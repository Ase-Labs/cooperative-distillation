"""Real LoRA / QLoRA training with transformers + peft.

One backend, deliberately.  The plan says the prototype should support exactly
one training backend, and this is it: ``transformers`` + ``peft``, with an
optional 4-bit base for a 1B-3B student on a single consumer GPU.

Points where a short micro-run differs from ordinary fine-tuning, and which are
handled here rather than left to defaults:

* **Loss on the answer only.**  With 40 examples, computing the loss over the
  prompt as well teaches the model to reproduce instructions.  Prompt tokens are
  masked to ``-100``.
* **A held-out validation slice** is carved out of the micro-dataset by index
  (deterministic, no shuffling), because ``val_loss`` rising while ``train_loss``
  falls is the signal the attribution needs to call overfitting.
* **Per-step gradient norms are recorded**, which is what makes the
  "training problem" branch of the attribution decidable instead of a guess.
* **The adapter is saved as its own directory per round** and never merged, so
  every accepted change is reversible by pointing at the previous directory --
  the plan's requirement that any accepted change can be rolled back.

Imports are lazy: this module can be imported on a machine without torch, and
only raises when :meth:`LoraTrainer.train` is actually called.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from .base import TrainingBackend, TrainingConfig, TrainingResult

__all__ = ["LoraTrainer", "PROMPT_TEMPLATE", "StructuralAdapterMismatch",
           "check_parent_structure"]


class StructuralAdapterMismatch(RuntimeError):
    """The requested LoRA shape differs from the parent adapter's actual shape.

    PEFT continues training the *parent's* modules; a new rank in the request is
    silently ignored.  The round report would then state a rank the run never
    used, and the learning profile would attribute an outcome to a structure that
    was never trained.  So this raises instead.
    """

    code = "STRUCTURAL_ADAPTER_CONFIG_MISMATCH"


def check_parent_structure(parent_adapter: str | Path,
                           config: TrainingConfig) -> Dict[str, Any]:
    """Compare a requested configuration against a parent adapter on disk.

    Returns the comparison; raises :class:`StructuralAdapterMismatch` when the
    structural fields differ.  Inside a cumulative adapter chain, v0.1.1 freezes
    ``lora_rank``, ``lora_alpha``, ``lora_dropout`` and ``target_modules``.
    Adaptive changes are limited to learning rate, epochs and the dataset.
    """
    root = Path(parent_adapter)
    path = root / "adapter_config.json"
    if not path.is_file():
        raise StructuralAdapterMismatch(
            "%s: parent adapter at %s has no adapter_config.json, so its structure "
            "cannot be verified. Refusing to continue a chain blind."
            % (StructuralAdapterMismatch.code, root))
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise StructuralAdapterMismatch(
            "%s: cannot read %s (%s)" % (StructuralAdapterMismatch.code, path, exc)
        ) from exc

    parent_targets = payload.get("target_modules") or []
    if isinstance(parent_targets, str):
        parent_targets = [parent_targets]
    parent = {
        "lora_rank": payload.get("r"),
        "lora_alpha": payload.get("lora_alpha"),
        "lora_dropout": payload.get("lora_dropout"),
        "target_modules": sorted(str(t) for t in parent_targets),
    }
    requested = {
        "lora_rank": config.lora_rank,
        "lora_alpha": config.lora_alpha,
        "lora_dropout": config.lora_dropout,
        "target_modules": sorted(str(t) for t in config.target_modules),
    }
    differences = []
    for field_name in ("lora_rank", "lora_alpha", "lora_dropout"):
        if parent[field_name] is None:
            continue
        if isinstance(parent[field_name], float) or isinstance(requested[field_name], float):
            if abs(float(parent[field_name]) - float(requested[field_name])) > 1e-9:
                differences.append((field_name, parent[field_name],
                                    requested[field_name]))
        elif parent[field_name] != requested[field_name]:
            differences.append((field_name, parent[field_name], requested[field_name]))
    # target modules: the parent's set must be a subset of what is requested,
    # because PEFT can only train what the parent adapter already wraps
    if parent["target_modules"] and not set(parent["target_modules"]).issubset(
            set(requested["target_modules"])):
        differences.append(("target_modules", parent["target_modules"],
                            requested["target_modules"]))
    comparison = {"parent": parent, "requested": requested,
                  "parent_path": str(root),
                  "differences": [{"field": f, "parent": p, "requested": r}
                                  for f, p, r in differences]}
    if differences:
        raise StructuralAdapterMismatch(
            "%s: continuing adapter %s but the requested LoRA structure differs "
            "(%s). Inside a cumulative chain the structure is frozen in v0.1.1; "
            "PEFT would keep training the parent's shape while the report claimed "
            "the new one. Either keep the structure, or start a new chain from the "
            "base checkpoint."
            % (StructuralAdapterMismatch.code, root,
               "; ".join("%s parent=%r requested=%r" % (f, p, r)
                         for f, p, r in differences)))
    return comparison


PROMPT_TEMPLATE = ("### Task\n{instruction}\n\n### Input\n{input}\n\n"
                   "### Corrected function\n")


class LoraTrainer(TrainingBackend):
    name = "transformers_peft"
    evidence_class = "REAL"

    def __init__(self, model_path: str, adapter_root: str, *,
                 device: str = "auto", dtype: str = "auto",
                 trust_remote_code: bool = False,
                 chat_template: bool = True,
                 log_dir: Optional[str] = None) -> None:
        self.model_path = model_path
        self.adapter_root = Path(adapter_root)
        self.device = device
        self.dtype = dtype
        self.trust_remote_code = trust_remote_code
        self.chat_template = chat_template
        self.log_dir = log_dir
        self._model = None
        self._tokenizer = None

    # ------------------------------------------------------------------ setup
    def _load(self, config: TrainingConfig):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        kwargs: Dict[str, Any] = {"trust_remote_code": self.trust_remote_code}
        kwargs["torch_dtype"] = "auto" if self.dtype == "auto" else getattr(torch, self.dtype)
        if self.device != "cpu":
            kwargs["device_map"] = self.device
        if config.load_in_4bit:
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
        tokenizer = AutoTokenizer.from_pretrained(
            self.model_path, trust_remote_code=self.trust_remote_code)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(self.model_path, **kwargs)
        model.config.use_cache = False
        return model, tokenizer

    # -------------------------------------------------------------- encoding
    def _encode(self, tokenizer, row: Mapping[str, Any], max_length: int
                ) -> Optional[Dict[str, Any]]:
        instruction = str(row.get("instruction") or "")
        user_input = str(row.get("input") or "")
        answer = str(row.get("output") or "")
        if self.chat_template and getattr(tokenizer, "chat_template", None):
            prompt = tokenizer.apply_chat_template(
                [{"role": "user",
                  "content": instruction + (("\n\n" + user_input) if user_input else "")}],
                tokenize=False, add_generation_prompt=True)
        else:
            prompt = PROMPT_TEMPLATE.format(instruction=instruction, input=user_input)
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        answer_ids = tokenizer(answer + (tokenizer.eos_token or ""),
                               add_special_tokens=False)["input_ids"]

        # Truncation must never eat the answer.  Cutting the sequence from the
        # right can leave an example whose every label is masked; a batch of
        # those computes a mean over zero tokens, the loss becomes NaN, and the
        # symptom looks exactly like "the optimiser did nothing" -- which the
        # cause attribution would then blame on the training configuration.  So
        # the *prompt* is truncated from the left instead, keeping its tail (the
        # part closest to the answer, which carries the instruction).
        if len(answer_ids) >= max_length:
            return None                      # answer alone does not fit: unusable
        room = max_length - len(answer_ids)
        if len(prompt_ids) > room:
            prompt_ids = prompt_ids[-room:]
        input_ids = prompt_ids + answer_ids
        labels = [-100] * len(prompt_ids) + list(answer_ids)
        assert len(labels) == len(input_ids)
        assert any(label != -100 for label in labels)
        return {"input_ids": input_ids, "labels": labels,
                "attention_mask": [1] * len(input_ids),
                "prompt_tokens": len(prompt_ids),
                "answer_tokens": len(answer_ids)}

    # ----------------------------------------------------------------- train
    def train(self, rows: Sequence[Mapping[str, Any]], config: TrainingConfig, *,
              adapter_id: str, base_adapter: Any = None) -> TrainingResult:
        try:
            import torch
            from peft import LoraConfig, PeftModel, get_peft_model
            from torch.utils.data import DataLoader
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError(
                "real LoRA training needs torch, transformers, peft and accelerate:\n"
                "  pip install torch --index-url https://download.pytorch.org/whl/cu121\n"
                "  pip install transformers peft accelerate datasets\n"
                "Until then run the experiment with training.backend: simulated, "
                "which validates the pipeline but produces no evidence."
            ) from exc

        if not rows:
            raise ValueError("refusing to train on an empty dataset")

        started = time.monotonic()
        torch.manual_seed(config.seed)
        model, tokenizer = self._load(config)

        if config.load_in_4bit:
            from peft import prepare_model_for_kbit_training
            model = prepare_model_for_kbit_training(
                model, use_gradient_checkpointing=config.gradient_checkpointing)
        elif config.gradient_checkpointing:
            model.gradient_checkpointing_enable()

        warnings: List[str] = []
        structural_comparison: Optional[Dict[str, Any]] = None
        if base_adapter:
            # continue from the previous accepted adapter -- but only if the
            # requested structure is the one the parent actually has
            structural_comparison = check_parent_structure(base_adapter, config)
            model = PeftModel.from_pretrained(model, str(base_adapter),
                                              is_trainable=True)
            warnings.append("continued from adapter %s; structure verified "
                            "(rank %s, alpha %s, %d target modules)"
                            % (base_adapter,
                               structural_comparison["parent"]["lora_rank"],
                               structural_comparison["parent"]["lora_alpha"],
                               len(structural_comparison["parent"]["target_modules"])))
        else:
            available = {name.split(".")[-1] for name, _ in model.named_modules()}
            targets = [m for m in config.target_modules if m in available]
            if not targets:
                targets = sorted(available & {"q_proj", "k_proj", "v_proj", "o_proj",
                                              "c_attn", "query_key_value", "Wqkv"})
            if not targets:
                raise RuntimeError(
                    "none of the configured LoRA target modules exist in this model; "
                    "inspect model.named_modules() and set training.target_modules")
            model = get_peft_model(model, LoraConfig(
                r=config.lora_rank, lora_alpha=config.lora_alpha,
                lora_dropout=config.lora_dropout, bias="none",
                task_type="CAUSAL_LM", target_modules=targets))
            warnings.append("LoRA target modules: %s" % ", ".join(targets))

        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())

        encoded: List[Dict[str, Any]] = []
        dropped: List[str] = []
        for row in rows:
            item = self._encode(tokenizer, row, config.max_sequence_length)
            if item is None:
                dropped.append(str(row.get("example_id", "?")))
                continue
            encoded.append(item)
        if dropped:
            warnings.append(
                "%d example(s) dropped: the target answer alone exceeds "
                "max_sequence_length=%d (%s). Raise the limit or shorten the "
                "answers -- silently truncating them would train the model on "
                "half a function." % (len(dropped), config.max_sequence_length,
                                      ", ".join(dropped[:5])))
        if not encoded:
            raise ValueError(
                "no example survived tokenisation at max_sequence_length=%d; "
                "nothing can be trained" % config.max_sequence_length)
        prompt_share = (sum(e["prompt_tokens"] for e in encoded)
                        / max(1, sum(e["prompt_tokens"] + e["answer_tokens"]
                                     for e in encoded)))
        warnings.append("loss is computed on the answer only; %.0f%% of the "
                        "tokens are masked prompt" % (100.0 * prompt_share))
        split = max(1, int(round(len(encoded) * config.validation_split))) \
            if config.validation_split > 0 else 0
        # deterministic split: every k-th example, so both halves stay representative
        stride = max(2, len(encoded) // split) if split else 0
        val_index = set(range(0, len(encoded), stride)) if split else set()
        val_index = set(sorted(val_index)[:split])
        train_set = [e for i, e in enumerate(encoded) if i not in val_index]
        val_set = [encoded[i] for i in sorted(val_index)]
        if not train_set:
            train_set = encoded
            val_set = []

        pad_id = tokenizer.pad_token_id or 0

        def collate(batch):
            width = max(len(b["input_ids"]) for b in batch)
            # only the three model inputs go to the GPU; prompt_tokens and
            # answer_tokens are bookkeeping and would be passed to forward()
            return {
                "input_ids": torch.tensor([b["input_ids"] + [pad_id] * (width - len(b["input_ids"]))
                                           for b in batch], dtype=torch.long),
                "attention_mask": torch.tensor(
                    [b["attention_mask"] + [0] * (width - len(b["attention_mask"]))
                     for b in batch], dtype=torch.long),
                "labels": torch.tensor([b["labels"] + [-100] * (width - len(b["labels"]))
                                        for b in batch], dtype=torch.long),
            }

        loader = DataLoader(train_set, batch_size=config.batch_size, shuffle=False,
                            collate_fn=collate)
        val_loader = DataLoader(val_set, batch_size=config.batch_size, shuffle=False,
                                collate_fn=collate) if val_set else None

        steps_per_epoch = max(1, math.ceil(len(loader) / config.gradient_accumulation))
        total_steps = steps_per_epoch * config.epochs
        optimiser = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=config.learning_rate, weight_decay=config.weight_decay)
        from transformers import get_cosine_schedule_with_warmup
        scheduler = get_cosine_schedule_with_warmup(
            optimiser, int(total_steps * config.warmup_ratio), total_steps)

        device = next(model.parameters()).device
        loss_curve: List[float] = []
        val_curve: List[float] = []
        grad_norms: List[float] = []
        tokens_seen = 0
        model.train()
        step = 0
        for epoch in range(config.epochs):
            optimiser.zero_grad(set_to_none=True)
            for index, batch in enumerate(loader):
                batch = {k: v.to(device) for k, v in batch.items()}
                tokens_seen += int(batch["attention_mask"].sum().item())
                loss = model(**batch).loss / config.gradient_accumulation
                if not torch.isfinite(loss):
                    raise RuntimeError(
                        "loss is %s at epoch %d step %d. This is almost always a "
                        "fully masked batch or a learning rate far too high; both "
                        "would otherwise be misread as 'the optimiser did nothing'."
                        % (loss.item(), epoch, index))
                loss.backward()
                if (index + 1) % config.gradient_accumulation == 0 or index + 1 == len(loader):
                    norm = torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad],
                        config.max_grad_norm)
                    grad_norms.append(float(norm))
                    optimiser.step()
                    scheduler.step()
                    optimiser.zero_grad(set_to_none=True)
                    step += 1
                loss_curve.append(float(loss.item() * config.gradient_accumulation))
            if val_loader is not None:
                model.eval()
                totals: List[float] = []
                with torch.inference_mode():
                    for batch in val_loader:
                        batch = {k: v.to(device) for k, v in batch.items()}
                        totals.append(float(model(**batch).loss.item()))
                val_curve.append(sum(totals) / len(totals) if totals else float("nan"))
                model.train()

        adapter_dir = self.adapter_root / adapter_id
        adapter_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(adapter_dir))
        tokenizer.save_pretrained(str(adapter_dir))
        (adapter_dir / "training_config.json").write_text(
            json.dumps(config.as_dict(), indent=2), encoding="utf-8")

        peak: Optional[float] = None
        if torch.cuda.is_available():
            peak = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

        self._model = model
        self._tokenizer = tokenizer
        return TrainingResult(
            adapter_path=str(adapter_dir),
            adapter=str(adapter_dir),
            adapter_id=adapter_id,
            backend=self.name,
            config=config,
            steps=step,
            train_loss_first=loss_curve[0] if loss_curve else None,
            train_loss_final=(sum(loss_curve[-max(1, len(loader) // 2):])
                              / max(1, len(loss_curve[-max(1, len(loader) // 2):])))
            if loss_curve else None,
            val_loss_first=val_curve[0] if val_curve else None,
            val_loss_final=val_curve[-1] if val_curve else None,
            loss_curve=loss_curve,
            val_curve=val_curve,
            grad_norms=grad_norms,
            seconds=time.monotonic() - started,
            peak_memory_mb=peak,
            trainable_parameters=trainable,
            total_parameters=total,
            tokens_seen=tokens_seen,
            evidence_class=self.evidence_class,
            warnings=warnings,
            structural_comparison=structural_comparison,
        )

    def release(self) -> None:
        self._model = None
        self._tokenizer = None
        try:
            import gc

            import torch
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:  # pragma: no cover
            pass
