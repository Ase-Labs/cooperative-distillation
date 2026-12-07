"""Producing student answers: three backends behind one interface.

``SimulatedStudent``
    A latent-ability model with no neural network in it.  It exists so that the
    entire loop -- diagnosis, cooperation, validation, training, evaluation,
    decision, proposal -- can be exercised end to end in seconds, and so that
    the *algorithms* can be tested against a known ground truth: the simulator
    has real per-category abilities, a real transfer coefficient and a real
    capacity ceiling, so one can check whether the attribution and the
    proposal engine actually recover them.  Its outputs are never evidence
    about a real model; every artifact produced with it is stamped
    ``evidence_class: "SIMULATION"``.

``ServerStudent``
    An OpenAI-compatible endpoint -- a GGUF of the student served by
    llama-server.  Correct for measuring the *base* model and for a
    fast baseline; it cannot carry a LoRA adapter unless the server was started
    with one.

``TransformersStudent``
    ``transformers`` + optional ``peft``.  This is the one that matters for the
    real experiment, because the adapter has to be attached, detached and
    swapped between rounds.  Imports are lazy so the rest of the project runs
    on a machine without torch.
"""

from __future__ import annotations

import hashlib
import math
import re
import time
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from ..algorithms.fingerprint import ast_fingerprint
from ..artifacts import sha256_json
from ..providers.base import ChatOptions
from ..tasks.model import Task
from .extract import Extraction, extract_code
from .identity import (AdapterRef, StudentState, adapter_reference,
                       checkpoint_identity)

__all__ = ["StudentAnswer", "Student", "SimulatedStudent", "ServerStudent",
           "TransformersStudent", "SYSTEM_PROMPT"]

SYSTEM_PROMPT = ("You are a careful Python developer. You repair small functions. "
                 "Answer with one ```python code block containing the complete "
                 "corrected function and nothing else.")


@dataclass
class StudentAnswer:
    task_id: str
    text: str
    extraction: Extraction
    latency_seconds: float = 0.0
    tokens: int = 0
    seed: int = 0
    backend: str = ""
    note: str = ""

    def as_dict(self, *, include_text: bool = True) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "task_id": self.task_id,
            "extraction": self.extraction.as_dict(),
            "latency_seconds": round(self.latency_seconds, 4),
            "tokens": self.tokens,
            "seed": self.seed,
            "backend": self.backend,
            "note": self.note,
        }
        if include_text:
            out["answer"] = self.text
            out["code"] = self.extraction.code
        return out


class Student:
    backend = "abstract"
    version = "student-v0"

    def answer(self, task: Task, *, seed: int = 0) -> StudentAnswer:
        raise NotImplementedError

    def attach_adapter(self, adapter: Any) -> None:
        raise NotImplementedError

    def detach_adapter(self) -> None:
        raise NotImplementedError

    def release(self) -> None:
        """Free accelerator memory (called by the resource arbiter)."""

    def state(self) -> StudentState:
        """Identity of the *current* weights, base plus adapter chain.

        A version string alone cannot do this job: base, base+adapter and a
        rolled-back state would all report the same name, and no measurement
        could be tied to the weights that produced it.
        """
        raise NotImplementedError

    def identity(self) -> Dict[str, Any]:
        return {"backend": self.backend, "version": self.version,
                "state": self.state().as_dict()}


# --------------------------------------------------------------------------
# simulated student
# --------------------------------------------------------------------------

def _unit(*parts: Any) -> float:
    blob = "|".join(str(p) for p in parts).encode("utf-8")
    digest = hashlib.blake2b(blob, digest_size=8).digest()
    return int.from_bytes(digest, "big") / float(1 << 64)


def _sigmoid(x: float) -> float:
    if x < -60:
        return 0.0
    if x > 60:
        return 1.0
    return 1.0 / (1.0 + math.exp(-x))


@dataclass
class SimulatedAbility:
    """Latent state of the simulated student.  This is the hidden truth."""

    base: float = -1.20
    per_category: Dict[str, float] = field(default_factory=dict)
    ceiling: float = 1.25
    discrimination: float = 1.35
    run_noise: float = 0.22
    memorised: Dict[str, str] = field(default_factory=dict)   # ast -> answer
    general_offset: float = 1.30        # retention pool is easier for the base model
    version: str = "student-v0.0"
    history: List[Dict[str, Any]] = field(default_factory=list)
    #: (adapter_id, digest) pairs, in application order -- the simulated
    #: equivalent of a real adapter chain, so state identity behaves the same way
    chain: List[Dict[str, str]] = field(default_factory=list)

    def theta(self, category: str) -> float:
        return self.base + self.per_category.get(category, 0.0)

    def clone(self, version: str) -> "SimulatedAbility":
        return SimulatedAbility(
            base=self.base, per_category=dict(self.per_category),
            ceiling=self.ceiling, discrimination=self.discrimination,
            run_noise=self.run_noise, memorised=dict(self.memorised),
            general_offset=self.general_offset, version=version,
            history=list(self.history), chain=[dict(c) for c in self.chain])

    def as_dict(self) -> Dict[str, Any]:
        return {"version": self.version, "base": round(self.base, 4),
                "per_category": {k: round(v, 4)
                                 for k, v in sorted(self.per_category.items())},
                "ceiling": self.ceiling, "memorised_structures": len(self.memorised),
                "general_offset": round(self.general_offset, 4),
                "chain": [dict(c) for c in self.chain]}

    def persistable(self) -> Dict[str, Any]:
        """Everything needed to reconstruct this state exactly.

        ``as_dict`` is a *report*: it rounds, and it counts the memorised
        structures instead of listing them.  Reconstructing an adapter after a
        process restart needs the state itself, which is what this returns.
        """
        return {"base": self.base, "per_category": dict(self.per_category),
                "ceiling": self.ceiling, "discrimination": self.discrimination,
                "run_noise": self.run_noise, "memorised": dict(self.memorised),
                "general_offset": self.general_offset, "version": self.version,
                "history": [dict(h) for h in self.history],
                "chain": [dict(c) for c in self.chain]}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SimulatedAbility":
        data = dict(payload)
        return cls(
            base=float(data.get("base", -1.20)),
            per_category={str(k): float(v)
                          for k, v in (data.get("per_category") or {}).items()},
            ceiling=float(data.get("ceiling", 1.25)),
            discrimination=float(data.get("discrimination", 1.35)),
            run_noise=float(data.get("run_noise", 0.22)),
            memorised={str(k): str(v)
                       for k, v in (data.get("memorised") or {}).items()},
            general_offset=float(data.get("general_offset", 1.30)),
            version=str(data.get("version", "student-v0.0")),
            history=[dict(h) for h in (data.get("history") or [])],
            chain=[{str(k): str(v) for k, v in dict(c).items()}
                   for c in (data.get("chain") or [])])

    def base_state_ability(self) -> "SimulatedAbility":
        """A copy with nothing learned: the base checkpoint of the simulation."""
        return SimulatedAbility(
            base=self.base, per_category={}, ceiling=self.ceiling,
            discrimination=self.discrimination, run_noise=self.run_noise,
            memorised={}, general_offset=1.30, version=self.version,
            history=[], chain=[])

    def base_identity(self) -> str:
        """Identity of the untouched simulated checkpoint."""
        return "simulated:" + sha256_json({
            "base": round(self.base, 6), "ceiling": self.ceiling,
            "discrimination": self.discrimination,
            "run_noise": self.run_noise})[:24]

    def state_digest(self) -> str:
        return sha256_json({"per_category": {k: round(v, 6) for k, v in
                                             sorted(self.per_category.items())},
                            "general_offset": round(self.general_offset, 6),
                            "memorised": sorted(self.memorised)})[:32]


class SimulatedStudent(Student):
    backend = "simulated"

    def __init__(self, ability: Optional[SimulatedAbility] = None) -> None:
        self.ability = ability or SimulatedAbility()
        self.base_ability = self.ability.base_state_ability()

    @property
    def version(self) -> str:  # type: ignore[override]
        return self.ability.version

    def attach_adapter(self, adapter: Any) -> None:
        if isinstance(adapter, SimulatedAbility):
            self.ability = adapter

    def detach_adapter(self) -> None:
        self.ability = self.base_ability.base_state_ability()

    def state(self) -> StudentState:
        refs = [AdapterRef(adapter_id=str(row.get("adapter_id")),
                           digest=str(row.get("digest")))
                for row in self.ability.chain]
        return StudentState.from_chain(self.ability.base_identity(), refs,
                                       backend=self.backend,
                                       label=self.ability.version)

    def answer(self, task: Task, *, seed: int = 0) -> StudentAnswer:
        started = time.monotonic()
        category = task.failure_category or task.family
        theta = self.ability.theta(category)
        if task.skill != "python_exception_handling":
            theta += self.ability.general_offset
        difficulty_logit = (task.difficulty - 2.5) * 0.8
        jitter = (_unit("jitter", seed, self.ability.version) - 0.5) * 2.0 \
            * self.ability.run_noise
        p = _sigmoid(self.ability.discrimination * (theta + jitter - difficulty_logit))

        fingerprint = task.ast_fingerprint()
        memorised = fingerprint is not None and fingerprint in self.ability.memorised
        if memorised:
            p = max(p, 0.94)

        draw = _unit(task.task_id, seed, self.ability.version)
        solved = draw < p
        if memorised and solved:
            code = self.ability.memorised[fingerprint]
            note = "reproduced a memorised training target"
        elif solved:
            code = task.reference_solution
            note = ""
        else:
            code = self._plausible_failure(task, draw)
            note = "simulated failure"
        text = "Here is the fix.\n\n```python\n%s```\n" % code
        # a small share of answers is malformed, as with a real small model
        if _unit("format", task.task_id, seed, self.ability.version) < 0.04:
            text = code
        extraction = extract_code(text, task.entry_point)
        return StudentAnswer(
            task_id=task.task_id, text=text, extraction=extraction,
            latency_seconds=time.monotonic() - started,
            tokens=max(1, len(text) // 4), seed=seed, backend=self.backend, note=note)

    @staticmethod
    def _plausible_failure(task: Task, draw: float) -> str:
        """Return code that is wrong the way a small model is wrong."""
        code = task.buggy_code
        mode = int(draw * 1000) % 4
        if mode == 0:
            return code                                        # no change at all
        if mode == 1:
            return re.sub(r"except\s+[^\n:]+:", "except Exception:", code, count=1)
        if mode == 2:
            return re.sub(r"except[^\n]*:", "except:", code, count=1)
        return code.replace("    return value", "    return None") \
            if "    return value" in code else code + "\n"

    def identity(self) -> Dict[str, Any]:
        return {"backend": self.backend, "version": self.version,
                "state": self.state().as_dict(),
                "ability": self.ability.as_dict(),
                "adapter": (self.ability.chain[-1]["adapter_id"]
                            if self.ability.chain else None),
                "warning": "simulated student: outputs are not evidence about any "
                           "real model"}


# --------------------------------------------------------------------------
# server-backed student
# --------------------------------------------------------------------------

class ServerStudent(Student):
    backend = "llama_server"

    def __init__(self, provider: Any, *, version: str = "student-server",
                 temperature: float = 0.2, max_tokens: int = 768,
                 system_prompt: str = SYSTEM_PROMPT) -> None:
        self.provider = provider
        self._version = version
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.system_prompt = system_prompt

    @property
    def version(self) -> str:  # type: ignore[override]
        return self._version

    def answer(self, task: Task, *, seed: int = 0) -> StudentAnswer:
        options = ChatOptions(temperature=self.temperature, max_tokens=self.max_tokens,
                              seed=seed, json_object=False)
        result = self.provider.chat(
            [{"role": "system", "content": self.system_prompt},
             {"role": "user", "content": task.prompt()}], options)
        extraction = extract_code(result.text, task.entry_point)
        return StudentAnswer(task_id=task.task_id, text=result.text,
                             extraction=extraction,
                             latency_seconds=result.latency_seconds,
                             tokens=result.completion_tokens, seed=seed,
                             backend=self.backend)

    def attach_adapter(self, adapter: Any) -> None:
        raise NotImplementedError(
            "a llama-server student cannot switch LoRA adapters at runtime; use the "
            "transformers backend for the training rounds")

    def detach_adapter(self) -> None:
        return None

    def state(self) -> StudentState:
        return StudentState(
            base_checkpoint_id="unverified:server:%s" % getattr(
                self.provider, "model", "unknown"),
            backend=self.backend, label=self._version)

    def identity(self) -> Dict[str, Any]:
        return {"backend": self.backend, "version": self._version,
                "state": self.state().as_dict(),
                "adapter": None,
                "provider": self.provider.identity()}


# --------------------------------------------------------------------------
# transformers / peft student
# --------------------------------------------------------------------------

class TransformersStudent(Student):
    backend = "transformers"

    def __init__(self, model_path: str, *, version: str = "student-v0.0",
                 device: str = "auto", dtype: str = "auto",
                 max_new_tokens: int = 640, temperature: float = 0.2,
                 top_p: float = 0.95, load_in_4bit: bool = False,
                 system_prompt: str = SYSTEM_PROMPT,
                 trust_remote_code: bool = False) -> None:
        self.model_path = model_path
        self._version = version
        self.device = device
        self.dtype = dtype
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.load_in_4bit = load_in_4bit
        self.system_prompt = system_prompt
        self.trust_remote_code = trust_remote_code
        self._model = None
        self._tokenizer = None
        self._adapter_name: Optional[str] = None
        self._adapter_chain: List[str] = []

    @property
    def version(self) -> str:  # type: ignore[override]
        return self._version

    # ------------------------------------------------------------------ setup
    def _ensure(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError(
                "the transformers student needs torch and transformers: "
                "pip install torch transformers peft accelerate") from exc
        kwargs: Dict[str, Any] = {"trust_remote_code": self.trust_remote_code}
        if self.dtype != "auto":
            kwargs["torch_dtype"] = getattr(torch, self.dtype)
        else:
            kwargs["torch_dtype"] = "auto"
        if self.device != "cpu":
            kwargs["device_map"] = self.device
        if self.load_in_4bit:
            try:
                from transformers import BitsAndBytesConfig
                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
            except ImportError:  # pragma: no cover
                pass
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_path, trust_remote_code=self.trust_remote_code)
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        self._model = AutoModelForCausalLM.from_pretrained(self.model_path, **kwargs)
        self._model.eval()

    # --------------------------------------------------------------- adapters
    def attach_adapter(self, adapter: Any) -> None:
        """``adapter`` is a path to a saved PEFT adapter directory."""
        self._ensure()
        try:
            from peft import PeftModel
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("attaching an adapter needs peft: pip install peft") from exc
        self.detach_adapter()
        self._model = PeftModel.from_pretrained(self._model, str(adapter))
        self._model.eval()
        self._adapter_name = str(adapter)
        self._adapter_chain = [str(adapter)]

    def detach_adapter(self) -> None:
        if self._adapter_name is None or self._model is None:
            return
        try:
            base = getattr(self._model, "base_model", None)
            if base is not None and hasattr(self._model, "unload"):
                self._model = self._model.unload()
        except Exception:  # noqa: BLE001 - fall back to a full reload
            self._model = None
            self._tokenizer = None
        self._adapter_name = None
        self._adapter_chain = []

    def release(self) -> None:
        self._model = None
        self._tokenizer = None
        self._adapter_name = None
        self._adapter_chain = []
        try:
            import gc

            import torch
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:  # pragma: no cover
            pass

    # ---------------------------------------------------------------- answer
    def answer(self, task: Task, *, seed: int = 0) -> StudentAnswer:
        self._ensure()
        import torch
        torch.manual_seed(seed)
        messages = [{"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": task.prompt()}]
        if getattr(self._tokenizer, "chat_template", None):
            prompt = self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True)
        else:
            prompt = "%s\n\n%s\n\n### Corrected function\n" % (
                self.system_prompt, task.prompt())
        inputs = self._tokenizer(prompt, return_tensors="pt")
        if hasattr(self._model, "device"):
            inputs = {k: v.to(self._model.device) for k, v in inputs.items()}
        started = time.monotonic()
        with torch.inference_mode():
            output = self._model.generate(
                **inputs, max_new_tokens=self.max_new_tokens,
                do_sample=self.temperature > 0.0, temperature=max(1e-4, self.temperature),
                top_p=self.top_p, pad_token_id=self._tokenizer.pad_token_id)
        generated = output[0][inputs["input_ids"].shape[-1]:]
        text = self._tokenizer.decode(generated, skip_special_tokens=True)
        extraction = extract_code(text, task.entry_point)
        return StudentAnswer(task_id=task.task_id, text=text, extraction=extraction,
                             latency_seconds=time.monotonic() - started,
                             tokens=int(generated.shape[-1]), seed=seed,
                             backend=self.backend)

    def state(self) -> StudentState:
        base = checkpoint_identity(self.model_path, label=Path(self.model_path).name
                                   if self.model_path else "student")
        refs: List[AdapterRef] = []
        for path in self._adapter_chain:
            refs.append(adapter_reference(path))
        return StudentState.from_chain(base, refs, backend=self.backend,
                                       label=self._version)

    def identity(self) -> Dict[str, Any]:
        return {"backend": self.backend, "version": self._version,
                "model_path": self.model_path, "adapter": self._adapter_name,
                "adapter_chain": list(self._adapter_chain),
                "state": self.state().as_dict(),
                "load_in_4bit": self.load_in_4bit}
