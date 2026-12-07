"""Training backend contract and telemetry.

The telemetry fields are not decoration: the decision cascade and the cause
attribution both read them.  ``train_loss_first``/``train_loss_final`` separate
"the data was wrong" from "the optimiser did nothing"; ``grad_norm_cv``
separates "the learning rate is too high" from "the rank is too small"; and
``train_fit_delta`` -- how much better the model solves *its own training
examples* afterwards -- is the single most informative number for telling a data
problem from a training problem.  A backend that cannot report a field leaves it
``None`` and the attribution simply drops that indicator instead of guessing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence

__all__ = ["TrainingConfig", "TrainingResult", "TrainingBackend"]


@dataclass
class TrainingConfig:
    learning_rate: float = 1e-4
    epochs: int = 2
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: Sequence[str] = ("q_proj", "k_proj", "v_proj", "o_proj",
                                     "gate_proj", "up_proj", "down_proj")
    batch_size: int = 2
    gradient_accumulation: int = 4
    max_sequence_length: int = 1024
    warmup_ratio: float = 0.06
    weight_decay: float = 0.0
    seed: int = 42
    validation_split: float = 0.15
    method: str = "lora"
    gradient_checkpointing: bool = True
    load_in_4bit: bool = False
    max_grad_norm: float = 1.0

    def as_dict(self) -> Dict[str, Any]:
        return {
            "method": self.method, "learning_rate": self.learning_rate,
            "epochs": self.epochs, "lora_rank": self.lora_rank,
            "lora_alpha": self.lora_alpha, "lora_dropout": self.lora_dropout,
            "target_modules": list(self.target_modules),
            "batch_size": self.batch_size,
            "gradient_accumulation": self.gradient_accumulation,
            "effective_batch": self.batch_size * self.gradient_accumulation,
            "max_sequence_length": self.max_sequence_length,
            "warmup_ratio": self.warmup_ratio, "weight_decay": self.weight_decay,
            "seed": self.seed, "validation_split": self.validation_split,
            "gradient_checkpointing": self.gradient_checkpointing,
            "load_in_4bit": self.load_in_4bit, "max_grad_norm": self.max_grad_norm,
        }


@dataclass
class TrainingResult:
    adapter: Any                                  # path, object, or ability state
    adapter_id: str
    backend: str
    config: TrainingConfig
    #: Where the adapter lives on disk.  Every backend writes one, so a resumed
    #: process can reload the chain instead of starting from the base model.
    adapter_path: str = ""
    steps: int = 0
    train_loss_first: Optional[float] = None
    train_loss_final: Optional[float] = None
    val_loss_first: Optional[float] = None
    val_loss_final: Optional[float] = None
    loss_curve: List[float] = field(default_factory=list)
    val_curve: List[float] = field(default_factory=list)
    grad_norms: List[float] = field(default_factory=list)
    seconds: float = 0.0
    peak_memory_mb: Optional[float] = None
    trainable_parameters: Optional[int] = None
    total_parameters: Optional[int] = None
    tokens_seen: Optional[int] = None
    dataset_digest: str = ""
    evidence_class: str = "REAL"
    warnings: List[str] = field(default_factory=list)
    #: Present when this round continued a parent adapter: what the parent's
    #: LoRA structure actually is, next to what was requested.
    structural_comparison: Optional[Dict[str, Any]] = None

    @property
    def train_loss_drop(self) -> Optional[float]:
        if self.train_loss_first is None or self.train_loss_final is None:
            return None
        if self.train_loss_first <= 0:
            return None
        return (self.train_loss_first - self.train_loss_final) / self.train_loss_first

    @property
    def val_loss_delta(self) -> Optional[float]:
        if self.val_loss_first is None or self.val_loss_final is None:
            return None
        return self.val_loss_final - self.val_loss_first

    @property
    def grad_norm_cv(self) -> Optional[float]:
        if len(self.grad_norms) < 3:
            return None
        mean = math.fsum(self.grad_norms) / len(self.grad_norms)
        if mean <= 1e-9:
            return None
        var = math.fsum((g - mean) ** 2 for g in self.grad_norms) / (len(self.grad_norms) - 1)
        return math.sqrt(var) / mean

    def as_dict(self) -> Dict[str, Any]:
        return {
            "adapter_id": self.adapter_id,
            "adapter_path": self.adapter_path,
            "backend": self.backend,
            "evidence_class": self.evidence_class,
            "config": self.config.as_dict(),
            "steps": self.steps,
            "train_loss_first": self.train_loss_first,
            "train_loss_final": self.train_loss_final,
            "train_loss_drop": (round(self.train_loss_drop, 6)
                                if self.train_loss_drop is not None else None),
            "val_loss_first": self.val_loss_first,
            "val_loss_final": self.val_loss_final,
            "val_loss_delta": (round(self.val_loss_delta, 6)
                               if self.val_loss_delta is not None else None),
            "grad_norm_cv": (round(self.grad_norm_cv, 6)
                             if self.grad_norm_cv is not None else None),
            "loss_curve": [round(v, 5) for v in self.loss_curve],
            "val_curve": [round(v, 5) for v in self.val_curve],
            "seconds": round(self.seconds, 2),
            "peak_memory_mb": self.peak_memory_mb,
            "trainable_parameters": self.trainable_parameters,
            "total_parameters": self.total_parameters,
            "trainable_share": (round(self.trainable_parameters / self.total_parameters, 6)
                                if self.trainable_parameters and self.total_parameters
                                else None),
            "tokens_seen": self.tokens_seen,
            "dataset_digest": self.dataset_digest,
            "warnings": self.warnings,
            "structural_comparison": self.structural_comparison,
        }


class TrainingBackend:
    name = "abstract"
    evidence_class = "REAL"

    def train(self, rows: Sequence[Mapping[str, Any]], config: TrainingConfig, *,
              adapter_id: str, base_adapter: Any = None) -> TrainingResult:
        raise NotImplementedError

    def release(self) -> None:
        """Free accelerator memory."""
