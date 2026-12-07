"""Configuration loading.

YAML if ``pyyaml`` is present, otherwise a JSON file with the same shape.  The
loader is strict about one thing only: unknown top-level sections are reported,
because a silently ignored ``evaluaton:`` typo has cost a full experiment run
before.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from .algorithms.decision import Thresholds
from .training.base import TrainingConfig

__all__ = ["ExperimentConfig", "TeacherConfig", "StudentConfig", "load_config",
           "SECTIONS"]

SECTIONS = ("experiment", "teachers", "student", "training", "evaluation", "panel",
            "datasets", "paths", "validation", "proposal", "sandbox", "execution")


def _read(path: str | Path) -> Dict[str, Any]:
    text = Path(path).read_text(encoding="utf-8")
    if str(path).endswith((".json",)):
        return json.loads(text)
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "reading %s needs pyyaml (pip install pyyaml), or supply the same "
            "configuration as .json" % path) from exc
    return yaml.safe_load(text) or {}


@dataclass
class TeacherConfig:
    role: str
    label: str = ""
    base_url: str = ""
    port: int = 0
    model: str = "server"
    model_path: str = ""
    device: str = "auto"
    context: int = 16384
    timeout_seconds: float = 900.0
    extra_args: str = ""
    api_key_env: str = ""
    role_first_round: str = ""
    #: External process hooks: only a stop that ran and was verified counts.
    start_command: str = ""
    stop_command: str = ""
    health_url: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class StudentConfig:
    model_path: str = "models/student_base"
    backend: str = "simulated"          # simulated | transformers | llama_server
    version: str = "student-v0.0"
    base_url: str = ""
    device: str = "auto"
    dtype: str = "auto"
    load_in_4bit: bool = False
    max_new_tokens: int = 640
    temperature: float = 0.2
    top_p: float = 0.95
    trust_remote_code: bool = False

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ExperimentConfig:
    experiment_id: str = "cooperative-distillation-001"
    target_skill: str = "python_exception_handling"
    max_rounds: int = 5
    min_examples: int = 20
    max_examples: int = 60
    human_approval_before_training: bool = True
    control_arms: List[str] = field(default_factory=lambda: ["A", "B", "C"])
    repeat_runs: int = 3
    base_seed: int = 1000
    teachers: List[TeacherConfig] = field(default_factory=list)
    student: StudentConfig = field(default_factory=StudentConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    training_backend: str = "simulated"
    thresholds: Thresholds = field(default_factory=Thresholds)
    panel_mode: str = "auto"
    panel_shared_port: int = 8080
    autopilot_path: str = ""
    dataset_dir: str = "datasets"
    runs_dir: str = "runs"
    adapters_dir: str = "models/adapters"
    protocols_dir: str = "protocols"
    schemas_dir: str = "schemas"
    sandbox_timeout: float = 10.0
    sandbox_memory_mb: int = 1024
    evaluation_workers: int = 4
    validation: Dict[str, Any] = field(default_factory=dict)
    proposal: Dict[str, Any] = field(default_factory=dict)
    #: How model-generated code is executed: host | wsl | docker.  See
    #: :mod:`cooperative_distillation.sandbox.isolation`.
    execution: Dict[str, Any] = field(default_factory=lambda: {"backend": "host"})
    unknown_sections: List[str] = field(default_factory=list)
    source_files: List[str] = field(default_factory=list)

    # ---------------------------------------------------------------- helpers
    def teacher(self, role: str) -> Optional[TeacherConfig]:
        for teacher in self.teachers:
            if teacher.role == role:
                return teacher
        return None

    @property
    def teacher_roles(self) -> List[str]:
        return [t.role for t in self.teachers]

    def as_dict(self) -> Dict[str, Any]:
        return {
            "experiment": {
                "id": self.experiment_id, "target_skill": self.target_skill,
                "max_rounds": self.max_rounds,
                "examples_per_round": {"minimum": self.min_examples,
                                       "maximum": self.max_examples},
                "human_approval_before_training": self.human_approval_before_training,
                "control_arms": self.control_arms, "base_seed": self.base_seed,
            },
            "teachers": [t.as_dict() for t in self.teachers],
            "student": self.student.as_dict(),
            "training": {**self.training.as_dict(), "backend": self.training_backend},
            "evaluation": {**self.thresholds.as_dict(), "repeat_runs": self.repeat_runs,
                           "workers": self.evaluation_workers},
            "panel": {"mode": self.panel_mode, "shared_port": self.panel_shared_port,
                      "autopilot_path": self.autopilot_path},
            "paths": {"datasets": self.dataset_dir, "runs": self.runs_dir,
                      "adapters": self.adapters_dir, "protocols": self.protocols_dir,
                      "schemas": self.schemas_dir},
            "sandbox": {"timeout_seconds": self.sandbox_timeout,
                        "memory_mb": self.sandbox_memory_mb},
            "validation": self.validation,
            "proposal": self.proposal,
            "execution": self.execution,
            "source_files": self.source_files,
            "unknown_sections": self.unknown_sections,
        }


def load_config(*paths: str | Path) -> ExperimentConfig:
    """Merge one or more configuration files, later files winning."""
    merged: Dict[str, Any] = {}
    sources: List[str] = []
    for path in paths:
        if not path:
            continue
        target = Path(path)
        if not target.exists():
            continue
        data = _read(target)
        sources.append(str(target))
        for key, value in (data or {}).items():
            if isinstance(value, Mapping) and isinstance(merged.get(key), dict):
                merged[key] = {**merged[key], **dict(value)}
            else:
                merged[key] = value

    unknown = [k for k in merged if k not in SECTIONS]
    experiment = dict(merged.get("experiment") or {})
    per_round = dict(experiment.get("examples_per_round") or {})
    teachers_raw = merged.get("teachers") or {}
    teachers: List[TeacherConfig] = []
    if isinstance(teachers_raw, Mapping):
        for role, spec in teachers_raw.items():
            spec = dict(spec or {})
            teachers.append(TeacherConfig(
                role=str(role), label=str(spec.get("label") or role),
                base_url=str(spec.get("base_url") or ""),
                port=int(spec.get("port") or 0),
                model=str(spec.get("model") or "server"),
                model_path=str(spec.get("model_path") or ""),
                device=str(spec.get("device") or "auto"),
                context=int(spec.get("context") or 16384),
                timeout_seconds=float(spec.get("timeout_seconds") or 900.0),
                extra_args=str(spec.get("extra_args") or ""),
                api_key_env=str(spec.get("api_key_env") or ""),
                role_first_round=str(spec.get("role_first_round") or ""),
                start_command=str(spec.get("start_command") or ""),
                stop_command=str(spec.get("stop_command") or ""),
                health_url=str(spec.get("health_url") or "")))
    elif isinstance(teachers_raw, Sequence):
        for spec in teachers_raw:
            spec = dict(spec or {})
            teachers.append(TeacherConfig(**{k: v for k, v in spec.items()
                                             if k in TeacherConfig.__annotations__}))

    student_raw = dict(merged.get("student") or {})
    student = StudentConfig(**{k: v for k, v in student_raw.items()
                              if k in StudentConfig.__annotations__})

    training_raw = dict(merged.get("training") or {})
    backend = str(training_raw.pop("backend", "simulated"))
    training = TrainingConfig(**{k: v for k, v in training_raw.items()
                                 if k in TrainingConfig.__annotations__})

    evaluation_raw = dict(merged.get("evaluation") or {})
    threshold_fields = set(Thresholds.__annotations__)
    alias = {
        "minimum_target_gain": "minimum_target_gain",
        "minimum_transfer_gain": "minimum_transfer_gain",
        "maximum_retention_loss": "maximum_retention_loss",
    }
    thresholds = Thresholds(**{alias.get(k, k): v for k, v in evaluation_raw.items()
                               if alias.get(k, k) in threshold_fields})

    panel = dict(merged.get("panel") or {})
    paths = dict(merged.get("paths") or {})
    sandbox = dict(merged.get("sandbox") or {})

    return ExperimentConfig(
        experiment_id=str(experiment.get("id") or experiment.get("experiment_id")
                          or "cooperative-distillation-001"),
        target_skill=str(experiment.get("target_skill") or "python_exception_handling"),
        max_rounds=int(experiment.get("max_rounds") or 5),
        min_examples=int(per_round.get("minimum") or 20),
        max_examples=int(per_round.get("maximum") or 60),
        human_approval_before_training=bool(
            experiment.get("human_approval_before_training", True)),
        control_arms=[str(a) for a in (experiment.get("control_arms") or ["A", "B", "C"])],
        repeat_runs=int(evaluation_raw.get("repeat_runs") or 3),
        base_seed=int(experiment.get("base_seed") or 1000),
        teachers=teachers,
        student=student,
        training=training,
        training_backend=backend,
        thresholds=thresholds,
        panel_mode=str(panel.get("mode") or "auto"),
        panel_shared_port=int(panel.get("shared_port") or 8080),
        autopilot_path=str(panel.get("autopilot_path") or ""),
        dataset_dir=str(paths.get("datasets") or "datasets"),
        runs_dir=str(paths.get("runs") or "runs"),
        adapters_dir=str(paths.get("adapters") or "models/adapters"),
        protocols_dir=str(paths.get("protocols") or "protocols"),
        schemas_dir=str(paths.get("schemas") or "schemas"),
        sandbox_timeout=float(sandbox.get("timeout_seconds") or 10.0),
        sandbox_memory_mb=int(sandbox.get("memory_mb") or 1024),
        evaluation_workers=int(evaluation_raw.get("workers") or 4),
        validation=dict(merged.get("validation") or {}),
        proposal=dict(merged.get("proposal") or {}),
        execution=dict(merged.get("execution") or {"backend": "host"}),
        unknown_sections=unknown,
        source_files=sources,
    )
