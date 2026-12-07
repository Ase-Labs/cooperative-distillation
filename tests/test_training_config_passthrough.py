"""The whole training configuration must reach the backend.

The defect these tests exist for: v0.1.0 built the round's ``TrainingConfig``
from five values and let every other field fall back to the Python default.
The report still showed plausible numbers -- because the Python defaults
happened to equal the YAML defaults.  Change ``batch_size`` in ``training.yaml``
and the report would keep saying 2 while the backend trained with 2 for a
different reason.  So the test uses values nobody would choose by accident.
"""

from __future__ import annotations

import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import pytest

from cooperative_distillation.algorithms.decision import Thresholds
from cooperative_distillation.algorithms.proposal import (DesignSpace, ProposalEngine,
                                                          RoundConfig)
from cooperative_distillation.artifacts import RunStore
from cooperative_distillation.controller.round_controller import RoundController
from cooperative_distillation.curriculum.cooperation import (CooperationEngine,
                                                             PromptLibrary)
from cooperative_distillation.dataset.builder import DatasetBuilder
from cooperative_distillation.dataset.validator import DatasetValidator
from cooperative_distillation.diagnosis.engine import DiagnosisEngine
from cooperative_distillation.evaluation.engine import EvaluationEngine
from cooperative_distillation.providers.mock import MockTeacherProvider
from cooperative_distillation.sandbox.runner import SandboxRunner
from cooperative_distillation.student.runner import SimulatedAbility, SimulatedStudent
from cooperative_distillation.tasks.generator import generate_pools
from cooperative_distillation.training.base import TrainingConfig, TrainingResult
from cooperative_distillation.training.simulated import SimulatedTrainer

ROOT = Path(__file__).resolve().parents[1]

#: deliberately unusual: no default anywhere in the project has these values
ODD = dict(batch_size=7, gradient_accumulation=3, max_sequence_length=333,
           lora_dropout=0.17, validation_split=0.21, max_grad_norm=0.73,
           warmup_ratio=0.11, weight_decay=0.013, gradient_checkpointing=False,
           target_modules=("q_proj", "v_proj"), method="lora")

#: the only five the round proposal is allowed to override
ADAPTIVE_FIELDS = ("learning_rate", "epochs", "lora_rank", "lora_alpha", "seed")

_POOLS = None


def pools():
    global _POOLS
    if _POOLS is None:
        _POOLS = generate_pools(verify=False)
    return {
        "diagnosis": _POOLS["diagnosis"][:6],
        "development": _POOLS["development"][:6],
        "hidden_test": ([t for t in _POOLS["hidden_test"] if t.slice == "target"][:6]
                        + [t for t in _POOLS["hidden_test"] if t.slice == "transfer"][:6]),
        "retention": _POOLS["retention"][:4],
    }


class RecordingTrainer(SimulatedTrainer):
    """A trainer that keeps every configuration it was handed."""

    def __init__(self) -> None:
        super().__init__()
        self.seen: List[TrainingConfig] = []
        self.released = 0

    def train(self, rows: Sequence[Mapping[str, Any]], config: TrainingConfig,
              **kwargs: Any) -> TrainingResult:
        self.seen.append(config)
        return super().train(rows, config, **kwargs)

    def release(self) -> None:
        self.released += 1
        super().release()


def controller(root: Path, base: TrainingConfig, *, base_seed: int = 1000):
    runner = SandboxRunner(timeout_seconds=10.0)
    trainer = RecordingTrainer()
    control = RoundController(
        store=RunStore(root), pools=pools(),
        student=SimulatedStudent(SimulatedAbility(version="student-v0.0")),
        evaluation=EvaluationEngine(runner, workers=4), trainer=trainer,
        validator=DatasetValidator(runner=runner, min_accepted=4,
                                   target_skill="python_exception_handling"),
        builder=DatasetBuilder(),
        cooperation=CooperationEngine(PromptLibrary(str(ROOT / "protocols"))),
        diagnosis_engine=DiagnosisEngine(),
        proposal_engine=ProposalEngine(DesignSpace(size_min=8, size_max=30)),
        base_training_config=base, thresholds=Thresholds(bootstrap_iterations=200),
        repeat_runs=1, evidence_class="SIMULATION", require_approval=False,
        base_seed=base_seed)
    return control, trainer


def one_round(root: Path, base: TrainingConfig, config: RoundConfig, *, index: int = 1):
    control, trainer = controller(root, base)
    baseline = control.evaluate_all(label="baseline", repeats=1)
    outcome = control.run_round(
        index=index, arm="B",
        designer_provider=MockTeacherProvider(name="teacher_a", plant_defects=True),
        critic_provider=None, baseline=baseline, config=config)
    return outcome, trainer, control


# --------------------------------------------------------------------------
# resolution, without running a round
# --------------------------------------------------------------------------

def test_resolution_keeps_every_non_adaptive_field():
    base = replace(TrainingConfig(), **ODD)
    control, _ = controller(Path(tempfile.mkdtemp()), base)
    resolved = control.resolve_training_config(
        RoundConfig(learning_rate=3.7e-5, epochs=5, lora_rank=8, lora_alpha=64), 3)
    for field, value in ODD.items():
        actual = getattr(resolved, field)
        if isinstance(value, tuple):
            assert tuple(actual) == value, field
        else:
            assert actual == value, "%s became %r" % (field, actual)


def test_resolution_overrides_exactly_the_five_adaptive_fields():
    base = replace(TrainingConfig(), **ODD)
    control, _ = controller(Path(tempfile.mkdtemp()), base, base_seed=1000)
    proposal = RoundConfig(learning_rate=3.7e-5, epochs=5, lora_rank=8, lora_alpha=64)
    resolved = control.resolve_training_config(proposal, 3)

    assert resolved.learning_rate == pytest.approx(3.7e-5)
    assert resolved.epochs == 5
    assert resolved.lora_rank == 8
    assert resolved.lora_alpha == 64
    assert resolved.seed == 1003                      # base_seed + index

    changed = {name for name in base.as_dict()
               if base.as_dict()[name] != resolved.as_dict()[name]}
    # effective_batch is derived, not configured
    changed.discard("effective_batch")
    assert changed == set(ADAPTIVE_FIELDS), changed


def test_a_changed_base_config_changes_the_resolved_config():
    """Guards against the failure mode that hid the bug: matching defaults."""
    root = Path(tempfile.mkdtemp())
    plain, _ = controller(root, TrainingConfig())
    odd, _ = controller(root, replace(TrainingConfig(), **ODD))
    proposal = RoundConfig()
    a = plain.resolve_training_config(proposal, 1)
    b = odd.resolve_training_config(proposal, 1)
    assert a.batch_size != b.batch_size
    assert a.as_dict() != b.as_dict()


# --------------------------------------------------------------------------
# the values must actually arrive at the backend
# --------------------------------------------------------------------------

def test_unusual_values_reach_the_training_backend():
    base = replace(TrainingConfig(), **ODD)
    outcome, trainer, _ = one_round(Path(tempfile.mkdtemp()), base,
                                   RoundConfig(dataset_size=16, epochs=5,
                                               lora_rank=8, lora_alpha=64,
                                               learning_rate=3.7e-5))
    assert len(trainer.seen) == 1, "training did not happen exactly once"
    arrived = trainer.seen[0]
    assert arrived.batch_size == 7
    assert arrived.gradient_accumulation == 3
    assert arrived.max_sequence_length == 333
    assert arrived.lora_dropout == pytest.approx(0.17)
    assert arrived.validation_split == pytest.approx(0.21)
    assert arrived.max_grad_norm == pytest.approx(0.73)
    assert tuple(arrived.target_modules) == ("q_proj", "v_proj")
    assert arrived.gradient_checkpointing is False
    # and the adaptive five arrived from the proposal, not from the base
    assert arrived.epochs == 5 and arrived.lora_rank == 8
    assert arrived.learning_rate == pytest.approx(3.7e-5)
    assert outcome.training is not None


def test_the_training_artifact_stores_the_resolved_configuration():
    root = Path(tempfile.mkdtemp())
    base = replace(TrainingConfig(), **ODD)
    outcome, trainer, _ = one_round(root, base,
                                    RoundConfig(dataset_size=16, epochs=5,
                                                lora_rank=8, lora_alpha=64))
    stored = RunStore(root).read_json("B/round_001/07_training.json")
    config = stored["config"]
    assert config["batch_size"] == 7
    assert config["gradient_accumulation"] == 3
    assert config["effective_batch"] == 21
    assert config["max_sequence_length"] == 333
    assert config["lora_dropout"] == pytest.approx(0.17)
    assert config["validation_split"] == pytest.approx(0.21)
    assert config["max_grad_norm"] == pytest.approx(0.73)
    assert config["target_modules"] == ["q_proj", "v_proj"]
    # the artifact says which fields the proposal moved, so a reader can tell
    # an adaptive value from a configured one
    assert set(stored["adaptive_overrides"]) == set(ADAPTIVE_FIELDS)
    assert config == trainer.seen[0].as_dict()


def test_the_validation_artifact_repeats_the_resolved_configuration():
    """The gate a human approves must show what will be trained."""
    root = Path(tempfile.mkdtemp())
    base = replace(TrainingConfig(), **ODD)
    one_round(root, base, RoundConfig(dataset_size=16, epochs=5))
    stored = RunStore(root).read_json("B/round_001/06_validation.json")
    resolved = stored["resolved_training_config"]
    assert resolved["batch_size"] == 7
    assert resolved["max_sequence_length"] == 333
    assert resolved["epochs"] == 5


def test_the_history_record_carries_the_resolved_configuration():
    root = Path(tempfile.mkdtemp())
    base = replace(TrainingConfig(), **ODD)
    outcome, trainer, _ = one_round(root, base, RoundConfig(dataset_size=16))
    record = outcome.training
    assert record is not None
    config = record.config.as_dict() if hasattr(record.config, "as_dict") \
        else dict(record.config)
    assert config["batch_size"] == 7
    assert config["validation_split"] == pytest.approx(0.21)


def _prereg(training: Mapping[str, Any]):
    from cooperative_distillation.preregistration import Preregistration
    return Preregistration(
        experiment_id="config-test", target_skill="python_exception_handling",
        thresholds={"minimum_target_gain": 0.05}, pool_sizes={"development": 6},
        pool_digests={"development": "abc"}, student={"version": "student-v0.0"},
        teachers={}, training_defaults=dict(training), seeds={"base": 1000},
        max_rounds=1, control_arms=["B"])


def test_the_preregistration_pins_the_base_configuration():
    base = replace(TrainingConfig(), **ODD)
    payload = _prereg(base.as_dict()).as_dict()
    assert payload["training_defaults"]["batch_size"] == 7
    assert payload["training_defaults"]["max_sequence_length"] == 333
    # and the digest moves when the training configuration moves
    changed = _prereg(replace(base, batch_size=8).as_dict())
    assert _prereg(base.as_dict()).compute_digest() != changed.compute_digest()


def test_the_config_loader_reads_the_unusual_values_from_yaml():
    """A value in training.yaml must survive the loader, not just the dataclass."""
    from cooperative_distillation.config import load_config
    directory = Path(tempfile.mkdtemp())
    path = directory / "training.yaml"
    path.write_text(
        "training:\n"
        "  batch_size: 7\n"
        "  gradient_accumulation: 3\n"
        "  max_sequence_length: 333\n"
        "  lora_dropout: 0.17\n"
        "  validation_split: 0.21\n"
        "  max_grad_norm: 0.73\n"
        "  target_modules: [q_proj, v_proj]\n",
        encoding="utf-8")
    loaded = load_config(path).training
    assert loaded.batch_size == 7
    assert loaded.gradient_accumulation == 3
    assert loaded.max_sequence_length == 333
    assert loaded.lora_dropout == pytest.approx(0.17)
    assert loaded.validation_split == pytest.approx(0.21)
    assert loaded.max_grad_norm == pytest.approx(0.73)
    assert tuple(loaded.target_modules) == ("q_proj", "v_proj")
