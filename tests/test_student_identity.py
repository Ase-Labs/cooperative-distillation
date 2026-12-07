"""Every set of weights has its own name.

The defect these tests exist for: ``TransformersStudent.version`` stayed
``student-v0.0`` while adapters were attached, trained on and rolled back.  The
base model, base+round-1, base+round-1+round-2 and a rolled-back state all
appeared in the learning profile under one identity, so no measurement could be
attributed to the weights that produced it.

The identity is a hash over the base checkpoint, the ordered adapter chain and
the parent state, which makes it sensitive to *history*: retraining round 2
from a different round-1 adapter yields a different id even when the file names
match.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Dict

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
from cooperative_distillation.student.identity import (BASE_STATE_PARENT, AdapterRef,
                                                       StudentState, adapter_reference,
                                                       checkpoint_identity)
from cooperative_distillation.student.runner import SimulatedAbility, SimulatedStudent
from cooperative_distillation.tasks.generator import generate_pools
from cooperative_distillation.training.base import TrainingConfig
from cooperative_distillation.training.simulated import SimulatedTrainer

ROOT = Path(__file__).resolve().parents[1]
_POOLS = None


def pools():
    global _POOLS
    if _POOLS is None:
        _POOLS = generate_pools(verify=False)
    return {
        "diagnosis": _POOLS["diagnosis"][:5],
        "development": _POOLS["development"][:5],
        "hidden_test": ([t for t in _POOLS["hidden_test"] if t.slice == "target"][:5]
                        + [t for t in _POOLS["hidden_test"] if t.slice == "transfer"][:5]),
        "retention": _POOLS["retention"][:4],
    }


def controller(root: Path, student: SimulatedStudent) -> RoundController:
    runner = SandboxRunner(timeout_seconds=10.0)
    return RoundController(
        store=RunStore(root), pools=pools(), student=student,
        evaluation=EvaluationEngine(runner, workers=4), trainer=SimulatedTrainer(),
        validator=DatasetValidator(runner=runner, min_accepted=4,
                                   target_skill="python_exception_handling"),
        builder=DatasetBuilder(),
        cooperation=CooperationEngine(PromptLibrary(str(ROOT / "protocols"))),
        diagnosis_engine=DiagnosisEngine(),
        proposal_engine=ProposalEngine(DesignSpace(size_min=8, size_max=24)),
        base_training_config=TrainingConfig(),
        thresholds=Thresholds(bootstrap_iterations=200), repeat_runs=1,
        evidence_class="SIMULATION", require_approval=False)


def fresh_student() -> SimulatedStudent:
    return SimulatedStudent(SimulatedAbility(version="student-v0.0"))


def one_round(control: RoundController, index: int, arm: str, *, parent: Any = None,
              baseline: Any = None):
    baseline = baseline if baseline is not None else \
        control.evaluate_all(label="baseline", repeats=1)
    return control.run_round(
        index=index, arm=arm,
        designer_provider=MockTeacherProvider(name="teacher_a", plant_defects=True),
        critic_provider=None, baseline=baseline,
        config=RoundConfig(dataset_size=12), parent_adapter=parent), baseline


# --------------------------------------------------------------------------
# the five required tests
# --------------------------------------------------------------------------

def test_base_state_is_identical_across_arms():
    """Two arms start from the same weights, so they start from the same id."""
    a = fresh_student().state()
    b = fresh_student().state()
    assert a.student_state_id == b.student_state_id
    assert a.parent_state_id == BASE_STATE_PARENT
    assert a.is_base is True

    # and across four arms in one experiment
    ids = {fresh_student().state().student_state_id for _ in "ABCD"}
    assert len(ids) == 1

    # a different base checkpoint is a different state, even with no adapters
    other = SimulatedStudent(SimulatedAbility(version="student-v0.0",
                                              base=0.9)).state()
    assert other.student_state_id != a.student_state_id


def test_attaching_adapter_changes_student_state_id():
    student = fresh_student()
    before = student.state().student_state_id
    trainer = SimulatedTrainer()
    result = trainer.train([{"instruction": "i", "input": "", "output": "o",
                             "bucket": "direct_solution", "difficulty": 2}],
                           TrainingConfig(), adapter_id="r001")
    student.attach_adapter(result.adapter)
    after = student.state()
    assert after.student_state_id != before
    assert len(after.adapter_chain) == 1
    assert after.adapter_chain[0].adapter_id == "r001"
    assert after.parent_state_id == before      # the chain remembers where it came from
    assert after.is_base is False


def test_detaching_adapter_restores_base_state_id():
    student = fresh_student()
    base = student.state().student_state_id
    trainer = SimulatedTrainer()
    result = trainer.train([{"instruction": "i", "input": "", "output": "o",
                             "bucket": "direct_solution", "difficulty": 2}],
                           TrainingConfig(), adapter_id="r001")
    student.attach_adapter(result.adapter)
    assert student.state().student_state_id != base
    student.detach_adapter()
    restored = student.state()
    assert restored.student_state_id == base
    assert restored.adapter_chain == []
    assert student.identity()["adapter"] is None


def test_two_adapter_revisions_have_distinct_state_ids():
    student = fresh_student()
    trainer = SimulatedTrainer()
    seen = [student.state().student_state_id]
    parent = None
    for index in (1, 2):
        result = trainer.train(
            [{"instruction": "i%d" % index, "input": "", "output": "o%d" % index,
              "bucket": "direct_solution", "difficulty": 2}],
            TrainingConfig(seed=index), adapter_id="r%03d" % index,
            base_adapter=parent)
        student.attach_adapter(result.adapter)
        seen.append(student.state().student_state_id)
        parent = result.adapter
    assert len(set(seen)) == 3, seen
    chain = student.state().adapter_chain
    assert [a.adapter_id for a in chain] == ["r001", "r002"]
    # depth grew: the second state is not the first with a new label
    assert len(chain) == 2


def test_evaluation_records_the_exact_student_state():
    root = Path(tempfile.mkdtemp())
    student = fresh_student()
    control = controller(root, student)
    outcome, _ = one_round(control, 1, "B")
    assert outcome.training is not None

    before = outcome.student_state_before["student_state_id"]
    evaluated = outcome.student_state_evaluated["student_state_id"]
    ended = outcome.student_state_after["student_state_id"]
    assert before != evaluated, "the after-measurement ran on the old weights"

    store = RunStore(root)
    evaluation = store.read_json("B/round_001/08_evaluation.json")
    for pool in evaluation["after"].values():
        assert pool["student_state_id"] == evaluated, \
            "an after-measurement was recorded against the wrong state"
    for pool in evaluation["before"].values():
        assert pool["student_state_id"] == before
    training = store.read_json("B/round_001/07_training.json")
    assert training["student_state_before"]["student_state_id"] == before
    decision = store.read_json("B/round_001/09_decision.json")
    assert decision["student_state_before"]["student_state_id"] == before
    assert decision["student_state_evaluated"]["student_state_id"] == evaluated
    # a discarded adapter must leave the student where it started -- and the
    # record must say so rather than claiming the evaluated state
    if outcome.decision.disposition not in ("ACCEPTED", "CANDIDATE"):
        assert ended == before


# --------------------------------------------------------------------------
# the identity itself
# --------------------------------------------------------------------------

def test_the_state_id_depends_on_the_order_of_the_chain():
    base = "qwen2.5-0.5b:abc"
    first = AdapterRef(adapter_id="r001", digest="aaa")
    second = AdapterRef(adapter_id="r002", digest="bbb")
    forward = StudentState.from_chain(base, [first, second])
    backward = StudentState.from_chain(base, [second, first])
    assert forward.student_state_id != backward.student_state_id


def test_the_state_id_depends_on_the_parent():
    """Retraining round 2 from a different round 1 is a different state."""
    base = "qwen2.5-0.5b:abc"
    adapter = AdapterRef(adapter_id="r002", digest="bbb")
    one = StudentState(base_checkpoint_id=base, adapter_chain=[adapter],
                       parent_state_id="sha256:parent-one")
    two = StudentState(base_checkpoint_id=base, adapter_chain=[adapter],
                       parent_state_id="sha256:parent-two")
    assert one.student_state_id != two.student_state_id


def test_the_state_id_depends_on_the_adapter_file_digest():
    base = "qwen2.5-0.5b:abc"
    a = StudentState.from_chain(base, [AdapterRef(adapter_id="r001", digest="aaa")])
    b = StudentState.from_chain(base, [AdapterRef(adapter_id="r001", digest="ccc")])
    assert a.student_state_id != b.student_state_id, \
        "the same adapter name with different weights got the same id"


def test_an_absent_checkpoint_is_marked_unverified():
    identity = checkpoint_identity(Path(tempfile.mkdtemp()) / "not-a-model",
                                   label="qwen2.5-0.5b")
    assert identity.startswith("unverified:")


def test_a_checkpoint_identity_changes_when_the_files_change():
    directory = Path(tempfile.mkdtemp())
    (directory / "config.json").write_text(
        json.dumps({"architectures": ["Qwen2ForCausalLM"], "hidden_size": 896,
                    "num_hidden_layers": 24, "vocab_size": 151936}),
        encoding="utf-8")
    (directory / "model.safetensors").write_bytes(b"weights-one")
    first = checkpoint_identity(directory)
    (directory / "model.safetensors").write_bytes(b"weights-two")
    assert checkpoint_identity(directory) != first
    assert not first.startswith("unverified:")


def test_an_adapter_reference_reads_the_lora_structure():
    directory = Path(tempfile.mkdtemp()) / "adapter"
    directory.mkdir(parents=True)
    (directory / "adapter_config.json").write_text(
        json.dumps({"r": 16, "lora_alpha": 32, "lora_dropout": 0.05,
                    "target_modules": ["v_proj", "q_proj"]}), encoding="utf-8")
    (directory / "adapter_model.safetensors").write_bytes(b"adapter-weights")
    ref = adapter_reference(directory, adapter_id="echt-01-C-r001")
    assert ref.lora_rank == 16 and ref.lora_alpha == 32
    assert ref.target_modules == ("q_proj", "v_proj")       # sorted, order-free
    assert ref.digest and ref.digest != "empty"
    assert ref.as_dict()["structural"]["lora_rank"] == 16


def test_the_state_serialises_everything_a_report_needs():
    state = StudentState.from_chain(
        "qwen2.5-0.5b:abc",
        [AdapterRef(adapter_id="echt-01-C-r001", digest="deadbeef")],
        backend="transformers", label="student-v0.0")
    payload = state.as_dict()
    assert payload["base_checkpoint_id"] == "qwen2.5-0.5b:abc"
    assert payload["adapter_chain"][0]["adapter_id"] == "echt-01-C-r001"
    assert payload["student_state_id"].startswith("sha256:")
    assert payload["parent_state_id"]
    assert payload["depth"] == 1


def test_the_history_store_keeps_the_state_id_per_round():
    root = Path(tempfile.mkdtemp())
    student = fresh_student()
    control = controller(root, student)
    outcome, baseline = one_round(control, 1, "B")
    record = RunStore(root).read_json("B/round_001/09_decision.json")
    assert record["student_state_evaluated"]["student_state_id"] == \
        outcome.student_state_evaluated["student_state_id"]
    assert record["student_state_evaluated"]["depth"] >= 1
    assert record["student_state_before"]["depth"] == 0
