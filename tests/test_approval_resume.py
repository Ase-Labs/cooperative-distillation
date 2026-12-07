"""The approval gate, and getting through it.

The defect these tests exist for: v0.1.0 stopped at ``AWAITING_APPROVAL``
correctly and then had no way onward.  Re-running the round restarted at the
diagnosis, called the teachers again and crashed against its own append-only
artifacts with ``FileExistsError: C/round_001/01_diagnosis.json already
exists``.  The documented instruction -- "continue with ``--approve``" -- did
not work.

What is under test here is therefore not "does a gate exist" but: does the
round stop, can a human approve exactly what they reviewed, does the resume
train that dataset without calling a teacher again, and is the approval refused
when the thing it was granted for has moved.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import pytest

from cooperative_distillation.algorithms.decision import Thresholds
from cooperative_distillation.algorithms.proposal import (DesignSpace, ProposalEngine,
                                                          RoundConfig)
from cooperative_distillation.artifacts import RunStore
from cooperative_distillation.controller import approval as approval_mod
from cooperative_distillation.controller.approval import (ApprovalError, grant_approval,
                                                          pending_rounds, resume_plan,
                                                          round_phase, verify_approval)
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


class CountingProvider(MockTeacherProvider):
    """A teacher that records every call, so a silent re-run is detectable."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.calls = 0

    def chat(self, *args: Any, **kwargs: Any) -> Any:
        self.calls += 1
        return super().chat(*args, **kwargs)

    def chat_json(self, *args: Any, **kwargs: Any) -> Any:
        self.calls += 1
        return super().chat_json(*args, **kwargs)


def controller(root: Path, *, require_approval: bool = True,
               student: Any = None) -> RoundController:
    runner = SandboxRunner(timeout_seconds=10.0)
    return RoundController(
        store=RunStore(root), pools=pools(),
        student=student or SimulatedStudent(SimulatedAbility(version="student-v0.0")),
        evaluation=EvaluationEngine(runner, workers=4), trainer=SimulatedTrainer(),
        validator=DatasetValidator(runner=runner, min_accepted=4,
                                   target_skill="python_exception_handling"),
        builder=DatasetBuilder(),
        cooperation=CooperationEngine(PromptLibrary(str(ROOT / "protocols"))),
        diagnosis_engine=DiagnosisEngine(),
        proposal_engine=ProposalEngine(DesignSpace(size_min=8, size_max=24)),
        base_training_config=TrainingConfig(),
        thresholds=Thresholds(bootstrap_iterations=200), repeat_runs=1,
        evidence_class="SIMULATION", require_approval=require_approval,
        preregistration_digest="prereg-digest-under-test")


def stop_at_the_gate(root: Path, *, arm: str = "C"):
    """Run one round up to AWAITING_APPROVAL and return everything about it."""
    designer = CountingProvider(name="teacher_a", plant_defects=True)
    critic = CountingProvider(name="teacher_b")
    control = controller(root)
    baseline = control.evaluate_all(label="baseline", repeats=1)
    outcome = control.run_round(index=1, arm=arm, designer_provider=designer,
                                critic_provider=critic, baseline=baseline,
                                config=RoundConfig(dataset_size=12))
    assert outcome.status == "AWAITING_APPROVAL", outcome.status
    return dict(outcome=outcome, control=control, baseline=baseline,
                designer=designer, critic=critic, arm=arm,
                calls=designer.calls + critic.calls)


def resume_after_approval(root: Path, gate: Mapping[str, Any]):
    """A fresh controller, as a separate process would have."""
    designer = CountingProvider(name="teacher_a", plant_defects=True)
    critic = CountingProvider(name="teacher_b")
    control = controller(root)
    outcome = control.run_round(
        index=1, arm=gate["arm"], designer_provider=designer,
        critic_provider=critic, baseline=gate["baseline"],
        config=RoundConfig(dataset_size=12), resume=True)
    return dict(outcome=outcome, designer=designer, critic=critic,
                calls=designer.calls + critic.calls)


# --------------------------------------------------------------------------
# the six required tests
# --------------------------------------------------------------------------

def test_pending_round_can_be_approved_and_resumed():
    root = Path(tempfile.mkdtemp())
    gate = stop_at_the_gate(root)
    store = RunStore(root)

    phase = round_phase(store, "C", 1)
    assert phase.phase == "awaiting_approval"
    assert phase.can_resume is True
    assert [p.arm for p in pending_rounds(store)] == ["C"]
    assert store.exists("C/round_001/07_pending_approval.json")
    assert not store.exists("C/round_001/07_training.json")

    approval = grant_approval(store, "C", 1, approved_by="test-human",
                              note="reviewed the twelve examples")
    assert approval["status"] == "APPROVED"
    assert round_phase(store, "C", 1).phase == "approved"

    plan = resume_plan(store, "C", 1)
    assert "validation" in plan["replay_from_disk"]
    assert "diagnosis" in plan["replay_from_disk"]
    assert plan["execute"][:2] == ["training", "evaluation"]

    resumed = resume_after_approval(root, gate)
    assert resumed["outcome"].status != "AWAITING_APPROVAL"
    assert resumed["outcome"].resumed is True
    assert resumed["outcome"].training is not None
    assert store.exists("C/round_001/07_training.json")
    assert round_phase(store, "C", 1).phase in ("decided", "complete")


def test_resume_does_not_repeat_teacher_calls():
    root = Path(tempfile.mkdtemp())
    gate = stop_at_the_gate(root)
    assert gate["calls"] > 0, "the first pass never reached a teacher"

    grant_approval(RunStore(root), "C", 1)
    resumed = resume_after_approval(root, gate)
    assert resumed["calls"] == 0, \
        "the resume called a teacher %d times" % resumed["calls"]
    assert resumed["designer"].calls == 0 and resumed["critic"].calls == 0
    # and the dataset that was trained is the reviewed one, byte for byte
    trained = RunStore(root).read_json("C/round_001/07_training.json")
    assert trained["dataset_digest"] == gate["outcome"].dataset.digest


def test_resume_does_not_overwrite_existing_artifacts():
    root = Path(tempfile.mkdtemp())
    gate = stop_at_the_gate(root)
    store = RunStore(root)
    before = {name: store.read_json("C/round_001/%s" % name)
              for name in ("01_diagnosis.json", "03_design.json",
                           "06_validation.json")}
    rows_before = store.read_jsonl("C/round_001/dataset.jsonl")

    grant_approval(store, "C", 1)
    resume_after_approval(root, gate)          # must not raise FileExistsError

    after = {name: store.read_json("C/round_001/%s" % name) for name in before}
    assert after == before, "a replayed artifact was rewritten"
    assert store.read_jsonl("C/round_001/dataset.jsonl") == rows_before
    assert store.verify()["intact"] is True     # the hash chain still holds


def test_approval_is_bound_to_dataset_digest():
    root = Path(tempfile.mkdtemp())
    gate = stop_at_the_gate(root)
    store = RunStore(root)
    approval = grant_approval(store, "C", 1)

    assert approval["dataset_digest"] == gate["outcome"].dataset.digest
    assert approval["validation_digest"]
    assert approval["preregistration_digest"] == "prereg-digest-under-test"
    assert approval["parent_state_id"] == \
        gate["outcome"].student_state_before["student_state_id"]
    assert approval["approved_by"] == "human"
    # every digest in the artifact is a real digest of something on disk
    check = verify_approval(store, "C", 1,
                            preregistration_digest="prereg-digest-under-test",
                            parent_state_id=approval["parent_state_id"])
    assert check["ok"] is True, check["problems"]


def test_modified_dataset_invalidates_approval():
    root = Path(tempfile.mkdtemp())
    stop_at_the_gate(root)
    store = RunStore(root)
    grant_approval(store, "C", 1)
    assert verify_approval(store, "C", 1)["ok"] is True

    # swap one output for something a reviewer never saw
    path = store.root / "C" / "round_001" / "dataset.jsonl"
    rows = [json.loads(line) for line in
            path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows[0]["output"] = "def f():\n    raise SystemExit(1)\n"
    path.write_text("\n".join(json.dumps(r, sort_keys=True) for r in rows) + "\n",
                    encoding="utf-8")

    check = verify_approval(store, "C", 1)
    assert check["ok"] is False
    assert any("dataset digest changed" in p for p in check["problems"])


def test_wrong_parent_state_invalidates_approval():
    root = Path(tempfile.mkdtemp())
    gate = stop_at_the_gate(root)
    store = RunStore(root)
    approval = grant_approval(store, "C", 1)

    check = verify_approval(store, "C", 1,
                            parent_state_id="sha256:some-other-student-state")
    assert check["ok"] is False
    assert any("student state changed" in p for p in check["problems"])
    # the pre-registration is bound the same way
    moved = verify_approval(store, "C", 1, preregistration_digest="a-different-plan")
    assert moved["ok"] is False
    assert any("pre-registration changed" in p for p in moved["problems"])


# --------------------------------------------------------------------------
# the surrounding rules
# --------------------------------------------------------------------------

def test_a_round_that_never_reached_the_gate_cannot_be_approved():
    root = Path(tempfile.mkdtemp())
    controller(root)                      # creates the store, runs nothing
    with pytest.raises(ApprovalError) as caught:
        grant_approval(RunStore(root), "C", 1)
    assert "not waiting for approval" in str(caught.value)


def test_a_dataset_edited_before_approval_cannot_be_approved():
    """The gate refuses; it does not bless whatever is on disk at the time."""
    root = Path(tempfile.mkdtemp())
    stop_at_the_gate(root)
    store = RunStore(root)
    path = store.root / "C" / "round_001" / "dataset.jsonl"
    rows = [json.loads(line) for line in
            path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows[0]["output"] = "def f():\n    return 1\n"
    path.write_text("\n".join(json.dumps(r, sort_keys=True) for r in rows) + "\n",
                    encoding="utf-8")
    with pytest.raises(ApprovalError) as caught:
        grant_approval(store, "C", 1)
    assert "changed since the gate" in str(caught.value)


def test_approving_twice_is_the_same_approval():
    root = Path(tempfile.mkdtemp())
    stop_at_the_gate(root)
    store = RunStore(root)
    first = grant_approval(store, "C", 1, approved_by="a")
    second = grant_approval(store, "C", 1, approved_by="b")
    assert second == first, "a second approval overwrote the first"


def test_resuming_a_round_with_no_dataset_refuses():
    root = Path(tempfile.mkdtemp())
    control = controller(root)
    baseline = control.evaluate_all(label="baseline", repeats=1)
    with pytest.raises(RuntimeError) as caught:
        control.run_round(index=1, arm="C", designer_provider=None,
                          critic_provider=None, baseline=baseline,
                          config=RoundConfig(dataset_size=12), resume=True)
    assert "cannot resume" in str(caught.value)


def test_the_pending_artifact_says_how_to_continue():
    root = Path(tempfile.mkdtemp())
    stop_at_the_gate(root)
    pending = RunStore(root).read_json("C/round_001/07_pending_approval.json")
    text = " ".join(pending["how_to_continue"])
    assert "run.py approve" in text and "run.py resume" in text
    assert pending["status"] == "AWAITING_APPROVAL"
    assert pending["dataset_digest"] and pending["parent_state_id"]


def test_the_phase_machine_reports_every_step():
    root = Path(tempfile.mkdtemp())
    store = RunStore(root)
    assert round_phase(store, "C", 1).phase == "not_started"
    gate = stop_at_the_gate(root)
    assert round_phase(store, "C", 1).phase == "awaiting_approval"
    grant_approval(store, "C", 1)
    assert round_phase(store, "C", 1).phase == "approved"
    resume_after_approval(root, gate)
    assert round_phase(store, "C", 1).phase in ("decided", "complete")
    assert pending_rounds(store) == [] or \
        all(p.phase != "awaiting_approval" for p in pending_rounds(store))
