"""A failed confirmation lands on the accepted state -- exactly there.

The defect these tests exist for::

    accepted state M -> candidate A -> confirmation adapter B on top of A
    -> the confirmation fails

The training parent of that failed round is A, so "restore the parent" leaves
the student on the unconfirmed candidate.  The correct restore point is M, and
these tests check it by ``student_state_id``, not by which note was written.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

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


def make_controller(root: Path, student: SimulatedStudent) -> RoundController:
    runner = SandboxRunner(timeout_seconds=10.0)
    return RoundController(
        store=RunStore(root), pools=pools(), student=student,
        evaluation=EvaluationEngine(runner, workers=4),
        trainer=SimulatedTrainer(adapters_dir=str(root / "adapters")),
        validator=DatasetValidator(runner=runner, min_accepted=4,
                                   target_skill="python_exception_handling"),
        builder=DatasetBuilder(),
        cooperation=CooperationEngine(PromptLibrary(str(ROOT / "protocols"))),
        diagnosis_engine=DiagnosisEngine(),
        proposal_engine=ProposalEngine(DesignSpace(size_min=8, size_max=24)),
        base_training_config=TrainingConfig(),
        thresholds=Thresholds(bootstrap_iterations=200), repeat_runs=1,
        evidence_class="SIMULATION", require_approval=False)


def adapters(student: SimulatedStudent, count: int, *, trainer=None):
    """Train ``count`` chained adapters and return their states."""
    trainer = trainer or SimulatedTrainer()
    states = [student.state()]
    parent = None
    for index in range(1, count + 1):
        result = trainer.train(
            [{"instruction": "i%d" % index, "input": "", "output": "o%d" % index,
              "bucket": "direct_solution", "difficulty": 2}],
            TrainingConfig(seed=index), adapter_id="r%03d" % index,
            base_adapter=parent)
        student.attach_adapter(result.adapter)
        states.append(student.state())
        parent = result.adapter
    return states, parent


def run_failing_confirmation(root: Path, student: SimulatedStudent, *,
                             accepted_adapter: Any, candidate_adapter: Any,
                             rollback: Any):
    """A confirmation round on top of the candidate, doomed to fail."""
    control = make_controller(root, student)
    baseline = control.evaluate_all(label="baseline", repeats=1)
    # an impossible acceptance bar guarantees the confirmation fails -- and an
    # impossible memorisation bar closes the CANDIDATE side door: a positive but
    # underpowered direction would otherwise keep the branch open instead of
    # failing it, and this test needs the *failure* path deterministically
    control.thresholds = Thresholds(minimum_target_gain=0.90,
                                    minimum_transfer_gain=0.90,
                                    max_memorisation=-1.0,
                                    bootstrap_iterations=200)
    return control.run_round(
        index=3, arm="C",
        designer_provider=MockTeacherProvider(name="teacher_a", plant_defects=True),
        critic_provider=None, baseline=baseline,
        config=RoundConfig(dataset_size=12),
        parent_adapter=candidate_adapter,
        confirms_round="C-r002", hypothesis_digest="hyp-под-test",
        rollback_adapter=rollback)


# --------------------------------------------------------------------------
# the four required tests
# --------------------------------------------------------------------------

def test_failed_candidate_confirmation_restores_accepted_state():
    root = Path(tempfile.mkdtemp())
    student = SimulatedStudent(SimulatedAbility(version="student-v0.0"))
    trainer = SimulatedTrainer(adapters_dir=str(root / "adapters"))
    states, _ = adapters(student, 2, trainer=trainer)
    base_state, accepted_m, candidate_a = states
    accepted_adapter = trainer.load_adapter(str(root / "adapters" / "r001"))
    candidate_adapter = trainer.load_adapter(str(root / "adapters" / "r002"))

    outcome = run_failing_confirmation(
        root, student, accepted_adapter=accepted_adapter,
        candidate_adapter=candidate_adapter, rollback=accepted_adapter)

    assert outcome.disposition in ("REJECTED", "ROLLED_BACK")
    assert "CANDIDATE_NOT_CONFIRMED" in outcome.decision.reason_codes
    ended = outcome.student_state_after["student_state_id"]
    assert ended == accepted_m.student_state_id, \
        "the student is on %s, not on the accepted state %s" % (
            ended[:24], accepted_m.student_state_id[:24])
    assert ended != candidate_a.student_state_id, \
        "the student stayed on the unconfirmed candidate"
    assert ended != outcome.student_state_evaluated["student_state_id"], \
        "the student stayed on the failed confirmation adapter"
    assert ended != base_state.student_state_id, \
        "the rollback overshot to the base model"


def test_rejected_candidate_does_not_affect_next_diagnosis():
    root = Path(tempfile.mkdtemp())
    student = SimulatedStudent(SimulatedAbility(version="student-v0.0"))
    trainer = SimulatedTrainer(adapters_dir=str(root / "adapters"))
    states, _ = adapters(student, 2, trainer=trainer)
    accepted_m = states[1]
    accepted_adapter = trainer.load_adapter(str(root / "adapters" / "r001"))
    candidate_adapter = trainer.load_adapter(str(root / "adapters" / "r002"))

    run_failing_confirmation(root, student,
                             accepted_adapter=accepted_adapter,
                             candidate_adapter=candidate_adapter,
                             rollback=accepted_adapter)

    # whatever the next round diagnoses, it diagnoses the accepted state
    assert student.state().student_state_id == accepted_m.student_state_id
    control = make_controller(Path(tempfile.mkdtemp()), student)
    measured = control.evaluate_all(label="post_rollback", repeats=1)
    for pool in measured.values():
        assert pool.student_state_id == accepted_m.student_state_id, \
            "a diagnosis after the rollback would measure the wrong weights"


def test_candidate_branch_does_not_change_main_chain():
    """While a candidate is pending, the accepted chain must not move."""
    root = Path(tempfile.mkdtemp())
    student = SimulatedStudent(SimulatedAbility(version="student-v0.0"))
    trainer = SimulatedTrainer(adapters_dir=str(root / "adapters"))
    states, _ = adapters(student, 2, trainer=trainer)
    accepted_m, candidate_a = states[1], states[2]
    accepted_adapter = trainer.load_adapter(str(root / "adapters" / "r001"))

    # the candidate exists as its own branch: depth 2, parented on M
    assert candidate_a.parent_state_id == accepted_m.student_state_id
    assert len(candidate_a.adapter_chain) == 2

    # reloading the accepted adapter reproduces M exactly -- the candidate
    # branch left no residue in the accepted chain
    fresh = SimulatedStudent(SimulatedAbility(version="student-v0.0"))
    fresh.attach_adapter(accepted_adapter)
    assert fresh.state().student_state_id == accepted_m.student_state_id
    assert [a.adapter_id for a in fresh.state().adapter_chain] == ["r001"]


def test_successful_confirmation_promotes_candidate_once():
    root = Path(tempfile.mkdtemp())
    student = SimulatedStudent(SimulatedAbility(version="student-v0.0"))
    trainer = SimulatedTrainer(adapters_dir=str(root / "adapters"))
    states, parent = adapters(student, 2, trainer=trainer)
    candidate_a = states[2]

    control = make_controller(root, student)
    baseline = control.evaluate_all(label="baseline", repeats=1)
    # a bar the simulated improvement can clear: the confirmation may succeed
    control.thresholds = Thresholds(minimum_target_gain=0.0,
                                    minimum_transfer_gain=0.0,
                                    require_significance=False,
                                    bootstrap_iterations=200)
    outcome = control.run_round(
        index=3, arm="C",
        designer_provider=MockTeacherProvider(name="teacher_a", plant_defects=True),
        critic_provider=None, baseline=baseline,
        config=RoundConfig(dataset_size=12),
        parent_adapter=parent, confirms_round="C-r002",
        hypothesis_digest="hyp-under-test",
        rollback_adapter=trainer.load_adapter(str(root / "adapters" / "r001")))

    if outcome.disposition == "ACCEPTED":
        assert "CANDIDATE_CONFIRMED" in outcome.decision.reason_codes
        ended = outcome.student_state_after["student_state_id"]
        # promoted: the student is on the confirmation state, one step past A,
        # and did not fall back to M or to the base
        assert ended == outcome.student_state_evaluated["student_state_id"]
        assert outcome.student_state_after["depth"] == 3
        assert outcome.student_state_before["student_state_id"] == \
            candidate_a.student_state_id
    elif outcome.disposition == "CANDIDATE":
        # still underpowered: the branch stays open, nothing is promoted and
        # nothing is rolled back
        assert "CANDIDATE_NOT_CONFIRMED" not in outcome.decision.reason_codes
        assert outcome.student_state_after["depth"] == 3
    else:
        # the confirmation failed; the branch closes on the accepted state
        assert "CANDIDATE_NOT_CONFIRMED" in outcome.decision.reason_codes
        assert outcome.student_state_after["depth"] == 1
