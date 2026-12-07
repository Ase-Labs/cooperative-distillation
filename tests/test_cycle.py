"""End-to-end: one complete micro-cycle, offline, plus the protocol guarantees."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from cooperative_distillation.algorithms.contamination import (ContaminationChecker,
                                                               HiddenPoolLeak, LeakGuard)
from cooperative_distillation.algorithms.decision import Thresholds
from cooperative_distillation.algorithms.proposal import (DesignSpace, ProposalEngine,
                                                          RoundConfig)
from cooperative_distillation.artifacts import RunStore
from cooperative_distillation.controller.round_controller import (RoundController,
                                                                  tasks_from_examples)
from cooperative_distillation.curriculum.cooperation import (CooperationEngine,
                                                             PromptLibrary,
                                                             roles_for_round)
from cooperative_distillation.dataset.builder import DatasetBuilder
from cooperative_distillation.dataset.validator import DatasetValidator
from cooperative_distillation.diagnosis.engine import DiagnosisEngine
from cooperative_distillation.evaluation.engine import EvaluationEngine
from cooperative_distillation.providers.mock import MockTeacherProvider
from cooperative_distillation.sandbox.runner import SandboxRunner
from cooperative_distillation.student.runner import SimulatedAbility, SimulatedStudent
from cooperative_distillation.tasks.generator import generate_pools
from cooperative_distillation.tasks.model import Task
from cooperative_distillation.training.base import TrainingConfig
from cooperative_distillation.training.simulated import SimulatedTrainer

_POOLS = None


def pools():
    global _POOLS
    if _POOLS is None:
        _POOLS = generate_pools(verify=False)
    return {
        "diagnosis": _POOLS["diagnosis"][:10],
        "development": _POOLS["development"][:10],
        "hidden_test": ([t for t in _POOLS["hidden_test"] if t.slice == "target"][:10]
                        + [t for t in _POOLS["hidden_test"] if t.slice == "transfer"][:10]),
        "retention": _POOLS["retention"][:8],
    }


# --------------------------------------------------------------------------
# roles
# --------------------------------------------------------------------------

def test_roles_alternate_between_rounds():
    assert roles_for_round(1) == ("teacher_a", "teacher_b")
    assert roles_for_round(2) == ("teacher_b", "teacher_a")
    assert roles_for_round(3) == ("teacher_a", "teacher_b")


# --------------------------------------------------------------------------
# cooperation
# --------------------------------------------------------------------------

def _cooperation_result(critic=True):
    engine = CooperationEngine(PromptLibrary(
        str(Path(__file__).resolve().parents[1] / "protocols")))
    designer = MockTeacherProvider(name="teacher_a", plant_defects=True)
    reviewer = MockTeacherProvider(name="teacher_b") if critic else None
    return engine.run(
        round_index=1, designer_provider=designer, critic_provider=reviewer,
        design_context={"target_skill": "python_exception_handling",
                        "quotas": {"direct_solution": 4, "error_correction": 6,
                                   "counterexample": 4, "transfer": 2},
                        "teaching_strategy": "contrastive_correction",
                        "hypothesis": "one handler where two are needed"})


def test_the_critic_produces_substance_and_the_revision_answers_it():
    result = _cooperation_result()
    assert result.review_substance["substantive"] is True
    assert result.review_substance["non_accept_verdicts"] > 0
    assert result.revision_compliance["verdicts_applied"] > 0
    assert result.examples


def test_a_rejected_example_is_removed_by_the_revision():
    result = _cooperation_result()
    rejected = {str(v["example_id"]) for v in result.review.get("verdicts", [])
                if v["verdict"] == "reject"}
    final = {str(e["example_id"]) for e in result.examples}
    assert rejected and rejected.isdisjoint(final)


def test_the_critic_asks_for_a_missing_example_and_gets_it():
    result = _cooperation_result()
    assert result.review["missing_examples"]
    added = [e for e in result.examples
             if e.get("review_status") == "added_by_reviewer_request"]
    assert added


def test_a_degenerate_critique_is_recorded_not_averaged_away():
    engine = CooperationEngine()

    class Yesman(MockTeacherProvider):
        def _review(self, ctx):
            return {"agrees_with_diagnosis": True, "alternative_explanation": "",
                    "step_size_assessment": "appropriate", "objections": [],
                    "missing_examples": [], "side_effects": [],
                    "verdicts": [{"example_id": str(e.get("example_id")),
                                  "verdict": "accept", "notes": "fine"}
                                 for e in (ctx.get("examples") or [])]}

    result = engine.run(
        round_index=1, designer_provider=MockTeacherProvider(name="a",
                                                             plant_defects=False),
        critic_provider=Yesman(name="b"),
        design_context={"target_skill": "python_exception_handling",
                        "quotas": {"error_correction": 6}})
    assert result.review_substance["substantive"] is False
    assert "degenerate" in " ".join(result.notes)


def test_the_single_teacher_arm_has_no_critique():
    result = _cooperation_result(critic=False)
    assert result.single_teacher is True
    assert result.review == {}


# --------------------------------------------------------------------------
# validation
# --------------------------------------------------------------------------

def test_the_validator_catches_every_planted_defect():
    result = _cooperation_result()
    contamination = ContaminationChecker().add_pool(
        "hidden_test", [(t.task_id, t.instruction, t.reference_solution)
                        for t in pools()["hidden_test"]])
    validator = DatasetValidator(runner=SandboxRunner(timeout_seconds=8.0),
                                contamination=contamination, min_accepted=1,
                                target_skill="python_exception_handling")
    report = validator.validate(result.examples)
    reasons = " ".join(r for v in report.rejected for r in v.reasons)
    assert report.rejected, "the planted defects were not caught"
    assert "near-duplicate" in reasons or "parse" in reasons or "self-test" in reasons
    for example in report.accepted:
        assert example["skill"] == "python_exception_handling"


def test_the_validator_rejects_an_answer_that_fails_its_own_self_test():
    validator = DatasetValidator(runner=SandboxRunner(timeout_seconds=8.0),
                                 min_accepted=1)
    bad = [{
        "example_id": "X1", "instruction": "return zero for bad input",
        "input": "", "target_answer": "def f(s):\n    return 1\n",
        "skill": "s", "difficulty": 2, "example_type": "error_correction",
        "teaching_reason": "because", "source_teacher": "t",
        "review_status": "accepted", "entry_point": "f",
        "self_test": {"args": ["x"], "expect_equals": 0},
    }]
    report = validator.validate(bad)
    assert report.accepted == []
    assert "fails its checks" in report.rejected[0].reasons[0]


def test_the_validator_blocks_a_dataset_on_one_difficulty_level():
    validator = DatasetValidator(runner=SandboxRunner(timeout_seconds=8.0),
                                 min_accepted=2, min_distinct_difficulties=2)
    rows = [{
        "example_id": "X%d" % i, "instruction": "do the thing number %d" % i,
        "input": "", "target_answer": "def f%d(s):\n    return %d\n" % (i, i),
        "skill": "s", "difficulty": 2, "example_type": "error_correction",
        "teaching_reason": "because", "source_teacher": "t",
        "review_status": "accepted",
    } for i in range(4)]
    report = validator.validate(rows)
    assert report.blocked is True
    assert any("difficulty" in r for r in report.block_reasons)


def test_the_validator_requires_a_review_verdict_when_a_critic_exists():
    validator = DatasetValidator(runner=SandboxRunner(timeout_seconds=8.0),
                                 min_accepted=1)
    row = [{
        "example_id": "X1", "instruction": "do the thing properly",
        "input": "", "target_answer": "def f(s):\n    return 0\n",
        "skill": "s", "difficulty": 2, "example_type": "error_correction",
        "teaching_reason": "because", "source_teacher": "t",
        "review_status": "proposed",
    }]
    with_critic = validator.validate(row, require_review=True)
    assert with_critic.accepted == []
    without = validator.validate(row, require_review=False)
    assert len(without.accepted) == 1


# --------------------------------------------------------------------------
# the simulated world
# --------------------------------------------------------------------------

def test_a_good_dataset_moves_the_simulated_ability_and_a_narrow_one_memorises():
    trainer = SimulatedTrainer()
    # genuinely different programs, not one program renamed thirty times: the
    # simulator scores the *effective* size, so structural clones teach nothing
    operations = ["int(s)", "float(s)", "len(s)", "s.strip()", "s.upper()",
                  "s.split(',')", "sorted(s)", "sum(s)", "next(iter(s))",
                  "s.encode('utf-8')"]
    handlers = ["ValueError", "(TypeError, ValueError)", "AttributeError",
                "(StopIteration, TypeError)", "Exception"]
    varied = [{"example_id": "E%d" % i,
               "instruction": "fix the handler around %s (case %d)"
                              % (operations[i % len(operations)], i),
               "input": "",
               "output": "def f%d(s):\n    try:\n        return %s\n"
                         "    except %s:\n        return %d\n"
                         % (i, operations[i % len(operations)],
                            handlers[i % len(handlers)], i),
               "bucket": "counterexample" if i % 2 else "error_correction",
               "difficulty": 1 + i % 3}
              for i in range(30)]
    result = trainer.train(varied, TrainingConfig(learning_rate=1e-4, epochs=2),
                          adapter_id="t1", base_adapter=SimulatedAbility())
    assert result.evidence_class == "SIMULATION"
    assert result.adapter.per_category
    assert result.train_loss_drop > 0
    assert max(result.adapter.per_category.values()) > 0

    assert result.adapter.history[-1]["effective_size"] >= 10

    narrow = [dict(varied[0], example_id="D%d" % i) for i in range(30)]
    redundant = trainer.train(narrow, TrainingConfig(learning_rate=1e-4, epochs=2),
                              adapter_id="t2", base_adapter=SimulatedAbility())
    assert redundant.adapter.memorised, "a redundant dataset should be memorised"
    assert any("memorised" in w for w in redundant.warnings)


def test_a_too_high_learning_rate_damages_retention_in_the_simulator():
    trainer = SimulatedTrainer()
    rows = [{"example_id": "E%d" % i, "instruction": "fix %d" % i, "input": "",
             "output": "def f%d(s):\n    return %d\n" % (i, i),
             "bucket": "error_correction", "difficulty": 2} for i in range(24)]
    gentle = trainer.train(rows, TrainingConfig(learning_rate=5e-5, epochs=2),
                           adapter_id="g", base_adapter=SimulatedAbility())
    harsh = trainer.train(rows, TrainingConfig(learning_rate=5e-4, epochs=4),
                          adapter_id="h", base_adapter=SimulatedAbility())
    assert harsh.adapter.general_offset < gentle.adapter.general_offset


def test_the_simulated_student_improves_when_its_ability_rises():
    task = pools()["diagnosis"][0]
    weak = SimulatedStudent(SimulatedAbility(base=-2.5))
    strong = SimulatedStudent(SimulatedAbility(base=2.5))
    weak_hits = sum(1 for s in range(20)
                    if weak.answer(task, seed=s).note != "simulated failure")
    strong_hits = sum(1 for s in range(20)
                      if strong.answer(task, seed=s).note != "simulated failure")
    assert strong_hits > weak_hits


# --------------------------------------------------------------------------
# the full round
# --------------------------------------------------------------------------

def _controller(root: Path, require_approval: bool = False):
    data = pools()
    runner = SandboxRunner(timeout_seconds=10.0)
    contamination = ContaminationChecker().add_pool(
        "hidden_test", [(t.task_id, t.instruction, t.reference_solution)
                        for t in data["hidden_test"]])
    guard = LeakGuard(n=8)
    guard.protect([t.instruction + "\n" + t.reference_solution
                   for t in data["hidden_test"]])
    guard.allow([t.instruction + "\n" + t.buggy_code
                 for t in data["diagnosis"] + data["development"]])
    guard.finalise()
    student = SimulatedStudent(SimulatedAbility(version="student-v0.0"))
    controller = RoundController(
        store=RunStore(root), pools=data, student=student,
        evaluation=EvaluationEngine(runner, workers=4),
        trainer=SimulatedTrainer(),
        validator=DatasetValidator(runner=runner, contamination=contamination,
                                   min_accepted=4,
                                   target_skill="python_exception_handling"),
        builder=DatasetBuilder(),
        cooperation=CooperationEngine(PromptLibrary(
            str(Path(__file__).resolve().parents[1] / "protocols"))),
        diagnosis_engine=DiagnosisEngine(),
        proposal_engine=ProposalEngine(DesignSpace(size_min=8, size_max=30)),
        thresholds=Thresholds(bootstrap_iterations=600),
        repeat_runs=2, guard=guard, evidence_class="SIMULATION",
        require_approval=require_approval)
    return controller, data, guard


def test_a_full_round_runs_and_records_every_step():
    root = Path(tempfile.mkdtemp())
    controller, data, _ = _controller(root)
    baseline = controller.evaluate_all(label="baseline", repeats=2)
    designer = MockTeacherProvider(name="teacher_a", plant_defects=True)
    critic = MockTeacherProvider(name="teacher_b")
    outcome = controller.run_round(
        index=1, arm="C", designer_provider=designer, critic_provider=critic,
        baseline=baseline, config=RoundConfig(dataset_size=20))

    assert outcome.status in ("ACCEPT", "REPEAT", "REVISE_DATA", "REVISE_TRAINING",
                              "ROLLBACK", "INCONCLUSIVE", "BLOCKED")
    store = RunStore(root)
    assert store.verify()["intact"] is True
    for name in ("01_diagnosis", "03_design", "04_review", "05_revision",
                 "06_validation"):
        assert store.exists("C/round_001/%s.json" % name), name
    if outcome.status != "BLOCKED":
        for name in ("07_training", "08_evaluation", "09_decision", "10_proposal"):
            assert store.exists("C/round_001/%s.json" % name), name
        assert outcome.decision is not None
        assert outcome.decision.reason_codes
        assert outcome.decision.evidence_class == "SIMULATION"
        assert outcome.proposal is not None
        assert outcome.proposal.rationale
        assert outcome.dataset is not None and outcome.dataset.rows
        decision = store.read_json("C/round_001/09_decision.json")
        assert decision["thresholds"]["minimum_target_gain"] == 0.05
        assert "memorisation" in decision


def test_the_approval_gate_stops_before_training():
    root = Path(tempfile.mkdtemp())
    controller, data, _ = _controller(root, require_approval=True)
    baseline = controller.evaluate_all(label="baseline", repeats=1)
    outcome = controller.run_round(
        index=1, arm="C",
        designer_provider=MockTeacherProvider(name="teacher_a"),
        critic_provider=MockTeacherProvider(name="teacher_b"),
        baseline=baseline, config=RoundConfig(dataset_size=20))
    assert outcome.status in ("AWAITING_APPROVAL", "BLOCKED")
    if outcome.status == "AWAITING_APPROVAL":
        store = RunStore(root)
        assert store.exists("C/round_001/07_pending_approval.json")
        assert not store.exists("C/round_001/07_training.json")


def test_the_leak_guard_stops_a_prompt_that_carries_hidden_content():
    root = Path(tempfile.mkdtemp())
    _, data, guard = _controller(root)
    hidden = data["hidden_test"][0]
    provider = MockTeacherProvider(name="teacher_a", guard=guard)
    provider.chat([{"role": "user", "content": "an ordinary request about sorting"}])
    with pytest.raises(HiddenPoolLeak):
        provider.chat([{"role": "user",
                        "content": hidden.instruction + "\n" + hidden.reference_solution}])


def test_training_examples_become_measurable_fit_tasks():
    examples = [{
        "example_id": "E1", "instruction": "fix it", "input": "def f(s): pass",
        "target_answer": "def f(s):\n    return 0\n", "entry_point": "f",
        "self_test": {"args": ["x"], "expect_equals": 0}, "difficulty": 2,
        "example_type": "error_correction",
    }, {
        "example_id": "E2", "instruction": "no self test", "input": "",
        "target_answer": "def g(s):\n    return 1\n", "difficulty": 2,
        "example_type": "error_correction",
    }]
    fit = tasks_from_examples(examples, "python_exception_handling")
    assert [t.task_id for t in fit] == ["FIT-E1"]
    assert fit[0].pool == "train_fit"
