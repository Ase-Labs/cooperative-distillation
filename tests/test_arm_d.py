"""Arm D: a real generic control, or a refusal.

The defect these tests exist for: v0.1.0 accepted ``generic_examples``, stored
them and never used them, so arm D ran the same targeted teacher path as arm B
and produced, in one recorded simulation, an identical dataset.  A control arm
that copies the arm it controls for measures nothing.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from cooperative_distillation.algorithms.decision import Thresholds
from cooperative_distillation.algorithms.proposal import (DesignSpace, ProposalEngine,
                                                          RoundConfig)
from cooperative_distillation.artifacts import RunStore
from cooperative_distillation.controller.round_controller import (COOPERATIVE,
                                                                  GENERIC_CONTROL,
                                                                  RoundController)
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
from cooperative_distillation.tasks.generic_control import (GenericBank,
                                                            GenericControlMissing,
                                                            build_generic_bank,
                                                            compare_training_budgets,
                                                            load_generic_bank,
                                                            write_generic_bank)
from cooperative_distillation.training.base import TrainingConfig
from cooperative_distillation.training.simulated import SimulatedTrainer

ROOT = Path(__file__).resolve().parents[1]
_POOLS = None
_BANK = None


def pools():
    global _POOLS
    if _POOLS is None:
        _POOLS = generate_pools(verify=False)
    return {
        "diagnosis": _POOLS["diagnosis"][:8],
        "development": _POOLS["development"][:8],
        "hidden_test": ([t for t in _POOLS["hidden_test"] if t.slice == "target"][:8]
                        + [t for t in _POOLS["hidden_test"] if t.slice == "transfer"][:8]),
        "retention": _POOLS["retention"][:6],
    }


def bank() -> GenericBank:
    global _BANK
    if _BANK is None:
        shipped = ROOT / "datasets" / "generic_control"
        if shipped.exists():
            _BANK = load_generic_bank(shipped)
        else:
            examples, manifest = build_generic_bank(size=200)
            target = Path(tempfile.mkdtemp()) / "generic_control"
            write_generic_bank(target, examples, manifest)
            _BANK = load_generic_bank(target)
    return _BANK


def controller(root: Path, *, generic: bool):
    runner = SandboxRunner(timeout_seconds=10.0)
    data = pools()
    student = SimulatedStudent(SimulatedAbility(version="student-v0.0"))
    return RoundController(
        store=RunStore(root), pools=data, student=student,
        evaluation=EvaluationEngine(runner, workers=4),
        trainer=SimulatedTrainer(),
        validator=DatasetValidator(runner=runner, min_accepted=4,
                                   target_skill="python_exception_handling"),
        builder=DatasetBuilder(),
        cooperation=CooperationEngine(PromptLibrary(str(ROOT / "protocols"))),
        diagnosis_engine=DiagnosisEngine(),
        proposal_engine=ProposalEngine(DesignSpace(size_min=8, size_max=30)),
        base_training_config=TrainingConfig(),
        thresholds=Thresholds(bootstrap_iterations=400),
        repeat_runs=1, evidence_class="SIMULATION", require_approval=False,
        generic_bank=bank() if generic else None), student


def run_arm_d(root: Path, *, with_bank: bool = True, index: int = 1):
    control, student = controller(root, generic=with_bank)
    baseline = control.evaluate_all(label="baseline", repeats=1)
    return control.run_round(
        index=index, arm="D", designer_provider=None, critic_provider=None,
        baseline=baseline, config=RoundConfig(dataset_size=20),
        dataset_source=GENERIC_CONTROL, use_diagnosis=False), control


# --------------------------------------------------------------------------
# the six required tests
# --------------------------------------------------------------------------

def test_arm_d_uses_the_supplied_generic_examples():
    outcome, _ = run_arm_d(Path(tempfile.mkdtemp()))
    assert outcome.dataset is not None and outcome.dataset.rows
    bank_answers = {str(e["target_answer"]) for e in bank().examples}
    used = {str(row["output"]) for row in outcome.dataset.rows}
    assert used, "arm D produced no rows"
    assert used.issubset(bank_answers), \
        "arm D trained on something that is not in the frozen bank"


def test_arm_d_does_not_receive_student_diagnosis():
    root = Path(tempfile.mkdtemp())
    outcome, _ = run_arm_d(root)
    store = RunStore(root)
    diagnosis = store.read_json("D/round_001/01_diagnosis.json")
    assert diagnosis.get("skipped") is True
    assert "diagnosis" not in diagnosis           # no clusters, no findings
    assert outcome.diagnosis is None
    assert outcome.provenance.get("diagnosis_inputs_used") == []
    # no teacher was called at all, so no diagnosis could have reached one
    assert outcome.provenance.get("teacher_calls") == 0
    assert outcome.cooperation is None
    design = store.read_json("D/round_001/03_design.json")
    assert design.get("skipped") is True


def test_arm_d_has_generic_control_provenance():
    root = Path(tempfile.mkdtemp())
    outcome, _ = run_arm_d(root)
    assert outcome.dataset_source == GENERIC_CONTROL
    provenance = outcome.provenance
    assert provenance["source"] == "generic_control"
    assert provenance["generated_before_experiment"] is True
    assert provenance["student_diagnosis_used"] is False
    assert provenance["manifest_digest"]
    decision = RunStore(root).read_json("D/round_001/09_decision.json")
    assert decision["dataset_source"] == GENERIC_CONTROL
    assert decision["provenance"]["source"] == "generic_control"


def test_arm_d_refuses_to_run_without_generic_data():
    with pytest.raises(RuntimeError) as caught:
        run_arm_d(Path(tempfile.mkdtemp()), with_bank=False)
    message = str(caught.value)
    assert "generic control bank" in message
    assert "arm B" in message           # names the failure mode it is preventing


def test_arm_d_dataset_is_not_the_arm_b_dataset():
    root_d = Path(tempfile.mkdtemp())
    outcome_d, _ = run_arm_d(root_d)

    root_b = Path(tempfile.mkdtemp())
    control_b, _ = controller(root_b, generic=False)
    baseline = control_b.evaluate_all(label="baseline", repeats=1)
    outcome_b = control_b.run_round(
        index=1, arm="B",
        designer_provider=MockTeacherProvider(name="teacher_a", plant_defects=True),
        critic_provider=None, baseline=baseline,
        config=RoundConfig(dataset_size=20), dataset_source=COOPERATIVE)

    assert outcome_b.dataset is not None and outcome_b.dataset.rows
    assert outcome_d.dataset.digest != outcome_b.dataset.digest
    d_rows = {str(r["output"]) for r in outcome_d.dataset.rows}
    b_rows = {str(r["output"]) for r in outcome_b.dataset.rows}
    assert not (d_rows & b_rows), "arm D and arm B share training examples"
    assert outcome_b.dataset_source == COOPERATIVE
    assert outcome_b.provenance.get("teacher_calls", 0) >= 2


def test_control_arms_receive_comparable_training_budgets():
    # B first: arm D is a *matched* control, so its requested size is the size
    # the cooperative arm actually realised -- the same order the experiment
    # runner enforces (A, B, C, then D).
    root_b = Path(tempfile.mkdtemp())
    control_b, _ = controller(root_b, generic=False)
    baseline = control_b.evaluate_all(label="baseline", repeats=1)
    outcome_b = control_b.run_round(
        index=1, arm="B",
        designer_provider=MockTeacherProvider(name="teacher_a", plant_defects=True),
        critic_provider=None, baseline=baseline,
        config=RoundConfig(dataset_size=20), dataset_source=COOPERATIVE)

    realised = len(outcome_b.dataset.rows)
    root_d = Path(tempfile.mkdtemp())
    control_d, _ = controller(root_d, generic=True)
    baseline_d = control_d.evaluate_all(label="baseline", repeats=1)
    outcome_d = control_d.run_round(
        index=1, arm="D", designer_provider=None, critic_provider=None,
        baseline=baseline_d, config=RoundConfig(dataset_size=realised),
        dataset_source=GENERIC_CONTROL, use_diagnosis=False)

    report = compare_training_budgets({"B": outcome_b.budget, "D": outcome_d.budget})
    assert set(report["arms"]) == {"B", "D"}
    # the same requested size must produce comparable realised budgets
    assert report["comparable"] is True, report
    for arm in ("B", "D"):
        assert report["arms"][arm]["within_tolerance"] is True


# --------------------------------------------------------------------------
# the bank itself
# --------------------------------------------------------------------------

def test_the_bank_manifest_asserts_its_own_provenance():
    manifest = bank().manifest
    assert manifest["purpose"] == "generic_control"
    assert manifest["generated_before_experiment"] is True
    assert manifest["student_diagnosis_used"] is False
    assert manifest["examples"] == len(bank().examples)
    assert manifest["digest"]


def test_the_bank_detects_being_edited_after_freezing():
    examples, manifest = build_generic_bank(size=40)
    tampered = GenericBank(examples=[dict(e) for e in examples], manifest=manifest)
    assert tampered.verify()["intact"] is True
    tampered.examples[0]["target_answer"] += "\n# edited\n"
    check = tampered.verify()
    assert check["intact"] is False
    assert any("digest mismatch" in p for p in check["problems"])


def test_a_bank_that_admits_using_the_diagnosis_is_rejected():
    examples, manifest = build_generic_bank(size=40)
    manifest = dict(manifest, student_diagnosis_used=True)
    check = GenericBank(examples=examples, manifest=manifest).verify()
    assert check["intact"] is False
    assert any("diagnosis" in p for p in check["problems"])


def test_loading_a_missing_bank_names_the_command_that_builds_it():
    with pytest.raises(GenericControlMissing) as caught:
        load_generic_bank(Path(tempfile.mkdtemp()) / "nothing_here")
    assert "init-generic-control" in str(caught.value)


def test_the_draw_is_deterministic_and_respects_the_quota():
    quotas = {"direct_solution": 4, "error_correction": 6, "counterexample": 4,
              "transfer": 2}
    first = bank().draw(quotas, seed=7)
    second = bank().draw(quotas, seed=7)
    assert [e["example_id"] for e in first] == [e["example_id"] for e in second]
    # a surplus is drawn on purpose so the validator has slack; the builder then
    # selects the exact quota
    per_bucket: dict = {}
    for example in first:
        per_bucket[example["example_type"]] = \
            per_bucket.get(example["example_type"], 0) + 1
    for bucket, wanted in quotas.items():
        assert per_bucket.get(bucket, 0) >= wanted


def test_the_draw_never_reaches_for_the_student():
    """The signature has no place to pass a diagnosis, by construction."""
    import inspect
    parameters = set(inspect.signature(GenericBank.draw).parameters)
    assert parameters == {"self", "counts", "difficulty_center", "difficulty_spread",
                         "seed", "surplus"}


def test_budget_comparison_flags_a_real_outlier():
    report = compare_training_budgets({
        "B": {"examples": 40, "tokens": 10000,
              "difficulty_histogram": {"2": 20, "3": 20},
              "type_histogram": {"error_correction": 40}},
        "D": {"examples": 8, "tokens": 1200,
              "difficulty_histogram": {"1": 8},
              "type_histogram": {"direct_solution": 8}}})
    assert report["comparable"] is False
    assert "D" in report["outliers"]
