"""The GPU lifecycle, proven by call order rather than by existence.

The defect these tests exist for: v0.1.0 defined ``ResourceArbiter``, imported
it in ``cli.py`` and never instantiated it.  Nothing was ever released.  On a
single GPU that means the student, both teacher servers and the trainer's own
copy of the base weights can be resident at the same moment, and the only
symptom is an out-of-memory error inside the most expensive step.

A test that asserts the class exists proves nothing.  These tests record every
call on spy objects and assert the *sequence*.
"""

from __future__ import annotations

import tempfile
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
from cooperative_distillation.panel.panel import ResourceArbiter
from cooperative_distillation.providers.mock import MockTeacherProvider
from cooperative_distillation.sandbox.runner import SandboxRunner
from cooperative_distillation.student.runner import SimulatedAbility, SimulatedStudent
from cooperative_distillation.tasks.generator import generate_pools
from cooperative_distillation.training.base import TrainingConfig, TrainingResult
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


# --------------------------------------------------------------------------
# spies
# --------------------------------------------------------------------------

class Log:
    def __init__(self) -> None:
        self.calls: List[str] = []

    def add(self, name: str) -> None:
        self.calls.append(name)

    def index(self, name: str) -> int:
        return self.calls.index(name)

    def first(self, name: str) -> int:
        for position, call in enumerate(self.calls):
            if call == name:
                return position
        raise AssertionError("%s never happened; calls were %s" % (name, self.calls))

    def unique(self) -> List[str]:
        out: List[str] = []
        for call in self.calls:
            if not out or out[-1] != call:
                out.append(call)
        return out


class SpyPanel:
    def __init__(self, log: Log) -> None:
        self.log = log
        self.stopped = 0

    def stop_all(self) -> None:
        self.stopped += 1
        self.log.add("panel.stop_all")

    def summary(self) -> Dict[str, Any]:
        return {"mode": "spy"}


class SpyStudent(SimulatedStudent):
    def __init__(self, log: Log) -> None:
        super().__init__(SimulatedAbility(version="student-v0.0"))
        self.log = log
        self.released = 0

    def release(self) -> None:
        self.released += 1
        self.log.add("student.release")

    def attach_adapter(self, adapter: Any) -> None:
        self.log.add("student.attach_adapter")
        super().attach_adapter(adapter)

    def detach_adapter(self) -> None:
        self.log.add("student.detach_adapter")
        super().detach_adapter()

    def answer(self, task: Any, *, seed: int = 0):
        self.log.add("student.answer")
        return super().answer(task, seed=seed)


class SpyTrainer(SimulatedTrainer):
    def __init__(self, log: Log) -> None:
        super().__init__()
        self.log = log
        self.released = 0

    def train(self, rows: Sequence[Mapping[str, Any]], config: TrainingConfig,
              **kwargs: Any) -> TrainingResult:
        self.log.add("trainer.train")
        return super().train(rows, config, **kwargs)

    def release(self) -> None:
        self.released += 1
        self.log.add("trainer.release")
        super().release()


def wired_round(*, free_gpu_for_training: bool = True):
    log = Log()
    panel, student, trainer = SpyPanel(log), SpyStudent(log), SpyTrainer(log)
    events: List[Dict[str, Any]] = []
    arbiter = ResourceArbiter(panel, student_release=student.release,
                              trainer_release=trainer.release,
                              on_event=events.append,
                              free_gpu_for_training=free_gpu_for_training)
    runner = SandboxRunner(timeout_seconds=10.0)
    root = Path(tempfile.mkdtemp())
    control = RoundController(
        store=RunStore(root), pools=pools(), student=student,
        evaluation=EvaluationEngine(runner, workers=4), trainer=trainer,
        validator=DatasetValidator(runner=runner, min_accepted=4,
                                   target_skill="python_exception_handling"),
        builder=DatasetBuilder(),
        cooperation=CooperationEngine(PromptLibrary(str(ROOT / "protocols"))),
        diagnosis_engine=DiagnosisEngine(),
        proposal_engine=ProposalEngine(DesignSpace(size_min=8, size_max=24)),
        base_training_config=TrainingConfig(),
        thresholds=Thresholds(bootstrap_iterations=200), repeat_runs=1,
        evidence_class="SIMULATION", require_approval=False, arbiter=arbiter)
    baseline = control.evaluate_all(label="baseline", repeats=1)
    log.calls.clear()          # the baseline evaluation is not under test
    outcome = control.run_round(
        index=1, arm="C",
        designer_provider=MockTeacherProvider(name="teacher_a", plant_defects=True),
        critic_provider=MockTeacherProvider(name="teacher_b"),
        baseline=baseline, config=RoundConfig(dataset_size=12))
    return dict(log=log, arbiter=arbiter, events=events, outcome=outcome,
                panel=panel, student=student, trainer=trainer, root=root,
                control=control)


# --------------------------------------------------------------------------
# the arbiter in isolation
# --------------------------------------------------------------------------

def test_the_release_policy_covers_every_phase():
    assert set(ResourceArbiter.RELEASES) == {"diagnose", "teach", "train", "evaluate"}
    # the order inside 'train' is the order the acceptance criteria name
    assert ResourceArbiter.RELEASES["train"] == ("student", "panel")
    assert ResourceArbiter.RELEASES["evaluate"][0] == "trainer"


def test_entering_train_releases_the_student_before_the_teachers():
    log = Log()
    panel, student, trainer = SpyPanel(log), SpyStudent(log), SpyTrainer(log)
    arbiter = ResourceArbiter(panel, student_release=student.release,
                              trainer_release=trainer.release)
    with arbiter.phase_scope("train"):
        log.add("work")
    assert log.calls == ["student.release", "panel.stop_all", "work"]


def test_the_four_phases_release_in_the_documented_order():
    log = Log()
    panel, student, trainer = SpyPanel(log), SpyStudent(log), SpyTrainer(log)
    arbiter = ResourceArbiter(panel, student_release=student.release,
                              trainer_release=trainer.release)
    for phase in ("diagnose", "teach", "train", "evaluate"):
        with arbiter.phase_scope(phase):
            log.add("work:%s" % phase)
    assert log.calls == [
        "panel.stop_all", "trainer.release", "work:diagnose",
        "student.release", "trainer.release", "work:teach",
        "student.release", "panel.stop_all", "work:train",
        "trainer.release", "panel.stop_all", "work:evaluate"]


def test_an_unknown_phase_is_refused():
    with pytest.raises(ValueError):
        with ResourceArbiter(None).phase_scope("finetune"):
            pass


def test_a_disabled_arbiter_releases_nothing_but_still_times_phases():
    log = Log()
    panel, student, trainer = SpyPanel(log), SpyStudent(log), SpyTrainer(log)
    arbiter = ResourceArbiter(panel, student_release=student.release,
                              trainer_release=trainer.release, enabled=False)
    with arbiter.phase_scope("train"):
        log.add("work")
    assert log.calls == ["work"]
    assert arbiter.summary()["totals"]["train"] >= 0.0


def test_keeping_the_panel_up_during_training_is_an_explicit_choice():
    log = Log()
    panel, student, trainer = SpyPanel(log), SpyStudent(log), SpyTrainer(log)
    arbiter = ResourceArbiter(panel, student_release=student.release,
                              trainer_release=trainer.release,
                              free_gpu_for_training=False)
    with arbiter.phase_scope("train"):
        log.add("work")
    assert log.calls == ["student.release", "work"]


# --------------------------------------------------------------------------
# the arbiter inside a real round
# --------------------------------------------------------------------------

#: the sequence the v0.1.1 acceptance criteria name
REQUIRED = ("student.release", "panel.stop_all", "trainer.train", "trainer.release",
            "student.attach_adapter", "student.answer")


def handover_window(calls: Sequence[str]) -> List[str]:
    """The calls from the hand-over into training onwards.

    A round legitimately measures the student before it trains -- diagnosis and
    the pre-training fit measurement both call ``student.answer``.  The order
    under test is the hand-over from teaching to training and on into
    evaluation, so the window starts at the release that opens the train phase.
    """
    train = calls.index("trainer.train")
    start = max(index for index, call in enumerate(calls[:train])
                if call == "student.release")
    return [call for call in calls[start:] if call in REQUIRED]


def test_a_round_releases_resources_in_the_required_order():
    """The sequence the acceptance criteria name, in one real round."""
    window = handover_window(wired_round()["log"].calls)
    position = 0
    for name in REQUIRED:
        assert name in window[position:], \
            "%s did not follow %s; window was %s" % (name, REQUIRED, window)
        position = window.index(name, position) + 1


def test_nothing_is_loaded_between_training_and_the_adapter_being_attached():
    """Only releases may happen in the gap; a load there defeats the point."""
    calls = wired_round()["log"].calls
    gap = calls[calls.index("trainer.train") + 1:
                calls.index("student.attach_adapter")]
    assert gap, "the trainer was never released after training"
    assert all(call in ("trainer.release", "panel.stop_all", "student.release")
               for call in gap), gap


def test_the_trainer_is_released_before_the_student_is_reloaded():
    wired = wired_round()
    calls = wired["log"].calls
    train = calls.index("trainer.train")
    assert calls.index("trainer.release", train) < \
        calls.index("student.attach_adapter", train)
    assert wired["trainer"].released >= 1


def test_the_teachers_are_stopped_before_training_starts():
    wired = wired_round()
    calls = wired["log"].calls
    assert calls.index("panel.stop_all") < calls.index("trainer.train")
    # and again immediately before training, not only once at the start
    train = calls.index("trainer.train")
    assert "panel.stop_all" in calls[max(0, train - 4):train]
    assert wired["panel"].stopped >= 1


def test_the_round_writes_a_resource_report():
    wired = wired_round()
    report = RunStore(wired["root"]).read_json("C/round_001/11_resources.json")
    assert set(report["totals"]) >= {"diagnose", "teach", "train", "evaluate"}
    released = {(entry["phase"], entry["released"]) for entry in report["releases"]}
    assert ("train", "student") in released
    assert ("train", "panel") in released
    assert ("evaluate", "trainer") in released


def test_the_event_stream_shows_the_acceptance_sequence():
    """The order named in the v0.1.1 acceptance criteria, as events.

    A round enters ``evaluate`` twice -- once before training for the fit
    measurement and once after, on the new adapter.  The sequence under test is
    the second one, so the assertions anchor on the train phase.
    """
    wired = wired_round()
    flat = ["%s:%s" % (e.get("event"), e.get("resource") or e.get("phase") or "")
            for e in wired["events"]]
    train_in = flat.index("phase_enter:train")
    train_out = flat.index("phase_exit:train")
    before = flat[:train_in]
    after = flat[train_out:]

    # student released, teachers released, then training starts
    assert "resource_released:student" in before[-3:]
    assert "resource_released:panel" in before[-3:]
    # training finished, trainer released, then the student is loaded again
    assert "resource_released:trainer" in after[:3]
    assert "phase_enter:evaluate" in after
    assert after.index("resource_released:trainer") < \
        after.index("phase_enter:evaluate")


def test_a_round_without_an_arbiter_still_runs_and_says_so():
    """The arbiter is required for a real run, not for the test suite."""
    runner = SandboxRunner(timeout_seconds=10.0)
    root = Path(tempfile.mkdtemp())
    control = RoundController(
        store=RunStore(root), pools=pools(),
        student=SimulatedStudent(SimulatedAbility(version="student-v0.0")),
        evaluation=EvaluationEngine(runner, workers=4), trainer=SimulatedTrainer(),
        validator=DatasetValidator(runner=runner, min_accepted=4,
                                   target_skill="python_exception_handling"),
        builder=DatasetBuilder(),
        cooperation=CooperationEngine(PromptLibrary(str(ROOT / "protocols"))),
        diagnosis_engine=DiagnosisEngine(),
        proposal_engine=ProposalEngine(DesignSpace(size_min=8, size_max=24)),
        base_training_config=TrainingConfig(),
        thresholds=Thresholds(bootstrap_iterations=200), repeat_runs=1,
        evidence_class="SIMULATION", require_approval=False, arbiter=None)
    baseline = control.evaluate_all(label="baseline", repeats=1)
    control.run_round(index=1, arm="B",
                      designer_provider=MockTeacherProvider(name="teacher_a",
                                                            plant_defects=True),
                      critic_provider=None, baseline=baseline,
                      config=RoundConfig(dataset_size=12))
    report = RunStore(root).read_json("B/round_001/11_resources.json")
    assert "no arbiter" in str(report.get("note", "")).lower()
