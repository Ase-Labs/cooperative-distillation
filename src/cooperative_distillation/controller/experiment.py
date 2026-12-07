"""Running the whole experiment: baseline, control arms, adaptive rounds.

The arms are the point of the design.  Without them, "the student got better"
is not a finding about cooperation -- it is a finding about training on
something.

``A`` no training.  The same student measured twice with different seeds.  This
      is not a formality: it produces the *noise floor*.  If arm A shows a
      target delta of 0.04, then a 0.05 threshold is meaningless and the whole
      run has to be re-planned.  Arm A is run first for exactly that reason.
``B`` one teacher.  The designer's proposal is trained unreviewed.
``C`` two teachers.  Design, critique, revision -- the hypothesis under test.
``D`` generic dataset of the same size, not aimed at the observed weakness.
      Separates "tailored to this student" from "any exception-handling data".

Everything the arms share is held fixed by construction: the same starting
checkpoint, the same pools, the same seeds, the same training configuration
ladder, the same token budget.  Each arm gets a fresh copy of the student state,
so arm C cannot inherit arm B's progress.
"""

from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from ..algorithms.attribution import CauseAttributor
from ..algorithms.contamination import ContaminationChecker, LeakGuard
from ..algorithms.decision import Thresholds
from ..algorithms.irt import fit_rasch
from ..algorithms.hypothesis import (HypothesisContract,
                                     HypothesisContractViolation)
from ..algorithms.proposal import DesignSpace, Observation, ProposalEngine, RoundConfig
from ..algorithms.stats import paired_bootstrap
from ..artifacts import RunStore, sha256_json
from ..config import ExperimentConfig
from ..curriculum.cooperation import CooperationEngine, PromptLibrary, roles_for_round
from ..dataset.builder import DatasetBuilder
from ..dataset.validator import DatasetValidator
from ..diagnosis.engine import DiagnosisEngine
from ..evaluation.engine import EvaluationEngine, PoolResult
from ..history.store import LearningHistory
from ..session import (Checkpoint, Clock, SessionState, load_session,
                       save_session, write_checkpoint)
from ..preregistration import Preregistration, check as prereg_check, freeze as prereg_freeze
from ..sandbox.runner import SandboxRunner
from ..student.runner import Student
from ..student.identity import StudentState
from ..tasks.generic_control import (GenericBank, GenericControlMissing,
                                     compare_training_budgets, load_generic_bank)
from ..tasks.holdout import (HoldoutLedger, HoldoutPlan,
                             SealedHoldoutError, split_holdout)
from ..tasks.model import Task, pool_digest
from ..tasks.pools import check_separation
from ..training.base import TrainingBackend, TrainingConfig
from . import approval as approval_mod
from .round_controller import (COOPERATIVE, GENERIC_CONTROL, RoundController,
                               RoundOutcome)

__all__ = ["ArmResult", "ExperimentRunner", "GENERIC_DATASET_MARKER"]

GENERIC_DATASET_MARKER = "generic_control"


@dataclass
class ArmResult:
    arm: str
    label: str
    rounds: List[RoundOutcome] = field(default_factory=list)
    baseline: Dict[str, PoolResult] = field(default_factory=dict)
    final: Dict[str, PoolResult] = field(default_factory=dict)
    noise_floor: Dict[str, Any] = field(default_factory=dict)
    accepted_rounds: int = 0
    candidate_rounds: int = 0
    seconds: float = 0.0
    notes: List[str] = field(default_factory=list)
    base_student_state: Dict[str, Any] = field(default_factory=dict)
    final_student_state: Dict[str, Any] = field(default_factory=dict)
    resource_report: Dict[str, Any] = field(default_factory=dict)

    def summary(self) -> Dict[str, Any]:
        return {
            "arm": self.arm,
            "label": self.label,
            "rounds": [r.summary() for r in self.rounds],
            "accepted_rounds": self.accepted_rounds,
            "candidate_rounds": self.candidate_rounds,
            "dispositions": {d: sum(1 for r in self.rounds if r.disposition == d)
                             for d in ("ACCEPTED", "CANDIDATE", "REJECTED",
                                       "ROLLED_BACK")},
            "base_student_state": self.base_student_state.get("student_state_id"),
            "final_student_state": self.final_student_state.get("student_state_id"),
            "resource_phases": (self.resource_report or {}).get("totals", {}),
            "baseline": {k: round(v.pass_rate, 4) for k, v in self.baseline.items()},
            "final": {k: round(v.pass_rate, 4) for k, v in self.final.items()},
            "noise_floor": self.noise_floor,
            "seconds": round(self.seconds, 1),
            "notes": self.notes,
        }


#: The execution order is fixed, whatever order the user typed.  A comes first
#: (the noise floor every later verdict is read against), the cooperative arms
#: follow, and D runs last because it is a *matched* control: it takes the
#: example count the cooperative arms actually realised, which does not exist
#: before they ran.  "D,A,B,C" is therefore reordered, not obeyed.
ARM_PRECEDENCE = ("A", "B", "C", "D")


def canonical_arm_order(requested: Sequence[str]) -> List[str]:
    """A deterministic, dependency-respecting order -- or a refusal.

    Raises ``ValueError`` when arm D is requested without a cooperative arm in
    the same run: a matched control with nothing to match would silently fall
    back to its requested size, and the budget comparison would be an opinion.
    """
    arms = [str(a).strip().upper() for a in requested if str(a).strip()]
    unknown = sorted(set(arms) - set(ARM_PRECEDENCE))
    if unknown:
        raise ValueError("unknown arm(s): %s (known: %s)"
                         % (", ".join(unknown), ", ".join(ARM_PRECEDENCE)))
    ordered = [arm for arm in ARM_PRECEDENCE if arm in arms]
    if "D" in ordered and not ({"B", "C"} & set(ordered)):
        raise ValueError(
            "arm D cannot run unmatched: it is a matched control that takes the "
            "example budget the cooperative arms actually realised. Run it "
            "together with B or C (e.g. --arms B,D), or do not run it.")
    return ordered


class ResumeError(RuntimeError):
    """A run cannot be continued, and guessing would be worse than stopping."""


#: configuration fields that define *which experiment this is*.  A resume that
#: changed one of these would be measuring a different experiment under the old
#: one's pre-registration, so they are compared and the run stops on a
#: difference.  Everything not listed here -- worker counts, paths, timeouts --
#: is operational and may differ between processes.
BINDING_CONFIG_FIELDS = (
    "experiment.id", "experiment.target_skill", "experiment.max_rounds",
    "experiment.control_arms", "experiment.base_seed", "experiment.repeat_runs",
    "experiment.human_approval_before_training", "experiment.examples_per_round",
    "evaluation", "training", "student", "validation",
)


def _dig(payload: Mapping[str, Any], path: str) -> Any:
    """Read a dotted path out of the nested configuration dictionary."""
    node: Any = payload
    for part in path.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return _MISSING
        node = node[part]
    return node


_MISSING = object()

#: Operational settings inside otherwise-binding sections.  How many worker
#: threads a process uses does not define the experiment; how many bootstrap
#: iterations it draws does.
_OPERATIONAL = {"evaluation": ("workers",), "student": ("device", "dtype")}


def compare_configurations(recorded: Mapping[str, Any],
                           current: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Which binding fields moved between the stored run and this process."""
    out: List[Dict[str, Any]] = []
    for path in BINDING_CONFIG_FIELDS:
        was, now = _dig(recorded, path), _dig(current, path)
        if was is _MISSING and now is _MISSING:
            continue
        if isinstance(was, Mapping) and isinstance(now, Mapping):
            ignore = _OPERATIONAL.get(path, ())
            was = {k: v for k, v in was.items() if k not in ignore}
            now = {k: v for k, v in now.items() if k not in ignore}
        if isinstance(was, list) and isinstance(now, list):
            was, now = list(was), list(now)
        if was != now:
            out.append({"field": path,
                        "registered": None if was is _MISSING else was,
                        "current": None if now is _MISSING else now})
    return out


@dataclass
class ArmState:
    """What a resumed arm has to know about its own past.

    Reconstructed from the artifacts, not from memory.  The important one is
    ``accepted_adapter``: a continued round that starts from a freshly loaded
    base model, after round 1 was accepted, is not a continuation.
    """

    arm: str
    rounds_completed: int = 0
    last_round: int = 0
    accepted_adapter: Optional[str] = None
    accepted_round: int = 0
    accepted_state_id: str = ""
    candidate_adapter: Optional[str] = None
    candidate_round: str = ""
    candidate_hypothesis: str = ""
    candidate_contract: Dict[str, Any] = field(default_factory=dict)
    pending_round: int = 0
    pending_phase: str = ""
    observations: List[Any] = field(default_factory=list)
    configs: List[Dict[str, Any]] = field(default_factory=list)
    training_configs: List[Dict[str, Any]] = field(default_factory=list)
    baseline_label: str = ""
    dispositions: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "arm": self.arm, "rounds_completed": self.rounds_completed,
            "last_round": self.last_round,
            "accepted_adapter": self.accepted_adapter,
            "accepted_round": self.accepted_round,
            "accepted_state_id": self.accepted_state_id,
            "candidate_adapter": self.candidate_adapter,
            "candidate_round": self.candidate_round,
            "candidate_hypothesis": self.candidate_hypothesis,
            "pending_round": self.pending_round,
            "pending_phase": self.pending_phase,
            "observations": len(self.observations),
            "training_configs": len(self.training_configs),
            "dispositions": self.dispositions,
            "notes": self.notes,
        }


class ExperimentRunner:
    ARM_LABELS = {
        "A": "no training (noise floor)",
        "B": "one teacher, unreviewed dataset",
        "C": "two teachers, design + critique + revision",
        "D": "generic dataset of equal size",
    }

    def __init__(
        self,
        config: ExperimentConfig,
        *,
        pools: Mapping[str, List[Task]],
        student_factory: Callable[[], Student],
        trainer_factory: Callable[[], TrainingBackend],
        provider_factory: Callable[[str], Any],
        root: Optional[str] = None,
        on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
        evidence_class: str = "REAL",
        generic_bank: Optional[GenericBank] = None,
        arbiter: Optional[Any] = None,
        execution_backend: Optional[Any] = None,
        panel: Optional[Any] = None,
    ) -> None:
        self.config = config
        self.pools = {k: list(v) for k, v in pools.items()}
        self.student_factory = student_factory
        self.trainer_factory = trainer_factory
        self.provider_factory = provider_factory
        self.on_event = on_event or (lambda payload: None)
        self.evidence_class = evidence_class
        #: The frozen generic bank for arm D.  Loaded lazily from the dataset
        #: directory when not supplied, and its absence is a hard error for arm D
        #: rather than a quiet fallback to the single-teacher path.
        self._generic_bank = generic_bank
        self.arbiter = arbiter
        #: the frozen holdout split and its one-use ledger (order point 7)
        self.holdout: Optional[HoldoutPlan] = None
        self.holdout_ledger = HoldoutLedger()
        self.clock = Clock()
        #: the mutable session document (Z-Fabric bus/session principle): what
        #: is done, what must not run again, what comes next.  Lives beside the
        #: append-only store, atomically replaced, never part of the hash chain.
        self.session: Optional[SessionState] = None
        if execution_backend is None:
            from ..sandbox.backends import HostExecutionBackend
            execution_backend = HostExecutionBackend()
        self.execution_backend = execution_backend
        #: set by :meth:`_engines`; the one runner every execution goes through
        self.runner: Optional[Any] = None
        self.panel = panel
        self.root = Path(root or Path(config.runs_dir) / config.experiment_id)
        self.store = RunStore(self.root)
        self.history = LearningHistory(self.root / "history.sqlite")
        self.separation: Dict[str, Any] = {}
        self.item_difficulty: Dict[str, float] = {}
        self.guard = LeakGuard(n=8)
        self.contamination = ContaminationChecker()
        self.results: Dict[str, ArmResult] = {}
        self.preregistration_digest: str = ""
        self.budgets: Dict[str, Dict[str, Any]] = {}
        #: realised accepted-example counts per round, per arm.  Arm D is a
        #: *matched* control: the order asks for a dataset that is comparable in
        #: accepted examples and training tokens, and the cooperative arms lose
        #: examples to validation that a pre-verified bank does not.  Matching on
        #: the request alone would hand the control up to a quarter more data
        #: than the arms it controls for.
        self.realised_examples: Dict[int, Dict[str, int]] = {}

    # ------------------------------------------------------------------ setup
    def _emit(self, kind: str, **payload: Any) -> None:
        self.on_event({"event": kind, **payload})

    def generic_bank(self) -> GenericBank:
        """The frozen generic bank, or a clear refusal.

        Arm D without a generic bank must stop the run.  Degrading to the
        single-teacher path would produce a "control arm" whose dataset is the
        arm-B dataset, which is exactly the defect this version fixes.
        """
        if self._generic_bank is None:
            self._generic_bank = load_generic_bank(
                Path(self.config.dataset_dir) / GENERIC_CONTROL)
        return self._generic_bank

    # ------------------------------------------------------------- preparation
    def prepare(self, *, resume: bool = False) -> Dict[str, Any]:
        """Set up a new experiment, or load one that already exists.

        v0.1.1 had one entry point, and ``resume`` went through it: the second
        process recomputed the pool separation, wrote ``pool_separation.json``
        again and hit its own append-only store --

            FileExistsError: pool_separation.json already exists

        Preparation and resumption are different operations.  One creates the
        record of an experiment; the other has to accept an existing record as
        binding and continue underneath it.
        """
        return (self.load_existing_experiment() if resume
                else self.prepare_new_experiment())

    def load_existing_experiment(self) -> Dict[str, Any]:
        """Adopt the artifacts of a run that already started.

        Nothing here writes to the append-only store.  What it does instead:
        verify the hash chain, load the frozen pre-registration rather than
        minting a new one, and refuse if the configuration this process was
        given no longer matches the one the run was registered under.
        """
        problems: List[str] = []
        if not self.store.exists("experiment.json"):
            raise ResumeError(
                "cannot resume %s: there is no experiment.json in it. A resume "
                "continues a run that exists; start a new one with `run` instead."
                % self.store.root)

        chain = self.store.verify()
        if not chain.get("intact"):
            raise ResumeError(
                "refusing to resume %s: the artifact hash chain is broken (%s). "
                "Something edited or removed a stored artifact after it was "
                "recorded, so the run's own history can no longer be trusted."
                % (self.store.root, "; ".join(chain.get("problems", [])[:3])))

        recorded = self.store.read_json("experiment.json")
        differences = compare_configurations(recorded, self.config.as_dict())
        if differences:
            raise ResumeError(
                "refusing to resume %s: the configuration changed since the run "
                "started (%s). Continuing would mean measuring one experiment "
                "under the rules of another."
                % (self.store.root, "; ".join(
                    "%s: registered %r, now %r" % (d["field"], d["registered"],
                                                   d["current"])
                    for d in differences[:4])))

        # the frozen pre-registration is loaded, never regenerated: created_at
        # alone would give a fresh digest and every round would then read as a
        # PREREGISTRATION_MISMATCH against its own experiment
        prereg = self.store.read_json("preregistration.json")
        self.preregistration_digest = str(prereg.get("digest") or "")
        live = {"thresholds": self.config.thresholds.as_dict(),
                "control_arms": list(self.config.control_arms),
                "max_rounds": self.config.max_rounds}
        for field_name, value in live.items():
            if field_name in prereg and prereg[field_name] != value:
                problems.append("pre-registered %s %r, now %r"
                                % (field_name, prereg[field_name], value))
        if problems:
            raise ResumeError(
                "refusing to resume %s: %s" % (self.store.root, "; ".join(problems)))

        self.separation = (self.store.read_json("pool_separation.json")
                           if self.store.exists("pool_separation.json") else {})
        # the leak guard and the contamination index are in-memory derivatives of
        # the pools, not artifacts; rebuilding them writes nothing
        self._index_pools()
        if "D" in [a.upper() for a in self.config.control_arms]:
            self.generic_bank()                 # raises early, before any GPU time
        self.resumed = True
        if self.store.exists("holdout_plan.json"):
            frozen = self.store.read_json("holdout_plan.json")
            rebuilt = self._build_holdout()
            if rebuilt is not None and \
                    rebuilt.manifest()["sealed_digest"] != frozen.get("sealed_digest"):
                raise ResumeError(
                    "refusing to resume: the hidden pool changed since the "
                    "holdout split was frozen; the sealed set would no longer "
                    "be the registered one")
            self.holdout = rebuilt
            self.holdout_ledger = HoldoutLedger.from_dict(
                self.store.read_json("holdout_ledger.json")
                if self.store.exists("holdout_ledger.json") else {})
        self.session = load_session(self.store.root)
        if self.session is None:
            # a pre-session run: adopt it under a fresh session document
            import uuid as _uuid
            self.session = SessionState(
                experiment_id=self.config.experiment_id,
                session_id=str(_uuid.uuid4()),
                created_at=self.clock.stamp(), updated_at=self.clock.stamp())
        self.session.status = "ACTIVE"
        save_session(self.store.root, self.session)

        state = {arm: self.reconstruct_arm(arm).as_dict()
                 for arm in [a.upper() for a in self.config.control_arms]}
        out = {"resumed": True, "separation": self.separation,
               "preregistration_digest": self.preregistration_digest,
               "hash_chain": {"intact": True, "entries": chain.get("entries")},
               "arms": state}
        self._emit("resumed", **{k: v for k, v in out.items() if k != "arms"})
        return out

    def _adapter_handle(self, path: Optional[str]) -> Any:
        """Turn a stored adapter path back into something a trainer accepts.

        A resumed round that starts from a freshly loaded base model, after an
        earlier round was accepted, is not a continuation -- it is a different
        experiment wearing the same run directory.  So this either produces the
        adapter or refuses; it never returns None for an adapter that should
        exist.
        """
        if not path:
            return None
        location = Path(str(path))
        if not location.is_dir():
            raise ResumeError(
                "cannot resume: the run's history says an adapter at %s should be "
                "attached, but that directory is gone. Restore it, or start a new "
                "run -- continuing from the base model would silently discard "
                "everything the earlier rounds trained." % location)
        if (location / "simulated_adapter.json").is_file():
            from ..training.simulated import SimulatedTrainer
            return SimulatedTrainer.load_adapter(str(location))
        return str(location)

    def reconstruct_arm(self, arm: str) -> ArmState:
        """Rebuild an arm's position from its own artifacts.

        The decision record of every completed round says what happened to that
        round's adapter.  Replaying those records in order gives the accepted
        chain, the open candidate branch and the round that is waiting for a
        human -- without re-running anything and without trusting a variable
        that died with the previous process.
        """
        from ..algorithms.proposal import Observation, RoundConfig

        state = ArmState(arm=arm)
        arm_dir = self.store.root / arm
        if not arm_dir.is_dir():
            return state

        for round_dir in sorted(arm_dir.glob("round_*")):
            try:
                index = int(round_dir.name.split("_")[1])
            except (IndexError, ValueError):
                continue
            state.last_round = max(state.last_round, index)
            prefix = "%s/%s" % (arm, round_dir.name)
            phase = approval_mod.round_phase(self.store, arm, index)
            if phase.phase in ("awaiting_approval", "approved"):
                state.pending_round = index
                state.pending_phase = phase.phase
            if not self.store.exists("%s/09_decision.json" % prefix):
                continue

            decision = self.store.read_json("%s/09_decision.json" % prefix)
            state.rounds_completed += 1
            disposition = str(decision.get("disposition") or "REJECTED")
            state.dispositions.append("%d:%s" % (index, disposition))

            training = (self.store.read_json("%s/07_training.json" % prefix)
                        if self.store.exists("%s/07_training.json" % prefix) else {})
            adapter_id = str(training.get("adapter_id") or "")
            adapter_path = training.get("adapter_path") or training.get("adapter")
            if training.get("config"):
                state.training_configs.append(dict(training["config"]))

            if disposition == "ACCEPTED":
                state.accepted_adapter = adapter_path or adapter_id or None
                state.accepted_round = index
                state.accepted_state_id = str(
                    (decision.get("student_state_evaluated") or {})
                    .get("student_state_id") or "")
                # promoting a candidate closes its branch
                state.candidate_adapter = None
                state.candidate_round = ""
                state.candidate_hypothesis = ""
                state.candidate_contract = {}
            elif disposition == "CANDIDATE":
                state.candidate_adapter = adapter_path or adapter_id or None
                state.candidate_round = "%s-r%03d" % (arm, index)
                state.candidate_hypothesis = str(decision.get("hypothesis_digest")
                                                 or "")
                state.candidate_contract = dict(decision.get("hypothesis_contract")
                                                or {})
            else:
                # REJECTED or ROLLED_BACK: whatever branch this round was on is
                # closed, and the accepted chain is untouched
                if decision.get("confirms_round"):
                    state.candidate_adapter = None
                    state.candidate_round = ""
                    state.candidate_hypothesis = ""
                    state.candidate_contract = {}

            metrics = decision.get("metrics") or {}
            config_payload = {}
            if self.store.exists("%s/06_validation.json" % prefix):
                validation = self.store.read_json("%s/06_validation.json" % prefix)
                config_payload = dict(validation.get("round_config") or {})
            if config_payload:
                state.configs.append(config_payload)
                try:
                    config = RoundConfig(**{
                        k: v for k, v in config_payload.items()
                        if k in RoundConfig.__dataclass_fields__})
                except TypeError:               # pragma: no cover - defensive
                    config = RoundConfig()
                state.observations.append(Observation(
                    config=config,
                    target_delta=float((metrics.get("target") or {}).get("delta")
                                       or 0.0),
                    transfer_delta=float((metrics.get("transfer") or {}).get("delta")
                                         or 0.0),
                    retention_delta=float((metrics.get("retention") or {})
                                          .get("delta") or 0.0),
                    decision=str(decision.get("status") or ""),
                    round_id="%s-r%03d" % (arm, index),
                    valid=not bool(decision.get("invalidated"))))

        if state.accepted_adapter:
            state.notes.append(
                "round %d was accepted; a continued round trains on top of that "
                "adapter, not on a freshly loaded base model" % state.accepted_round)
        if state.candidate_adapter:
            state.notes.append(
                "candidate branch open from %s; the next round confirms it under "
                "the same hypothesis" % state.candidate_round)
        return state

    def _build_holdout(self) -> Optional[HoldoutPlan]:
        hidden = self.pools.get("hidden_test", [])
        if len(hidden) < 6:
            return None
        return split_holdout(hidden, slices=max(1, self.config.max_rounds),
                             sealed_share=0.5,
                             seed="holdout:%s" % self.config.experiment_id)

    def _freeze_holdout(self) -> None:
        self.holdout = self._build_holdout()
        if self.holdout is not None:
            self.store.write_json("holdout_plan.json", self.holdout.manifest(),
                                  note="frozen holdout split: rotating one-use "
                                       "transfer slices plus a sealed final set")

    def evaluate_sealed_holdout(self, student: Any) -> Dict[str, Any]:
        """The one measurement that is final -- run it once, after everything.

        Refuses while any round is waiting, and its result is labelled so it
        can never be quoted as one more development number.
        """
        if self.holdout is None:
            return {"skipped": True, "reason": "no holdout plan (pool too small)"}
        open_rounds = approval_mod.pending_rounds(self.store)
        if open_rounds:
            raise SealedHoldoutError(
                "the sealed holdout stays sealed: %d round(s) are still open (%s)"
                % (len(open_rounds),
                   ", ".join("%s r%d" % (p.arm, p.index) for p in open_rounds)))
        self.holdout.unseal(run_complete=True)
        evaluation, *_ = self._engines(student)
        tasks = self.holdout.sealed_tasks()
        result = evaluation.evaluate_pool(
            student, tasks, repeats=self.config.repeat_runs,
            base_seed=self.config.base_seed + 990_001, label="sealed_final")
        payload = {
            "evidence_class": "sealed_final_evidence",
            "pool": result.as_dict(),
            "student_state_id": result.student_state_id,
            "rules": ["evaluated exactly once, after all rounds and decisions",
                      "not shown to the teachers",
                      "may not trigger another training round"],
        }
        self.store.write_json("sealed_final_evaluation.json", payload,
                              note="the sealed final holdout, evaluated once")
        return payload

    def _index_pools(self) -> None:

        """Leak guard and contamination index: derived, never written."""
        hidden = self.pools.get("hidden_test", [])
        visible = (self.pools.get("diagnosis", []) + self.pools.get("development", [])
                   + self.pools.get("retention", []))
        self.guard.protect([t.instruction + "\n" + t.buggy_code + "\n"
                            + t.reference_solution for t in hidden])
        self.guard.allow([t.instruction + "\n" + t.buggy_code for t in visible])
        self.guard.finalise()
        self.contamination.add_pool(
            "hidden_test", [(t.task_id, t.instruction, t.reference_solution)
                            for t in hidden])
        # Development overlap is advisory, not disqualifying: the teachers are
        # allowed to see development results, so an overlap there costs that pool
        # its independence but does not touch the held-out measurement.
        self.contamination.add_pool(
            "development", [(t.task_id, t.instruction, t.reference_solution)
                            for t in self.pools.get("development", [])],
            blocking=False)

    def prepare_new_experiment(self) -> Dict[str, Any]:
        """Pool separation, leak guard, contamination index, pre-registration."""
        if self.store.exists("experiment.json"):
            raise ResumeError(
                "%s already holds an experiment. Use `resume` to continue it, or "
                "choose a different --experiment-id for a new one."
                % self.store.root)
        self.separation = check_separation(self.pools).as_dict()
        self.store.write_json("pool_separation.json", self.separation,
                              note="phase 2 acceptance criterion")

        self._index_pools()

        prereg = Preregistration(
            experiment_id=self.config.experiment_id,
            target_skill=self.config.target_skill,
            thresholds=self.config.thresholds.as_dict(),
            pool_sizes={k: len(v) for k, v in self.pools.items()},
            pool_digests={k: pool_digest(v) for k, v in self.pools.items()},
            student=self.config.student.as_dict(),
            teachers=[t.as_dict() for t in self.config.teachers],
            training_defaults=self.config.training.as_dict(),
            seeds={"base_seed": self.config.base_seed,
                   "training_seed": self.config.training.seed,
                   "bootstrap_seed": self.config.thresholds.bootstrap_seed},
            max_rounds=self.config.max_rounds,
            control_arms=list(self.config.control_arms),
            created_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )
        prereg = prereg_freeze(self.store, prereg)
        self.preregistration_digest = prereg.digest
        if "D" in [a.upper() for a in self.config.control_arms]:
            bank = self.generic_bank()          # raises early, before any GPU time
            self.store.write_json("generic_control.json", {
                **bank.provenance(), "verification": bank.verify(),
                "manifest": bank.manifest,
            }, note="frozen generic control bank for arm D")
            # the control strategy is registered before anything runs: what may
            # vary per round is the realised example count (matched to the
            # cooperative arms), inside this band -- never D's content, never
            # anything derived from D's own later results
            per_round = {"minimum": self.config.min_examples,
                         "maximum": self.config.max_examples}
            self.store.write_json("generic_control_schedule.json", {
                "schema": "cooperative-distillation-arm-d-schedule-v1",
                "examples_per_round": per_round,
                "token_budget_range": [per_round["minimum"] * 60,
                                       per_round["maximum"] * 220],
                "difficulty_center": 2.5,
                "difficulty_spread": 0.5,
                "example_types": ["direct_solution", "error_correction",
                                  "counterexample", "transfer"],
                "training_config": self.config.training.as_dict(),
                "bank_digest": bank.manifest.get("digest"),
                "matched_to": "the realised accepted-example count of the "
                              "cooperative arms in the same round",
                "never_adapts_to": ["arm D's own results",
                                    "the student's diagnosis",
                                    "any teacher output"],
            }, note="pre-registered control strategy for arm D")
        self.store.write_json("experiment.json", {
            **self.config.as_dict(),
            "evidence_class": self.evidence_class,
            "leak_guard": self.guard.stats(),
        }, note="resolved configuration")
        self.history.record_experiment(
            experiment_id=self.config.experiment_id,
            created_at=prereg.created_at,
            target_skill=self.config.target_skill,
            student=self.config.student.as_dict(),
            teachers=[t.as_dict() for t in self.config.teachers],
            thresholds=self.config.thresholds.as_dict(),
            preregistration_digest=prereg.digest,
            config=self.config.as_dict(),
            evidence_class=self.evidence_class)
        self._freeze_holdout()
        import uuid as _uuid
        self.session = SessionState(
            experiment_id=self.config.experiment_id,
            session_id=str(_uuid.uuid4()),
            created_at=self.clock.stamp(), updated_at=self.clock.stamp())
        save_session(self.store.root, self.session)
        out = {"separation": self.separation, "preregistration_digest": prereg.digest,
               "leak_guard": self.guard.stats(),
               "session_id": self.session.session_id}
        self._emit("prepared", **out)
        return out

    # -------------------------------------------------------------- machinery
    def _engines(self, student: Student) -> Tuple[EvaluationEngine, DatasetValidator,
                                                  DatasetBuilder, CooperationEngine,
                                                  DiagnosisEngine, ProposalEngine]:
        # the *selected* backend, not a host subprocess with a policy file next
        # to it.  Everything below -- reference code, broken code, student
        # answers, generated target answers -- goes through this one runner.
        runner = SandboxRunner(timeout_seconds=self.config.sandbox_timeout,
                               memory_mb=self.config.sandbox_memory_mb,
                               backend=self.execution_backend)
        self.runner = runner
        evaluation = EvaluationEngine(runner, workers=self.config.evaluation_workers,
                                      on_progress=self.on_event)
        validation_cfg = dict(self.config.validation or {})
        validator = DatasetValidator(
            runner=runner, contamination=self.contamination,
            max_chars=int(validation_cfg.get("max_chars", 4000)),
            min_accepted=int(validation_cfg.get("min_accepted",
                                                max(8, self.config.min_examples // 2))),
            max_cluster_share=float(validation_cfg.get("max_cluster_share", 0.25)),
            near_duplicate_threshold=float(
                validation_cfg.get("near_duplicate_threshold", 0.80)),
            max_mean_similarity=float(validation_cfg.get("max_mean_similarity", 0.45)),
            min_distinct_difficulties=int(
                validation_cfg.get("min_distinct_difficulties", 2)),
            require_execution=bool(validation_cfg.get("require_execution", True)),
            # the first real run demands several independent checks per example;
            # the simulation keeps testing the pipeline with single self-tests
            require_check_suite=bool(validation_cfg.get(
                "require_check_suite", self.evidence_class == "REAL")),
            contamination_block_share=float(
                validation_cfg.get("contamination_block_share", 0.25)),
            target_skill=self.config.target_skill)
        builder = DatasetBuilder()
        prompts = PromptLibrary(self.config.protocols_dir)
        cooperation = CooperationEngine(prompts, on_event=self.on_event,
                                        seed=self.config.base_seed)
        diagnosis = DiagnosisEngine()
        space = DesignSpace(size_min=self.config.min_examples,
                            size_max=self.config.max_examples)
        proposal_cfg = dict(self.config.proposal or {})
        proposal = ProposalEngine(
            space,
            retention_margin=self.config.thresholds.maximum_retention_loss,
            w_target=float(proposal_cfg.get("w_target", 0.5)),
            w_transfer=float(proposal_cfg.get("w_transfer", 0.5)),
            min_observations=int(proposal_cfg.get("min_observations", 3)),
            candidates=int(proposal_cfg.get("candidates", 512)))
        return evaluation, validator, builder, cooperation, diagnosis, proposal

    def calibrate_item_bank(self, results: Mapping[str, PoolResult]) -> Dict[str, float]:
        """Calibrate item difficulties once, so later ability values share a scale."""
        responses: Dict[str, Dict[str, float]] = {}
        for pool, result in results.items():
            for seed, scores in result.per_seed.items():
                key = "%s@%s" % (result.student_version, seed)
                row = responses.setdefault(key, {})
                for i, task_id in enumerate(result.task_ids):
                    row[task_id] = 1.0 if scores[i] >= 1.0 else 0.0
        if not responses:
            return {}
        fit = fit_rasch(responses)
        self.item_difficulty = dict(fit.difficulty)
        # the calibration belongs to the experiment, not to this process: a
        # resumed run adopts the frozen one instead of writing a second
        if not self.store.exists("item_calibration.json"):
            self.store.write_json("item_calibration.json", fit.as_dict(),
                                  note="Rasch calibration of the item bank")
        return self.item_difficulty

    # -------------------------------------------------------------------- arms
    def run_arm(self, arm: str, *, rounds: Optional[int] = None,
                approve: bool = False, resume: bool = False) -> ArmResult:
        started = time.monotonic()
        label = self.ARM_LABELS.get(arm, arm)
        student = self.student_factory()
        trainer = self.trainer_factory()
        evaluation, validator, builder, cooperation, diagnosis_engine, proposal = \
            self._engines(student)

        arbiter = self.arbiter
        if arbiter is None and self.panel is not None:
            from ..panel.panel import ResourceArbiter
            arbiter = ResourceArbiter(self.panel,
                                      student_release=student.release,
                                      trainer_release=trainer.release,
                                      on_event=self.on_event)
        elif arbiter is not None:
            # rebind the callbacks: this arm has its own student and trainer
            arbiter.student_release = student.release
            arbiter.trainer_release = trainer.release
            arbiter.on_event = self.on_event

        bank = self.generic_bank() if arm == "D" else None
        controller = RoundController(
            store=self.store, pools=self.pools, student=student,
            evaluation=evaluation, trainer=trainer, validator=validator,
            builder=builder, cooperation=cooperation,
            diagnosis_engine=diagnosis_engine, proposal_engine=proposal,
            base_training_config=self.config.training,
            attributor=CauseAttributor(), thresholds=self.config.thresholds,
            target_skill=self.config.target_skill,
            repeat_runs=self.config.repeat_runs, base_seed=self.config.base_seed,
            guard=self.guard, item_difficulty=self.item_difficulty,
            on_event=self.on_event, evidence_class=self.evidence_class,
            require_approval=self.config.human_approval_before_training and not approve,
            arbiter=arbiter, generic_bank=bank,
            preregistration_digest=self.preregistration_digest)

        # A resumed arm has to be put back on its own weights *before* anything
        # is measured.  Evaluating a freshly loaded base model and calling that
        # the baseline of round 2 would compare the new adapter against the
        # wrong reference, and the approval bound to the parent state would be
        # refused because the student is not where the approval says it is.
        prior_state: Optional[ArmState] = None
        if resume:
            prior_state = self.reconstruct_arm(arm)
            restore = prior_state.candidate_adapter or prior_state.accepted_adapter
            if restore:
                handle = self._adapter_handle(restore)
                student.attach_adapter(handle)
                self._emit("student_state_restored", arm=arm,
                           adapter=str(restore),
                           student_state=student.state().student_state_id,
                           branch=("candidate" if prior_state.candidate_adapter
                                   else "accepted"))

        if not self.item_difficulty and self.store.exists("item_calibration.json"):
            # a resumed process starts with no calibration in memory; the run's
            # own frozen one is the only correct source
            stored = self.store.read_json("item_calibration.json")
            self.item_difficulty = {str(k): float(v) for k, v in
                                    (stored.get("difficulty") or {}).items()}
            controller.item_difficulty = self.item_difficulty

        baseline = controller.evaluate_all(label="baseline_%s" % arm, seed_offset=0)
        result = ArmResult(arm=arm, label=label, baseline=baseline)
        result.base_student_state = student.state().as_dict()
        if not self.item_difficulty:
            self.calibrate_item_bank(baseline)
            controller.item_difficulty = self.item_difficulty

        if not self.store.exists("%s/baseline.json" % arm):
            self.store.write_json("%s/baseline.json" % arm, {
                "pools": {k: v.as_dict() for k, v in baseline.items()},
                "student_state": student.state().as_dict(),
            }, note="arm baseline")

        # ---- arm A: measure twice, train nothing --------------------------
        if arm == "A":
            second = controller.evaluate_all(label="noise_%s" % arm, seed_offset=997)
            floor: Dict[str, Any] = {}
            for key in baseline:
                if key not in second:
                    continue
                aligned = evaluation.align(baseline[key], second[key])
                paired = paired_bootstrap(
                    aligned["before"], aligned["after"],
                    iterations=self.config.thresholds.bootstrap_iterations,
                    seed=self.config.thresholds.bootstrap_seed)
                floor[key] = paired.as_dict()
            result.final = second
            result.noise_floor = floor
            worst = max((abs(v["delta"]) for v in floor.values()), default=0.0)
            if worst >= self.config.thresholds.minimum_target_gain:
                result.notes.append(
                    "the untrained student already moves by %.3f between two "
                    "measurements, which is at or above the %.3f success threshold. "
                    "Enlarge the pools or raise the repeat count before believing any "
                    "arm." % (worst, self.config.thresholds.minimum_target_gain))
            self.store.write_json("A/noise_floor.json", {
                "second_measurement": {k: v.as_dict() for k, v in second.items()},
                "paired": floor,
                "worst_absolute_delta": round(worst, 6),
                "student_state": student.state().as_dict(),
                "interpretation": result.notes or ["noise floor is below the success "
                                                   "threshold"],
            }, note="arm A: noise floor", overwrite=True)
            result.seconds = time.monotonic() - started
            self.results[arm] = result
            return result

        # ---- arms B, C, D -------------------------------------------------
        dataset_source = GENERIC_CONTROL if arm == "D" else COOPERATIVE
        observations: List[Observation] = []
        accepted_adapter = None            # the confirmed main chain
        candidate_adapter = None           # the isolated candidate branch
        candidate_round = ""
        candidate_hypothesis = ""
        candidate_contract: Dict[str, Any] = {}
        current_baseline = baseline
        config = proposal.propose([], seed=1).config
        last_decision = ""
        last_cause = ""
        first_open_round = 1

        if resume:
            # the previous process is gone; its variables are not the state.
            # The artifacts are.
            prior = prior_state if prior_state is not None \
                else self.reconstruct_arm(arm)
            accepted_adapter = self._adapter_handle(prior.accepted_adapter)
            candidate_adapter = self._adapter_handle(prior.candidate_adapter)
            candidate_round = prior.candidate_round
            candidate_hypothesis = prior.candidate_hypothesis
            candidate_contract = dict(prior.candidate_contract)
            observations = list(prior.observations)
            for observed in observations:
                proposal.register(observed)
            if prior.configs:
                latest = prior.configs[-1]
                try:
                    config = RoundConfig(**{
                        k: v for k, v in latest.items()
                        if k in RoundConfig.__dataclass_fields__})
                except TypeError:               # pragma: no cover - defensive
                    pass
            first_open_round = (prior.pending_round or (prior.last_round + 1))
            result.notes.extend(prior.notes)
            result.notes.append(
                "resumed arm %s at round %d from %d completed round(s)"
                % (arm, first_open_round, prior.rounds_completed))
            self._emit("arm_state_restored", **prior.as_dict())
        consecutive_failures = 0
        seen_configs: set = set()
        seen_strategies: set = set()
        limit = rounds if rounds is not None else self.config.max_rounds

        for index in range(1, limit + 1):
            phase = approval_mod.round_phase(self.store, arm, index)
            if resume and index < first_open_round and phase.phase == "complete":
                continue
            resuming = resume and phase.can_resume
            if resume and not resuming and phase.phase == "complete":
                self._emit("round_already_complete", arm=arm, round=index)
                continue
            if resuming and not phase.approval:
                result.notes.append(
                    "%s round %d is still waiting for approval; approve it first "
                    "(`python run.py approve %s --arm %s --round %d`)"
                    % (arm, index, self.store.root, arm, index))
                break
            if resuming:
                verified = approval_mod.verify_approval(
                    self.store, arm, index,
                    preregistration_digest=self.preregistration_digest or None,
                    parent_state_id=student.state().student_state_id)
                if not verified["ok"]:
                    result.notes.append(
                        "refusing to resume %s round %d: %s"
                        % (arm, index, "; ".join(verified["problems"])))
                    break

            roles = self.config.teacher_roles or ["teacher_a", "teacher_b"]
            designer_role, critic_role = roles_for_round(index, roles)
            if arm == "D":
                designer = None
                critic = None
                designer_role, critic_role = GENERIC_CONTROL, ""
            else:
                designer = self.provider_factory(designer_role)
                critic = self.provider_factory(critic_role) if arm == "C" else None

            prereg_state = prereg_check(self.store, self.config.thresholds.as_dict(),
                                        live_pool_digests={k: pool_digest(v)
                                                           for k, v in self.pools.items()})
            history_signals = {
                "distinct_data_strategies": float(len(seen_strategies)),
                "distinct_training_configs": float(len(seen_configs)),
                "consecutive_failures": float(consecutive_failures),
                "preregistration_ok": 1.0 if prereg_state["ok"] else 0.0,
            }
            # a confirmation round continues the candidate branch under the
            # unchanged hypothesis; otherwise the accepted chain continues
            # a confirmation round continues the candidate branch; if it
            # fails, the restore point is the accepted chain, never the
            # candidate that was just left unconfirmed
            parent = candidate_adapter if candidate_adapter is not None \
                else accepted_adapter
            rollback = accepted_adapter
            if self.holdout is not None and self.holdout.rotating:
                # one fresh transfer slice per adaptive decision of this arm.
                # The target slice stays: it is the development-adaptive primary
                # measure.  What rotates is the *transfer* claim.
                slice_index = (index - 1) % len(self.holdout.rotating)
                if not self.holdout_ledger.is_spent(slice_index, scope=arm):
                    entry = self.holdout_ledger.use(
                        slice_index, round_id="%s-r%03d" % (arm, index),
                        scope=arm)
                    self._emit("transfer_slice_spent", **entry)
                    target_tasks = [t for t in self.pools.get("hidden_test", [])
                                    if t.slice == "target"]
                    controller.pools = {
                        **self.pools,
                        "hidden_test": target_tasks
                        + self.holdout.rotating_slice(slice_index)}
                    (self.store.root / "holdout_ledger.json").write_text(
                        json.dumps(self.holdout_ledger.as_dict(), indent=2,
                                   sort_keys=True), encoding="utf-8")

            if candidate_round and candidate_contract:
                contract = (candidate_contract
                            if isinstance(candidate_contract, HypothesisContract)
                            else HypothesisContract.from_dict(candidate_contract))
                resolved_preview = controller.resolve_training_config(config, index)
                try:
                    check = contract.check_confirmation(
                        target_skill=self.config.target_skill,
                        failure_category=contract.failure_category,
                        teaching_strategy=config.teaching_strategy,
                        example_types=[k for k, v in config.composition.items()
                                       if v > 0],
                        difficulty_center=config.difficulty_center,
                        dataset_size=config.dataset_size,
                        structural_config={
                            "lora_rank": resolved_preview.lora_rank,
                            "lora_alpha": resolved_preview.lora_alpha,
                            "lora_dropout": resolved_preview.lora_dropout,
                            "target_modules": list(
                                resolved_preview.target_modules),
                        })
                    self._emit("hypothesis_contract_ok", round=index, **check)
                except HypothesisContractViolation as exc:
                    result.notes.append(str(exc))
                    self._emit("hypothesis_contract_violation", round=index,
                               error=str(exc))
                    raise

            # a matched control: take the size the cooperative arms actually
            # realised in this round, not the size they asked for
            round_config = config
            if arm == "D":
                realised = sorted(self.realised_examples.get(index, {}).values())
                if realised:
                    target = realised[len(realised) // 2]
                    round_config = replace(config, dataset_size=int(target))
                    self._emit("generic_control_budget_matched", round=index,
                               matched_to=target,
                               observed=self.realised_examples.get(index, {}))

            outcome = controller.run_round(
                index=index, arm=arm,
                designer_provider=designer, critic_provider=critic,
                baseline=current_baseline, config=round_config,
                parent_adapter=parent, observations=observations,
                last_decision=last_decision, last_cause=last_cause,
                history_signals={**history_signals,
                                 "preregistration_detail": prereg_state},
                approved=True if approve else None,
                teacher_roles=(designer_role, critic_role),
                dataset_source=dataset_source,
                use_diagnosis=arm != "D",
                resume=resuming,
                confirms_round=candidate_round,
                hypothesis_digest=candidate_hypothesis,
                rollback_adapter=rollback)
            result.rounds.append(outcome)
            self._emit("round_done", **outcome.summary())

            if outcome.status in ("AWAITING_APPROVAL", "BLOCKED"):
                if self.session is not None and outcome.status == "AWAITING_APPROVAL":
                    self.session.advance(
                        clock=self.clock,
                        completed="%s_r%03d_dataset_completed" % (arm, index),
                        next_action="approve %s round %d, then resume"
                                    % (arm, index),
                        training_state="AWAITING_APPROVAL", current_round=index,
                        current_student_state_id=(
                            outcome.student_state_before or {}).get(
                                "student_state_id", ""))
                    save_session(self.store.root, self.session)
                result.notes.append("arm %s stopped at round %d: %s"
                                    % (arm, index, outcome.status))
                break

            seen_strategies.add(config.teaching_strategy)
            seen_configs.add((config.learning_rate, config.epochs, config.lora_rank))
            if outcome.budget and arm != "D":
                self.realised_examples.setdefault(index, {})[arm] = int(
                    outcome.budget.get("examples") or 0)
            if outcome.budget:
                self.budgets["%s" % arm] = {
                    **outcome.budget,
                    "rounds_counted": len([r for r in result.rounds if r.budget]),
                }
            if outcome.decision is not None:
                self._record_round(arm, index, designer_role, critic_role, student,
                                   parent, config, outcome)
                self._checkpoint(arm, index, outcome, student)

            # ---- chain bookkeeping ---------------------------------------
            disposition = outcome.disposition
            if disposition == "ACCEPTED":
                accepted_adapter = outcome.adapter
                candidate_adapter = None
                candidate_round = ""
                candidate_hypothesis = ""
                candidate_contract = {}
                current_baseline = outcome.after
                result.accepted_rounds += 1
                consecutive_failures = 0
            elif disposition == "CANDIDATE":
                candidate_adapter = outcome.adapter
                candidate_round = "%s-r%03d" % (arm, index)
                resolved = outcome.resolved_training_config
                candidate_contract = HypothesisContract.from_round(
                    round_id=candidate_round,
                    target_skill=self.config.target_skill,
                    failure_category=(outcome.diagnosis.primary_category
                                      if outcome.diagnosis else ""),
                    teaching_strategy=config.teaching_strategy,
                    example_types=[k for k, v in config.composition.items()
                                   if v > 0],
                    difficulty_center=config.difficulty_center,
                    difficulty_spread=config.difficulty_spread,
                    dataset_size=config.dataset_size,
                    structural_config={
                        "lora_rank": resolved.lora_rank if resolved else
                        config.lora_rank,
                        "lora_alpha": resolved.lora_alpha if resolved else
                        config.lora_alpha,
                        "lora_dropout": resolved.lora_dropout if resolved
                        else None,
                        "target_modules": list(resolved.target_modules)
                        if resolved else [],
                    })
                candidate_hypothesis = candidate_contract.hypothesis_id
                self.store.write_json(
                    "%s/round_%03d/13_hypothesis_contract.json" % (arm, index),
                    candidate_contract.as_dict(),
                    note="the hypothesis a confirmation round is bound to")
                result.candidate_rounds += 1
                consecutive_failures += 1
                result.notes.append(
                    "round %d produced a candidate (%s), not a success; the next "
                    "round confirms or discards it under the same hypothesis"
                    % (index, ", ".join(outcome.decision.reason_codes)))
            else:
                if candidate_round:
                    result.notes.append(
                        "candidate %s was not confirmed; the student is back on "
                        "the accepted state and the branch is closed"
                        % candidate_round)
                candidate_adapter = None
                candidate_round = ""
                candidate_hypothesis = ""
                candidate_contract = {}
                consecutive_failures += 1

            observations.append(Observation(
                config=config,
                target_delta=float(outcome.decision.metrics["target"]["delta"])
                if outcome.decision else 0.0,
                transfer_delta=float(outcome.decision.metrics["transfer"]["delta"])
                if outcome.decision else 0.0,
                retention_delta=float(outcome.decision.metrics["retention"]["delta"])
                if outcome.decision else 0.0,
                decision=outcome.status,
                round_id="%s-r%03d" % (arm, index),
                valid=not (outcome.decision.invalidated if outcome.decision else False)))
            last_decision = outcome.status
            last_cause = outcome.attribution.cause if outcome.attribution else ""
            if outcome.proposal is not None:
                config = outcome.proposal.config
            if candidate_round and candidate_contract:
                # the next round is a confirmation: whatever the proposal engine
                # would like to explore, the hypothesis stays as contracted.
                # Only the seed, the phrasings and the individual examples may
                # differ -- that is what makes it a replication.
                contract = (candidate_contract
                            if isinstance(candidate_contract, HypothesisContract)
                            else HypothesisContract.from_dict(candidate_contract))
                config = replace(
                    config,
                    teaching_strategy=contract.teaching_strategy,
                    difficulty_center=min(
                        max(config.difficulty_center, contract.difficulty_range[0]),
                        contract.difficulty_range[1]),
                    dataset_size=min(
                        max(config.dataset_size, contract.dataset_size_range[0]),
                        contract.dataset_size_range[1]))

        result.final = current_baseline
        result.final_student_state = student.state().as_dict()
        result.seconds = time.monotonic() - started
        result.resource_report = (arbiter.summary() if arbiter is not None else {})
        self.store.write_json("%s/arm_summary.json" % arm, result.summary(),
                              note="arm result", overwrite=True)
        self.results[arm] = result
        trainer.release()
        student.release()
        return result

    # ---------------------------------------------------------------- history
    def _checkpoint(self, arm: str, index: int, outcome: Any, student: Any) -> None:
        """One atomic checkpoint per completed decision (Z-Fabric soak principle)."""
        if self.session is None:
            return
        disposition = outcome.decision.disposition if outcome.decision else ""
        evaluated = (outcome.student_state_evaluated or {}).get(
            "student_state_id", "")
        ended = (outcome.student_state_after or {}).get("student_state_id", "")
        accepted = evaluated if disposition == "ACCEPTED" else \
            self.session.accepted_student_state_id
        candidate = evaluated if disposition == "CANDIDATE" else ""
        training_state = ("CANDIDATE_PENDING_CONFIRMATION"
                          if disposition == "CANDIDATE" else "ACTIVE")
        self.session.advance(
            clock=self.clock,
            completed="%s_r%03d_decision_completed" % (arm, index),
            next_action="start_round_%d" % (index + 1),
            training_state=training_state, current_round=index,
            current_student_state_id=ended,
            accepted_student_state_id=accepted,
            candidate_state_id=candidate)
        save_session(self.store.root, self.session)
        adapter_path = ""
        if outcome.training is not None:
            adapter_path = getattr(outcome.training, "adapter_path", "") or ""
        write_checkpoint(self.store.root / "checkpoints", Checkpoint(
            step="decision_completed", session_id=self.session.session_id,
            experiment_id=self.config.experiment_id, arm=arm, round_index=index,
            state_version=self.session.state_version,
            sequence_number=self.session.state_version,
            created_at=self.clock.stamp(),
            student_state_id=evaluated,
            accepted_student_state_id=accepted,
            candidate_state_id=candidate,
            adapter_path=adapter_path,
            dataset_digest=outcome.dataset.digest if outcome.dataset else "",
            preregistration_digest=self.preregistration_digest,
            next_required_action=self.session.next_required_action))

    def _record_round(self, arm: str, index: int, designer_role: str,
                      critic_role: str, student: Student, parent: Any,
                      config: Any, outcome: RoundOutcome) -> None:
        self.history.record_round({
            "experiment_id": self.config.experiment_id,
            "arm": arm, "round_index": index,
            "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "designer": designer_role,
            "critic": critic_role,
            "student_version": (outcome.student_state_after or {}).get(
                "student_state_id", student.version),
            "student_state_before": outcome.student_state_before,
            "student_state_after": outcome.student_state_after,
            "parent_adapter": str(parent) if parent else None,
            "adapter_id": outcome.training.adapter_id if outcome.training else None,
            "disposition": outcome.disposition,
            "dataset_source": outcome.dataset_source,
            "provenance": outcome.provenance,
            "hypothesis": ((outcome.cooperation.design.get("round_hypothesis", {})
                            or {}).get("hypothesis", "")
                           if outcome.cooperation else "generic control draw"),
            "target_category": (outcome.diagnosis.primary_category
                                if outcome.diagnosis else ""),
            "config": config.as_dict(),
            "resolved_training_config": (outcome.resolved_training_config.as_dict()
                                         if outcome.resolved_training_config else {}),
            "dataset": {**(outcome.dataset.as_dict() if outcome.dataset else {}),
                        "diversity": (outcome.validation.diversity.as_dict()
                                      if (outcome.validation
                                          and outcome.validation.diversity) else {})},
            "validation": outcome.validation.as_dict() if outcome.validation else {},
            "training": outcome.training.as_dict() if outcome.training else {},
            "evaluation": {k: v.as_dict() for k, v in outcome.after.items()},
            "decision": outcome.decision.as_dict() if outcome.decision else {},
            "attribution": (outcome.attribution.as_dict()
                            if outcome.attribution else None),
            "proposal": outcome.proposal.as_dict() if outcome.proposal else None,
            "budget": outcome.budget,
            "evidence_class": self.evidence_class,
        })
        for pool_name, pool_result in outcome.after.items():
            self.history.record_items(
                experiment_id=self.config.experiment_id, arm=arm,
                round_index=index, phase="after", pool=pool_name,
                records=pool_result.records)

    # --------------------------------------------------------------- budgets
    def compare_budgets(self) -> Dict[str, Any]:
        """Are the control arms comparable in what they cost the student?"""
        per_arm: Dict[str, Dict[str, Any]] = {}
        for arm, result in self.results.items():
            rounds = [r for r in result.rounds if r.budget]
            if not rounds:
                continue
            examples = sum(int(r.budget.get("examples") or 0) for r in rounds)
            tokens = sum(int(r.budget.get("tokens") or 0) for r in rounds)
            difficulty: Dict[str, int] = {}
            types: Dict[str, int] = {}
            for row in rounds:
                for key, value in (row.budget.get("difficulty_histogram") or {}).items():
                    difficulty[str(key)] = difficulty.get(str(key), 0) + int(value)
                for key, value in (row.budget.get("type_histogram") or {}).items():
                    types[str(key)] = types.get(str(key), 0) + int(value)
            per_arm[arm] = {"examples": examples, "tokens": tokens,
                            "rounds": len(rounds),
                            "difficulty_histogram": difficulty,
                            "type_histogram": types,
                            "dataset_source": rounds[0].dataset_source}
        report = compare_training_budgets(per_arm)
        self.store.write_revision("budget_comparison.json", report,
                              note="are the arms comparable in cost?")
        return report

    # ------------------------------------------------------------- comparison
    def compare_arms(self) -> Dict[str, Any]:
        """Section 19: is the two-teacher variant better than the alternatives?"""
        rows: Dict[str, Any] = {}
        for arm, result in self.results.items():
            deltas: Dict[str, Any] = {}
            for key in result.baseline:
                if key not in result.final:
                    continue
                before = result.baseline[key]
                after = result.final[key]
                shared = [tid for tid in before.task_ids if tid in set(after.task_ids)]
                bi = {tid: before.item_solved[i] for i, tid in enumerate(before.task_ids)}
                ai = {tid: after.item_solved[i] for i, tid in enumerate(after.task_ids)}
                paired = paired_bootstrap(
                    [bi[t] for t in shared], [ai[t] for t in shared],
                    iterations=self.config.thresholds.bootstrap_iterations,
                    seed=self.config.thresholds.bootstrap_seed)
                deltas[key] = paired.as_dict()
            rows[arm] = {"label": result.label, "deltas": deltas,
                         "accepted_rounds": result.accepted_rounds,
                         "rounds": len(result.rounds),
                         "noise_floor": result.noise_floor}

        verdict: List[str] = []
        noise = 0.0
        if "A" in rows and rows["A"]["noise_floor"]:
            noise = max((abs(v["delta"]) for v in rows["A"]["noise_floor"].values()),
                        default=0.0)
        def gain(arm: str, pool: str) -> Optional[float]:
            return (rows.get(arm, {}).get("deltas", {}).get(pool) or {}).get("delta")

        c_target, c_transfer = gain("C", "hidden_target"), gain("C", "hidden_transfer")
        b_target, b_transfer = gain("B", "hidden_target"), gain("B", "hidden_transfer")
        th = self.config.thresholds
        if c_target is None:
            verdict.append("arm C did not complete; no comparison possible")
        else:
            if c_target > noise and c_target >= th.minimum_target_gain:
                verdict.append("arm C beats the noise floor on the target slice "
                               "(%.3f vs %.3f)" % (c_target, noise))
            else:
                verdict.append("arm C does not clearly beat the noise floor "
                               "(%.3f vs %.3f)" % (c_target, noise))
            if c_transfer is not None:
                verdict.append("arm C transfer delta %.3f (threshold %.3f)"
                               % (c_transfer, th.minimum_transfer_gain))
            if b_target is not None:
                verdict.append("two teachers vs one on the target slice: %.3f vs %.3f"
                               % (c_target, b_target))
            if b_transfer is not None and c_transfer is not None:
                verdict.append("two teachers vs one on transfer: %.3f vs %.3f"
                               % (c_transfer, b_transfer))
        payload = {"arms": rows, "noise_floor_absolute": round(noise, 6),
                   "verdict": verdict,
                   "caution": ("A single set of arms is not a result. Section 19 "
                               "requires the effect to survive repetition; run the "
                               "experiment again with different seeds before "
                               "believing any line above."),
                   "evidence_class": self.evidence_class}
        self.store.write_revision("comparison.json", payload,
                                  note="section 19 comparison")
        return payload

    def close(self) -> None:
        self.history.close()
