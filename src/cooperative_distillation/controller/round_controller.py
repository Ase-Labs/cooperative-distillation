"""The micro-cycle, steps 1 to 11, with the real paths wired up.

Every step writes its artifact into the hash-chained run store before the next
step starts, so an interrupted round leaves a readable partial record rather
than nothing.  The order of authority is the same everywhere: measurement
decides, the teachers interpret.

Four things in v0.1.1 that were promises in v0.1.0 and are now mechanics:

**The training configuration arrives whole.**  The round proposal owns exactly
five adaptive fields; every other field comes from the user's configuration by
``dataclasses.replace``.  Previously the controller *constructed* a fresh
``TrainingConfig`` from those five, so batch size, target modules, sequence
length and the rest silently fell back to the Python defaults -- which happened
to equal the YAML defaults, which is why nobody noticed.

**The resource arbiter is used.**  Diagnosis, teaching, training and evaluation
run inside real phase scopes; entering ``train`` releases the student and stops
the panel, and the trainer is released the moment the adapter is on disk, before
the student is reloaded.  On one GPU this is the difference between a run and an
out-of-memory error at step 40.

**The gate can be passed.**  A round that stops at ``AWAITING_APPROVAL`` is
resumed from its own artifacts: no second round of teacher calls, no rewriting
of append-only files, and the dataset that gets trained is the one that was
reviewed, verified by digest.

**Arm D has its own path.**  It draws from a frozen generic bank and never
touches the diagnosis -- ``use_diagnosis=False`` is enforced by the code, not by
the caller's good intentions.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from ..algorithms import decision as dec
from ..algorithms.attribution import AttributionResult, CauseAttributor, build_signals
from ..algorithms.contamination import ContaminationChecker, LeakGuard
from ..algorithms.irt import ability_only, difficulty_to_level, zpd_band
from ..algorithms.proposal import Observation, Proposal, ProposalEngine, RoundConfig
from ..algorithms.quality import decisive_items, memorisation_report
from ..artifacts import RunStore, sha256_json
from ..curriculum.cooperation import CooperationEngine, CooperationResult
from ..dataset.builder import BuiltDataset, DatasetBuilder
from ..dataset.validator import DatasetValidator, ValidationReport
from ..diagnosis.engine import Diagnosis, DiagnosisEngine
from ..evaluation.engine import EvaluationEngine, PoolResult
from ..session import Clock, RevisionChain, RoundTimeline, build_learning_context
from ..student.identity import StudentState
from ..student.runner import Student
from ..tasks.generic_control import GenericBank, PROVENANCE as GENERIC_PROVENANCE
from ..tasks.model import Task
from ..training.base import TrainingBackend, TrainingConfig, TrainingResult
from . import approval as approval_mod

__all__ = ["RoundOutcome", "RoundController", "tasks_from_examples",
           "COOPERATIVE", "GENERIC_CONTROL"]

COOPERATIVE = "cooperative"
GENERIC_CONTROL = GENERIC_PROVENANCE


def tasks_from_examples(examples: Sequence[Mapping[str, Any]],
                        skill: str) -> List[Task]:
    """Turn training examples that carry a self-test into evaluable tasks.

    This is what makes ``train_fit_delta`` measurable: how much better the
    student solves *its own training examples* afterwards.  That single number
    separates "the data did not generalise" from "the optimiser did nothing".
    """
    out: List[Task] = []
    for example in examples:
        entry = str(example.get("entry_point") or "")
        self_test = example.get("self_test")
        if not entry or not isinstance(self_test, Mapping) or not self_test:
            continue
        out.append(Task(
            task_id="FIT-%s" % example.get("example_id"),
            pool="train_fit", skill=skill, slice="train_fit",
            instruction=str(example.get("instruction") or ""),
            buggy_code=str(example.get("input") or ""),
            entry_point=entry,
            tests=[dict(self_test, id=str(self_test.get("id", "self")))],
            reference_solution=str(example.get("target_answer") or ""),
            failure_category=str(example.get("example_type") or ""),
            difficulty=int(example.get("difficulty") or 2),
            family="training_example",
        ))
    return out


@dataclass
class RoundOutcome:
    index: int
    arm: str
    status: str
    decision: Optional[dec.RoundDecision]
    attribution: Optional[AttributionResult]
    proposal: Optional[Proposal]
    cooperation: Optional[CooperationResult]
    validation: Optional[ValidationReport]
    dataset: Optional[BuiltDataset]
    training: Optional[TrainingResult]
    diagnosis: Optional[Diagnosis]
    before: Dict[str, PoolResult] = field(default_factory=dict)
    after: Dict[str, PoolResult] = field(default_factory=dict)
    adapter: Any = None
    parent_adapter: Any = None
    seconds: float = 0.0
    notes: List[str] = field(default_factory=list)
    signals: Dict[str, float] = field(default_factory=dict)
    dataset_source: str = COOPERATIVE
    provenance: Dict[str, Any] = field(default_factory=dict)
    resolved_training_config: Optional[TrainingConfig] = None
    student_state_before: Optional[Dict[str, Any]] = None
    #: the state the after-measurement was taken on, i.e. with this round's
    #: adapter attached.  Not the same as ``student_state_after``: a rejected
    #: round detaches the adapter again, so the round *ends* at the parent
    #: state while its numbers belong to the evaluated one.
    student_state_evaluated: Optional[Dict[str, Any]] = None
    student_state_after: Optional[Dict[str, Any]] = None
    resource_report: Dict[str, Any] = field(default_factory=dict)
    budget: Dict[str, Any] = field(default_factory=dict)
    resumed: bool = False

    @property
    def accepted(self) -> bool:
        return bool(self.decision and self.decision.disposition == "ACCEPTED")

    @property
    def disposition(self) -> str:
        if self.decision is not None:
            return self.decision.disposition
        return "REJECTED" if self.status in ("BLOCKED",) else "PENDING"

    @property
    def keep_adapter(self) -> bool:
        return bool(self.decision and self.decision.keep_adapter)

    @property
    def is_candidate(self) -> bool:
        return bool(self.decision and self.decision.candidate_adapter)

    def summary(self) -> Dict[str, Any]:
        return {
            "round_index": self.index,
            "arm": self.arm,
            "status": self.status,
            "disposition": self.disposition,
            "decision": self.decision.status if self.decision else None,
            "reason_codes": self.decision.reason_codes if self.decision else [],
            "cause": self.attribution.cause if self.attribution else None,
            "dataset_source": self.dataset_source,
            "dataset_size": len(self.dataset.rows) if self.dataset else 0,
            "student_state_before": (self.student_state_before or {}).get(
                "student_state_id"),
            "student_state_evaluated": (self.student_state_evaluated or {}).get(
                "student_state_id"),
            "student_state_after": (self.student_state_after or {}).get(
                "student_state_id"),
            "resumed": self.resumed,
            "seconds": round(self.seconds, 1),
            "notes": self.notes,
        }


class RoundController:
    def __init__(
        self,
        *,
        store: RunStore,
        pools: Mapping[str, List[Task]],
        student: Student,
        evaluation: EvaluationEngine,
        trainer: TrainingBackend,
        validator: DatasetValidator,
        builder: DatasetBuilder,
        cooperation: CooperationEngine,
        diagnosis_engine: DiagnosisEngine,
        proposal_engine: ProposalEngine,
        base_training_config: Optional[TrainingConfig] = None,
        attributor: Optional[CauseAttributor] = None,
        thresholds: Optional[dec.Thresholds] = None,
        target_skill: str = "python_exception_handling",
        repeat_runs: int = 3,
        base_seed: int = 1000,
        guard: Optional[LeakGuard] = None,
        item_difficulty: Optional[Mapping[str, float]] = None,
        on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
        evidence_class: str = "REAL",
        require_approval: bool = True,
        arbiter: Optional[Any] = None,
        generic_bank: Optional[GenericBank] = None,
        preregistration_digest: str = "",
    ) -> None:
        self.store = store
        self.pools = {k: list(v) for k, v in pools.items()}
        self.student = student
        self.evaluation = evaluation
        self.trainer = trainer
        self.validator = validator
        self.builder = builder
        self.cooperation = cooperation
        self.diagnosis_engine = diagnosis_engine
        self.proposal_engine = proposal_engine
        #: The user's configuration.  Only five fields are ever overridden.
        self.base_training_config = base_training_config or TrainingConfig()
        self.attributor = attributor or CauseAttributor()
        self.thresholds = thresholds or dec.Thresholds()
        self.target_skill = target_skill
        self.repeat_runs = int(repeat_runs)
        self.base_seed = int(base_seed)
        self.guard = guard
        self.item_difficulty = dict(item_difficulty or {})
        self.on_event = on_event or (lambda payload: None)
        self.evidence_class = evidence_class
        self.require_approval = bool(require_approval)
        self.arbiter = arbiter
        self.generic_bank = generic_bank
        self.preregistration_digest = preregistration_digest
        self.by_id: Dict[str, Task] = {t.task_id: t
                                       for tasks in self.pools.values() for t in tasks}

    # ------------------------------------------------------------------ utils
    def _emit(self, kind: str, **payload: Any) -> None:
        self.on_event({"event": kind, **payload})

    def _hidden(self, slice_name: str) -> List[Task]:
        return [t for t in self.pools.get("hidden_test", []) if t.slice == slice_name]

    def _phase(self, name: str):
        """Phase scope; a no-op context when no arbiter was supplied."""
        if self.arbiter is not None:
            return self.arbiter.phase_scope(name)
        import contextlib
        return contextlib.nullcontext()

    def resolve_training_config(self, config: RoundConfig, index: int
                               ) -> TrainingConfig:
        """The user's configuration with only the adaptive fields overridden.

        Constructing a fresh ``TrainingConfig`` here -- which is what v0.1.0 did
        -- silently discards every field the proposal does not own.  ``replace``
        makes the set of adaptive fields explicit and auditable: if a field is
        not named on this call, it comes from the user.
        """
        return replace(
            self.base_training_config,
            learning_rate=float(config.learning_rate),
            epochs=int(config.epochs),
            lora_rank=int(config.lora_rank),
            lora_alpha=int(config.lora_alpha),
            seed=int(self.base_seed + index),
        )

    def evaluate_all(self, *, label: str, repeats: Optional[int] = None,
                     seed_offset: int = 0,
                     extra: Optional[Mapping[str, List[Task]]] = None
                     ) -> Dict[str, PoolResult]:
        repeats = repeats or self.repeat_runs
        groups: Dict[str, List[Task]] = {
            "development": self.pools.get("development", []),
            "hidden_target": self._hidden("target"),
            "hidden_transfer": self._hidden("transfer"),
            "retention": self.pools.get("retention", []),
        }
        for key, tasks in (extra or {}).items():
            groups[key] = list(tasks)
        out: Dict[str, PoolResult] = {}
        for name, tasks in groups.items():
            if not tasks:
                continue
            out[name] = self.evaluation.evaluate_pool(
                self.student, tasks, repeats=repeats,
                base_seed=self.base_seed + seed_offset, label=name,
                slice_name=tasks[0].slice)
            self._emit("evaluated", phase=label, pool=name,
                       pass_rate=round(out[name].pass_rate, 4),
                       student_state=self.student.state().student_state_id)
        return out

    # ------------------------------------------------------------------ replay
    def _replay(self, prefix: str) -> Dict[str, Any]:
        """Read a stopped round's own artifacts back instead of re-running it."""
        out: Dict[str, Any] = {}
        for key, filename in (("diagnosis", "01_diagnosis.json"),
                              ("design", "03_design.json"),
                              ("review", "04_review.json"),
                              ("revision", "05_revision.json"),
                              ("validation", "06_validation.json")):
            relative = "%s/%s" % (prefix, filename)
            if self.store.exists(relative):
                out[key] = self.store.read_json(relative)
        out["rows"] = self.store.read_jsonl("%s/dataset.jsonl" % prefix)
        return out

    # -------------------------------------------------------------- the round
    def run_round(
        self,
        *,
        index: int,
        arm: str,
        designer_provider: Any = None,
        critic_provider: Any = None,
        baseline: Mapping[str, PoolResult],
        config: RoundConfig,
        parent_adapter: Any = None,
        observations: Sequence[Observation] = (),
        last_decision: str = "",
        last_cause: str = "",
        history_signals: Optional[Mapping[str, float]] = None,
        diagnosis_result: Optional[PoolResult] = None,
        approved: Optional[bool] = None,
        teacher_roles: Tuple[str, str] = ("teacher_a", "teacher_b"),
        dataset_source: str = COOPERATIVE,
        use_diagnosis: bool = True,
        resume: bool = False,
        confirms_round: str = "",
        hypothesis_digest: str = "",
        structural_frozen: Optional[bool] = None,
        frozen_structure: Optional[Mapping[str, Any]] = None,
        rollback_adapter: Any = None,
    ) -> RoundOutcome:
        started = time.monotonic()
        prefix = "%s/%s" % (arm, self.store.round_dir(index))
        clock = Clock()
        timeline = RoundTimeline().start(clock)
        arbiter_mark = self.arbiter.mark() if self.arbiter is not None else None
        notes: List[str] = []
        history = dict(history_signals or {})
        state_before = self.student.state()
        generic = dataset_source == GENERIC_CONTROL
        if generic:
            # enforced here, not requested politely: a generic control that reads
            # the diagnosis is arm B with a different label
            use_diagnosis = False
        if structural_frozen is None:
            structural_frozen = parent_adapter is not None

        replayed: Dict[str, Any] = {}
        if resume:
            replayed = self._replay(prefix)
            if not replayed.get("rows"):
                raise RuntimeError(
                    "cannot resume %s round %d: no dataset.jsonl on disk. Run the "
                    "round from the start instead." % (arm, index))
            notes.append("resumed from stored artifacts: %s"
                         % ", ".join(sorted(k for k in replayed if k != "rows")))

        # ================================================================
        # steps 1 + 2: diagnosis
        # ================================================================
        diagnosis: Optional[Diagnosis] = None
        target_level: Optional[float] = None
        theta = 0.0
        if resume:
            stored = replayed.get("diagnosis") or {}
            target_level = (stored.get("ability") or {}).get("target_difficulty_level")
        elif not use_diagnosis:
            self.store.write_json("%s/01_diagnosis.json" % prefix, {
                "skipped": True,
                "reason": ("this arm must not use the student diagnosis: it is the "
                           "generic control (arm D). No failure clusters, no primary "
                           "weakness and no ability estimate entered this round."),
                "dataset_source": dataset_source,
                "evidence_class": self.evidence_class,
            }, note="step 2 deliberately skipped for the generic control arm")
        else:
            with self._phase("diagnose"):
                if diagnosis_result is None:
                    diagnosis_result = self.evaluation.evaluate_pool(
                        self.student, self.pools.get("diagnosis", []),
                        repeats=max(1, self.repeat_runs - 1),
                        base_seed=self.base_seed - 500,
                        label="diagnosis", slice_name="target")
                diagnosis = self.diagnosis_engine.diagnose(
                    diagnosis_result, self.by_id, round_index=index)
                outcomes = {tid: diagnosis_result.item_binary[i]
                            for i, tid in enumerate(diagnosis_result.task_ids)}
                theta, theta_se = (ability_only(outcomes, self.item_difficulty)
                                   if self.item_difficulty else (0.0, float("inf")))
                band = zpd_band(theta)
                target_level = round(difficulty_to_level(sum(band) / 2.0), 2)
                self.store.write_json("%s/01_diagnosis.json" % prefix, {
                    "pool_result": diagnosis_result.as_dict(),
                    "diagnosis": diagnosis.as_dict(),
                    "ability": {"theta": round(theta, 4),
                                "standard_error": round(theta_se, 4)
                                if theta_se != float("inf") else None,
                                "zpd_logits": [round(band[0], 3), round(band[1], 3)],
                                "target_difficulty_level": target_level,
                                "anchored": bool(self.item_difficulty)},
                    "student_state": state_before.as_dict(),
                    "evidence_class": self.evidence_class,
                }, note="step 2: student diagnosed")

        # ================================================================
        # steps 3-6: where the examples come from
        # ================================================================
        cooperation: Optional[CooperationResult] = None
        candidate_examples: List[Dict[str, Any]] = []
        provenance: Dict[str, Any] = {"dataset_source": dataset_source}

        if resume:
            revision = replayed.get("revision") or {}
            candidate_examples = list(revision.get("examples") or [])
            validation_artifact = replayed.get("validation") or {}
            provenance = dict(validation_artifact.get("provenance_summary")
                              or {"dataset_source": dataset_source})
        elif generic:
            if self.generic_bank is None:
                raise RuntimeError(
                    "arm D was requested without a frozen generic control bank. "
                    "Build it once with `python run.py init-generic-control`. "
                    "Falling back to the single-teacher path would silently turn "
                    "arm D into a copy of arm B.")
            with self._phase("teach"):
                candidate_examples = self.generic_bank.draw(
                    config.counts(),
                    difficulty_center=config.difficulty_center,
                    difficulty_spread=config.difficulty_spread,
                    seed=self.base_seed + index)
            provenance = {
                "dataset_source": dataset_source,
                **self.generic_bank.provenance(),
                "drawn": len(candidate_examples),
                "requested": config.counts(),
                "diagnosis_inputs_used": [],
                "teacher_calls": 0,
            }
            self.store.write_json("%s/03_design.json" % prefix, {
                "skipped": True,
                "reason": ("no teacher designed this dataset: it was drawn from the "
                           "frozen generic bank, which was built before the "
                           "experiment and never saw this student."),
                "provenance": provenance,
                "examples": candidate_examples,
            }, note="arm D: generic control draw instead of a teacher design")
            self.store.write_json("%s/04_review.json" % prefix, {
                "skipped": True,
                "reason": "no critic: the generic control arm has no design to review",
            }, note="arm D: no critique by construction")
            self.store.write_json("%s/05_revision.json" % prefix, {
                "skipped": True, "examples": candidate_examples,
                "reason": "no revision: nothing was proposed",
            }, note="arm D: no revision by construction")
            notes.append("generic control: %d examples drawn from the frozen bank "
                         "(digest %s)" % (len(candidate_examples),
                                          str(provenance.get("manifest_digest"))[:12]))
        else:
            quotas = config.counts()
            seed_defects = [
                {"wrong_handler": (c.exception_types and sorted(c.exception_types)[0])
                 or "TypeError",
                 "right_handler": "(TypeError, ValueError)",
                 "category": c.dominant_category}
                for c in (diagnosis.clusters[:4] if diagnosis else [])] or [
                    {"wrong_handler": "TypeError",
                     "right_handler": "(TypeError, ValueError)"}]
            history_rounds = [{
                "round_id": o.round_id,
                "disposition": ("ACCEPTED" if o.decision == "ACCEPT" else
                                "REJECTED" if o.decision in ("ROLLBACK",)
                                else o.decision),
                "teaching_strategy": o.config.teaching_strategy,
                "target_delta": o.target_delta,
                "transfer_delta": o.transfer_delta,
                "student_state_id": state_before.student_state_id,
            } for o in observations]
            learning_context = build_learning_context(
                student_state_id=state_before.student_state_id,
                state_version=len(state_before.adapter_chain),
                round_number=index, history_rounds=history_rounds)
            design_context: Dict[str, Any] = {
                "learning_context": learning_context.as_dict(),
                "target_skill": self.target_skill,
                "round_index": index,
                "hypothesis": ("the student mishandles %s"
                               % ((diagnosis.primary_category if diagnosis else "")
                                  or "one failure class")),
                "diagnosis": diagnosis.evidence_for_prompt() if diagnosis else [],
                "quotas": quotas,
                "teaching_strategy": config.teaching_strategy,
                "difficulty_center": config.difficulty_center,
                "difficulty_spread": config.difficulty_spread,
                "planned_examples": config.dataset_size,
                "student_profile": {
                    "ability_logits": round(theta, 3),
                    "target_difficulty_level": target_level,
                    "category_scores": diagnosis.category_scores if diagnosis else {},
                    "note": ("aim the examples at difficulty level %s: that is where "
                             "the student currently succeeds between 25 and 55 "
                             "percent of the time" % target_level),
                },
                "seed_defects": seed_defects,
                "designer": teacher_roles[0],
                "constraints": {
                    "max_examples": config.dataset_size,
                    "min_distinct_difficulties": config.min_distinct_difficulties,
                    "forbidden": ["copying any evaluation task",
                                  "near-identical variants",
                                  "answers that do not run"],
                },
            }
            with self._phase("teach"):
                cooperation = self.cooperation.run(
                    round_index=index,
                    designer_provider=designer_provider,
                    critic_provider=critic_provider,
                    design_context=design_context,
                    diagnosis_context=(diagnosis.evidence_for_prompt()
                                       if diagnosis else []),
                    designer_role=teacher_roles[0],
                    critic_role=teacher_roles[1] if critic_provider is not None else "",
                )
            candidate_examples = list(cooperation.examples)
            revision_chain = RevisionChain(
                session_id=self.store.root.name, round_id="%s-r%03d" % (arm, index),
                order=(teacher_roles[0], teacher_roles[1] or teacher_roles[0]),
                clock=clock)
            revision_chain.append(
                model_id=teacher_roles[0], role="curriculum_designer",
                contract="DatasetProposal", payload=dict(cooperation.design or {}))
            if critic_provider is not None and teacher_roles[1]:
                revision_chain.append(
                    model_id=teacher_roles[1], role="dataset_reviewer",
                    contract="DatasetReview", payload=dict(cooperation.review or {}))
                revision_chain.append(
                    model_id=teacher_roles[0], role="curriculum_designer",
                    contract="DatasetRevision",
                    payload={"revision_notes": cooperation.revision.get(
                        "revision_notes") or [],
                        "examples": len(candidate_examples)})
            provenance = {
                "dataset_source": dataset_source,
                "designer": cooperation.designer,
                "critic": cooperation.critic,
                "single_teacher": cooperation.single_teacher,
                "diagnosis_inputs_used": ["failure_clusters", "primary_weakness",
                                          "ability_estimate"] if diagnosis else [],
                "teacher_calls": 2 if cooperation.single_teacher else 3,
            }
            self.store.write_json("%s/03_design.json" % prefix,
                                  {"design": cooperation.design,
                                   "prompts": cooperation.prompts,
                                   "provenance": provenance},
                                  note="step 5: dataset proposed")
            self.store.write_json("%s/04_review.json" % prefix,
                                  {"review": cooperation.review,
                                   "substance": cooperation.review_substance},
                                  note="step 6: critique")
            self.store.write_json("%s/05_revision.json" % prefix,
                                  {"revision_notes": cooperation.revision.get(
                                      "revision_notes"),
                                   "compliance": cooperation.revision_compliance,
                                   "examples": candidate_examples,
                                   "revision_chain": revision_chain.as_dict()},
                                  note="step 6: revision, hash-linked")

        # ================================================================
        # step 7: validation and assembly
        # ================================================================
        if resume:
            validation_artifact = replayed.get("validation") or {}
            accepted = list(validation_artifact.get("accepted_examples") or [])
            stored_rows = list(replayed.get("rows") or [])
            validation = None
            dataset = BuiltDataset(
                rows=[{k: r.get(k) for k in ("example_id", "instruction", "input",
                                             "output")} for r in stored_rows],
                provenance=list(validation_artifact.get("provenance") or []),
                selection=None,
                composition=dict((validation_artifact.get("dataset") or {}).get(
                    "composition") or {}),
                difficulty=dict((validation_artifact.get("dataset") or {}).get(
                    "difficulty") or {}),
                order=[str(r.get("example_id")) for r in stored_rows],
                digest=sha256_json([{k: r.get(k) for k in
                                     ("instruction", "input", "output")}
                                    for r in stored_rows]),
                shortfall={},
                notes=["replayed from disk"])
            stored_config = (validation_artifact.get("round_config") or {})
            if stored_config:
                notes.append("round configuration replayed from the stored artifact")
        else:
            validation = self.validator.validate(
                candidate_examples,
                require_review=(critic_provider is not None) and not generic)
            accepted = list(validation.accepted)
            dataset = self.builder.build(accepted, config)
            timeline.mark("dataset_finalized_at", clock)
            self.store.write_json("%s/06_validation.json" % prefix, {
                "validation": validation.as_dict(),
                "dataset": dataset.as_dict(),
                "provenance": dataset.provenance,
                "provenance_summary": provenance,
                "round_config": config.as_dict(),
                "resolved_training_config": self.resolve_training_config(
                    config, index).as_dict(),
                # kept so a resume trains exactly this set, self-tests included
                "accepted_examples": accepted,
                "student_state": state_before.as_dict(),
            }, note="step 7: technical validation")
            self.store.write_jsonl("%s/dataset.jsonl" % prefix, dataset.training_rows(),
                                   note="the micro-dataset actually trained on")

            if validation.blocked:
                notes.append("validation blocked the round: %s"
                             % "; ".join(validation.block_reasons))
                self.store.write_json("%s/09_decision.json" % prefix, {
                    "status": "BLOCKED", "disposition": "REJECTED",
                    "reason_codes": ["DATASET_REJECTED"],
                    "block_reasons": validation.block_reasons,
                    "dataset_source": dataset_source,
                    "student_state": state_before.as_dict(),
                    "evidence_class": self.evidence_class,
                }, note="round blocked before training")
                return RoundOutcome(
                    index=index, arm=arm, status="BLOCKED", decision=None,
                    attribution=None, proposal=None, cooperation=cooperation,
                    validation=validation, dataset=dataset, training=None,
                    diagnosis=diagnosis, parent_adapter=parent_adapter,
                    seconds=time.monotonic() - started, notes=notes,
                    dataset_source=dataset_source, provenance=provenance,
                    student_state_before=state_before.as_dict())

        # ================================================================
        # step 8 gate: human approval
        # ================================================================
        if self.require_approval and not resume:
            approval_state = approval_mod.verify_approval(
                self.store, arm, index,
                preregistration_digest=self.preregistration_digest or None,
                parent_state_id=state_before.student_state_id)
            granted = bool(approved) or approval_state["ok"]
            if not granted:
                approval_mod.write_pending(
                    self.store, arm, index,
                    dataset_digest=dataset.digest,
                    validation_digest=sha256_json(
                        self.store.read_json("%s/06_validation.json" % prefix)),
                    preregistration_digest=self.preregistration_digest,
                    parent_state_id=state_before.student_state_id,
                    student_state=state_before.as_dict(),
                    size=len(dataset.rows),
                    composition=dataset.composition,
                    difficulty=dataset.difficulty,
                    validation_stats=(validation.stats if validation else {}),
                    dataset_source=dataset_source)
                notes.append("waiting for human approval before training "
                             "(human_approval_before_training is true); resume with "
                             "`approve` then `resume`")
                return RoundOutcome(
                    index=index, arm=arm, status="AWAITING_APPROVAL", decision=None,
                    attribution=None, proposal=None, cooperation=cooperation,
                    validation=validation, dataset=dataset, training=None,
                    diagnosis=diagnosis, parent_adapter=parent_adapter,
                    seconds=time.monotonic() - started, notes=notes,
                    dataset_source=dataset_source, provenance=provenance,
                    student_state_before=state_before.as_dict())

        # ================================================================
        # pre-training measurement on the training examples themselves
        # ================================================================
        fit_tasks = tasks_from_examples(accepted, self.target_skill)
        fit_before = None
        if fit_tasks:
            with self._phase("evaluate"):
                fit_before = self.evaluation.evaluate_pool(
                    self.student, fit_tasks, repeats=1,
                    base_seed=self.base_seed - 900, label="train_fit",
                    slice_name="train_fit")

        # ================================================================
        # step 8: training
        # ================================================================
        resolved = self.resolve_training_config(config, index)
        adapter_id = "%s-%s-r%03d" % (self.store.root.name, arm, index)
        bucket_of = {str(e.get("example_id")): self.builder.bucket(
            str(e.get("example_type", ""))) for e in accepted}
        difficulty_of = {str(e.get("example_id")): int(e.get("difficulty") or 2)
                         for e in accepted}
        training_rows = [{**row,
                          "bucket": bucket_of.get(str(row.get("example_id")), ""),
                          "difficulty": difficulty_of.get(
                              str(row.get("example_id")), 2)}
                         for row in dataset.rows]

        if resume:
            # the dataset was finalized and approved by an earlier process; its
            # controller-made timestamps are the true ones, not this process's
            pending_path = "%s/%s" % (prefix, approval_mod.PENDING_FILE)
            if self.store.exists(pending_path):
                timeline.dataset_finalized_at = str(
                    self.store.read_json(pending_path).get("created_at") or "")
            approval_payload = approval_mod.load_approval(self.store, arm, index)
            if approval_payload:
                timeline.approval_received_at = str(
                    approval_payload.get("approved_at") or "")
            else:
                timeline.mark("approval_received_at", clock)
        with self._phase("train"):
            timeline.mark("training_started_at", clock)
            training = self.trainer.train(training_rows, resolved,
                                          adapter_id=adapter_id,
                                          base_adapter=parent_adapter)
            training.dataset_digest = dataset.digest
            # the adapter is on disk now; the trainer's own model must go before
            # the student is reloaded, or both live in VRAM at once
            self.trainer.release()
            timeline.mark("training_completed_at", clock)
            self._emit("trainer_released", arm=arm, round=index,
                       adapter_id=training.adapter_id)

        self.store.write_json("%s/07_training.json" % prefix, {
            **training.as_dict(),
            "resolved_from": "user configuration with five adaptive overrides",
            "adaptive_overrides": {
                "learning_rate": resolved.learning_rate, "epochs": resolved.epochs,
                "lora_rank": resolved.lora_rank, "lora_alpha": resolved.lora_alpha,
                "seed": resolved.seed},
            "student_state_before": state_before.as_dict(),
        }, note="step 8: training intervention")

        with self._phase("evaluate"):
            timeline.mark("evaluation_started_at", clock)
            self.student.attach_adapter(training.adapter)
            state_after = self.student.state()
            # the state these numbers belong to, kept even if the disposition
            # below detaches the adapter again
            state_evaluated = state_after
            self._emit("adapter_attached", arm=arm, round=index,
                       student_state=state_after.student_state_id)

            # ============================================================
            # step 9: effect measurement
            # ============================================================
            after = self.evaluate_all(label="after", seed_offset=index * 17)
            fit_after = None
            if fit_tasks:
                fit_after = self.evaluation.evaluate_pool(
                    self.student, fit_tasks, repeats=1,
                    base_seed=self.base_seed - 900, label="train_fit",
                    slice_name="train_fit")

        timeline.mark("evaluation_completed_at", clock)
        aligned: Dict[str, Dict[str, List[float]]] = {}
        aligned_partial: Dict[str, Dict[str, List[float]]] = {}
        for key in ("development", "hidden_target", "hidden_transfer", "retention"):
            if key in baseline and key in after:
                aligned[key] = self.evaluation.align(baseline[key], after[key])
                aligned_partial[key] = self.evaluation.align_partial(
                    baseline[key], after[key])

        self.store.write_json("%s/08_evaluation.json" % prefix, {
            "before": {k: v.as_dict() for k, v in baseline.items()},
            "after": {k: v.as_dict() for k, v in after.items()},
            "train_fit": {
                "before": fit_before.as_dict() if fit_before else None,
                "after": fit_after.as_dict() if fit_after else None,
            },
            "scoring": ("primary metric is the share of attempts that solved the "
                        "task outright; partial credit is diagnostic only"),
            "aligned_partial_credit": aligned_partial,
            "category_scores_after": {
                k: v.category_scores(self.by_id) for k, v in after.items()},
            "student_state_before": state_before.as_dict(),
            "student_state_after": state_after.as_dict(),
            "evidence_class": self.evidence_class,
        }, note="step 9: effect and side effect")

        # ================================================================
        # step 10: decision
        # ================================================================
        memorisation = memorisation_report(
            [{"item_id": r.task_id, "code": r.code}
             for r in after.get("hidden_target",
                                after.get("development")).records]
            if ("hidden_target" in after or "development" in after) else [],
            [row["output"] for row in dataset.rows])
        stability = (after.get("hidden_target", after.get("development")).stability()
                     if ("hidden_target" in after or "development" in after) else {})
        decisive = decisive_items(
            aligned.get("hidden_target", {}).get("before", []),
            aligned.get("hidden_target", {}).get("after", []),
            aligned.get("hidden_target", {}).get("task_ids", []))

        def delta(key: str) -> float:
            rows = aligned.get(key, {})
            before_rows = rows.get("before", [])
            after_rows = rows.get("after", [])
            if not before_rows:
                return 0.0
            return (sum(after_rows) - sum(before_rows)) / len(before_rows)

        target_delta = delta("hidden_target")
        transfer_delta = delta("hidden_transfer")
        retention_delta = delta("retention")
        dev_delta = delta("development")
        fit_delta = ((fit_after.pass_rate - fit_before.pass_rate)
                     if (fit_before and fit_after) else None)

        subskill_max = None
        if "hidden_target" in after and "hidden_target" in baseline:
            before_cats = baseline["hidden_target"].category_scores(self.by_id)
            after_cats = after["hidden_target"].category_scores(self.by_id)
            gains = [after_cats[k] - before_cats.get(k, 0.0) for k in after_cats]
            subskill_max = max(gains) if gains else None

        signals = build_signals(
            target_delta=target_delta, transfer_delta=transfer_delta,
            retention_delta=retention_delta, dev_delta=dev_delta,
            train_fit_delta=fit_delta,
            train_loss_first=training.train_loss_first,
            train_loss_final=training.train_loss_final,
            val_loss_first=training.val_loss_first,
            val_loss_final=training.val_loss_final,
            grad_norm_cv=training.grad_norm_cv,
            pass_rate_sd=stability.get("pass_rate_sd"),
            flip_rate=stability.get("flip_rate"),
            mde=None,
            minimum_target_gain=self.thresholds.minimum_target_gain,
            memorisation=memorisation.score,
            duplicate_share=(validation.diversity.duplicate_share
                             if (validation and validation.diversity) else 0.0),
            teacher_execution_kappa=(diagnosis.calibration.kappa
                                     if (diagnosis and diagnosis.calibration)
                                     else None),
            decisive_item_share=float(decisive.get("decisive_share") or 0.0),
            subskill_max_delta=subskill_max,
            distinct_data_strategies=int(history.get("distinct_data_strategies", 0)),
            distinct_training_configs=int(history.get("distinct_training_configs", 0)),
            consecutive_failures=int(history.get("consecutive_failures", 0)),
        )
        attribution = self.attributor.attribute(signals)

        leakage = bool(validation.contamination_blocking) if validation else False
        decision = dec.assess(
            target=dec.MetricSample("target",
                                    aligned.get("hidden_target", {}).get("before", []),
                                    aligned.get("hidden_target", {}).get("after", [])),
            transfer=dec.MetricSample(
                "transfer",
                aligned.get("hidden_transfer", {}).get("before", []),
                aligned.get("hidden_transfer", {}).get("after", [])),
            retention=dec.MetricSample("retention",
                                       aligned.get("retention", {}).get("before", []),
                                       aligned.get("retention", {}).get("after", [])),
            dev=dec.MetricSample("development",
                                 aligned.get("development", {}).get("before", []),
                                 aligned.get("development", {}).get("after", [])),
            thresholds=self.thresholds,
            attribution=attribution,
            stability=stability,
            signals=signals,
            leakage_detected=leakage,
            leakage_detail=(validation.contamination.as_dict()
                            if (validation and validation.contamination) else None),
            preregistration_ok=bool(history.get("preregistration_ok", 1)),
            preregistration_detail=history.get("preregistration_detail"),
            evidence_class=self.evidence_class,
            confirms_round=confirms_round,
            hypothesis_digest=hypothesis_digest,
        )
        signals["mde_ratio"] = (decision.metrics["target"]["minimal_detectable_effect"]
                                / max(1e-9, self.thresholds.minimum_target_gain))
        attribution = self.attributor.attribute(signals)

        budget = {
            "examples": len(dataset.rows),
            "tokens": int(training.tokens_seen or 0),
            "difficulty_histogram": dict(dataset.difficulty),
            "type_histogram": dict(dataset.composition),
            "epochs": resolved.epochs,
            "learning_rate": resolved.learning_rate,
            "effective_batch": resolved.batch_size * resolved.gradient_accumulation,
        }

        self.store.write_json("%s/09_decision.json" % prefix, {
            **decision.as_dict(),
            "attribution": attribution.as_dict(),
            "memorisation": memorisation.as_dict(),
            "decisive_items": decisive,
            "review_substance": (cooperation.review_substance if cooperation
                                 else {"substantive": False,
                                       "degenerate_reason": "no critique in this arm"}),
            "revision_compliance": (cooperation.revision_compliance if cooperation
                                    else {"compliant": True, "unhandled": []}),
            "dataset_source": dataset_source,
            "provenance": provenance,
            "training_budget": budget,
            "student_state_before": state_before.as_dict(),
            # the state the measurement was taken on: the adapter was attached.
            # What happens to that adapter afterwards is the disposition below.
            "student_state_evaluated": state_evaluated.as_dict(),
        }, note="step 10: decision")

        # ================================================================
        # adapter disposition
        # ================================================================
        adapter = training.adapter
        if decision.disposition == "ACCEPTED":
            notes.append("adapter accepted into the main chain (state %s)"
                         % state_after.short())
        elif decision.disposition == "CANDIDATE":
            notes.append("adapter kept as an isolated candidate, not as a success; a "
                         "confirmation round under the same hypothesis decides")
        else:
            # The training parent is not automatically the place to return to.
            # A failed candidate *confirmation* trained on top of candidate A,
            # but the state to restore is the accepted M -- going back only to
            # A would leave the student on a branch that was just not
            # confirmed.  ``rollback_adapter`` names the true restore point;
            # without one, the training parent is the restore point, and
            # without either the base model is.
            restore = rollback_adapter if rollback_adapter is not None \
                else parent_adapter
            if confirms_round and rollback_adapter is None:
                notes.append(
                    "warning: a failed confirmation had no rollback_adapter; "
                    "restoring the training parent, which is the unconfirmed "
                    "candidate itself")
            if restore is not None:
                self.student.attach_adapter(restore)
            else:
                self.student.detach_adapter()
            state_after = self.student.state()
            adapter = restore
            notes.append("adapter discarded (%s); student restored to %s"
                         % (decision.disposition, state_after.short()))

        # ================================================================
        # step 11: proposal for the next round
        # ================================================================
        observation = Observation(
            config=config, target_delta=target_delta, transfer_delta=transfer_delta,
            retention_delta=retention_delta, decision=decision.status,
            round_id="%s-r%03d" % (arm, index), valid=not decision.invalidated)
        self.proposal_engine.register(observation)
        proposal = self.proposal_engine.propose(
            list(observations) + [observation],
            last_decision=decision.status, cause=attribution.cause,
            signals=signals,
            # the generic control arm must not receive the ability model's target
            target_difficulty=None if generic else target_level,
            seed=index + 1,
            advice=decision.recommended_actions,
            structural_frozen=bool(structural_frozen or adapter is not None),
            frozen_structure=(frozen_structure
                              or {"lora_rank": resolved.lora_rank,
                                  "lora_alpha": resolved.lora_alpha}))
        self.store.write_json("%s/10_proposal.json" % prefix, proposal.as_dict(),
                              note="step 11: next step derived")

        resource_report = (self.arbiter.summary(since=arbiter_mark)
                           if self.arbiter is not None
                           else {"phases": [], "totals": {},
                                 "note": "no arbiter attached"})
        self.store.write_json("%s/11_resources.json" % prefix, {
            **resource_report, "arm": arm, "round": index,
        }, note="phase and release accounting")
        self.store.write_json("%s/12_timeline.json" % prefix, {
            **timeline.as_dict(), "arm": arm, "round": index,
        }, note="controller-made round chronology")

        return RoundOutcome(
            index=index, arm=arm, status=decision.status, decision=decision,
            attribution=attribution, proposal=proposal, cooperation=cooperation,
            validation=validation, dataset=dataset, training=training,
            diagnosis=diagnosis, before=dict(baseline), after=after,
            adapter=adapter, parent_adapter=parent_adapter,
            seconds=time.monotonic() - started, notes=notes, signals=signals,
            dataset_source=dataset_source, provenance=provenance,
            resolved_training_config=resolved,
            student_state_before=state_before.as_dict(),
            student_state_evaluated=state_evaluated.as_dict(),
            student_state_after=state_after.as_dict(),
            resource_report=resource_report, budget=budget, resumed=resume)
