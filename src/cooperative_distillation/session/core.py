"""Sessions, revision chains, causation, temporal context -- after Z-Fabric.

Z-Fabric already solved the bookkeeping this experiment needs: hash-linked full
revisions instead of best-of voting (``chat/collaborative.py``), sessions that
pause and resume over a persistent store (``z_s/bus/session.py``), trace events
that scrub secrets (``z_s/trace/events.py``), versioned states with parent links
(``core/state.py``, ``core/envelope.py``), and soak runs that survive restarts
(``z_t/soak.py``).  This module carries those *principles* over -- not the
files: the Z-layer's tokenizer bridging, probability masses and logit coupling
are out of scope for v0.1.2, and importing the whole fabric to get a hash chain
would create exactly the second parallel infrastructure the order forbids.

What is adopted, and from where:

===================  =====================================================
``RevisionChain``    alternating-full-revision with ``parent_hash`` /
                     ``output_hash`` / ``revision_hash`` links; no majority
                     vote, no best-of  (``collaborative.py``)
``TraceLog``         monotonic ``sequence_number``, ``correlation_id``,
                     ``causation_id``, secret scrubbing  (``trace/events.py``)
``SessionState``     ACTIVE/PAUSED/CLOSED/FAILED plus the training-specific
                     states; ``state_version``; ``next_required_action``
                     (``bus/session.py``, ``core/state.py``)
``Checkpoint``       atomic write-and-rename after each completed main step,
                     carrying identities rather than a bare counter
                     (``z_t/soak.py``)
``LearningContext``  deterministic view over the stored history; the models
                     may interpret the past, never rewrite it
``Observation``      findings bound to the student state they were observed
                     on, superseded rather than deleted
===================  =====================================================

All timestamps are made by the controller (:class:`Clock`).  A teacher model
never invents a time; whatever time strings appear in a model answer are
payload, not chronology.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence

__all__ = ["Clock", "canonical_hash", "scrub", "RevisionChain", "Revision",
           "TraceLog", "TraceEvent", "SessionState", "SESSION_STATES",
           "TRAINING_STATES", "Checkpoint", "write_checkpoint", "read_checkpoints",
           "RoundTimeline", "LearningContext", "build_learning_context",
           "Observation", "ObservationLog", "CONTRACT_TYPES"]

#: the versioned JSON contracts a revision may carry.  Free text between the
#: teachers is not a contract; every exchanged step is one of these.
CONTRACT_TYPES = ("DiagnosisDocument", "TrainingHypothesis", "DatasetProposal",
                  "DatasetReview", "DatasetRevision", "RoundInterpretation",
                  "NextInterventionProposal")

#: session lifecycle, verbatim from Z-Fabric ...
SESSION_STATES = ("ACTIVE", "PAUSED", "CLOSED", "FAILED")
#: ... plus what a training run adds on top
TRAINING_STATES = ("AWAITING_APPROVAL", "AWAITING_TEACHER_SHUTDOWN", "TRAINING",
                   "EVALUATING", "CANDIDATE_PENDING_CONFIRMATION")

_FORBIDDEN_KEYS = frozenset({"api_key", "apikey", "authorization", "secret",
                             "secret_key", "token", "password", "cookie"})


def canonical_hash(payload: Any) -> str:
    """SHA-256 over the canonical JSON form, as Z-Fabric's content_hash does."""
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"),
                   default=str).encode("utf-8")).hexdigest()


def scrub(payload: Mapping[str, Any]) -> Dict[str, Any]:
    """No secrets in a trace, ever (Z-Fabric Kapitel 21.2 / 28.6)."""
    cleaned: Dict[str, Any] = {}
    for key, value in payload.items():
        if str(key).lower() in _FORBIDDEN_KEYS:
            cleaned[key] = "[redacted]"
        elif isinstance(value, Mapping):
            cleaned[key] = scrub(value)
        else:
            cleaned[key] = value
    return cleaned


class Clock:
    """The controller's clock.  The only source of timestamps in a run.

    Injectable so tests can hold time still; the point is not fancy time
    handling but a single authority.  Model answers may *contain* time-like
    strings; nothing here reads them.
    """

    def __init__(self, now: Optional[Callable[[], float]] = None) -> None:
        self._now = now or time.time

    def stamp(self) -> str:
        return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self._now()))

    def seconds(self) -> float:
        return float(self._now())


# --------------------------------------------------------------------------
# the revision chain
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Revision:
    """One full revision by one model, hash-linked to its parent.

    The alternating-full-revision principle from Z-Fabric's collaborative
    chat: teacher A produces a complete draft, teacher B reviews or revises it
    against the evidence, teacher A produces the binding revision.  Nothing is
    voted on and nothing is selected from parallel candidates -- each step
    *replaces* the document, and the chain records who replaced what.
    """

    session_id: str
    round_id: str
    revision_index: int
    model_id: str
    role: str
    contract: str                      # one of CONTRACT_TYPES
    payload: Dict[str, Any]
    parent_hash: Optional[str]
    output_hash: str
    revision_hash: str
    created_at: str

    def as_dict(self, *, include_payload: bool = True) -> Dict[str, Any]:
        out = {
            "session_id": self.session_id, "round_id": self.round_id,
            "revision_index": self.revision_index, "model_id": self.model_id,
            "role": self.role, "contract": self.contract,
            "parent_hash": self.parent_hash, "output_hash": self.output_hash,
            "revision_hash": self.revision_hash, "created_at": self.created_at,
        }
        if include_payload:
            out["payload"] = self.payload
        return out


class RevisionChain:
    """Deterministic order, full revisions, every link checkable."""

    def __init__(self, *, session_id: str, round_id: str,
                 order: Sequence[str], clock: Optional[Clock] = None) -> None:
        if len(order) < 2:
            raise ValueError("a revision chain needs at least two participants")
        self.session_id = session_id
        self.round_id = round_id
        #: the fixed participant order; who acts next is a function of the
        #: index, never of which answer looked better
        self.order = tuple(order)
        self.clock = clock or Clock()
        self.revisions: List[Revision] = []

    def expected_model(self, index: int) -> str:
        return self.order[index % len(self.order)]

    def append(self, *, model_id: str, role: str, contract: str,
               payload: Mapping[str, Any]) -> Revision:
        if contract not in CONTRACT_TYPES:
            raise ValueError("unknown contract %r; the exchanged steps are %s"
                             % (contract, ", ".join(CONTRACT_TYPES)))
        index = len(self.revisions)
        expected = self.expected_model(index)
        if model_id != expected:
            raise ValueError(
                "revision %d belongs to %s (fixed order %s), not to %s: the "
                "order is deterministic, not merit-based"
                % (index, expected, "->".join(self.order), model_id))
        parent_hash = self.revisions[-1].revision_hash if self.revisions else None
        clean = scrub(dict(payload))
        output_hash = canonical_hash(clean)
        revision_hash = canonical_hash({
            "session_id": self.session_id, "round_id": self.round_id,
            "revision_index": index, "model_id": model_id, "role": role,
            "contract": contract, "parent_hash": parent_hash,
            "output_hash": output_hash,
        })
        revision = Revision(
            session_id=self.session_id, round_id=self.round_id,
            revision_index=index, model_id=model_id, role=role, contract=contract,
            payload=clean, parent_hash=parent_hash, output_hash=output_hash,
            revision_hash=revision_hash, created_at=self.clock.stamp())
        self.revisions.append(revision)
        return revision

    def verify(self) -> Dict[str, Any]:
        problems: List[str] = []
        previous: Optional[str] = None
        for revision in self.revisions:
            if revision.parent_hash != previous:
                problems.append("revision %d: parent hash does not match the chain"
                                % revision.revision_index)
            if canonical_hash(revision.payload) != revision.output_hash:
                problems.append("revision %d: payload was modified after hashing"
                                % revision.revision_index)
            expected = self.expected_model(revision.revision_index)
            if revision.model_id != expected:
                problems.append("revision %d: made by %s, expected %s"
                                % (revision.revision_index, revision.model_id,
                                   expected))
            previous = revision.revision_hash
        return {"intact": not problems, "problems": problems,
                "revisions": len(self.revisions),
                "strategy": "alternating-full-revision", "no_best_of": True}

    def as_dict(self, *, include_payloads: bool = False) -> Dict[str, Any]:
        return {"session_id": self.session_id, "round_id": self.round_id,
                "order": list(self.order),
                "strategy": "alternating-full-revision", "no_best_of": True,
                "revisions": [r.as_dict(include_payload=include_payloads)
                              for r in self.revisions],
                "verification": self.verify()}


# --------------------------------------------------------------------------
# trace and causation
# --------------------------------------------------------------------------

@dataclass
class TraceEvent:
    event_id: str
    sequence_number: int
    session_id: str
    kind: str
    created_at: str
    correlation_id: str = ""           # the round this belongs to
    causation_id: str = ""             # the event that caused this one
    parent_state_id: str = ""
    result_state_id: str = ""
    details: Dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return {"event_id": self.event_id, "sequence_number": self.sequence_number,
                "session_id": self.session_id, "kind": self.kind,
                "created_at": self.created_at,
                "correlation_id": self.correlation_id,
                "causation_id": self.causation_id,
                "parent_state_id": self.parent_state_id,
                "result_state_id": self.result_state_id,
                "details": scrub(self.details)}


class TraceLog:
    """Monotonic sequence numbers and an explicit causal chain.

    An outcome may be attributed to a training intervention only if the chain
    from diagnosis to decision is complete -- :meth:`causation_chain` walks it
    and says whether it is.
    """

    def __init__(self, session_id: str, *, clock: Optional[Clock] = None,
                 sink: Optional[Callable[[Dict[str, Any]], None]] = None) -> None:
        self.session_id = session_id
        self.clock = clock or Clock()
        self.sink = sink
        self.events: List[TraceEvent] = []
        self._sequence = 0

    def record(self, kind: str, *, correlation_id: str = "",
               causation_id: str = "", parent_state_id: str = "",
               result_state_id: str = "",
               details: Optional[Mapping[str, Any]] = None) -> TraceEvent:
        self._sequence += 1
        event = TraceEvent(
            event_id=str(uuid.uuid4()), sequence_number=self._sequence,
            session_id=self.session_id, kind=kind,
            created_at=self.clock.stamp(), correlation_id=correlation_id,
            causation_id=causation_id, parent_state_id=parent_state_id,
            result_state_id=result_state_id, details=dict(details or {}))
        self.events.append(event)
        if self.sink is not None:
            self.sink(event.as_dict())
        return event

    def causation_chain(self, event_id: str) -> List[TraceEvent]:
        """The path from an event back to its root cause, oldest first."""
        by_id = {event.event_id: event for event in self.events}
        chain: List[TraceEvent] = []
        current = by_id.get(event_id)
        seen: set = set()
        while current is not None and current.event_id not in seen:
            seen.add(current.event_id)
            chain.append(current)
            current = by_id.get(current.causation_id)
        return list(reversed(chain))

    def verify_sequence(self) -> Dict[str, Any]:
        numbers = [event.sequence_number for event in self.events]
        problems: List[str] = []
        if numbers != sorted(numbers):
            problems.append("sequence numbers are not monotonic")
        if len(set(numbers)) != len(numbers):
            problems.append("sequence numbers repeat")
        return {"intact": not problems, "problems": problems,
                "events": len(numbers)}


# --------------------------------------------------------------------------
# session state and checkpoints
# --------------------------------------------------------------------------

@dataclass
class SessionState:
    """What a restarted process needs to know first.

    ``next_required_action`` is the load-bearing field: after a restart the
    question is never "what happened" -- the artifacts say that -- but "what
    must happen next, and what must not happen again".
    """

    experiment_id: str
    session_id: str
    created_at: str
    updated_at: str
    status: str = "ACTIVE"
    training_state: str = ""
    current_round: int = 0
    state_version: int = 0
    current_student_state_id: str = ""
    accepted_student_state_id: str = ""
    candidate_state_id: str = ""
    last_completed_event: str = ""
    next_required_action: str = "start_round_1"
    completed_steps: List[str] = field(default_factory=list)
    forbidden_repeats: List[str] = field(default_factory=list)

    def advance(self, *, clock: Clock, completed: str, next_action: str,
                training_state: str = "", current_round: Optional[int] = None,
                current_student_state_id: str = "",
                accepted_student_state_id: str = "",
                candidate_state_id: str = "") -> "SessionState":
        self.state_version += 1
        self.updated_at = clock.stamp()
        self.last_completed_event = completed
        self.completed_steps.append(completed)
        if completed not in self.forbidden_repeats:
            self.forbidden_repeats.append(completed)
        self.next_required_action = next_action
        if training_state:
            if training_state not in SESSION_STATES + TRAINING_STATES:
                raise ValueError("unknown state %r" % training_state)
            self.training_state = training_state
        if current_round is not None:
            self.current_round = int(current_round)
        if current_student_state_id:
            self.current_student_state_id = current_student_state_id
        if accepted_student_state_id:
            self.accepted_student_state_id = accepted_student_state_id
        self.candidate_state_id = candidate_state_id
        return self

    def as_dict(self) -> Dict[str, Any]:
        return {
            "experiment_id": self.experiment_id, "session_id": self.session_id,
            "created_at": self.created_at, "updated_at": self.updated_at,
            "status": self.status, "training_state": self.training_state,
            "current_round": self.current_round,
            "state_version": self.state_version,
            "current_student_state_id": self.current_student_state_id,
            "accepted_student_state_id": self.accepted_student_state_id,
            "candidate_state_id": self.candidate_state_id,
            "last_completed_event": self.last_completed_event,
            "next_required_action": self.next_required_action,
            "completed_steps": list(self.completed_steps),
            "forbidden_repeats": list(self.forbidden_repeats),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "SessionState":
        data = dict(payload)
        return cls(
            experiment_id=str(data.get("experiment_id") or ""),
            session_id=str(data.get("session_id") or ""),
            created_at=str(data.get("created_at") or ""),
            updated_at=str(data.get("updated_at") or ""),
            status=str(data.get("status") or "ACTIVE"),
            training_state=str(data.get("training_state") or ""),
            current_round=int(data.get("current_round") or 0),
            state_version=int(data.get("state_version") or 0),
            current_student_state_id=str(data.get("current_student_state_id") or ""),
            accepted_student_state_id=str(data.get("accepted_student_state_id")
                                          or ""),
            candidate_state_id=str(data.get("candidate_state_id") or ""),
            last_completed_event=str(data.get("last_completed_event") or ""),
            next_required_action=str(data.get("next_required_action") or ""),
            completed_steps=[str(s) for s in (data.get("completed_steps") or [])],
            forbidden_repeats=[str(s) for s in (data.get("forbidden_repeats") or [])])


#: the main steps after which a checkpoint is written, in cycle order
CHECKPOINT_STEPS = ("diagnosis_completed", "dataset_completed",
                    "approval_completed", "training_completed",
                    "evaluation_completed", "decision_completed")


@dataclass
class Checkpoint:
    """Everything a safe resume needs, not a bare running number."""

    step: str
    session_id: str
    experiment_id: str
    arm: str
    round_index: int
    state_version: int
    sequence_number: int
    created_at: str
    student_state_id: str = ""
    accepted_student_state_id: str = ""
    candidate_state_id: str = ""
    adapter_path: str = ""
    dataset_digest: str = ""
    preregistration_digest: str = ""
    next_required_action: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {"step": self.step, "session_id": self.session_id,
                "experiment_id": self.experiment_id, "arm": self.arm,
                "round_index": self.round_index,
                "state_version": self.state_version,
                "sequence_number": self.sequence_number,
                "created_at": self.created_at,
                "student_state_id": self.student_state_id,
                "accepted_student_state_id": self.accepted_student_state_id,
                "candidate_state_id": self.candidate_state_id,
                "adapter_path": self.adapter_path,
                "dataset_digest": self.dataset_digest,
                "preregistration_digest": self.preregistration_digest,
                "next_required_action": self.next_required_action}


def _atomic_write(target: Path, payload: Mapping[str, Any]) -> None:
    """Write-and-rename, so a crash leaves either the old file or the new one."""
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, temp = tempfile.mkstemp(dir=str(target.parent), suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True, default=str)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, target)
    except OSError:
        try:
            os.unlink(temp)
        except OSError:
            pass
        raise


def write_checkpoint(directory: str | Path, checkpoint: Checkpoint) -> Path:
    target = Path(directory) / ("checkpoint_%06d_%s.json"
                                % (checkpoint.sequence_number, checkpoint.step))
    _atomic_write(target, checkpoint.as_dict())
    return target


def read_checkpoints(directory: str | Path) -> List[Dict[str, Any]]:
    root = Path(directory)
    if not root.is_dir():
        return []
    out: List[Dict[str, Any]] = []
    for path in sorted(root.glob("checkpoint_*.json")):
        try:
            out.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    return out


def save_session(directory: str | Path, state: SessionState) -> Path:
    target = Path(directory) / "session_state.json"
    _atomic_write(target, state.as_dict())
    return target


def load_session(directory: str | Path) -> Optional[SessionState]:
    target = Path(directory) / "session_state.json"
    if not target.is_file():
        return None
    return SessionState.from_dict(
        json.loads(target.read_text(encoding="utf-8")))


# --------------------------------------------------------------------------
# the round timeline
# --------------------------------------------------------------------------

@dataclass
class RoundTimeline:
    """Controller-made timestamps for one round.  Models never invent time."""

    round_started_at: str = ""
    dataset_finalized_at: str = ""
    approval_received_at: str = ""
    training_started_at: str = ""
    training_completed_at: str = ""
    evaluation_started_at: str = ""
    evaluation_completed_at: str = ""
    elapsed_seconds: float = 0.0
    _t0: float = 0.0

    def start(self, clock: Clock) -> "RoundTimeline":
        self.round_started_at = clock.stamp()
        self._t0 = clock.seconds()
        return self

    def mark(self, name: str, clock: Clock) -> None:
        setattr(self, name, clock.stamp())
        self.elapsed_seconds = round(clock.seconds() - self._t0, 2)

    def as_dict(self) -> Dict[str, Any]:
        return {"round_started_at": self.round_started_at,
                "dataset_finalized_at": self.dataset_finalized_at,
                "approval_received_at": self.approval_received_at,
                "training_started_at": self.training_started_at,
                "training_completed_at": self.training_completed_at,
                "evaluation_started_at": self.evaluation_started_at,
                "evaluation_completed_at": self.evaluation_completed_at,
                "elapsed_seconds": self.elapsed_seconds,
                "source": "controller clock; model-reported times are payload, "
                          "not chronology"}


# --------------------------------------------------------------------------
# observations: findings age with the student
# --------------------------------------------------------------------------

@dataclass
class Observation:
    """A learning observation, valid for the state it was observed on.

    "This model learns well with 40 error corrections" is not a storable
    sentence; "at student state S2, 40 error corrections produced a positive
    transfer trend in two runs" is.  Later states may confirm, narrow, refute
    or supersede it -- never silently delete it.
    """

    observation_id: str
    text: str
    observed_on_state_id: str
    valid_from_state_version: int
    round_id: str = ""
    kind: str = "finding"              # finding | saturation | strategy
    superseded_by_state_id: str = ""
    superseded_reason: str = ""
    confirmations: List[str] = field(default_factory=list)
    refutations: List[str] = field(default_factory=list)

    @property
    def active(self) -> bool:
        return not self.superseded_by_state_id

    def as_dict(self) -> Dict[str, Any]:
        return {"observation_id": self.observation_id, "text": self.text,
                "observed_on_state_id": self.observed_on_state_id,
                "valid_from_state_version": self.valid_from_state_version,
                "round_id": self.round_id, "kind": self.kind,
                "superseded_by_state_id": self.superseded_by_state_id or None,
                "superseded_reason": self.superseded_reason or None,
                "confirmations": list(self.confirmations),
                "refutations": list(self.refutations),
                "active": self.active}


class ObservationLog:
    """Append, confirm, refute, supersede.  There is no delete."""

    def __init__(self) -> None:
        self._observations: Dict[str, Observation] = {}

    def add(self, text: str, *, observed_on_state_id: str,
            valid_from_state_version: int, round_id: str = "",
            kind: str = "finding") -> Observation:
        observation = Observation(
            observation_id=str(uuid.uuid4()), text=text,
            observed_on_state_id=observed_on_state_id,
            valid_from_state_version=int(valid_from_state_version),
            round_id=round_id, kind=kind)
        self._observations[observation.observation_id] = observation
        return observation

    def confirm(self, observation_id: str, round_id: str) -> None:
        self._observations[observation_id].confirmations.append(round_id)

    def refute(self, observation_id: str, round_id: str) -> None:
        self._observations[observation_id].refutations.append(round_id)

    def supersede(self, observation_id: str, *, by_state_id: str,
                  reason: str) -> Observation:
        observation = self._observations[observation_id]
        observation.superseded_by_state_id = by_state_id
        observation.superseded_reason = reason
        return observation

    def active(self) -> List[Observation]:
        return [o for o in self._observations.values() if o.active]

    def all(self) -> List[Observation]:
        return list(self._observations.values())

    def as_dict(self) -> Dict[str, Any]:
        return {"observations": [o.as_dict() for o in self._observations.values()],
                "active": len(self.active()), "total": len(self._observations),
                "note": "superseded observations are kept, never deleted"}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ObservationLog":
        log = cls()
        for row in payload.get("observations") or []:
            observation = Observation(
                observation_id=str(row.get("observation_id")),
                text=str(row.get("text") or ""),
                observed_on_state_id=str(row.get("observed_on_state_id") or ""),
                valid_from_state_version=int(row.get("valid_from_state_version")
                                             or 0),
                round_id=str(row.get("round_id") or ""),
                kind=str(row.get("kind") or "finding"),
                superseded_by_state_id=str(row.get("superseded_by_state_id") or ""),
                superseded_reason=str(row.get("superseded_reason") or ""),
                confirmations=[str(c) for c in (row.get("confirmations") or [])],
                refutations=[str(r) for r in (row.get("refutations") or [])])
            log._observations[observation.observation_id] = observation
        return log


# --------------------------------------------------------------------------
# the learning context the teachers receive
# --------------------------------------------------------------------------

@dataclass
class LearningContext:
    """The compact temporal view the panel gets before a round.

    Produced deterministically from stored history.  The teachers may reason
    about it; nothing they say flows back into it except through the
    controller's own decision path.
    """

    student_state_id: str
    state_version: int
    round_number: int
    accepted_interventions: List[Dict[str, Any]] = field(default_factory=list)
    rejected_interventions: List[Dict[str, Any]] = field(default_factory=list)
    active_candidate: Optional[Dict[str, Any]] = None
    recent_results: List[Dict[str, Any]] = field(default_factory=list)
    repeated_failure_patterns: List[str] = field(default_factory=list)
    effective_strategies: List[str] = field(default_factory=list)
    observed_saturation: List[str] = field(default_factory=list)
    open_questions: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {"student_state_id": self.student_state_id,
                "state_version": self.state_version,
                "round_number": self.round_number,
                "accepted_interventions": self.accepted_interventions,
                "rejected_interventions": self.rejected_interventions,
                "active_candidate": self.active_candidate,
                "recent_results": self.recent_results,
                "repeated_failure_patterns": self.repeated_failure_patterns,
                "effective_strategies": self.effective_strategies,
                "observed_saturation": self.observed_saturation,
                "open_questions": self.open_questions,
                "generated_by": "controller, deterministically, from stored history",
                "mutability": "read-only for the teachers"}


def build_learning_context(*, student_state_id: str, state_version: int,
                           round_number: int,
                           history_rounds: Sequence[Mapping[str, Any]],
                           observations: Optional[ObservationLog] = None,
                           candidate: Optional[Mapping[str, Any]] = None
                           ) -> LearningContext:
    """A pure function of the stored history -- same input, same context."""
    accepted: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    recent: List[Dict[str, Any]] = []
    failures: Dict[str, int] = {}
    strategies: Dict[str, int] = {}

    for row in history_rounds:
        entry = {
            "round_id": str(row.get("round_id") or ""),
            "disposition": str(row.get("disposition") or ""),
            "teaching_strategy": str(row.get("teaching_strategy") or ""),
            "target_delta": row.get("target_delta"),
            "transfer_delta": row.get("transfer_delta"),
            "observed_on_state_id": str(row.get("student_state_id") or ""),
        }
        if entry["disposition"] == "ACCEPTED":
            accepted.append(entry)
            if entry["teaching_strategy"]:
                strategies[entry["teaching_strategy"]] = \
                    strategies.get(entry["teaching_strategy"], 0) + 1
        elif entry["disposition"] in ("REJECTED", "ROLLED_BACK"):
            rejected.append(entry)
        for pattern in row.get("failure_patterns") or []:
            failures[str(pattern)] = failures.get(str(pattern), 0) + 1
        recent.append({k: entry[k] for k in ("round_id", "disposition",
                                             "target_delta", "transfer_delta",
                                             "observed_on_state_id")})

    saturation: List[str] = []
    open_questions: List[str] = []
    if observations is not None:
        for observation in observations.active():
            if observation.kind == "saturation":
                saturation.append(observation.text)
            elif observation.kind == "open_question":
                open_questions.append(observation.text)

    return LearningContext(
        student_state_id=student_state_id, state_version=int(state_version),
        round_number=int(round_number),
        accepted_interventions=accepted, rejected_interventions=rejected,
        active_candidate=dict(candidate) if candidate else None,
        recent_results=recent[-5:],
        repeated_failure_patterns=[name for name, count in
                                   sorted(failures.items(),
                                          key=lambda kv: (-kv[1], kv[0]))
                                   if count >= 2],
        effective_strategies=[name for name, count in
                              sorted(strategies.items(),
                                     key=lambda kv: (-kv[1], kv[0]))],
        observed_saturation=saturation, open_questions=open_questions)
