"""The Z-Fabric-derived layer: revisions, causation, time, and memory.

What these tests pin down, in the order the Ergänzungsauftrag lists it: the
teacher exchange is a hash-linked chain of full revisions in a fixed order (no
best-of, no majority); every event carries a monotonic sequence number and a
causal parent; the learning context the panel sees is a deterministic, read-only
view over stored history; time comes from the controller and never from a
model; an observation belongs to the student state it was made on and is
superseded, not deleted; and a resumed session knows what is finished, what
must not run again, and what comes next.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import pytest

from cooperative_distillation.session import (CONTRACT_TYPES, SESSION_STATES,
                                              TRAINING_STATES, Checkpoint, Clock,
                                              ObservationLog, RevisionChain,
                                              RoundTimeline, SessionState, TraceLog,
                                              build_learning_context,
                                              canonical_hash, load_session,
                                              read_checkpoints, save_session,
                                              write_checkpoint)


def frozen_clock(start: float = 1_700_000_000.0):
    state = {"now": start}

    def advance(seconds: float) -> None:
        state["now"] += seconds

    return Clock(now=lambda: state["now"]), advance


def chain(**kwargs: Any) -> RevisionChain:
    return RevisionChain(session_id="sess-1", round_id="C-r001",
                         order=("teacher_a", "teacher_b"), **kwargs)


def full_exchange(linked: RevisionChain) -> None:
    """Draft -> review -> binding revision, as the protocol runs it."""
    linked.append(model_id="teacher_a", role="curriculum_designer",
                  contract="DatasetProposal",
                  payload={"examples": ["E1", "E2"], "strategy": "contrastive"})
    linked.append(model_id="teacher_b", role="dataset_reviewer",
                  contract="DatasetReview",
                  payload={"verdicts": [{"id": "E1", "verdict": "correct"},
                                        {"id": "E2", "verdict": "revise"}]})
    linked.append(model_id="teacher_a", role="curriculum_designer",
                  contract="DatasetRevision",
                  payload={"examples": ["E1", "E2b"],
                           "revision_notes": ["E2 rewritten per review"]})


# --------------------------------------------------------------------------
# revision chain
# --------------------------------------------------------------------------

def test_teacher_revision_chain_is_hash_linked():
    linked = chain()
    full_exchange(linked)
    verification = linked.verify()
    assert verification["intact"] is True, verification["problems"]
    assert verification["no_best_of"] is True

    first, second, third = linked.revisions
    assert first.parent_hash is None
    assert second.parent_hash == first.revision_hash
    assert third.parent_hash == second.revision_hash
    # tampering with a payload breaks the link it is hashed into
    object.__setattr__(second, "payload", {"verdicts": "edited afterwards"})
    broken = linked.verify()
    assert broken["intact"] is False
    assert any("modified after hashing" in p for p in broken["problems"])


def test_teacher_order_is_deterministic():
    linked = chain()
    assert [linked.expected_model(i) for i in range(4)] == \
        ["teacher_a", "teacher_b", "teacher_a", "teacher_b"]
    linked.append(model_id="teacher_a", role="curriculum_designer",
                  contract="DatasetProposal", payload={"examples": []})
    # teacher_a cannot take teacher_b's slot, however good its answer was
    with pytest.raises(ValueError) as caught:
        linked.append(model_id="teacher_a", role="curriculum_designer",
                      contract="DatasetRevision", payload={})
    assert "deterministic, not merit-based" in str(caught.value)
    # and the same exchange replayed gives the same hashes: order is a function
    # of index, never of content quality
    one, two = chain(), chain()
    full_exchange(one)
    full_exchange(two)
    assert [r.output_hash for r in one.revisions] == \
        [r.output_hash for r in two.revisions]


def test_each_revision_has_parent_hash():
    linked = chain()
    full_exchange(linked)
    for index, revision in enumerate(linked.revisions):
        payload = revision.as_dict()
        assert "parent_hash" in payload and "output_hash" in payload
        assert payload["revision_index"] == index
        assert payload["contract"] in CONTRACT_TYPES
        assert payload["session_id"] == "sess-1"
        assert payload["round_id"] == "C-r001"
        if index == 0:
            assert payload["parent_hash"] is None
        else:
            assert payload["parent_hash"] == \
                linked.revisions[index - 1].revision_hash
    # free text is not a contract
    with pytest.raises(ValueError):
        chain().append(model_id="teacher_a", role="x", contract="FreeText",
                       payload={"text": "whatever"})


# --------------------------------------------------------------------------
# learning context
# --------------------------------------------------------------------------

HISTORY = [
    {"round_id": "C-r001", "disposition": "ACCEPTED",
     "teaching_strategy": "contrastive_correction", "target_delta": 0.06,
     "transfer_delta": 0.03, "student_state_id": "S1",
     "failure_patterns": ["bare_except", "wrong_handler"]},
    {"round_id": "C-r002", "disposition": "REJECTED",
     "teaching_strategy": "worked_examples", "target_delta": -0.01,
     "transfer_delta": 0.0, "student_state_id": "S2",
     "failure_patterns": ["wrong_handler"]},
]


def test_learning_context_is_generated_from_history():
    log = ObservationLog()
    log.add("difficulty 4 tasks show no movement across two rounds",
            observed_on_state_id="S2", valid_from_state_version=2,
            kind="saturation")
    context = build_learning_context(
        student_state_id="S3", state_version=3, round_number=4,
        history_rounds=HISTORY, observations=log,
        candidate=None)
    payload = context.as_dict()
    assert payload["student_state_id"] == "S3"
    assert [e["round_id"] for e in payload["accepted_interventions"]] == ["C-r001"]
    assert [e["round_id"] for e in payload["rejected_interventions"]] == ["C-r002"]
    assert payload["repeated_failure_patterns"] == ["wrong_handler"]
    assert payload["effective_strategies"] == ["contrastive_correction"]
    assert payload["observed_saturation"] == \
        ["difficulty 4 tasks show no movement across two rounds"]
    # every intervention names the state it was observed on
    assert all(e["observed_on_state_id"] for e in payload["recent_results"])
    # deterministic: the same history yields the same context
    again = build_learning_context(student_state_id="S3", state_version=3,
                                   round_number=4, history_rounds=HISTORY,
                                   observations=log, candidate=None)
    assert canonical_hash(again.as_dict()) == canonical_hash(payload)


def test_learning_context_cannot_modify_history():
    history = [dict(row, failure_patterns=list(row["failure_patterns"]))
               for row in HISTORY]
    before = json.dumps(history, sort_keys=True)
    context = build_learning_context(student_state_id="S3", state_version=3,
                                     round_number=4, history_rounds=history)
    # mutating what the teachers received does not touch the stored history
    context.accepted_interventions.clear()
    context.recent_results.append({"round_id": "invented"})
    assert json.dumps(history, sort_keys=True) == before
    payload = context.as_dict()
    assert payload["mutability"] == "read-only for the teachers"
    assert "deterministically" in payload["generated_by"]


# --------------------------------------------------------------------------
# trace and causation
# --------------------------------------------------------------------------

def test_event_sequence_is_monotonic():
    trace = TraceLog("sess-1")
    for kind in ("diagnosis", "hypothesis", "dataset", "approval", "training"):
        trace.record(kind, correlation_id="C-r001")
    numbers = [event.sequence_number for event in trace.events]
    assert numbers == [1, 2, 3, 4, 5]
    assert trace.verify_sequence()["intact"] is True


def test_causation_chain_reaches_training_intervention():
    trace = TraceLog("sess-1")
    diagnosis = trace.record("diagnosis", correlation_id="C-r001",
                             parent_state_id="S0")
    hypothesis = trace.record("hypothesis", correlation_id="C-r001",
                              causation_id=diagnosis.event_id)
    dataset = trace.record("dataset", correlation_id="C-r001",
                           causation_id=hypothesis.event_id)
    revision = trace.record("revision", correlation_id="C-r001",
                            causation_id=dataset.event_id)
    approval = trace.record("approval", correlation_id="C-r001",
                            causation_id=revision.event_id)
    training = trace.record("training", correlation_id="C-r001",
                            causation_id=approval.event_id,
                            parent_state_id="S0", result_state_id="S1")
    evaluation = trace.record("evaluation", correlation_id="C-r001",
                              causation_id=training.event_id,
                              parent_state_id="S1")
    decision = trace.record("decision", correlation_id="C-r001",
                            causation_id=evaluation.event_id)

    walked = trace.causation_chain(decision.event_id)
    assert [event.kind for event in walked] == \
        ["diagnosis", "hypothesis", "dataset", "revision", "approval",
         "training", "evaluation", "decision"]
    assert "training" in [event.kind for event in walked], \
        "the decision cannot be attributed: the chain never passes training"
    # an orphaned evaluation cannot be attributed to any intervention
    stray = trace.record("evaluation", correlation_id="C-r002")
    assert [e.kind for e in trace.causation_chain(stray.event_id)] == ["evaluation"]
    # secrets never enter the trace
    scrubbed = trace.record("provider_call",
                            details={"api_key": "sk-live", "prompt_chars": 512})
    assert scrubbed.as_dict()["details"]["api_key"] == "[redacted]"
    assert scrubbed.as_dict()["details"]["prompt_chars"] == 512


# --------------------------------------------------------------------------
# resume
# --------------------------------------------------------------------------

def test_resume_restores_next_required_action():
    clock, advance = frozen_clock()
    directory = Path(tempfile.mkdtemp())
    state = SessionState(experiment_id="exp-1", session_id="sess-1",
                         created_at=clock.stamp(), updated_at=clock.stamp())
    advance(60)
    state.advance(clock=clock, completed="diagnosis_completed",
                  next_action="build_dataset", current_round=1,
                  current_student_state_id="S0")
    advance(60)
    state.advance(clock=clock, completed="dataset_completed",
                  next_action="await_approval",
                  training_state="AWAITING_APPROVAL", current_round=1)
    save_session(directory, state)

    restored = load_session(directory)
    assert restored is not None
    assert restored.next_required_action == "await_approval"
    assert restored.training_state == "AWAITING_APPROVAL"
    assert restored.last_completed_event == "dataset_completed"
    # a restart can answer all three questions
    assert restored.completed_steps == ["diagnosis_completed",
                                        "dataset_completed"]   # what is done
    assert "dataset_completed" in restored.forbidden_repeats   # what must not rerun
    assert restored.next_required_action                       # what comes next
    assert restored.state_version == 2


def test_resume_preserves_student_state():
    clock, advance = frozen_clock()
    directory = Path(tempfile.mkdtemp())
    state = SessionState(experiment_id="exp-1", session_id="sess-1",
                         created_at=clock.stamp(), updated_at=clock.stamp())
    state.advance(clock=clock, completed="training_completed",
                  next_action="evaluate", training_state="EVALUATING",
                  current_round=1, current_student_state_id="sha256:S1",
                  accepted_student_state_id="")
    advance(30)
    state.advance(clock=clock, completed="decision_completed",
                  next_action="start_round_2", current_round=1,
                  current_student_state_id="sha256:S1",
                  accepted_student_state_id="sha256:S1")
    save_session(directory, state)
    write_checkpoint(directory, Checkpoint(
        step="decision_completed", session_id="sess-1", experiment_id="exp-1",
        arm="C", round_index=1, state_version=state.state_version,
        sequence_number=9, created_at=clock.stamp(),
        student_state_id="sha256:S1", accepted_student_state_id="sha256:S1",
        adapter_path="models/adapters/exp-1-C-r001",
        dataset_digest="d" * 16, preregistration_digest="p" * 16,
        next_required_action="start_round_2"))

    restored = load_session(directory)
    assert restored.current_student_state_id == "sha256:S1"
    assert restored.accepted_student_state_id == "sha256:S1"
    checkpoints = read_checkpoints(directory)
    assert checkpoints, "no checkpoint was written"
    last = checkpoints[-1]
    # the checkpoint carries identities, not a bare number
    assert last["student_state_id"] == "sha256:S1"
    assert last["adapter_path"].endswith("exp-1-C-r001")
    assert last["dataset_digest"] and last["preregistration_digest"]
    assert last["next_required_action"] == "start_round_2"


def test_the_states_are_the_documented_ones():
    assert SESSION_STATES == ("ACTIVE", "PAUSED", "CLOSED", "FAILED")
    assert TRAINING_STATES == ("AWAITING_APPROVAL", "AWAITING_TEACHER_SHUTDOWN",
                               "TRAINING", "EVALUATING",
                               "CANDIDATE_PENDING_CONFIRMATION")
    clock, _ = frozen_clock()
    state = SessionState(experiment_id="e", session_id="s",
                         created_at=clock.stamp(), updated_at=clock.stamp())
    with pytest.raises(ValueError):
        state.advance(clock=clock, completed="x", next_action="y",
                      training_state="DAYDREAMING")


# --------------------------------------------------------------------------
# observations over time
# --------------------------------------------------------------------------

def test_later_state_can_supersede_old_learning_observation():
    log = ObservationLog()
    observation = log.add(
        "at student state S2, 40 error corrections produced a positive transfer "
        "trend in two runs",
        observed_on_state_id="S2", valid_from_state_version=2, round_id="C-r002")
    assert observation.active is True
    log.confirm(observation.observation_id, "C-r003")
    log.supersede(observation.observation_id, by_state_id="S4",
                  reason="from S4 on, the same intervention shows no transfer "
                         "movement in two consecutive rounds")
    assert observation.active is False
    assert observation.superseded_by_state_id == "S4"
    assert log.active() == []
    # the observation form is state-bound, not a timeless truth
    payload = observation.as_dict()
    assert payload["observed_on_state_id"] == "S2"
    assert payload["valid_from_state_version"] == 2
    assert "S2" in payload["text"]


def test_old_observation_is_not_deleted():
    log = ObservationLog()
    first = log.add("finding one", observed_on_state_id="S1",
                    valid_from_state_version=1)
    log.supersede(first.observation_id, by_state_id="S2", reason="refuted")
    second = log.add("finding two", observed_on_state_id="S2",
                     valid_from_state_version=2)
    assert len(log.all()) == 2, "a superseded observation disappeared"
    assert [o.observation_id for o in log.active()] == [second.observation_id]
    # and it survives a round-trip through storage
    restored = ObservationLog.from_dict(log.as_dict())
    assert len(restored.all()) == 2
    kept = [o for o in restored.all() if o.observation_id == first.observation_id][0]
    assert kept.superseded_by_state_id == "S2"
    assert kept.superseded_reason == "refuted"
    assert "never deleted" in log.as_dict()["note"]


# --------------------------------------------------------------------------
# controller time
# --------------------------------------------------------------------------

def test_models_receive_controller_time_not_self_invented_time():
    clock, advance = frozen_clock()
    timeline = RoundTimeline().start(clock)
    advance(120)
    timeline.mark("dataset_finalized_at", clock)
    advance(600)
    timeline.mark("approval_received_at", clock)
    advance(30)
    timeline.mark("training_started_at", clock)
    advance(240)
    timeline.mark("training_completed_at", clock)
    advance(10)
    timeline.mark("evaluation_started_at", clock)
    advance(90)
    timeline.mark("evaluation_completed_at", clock)

    payload = timeline.as_dict()
    for name in ("round_started_at", "dataset_finalized_at",
                 "approval_received_at", "training_started_at",
                 "training_completed_at", "evaluation_started_at",
                 "evaluation_completed_at"):
        assert payload[name], name
    assert payload["elapsed_seconds"] == 1090.0
    assert "controller clock" in payload["source"]

    # a model answer claiming a different time changes nothing: the revision's
    # created_at comes from the controller's clock, and time-like strings in
    # the payload stay payload
    linked = RevisionChain(session_id="s", round_id="r",
                           order=("teacher_a", "teacher_b"), clock=clock)
    revision = linked.append(
        model_id="teacher_a", role="designer", contract="DatasetProposal",
        payload={"examples": [], "created_at": "1999-01-01T00:00:00Z",
                 "claimed_time": "yesterday"})
    assert revision.created_at == clock.stamp()
    assert revision.created_at != "1999-01-01T00:00:00Z"
    assert revision.payload["created_at"] == "1999-01-01T00:00:00Z", \
        "payload content must not be rewritten either"
