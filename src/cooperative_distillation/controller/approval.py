"""Human approval and real resumption.

The plan requires a human to see the dataset before it is trained on.  v0.1.0
stopped correctly at that gate and then had no way through it: re-running the
round restarted at the diagnosis and crashed against its own append-only
artifacts.  A gate you cannot pass is not a gate, it is a wall.

What this module adds is a small state machine over the artifacts already on
disk:

``phase``     how far the round got, derived from which artifacts exist
``approval``  a separate artifact, bound to digests, written by an explicit
              command and by nothing else
``resume``    the plan for continuing: which steps are replayed *from disk* and
              which are executed

The binding matters more than the mechanism.  An approval that says only "yes"
would still be valid after the dataset was regenerated, which is precisely the
loophole that lets a reviewed dataset be swapped for an unreviewed one.  So the
approval carries the digest of the dataset, of the validation report, of the
pre-registration, and the id of the student state it was granted against.  If
any of those moved, the approval is refused and says which one moved.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ..artifacts import RunStore, sha256_json

__all__ = ["PHASES", "RoundPhase", "ApprovalError", "Approval", "round_phase",
           "pending_rounds", "write_pending", "grant_approval", "load_approval",
           "verify_approval", "resume_plan", "APPROVAL_FILE", "PENDING_FILE"]

PENDING_FILE = "07_pending_approval.json"
APPROVAL_FILE = "07_approval.json"

#: The artifact that proves each step ran.  Order is the order of the cycle.
_STEP_ARTIFACTS: Tuple[Tuple[str, str], ...] = (
    ("diagnosis", "01_diagnosis.json"),
    ("design", "03_design.json"),
    ("review", "04_review.json"),
    ("revision", "05_revision.json"),
    ("validation", "06_validation.json"),
    ("training", "07_training.json"),
    ("evaluation", "08_evaluation.json"),
    ("decision", "09_decision.json"),
    ("proposal", "10_proposal.json"),
)

PHASES = ("not_started", "designed", "validated", "awaiting_approval", "approved",
          "trained", "evaluated", "decided", "complete")


class ApprovalError(RuntimeError):
    pass


# --------------------------------------------------------------------------
# state
# --------------------------------------------------------------------------

@dataclass
class RoundPhase:
    arm: str
    index: int
    prefix: str
    present: List[str]
    phase: str
    blocked: bool
    approval: Optional[Dict[str, Any]] = None
    pending: Optional[Dict[str, Any]] = None

    @property
    def can_resume(self) -> bool:
        return self.phase in ("awaiting_approval", "approved") and not self.blocked

    def as_dict(self) -> Dict[str, Any]:
        return {"arm": self.arm, "round": self.index, "phase": self.phase,
                "artifacts_present": self.present, "blocked": self.blocked,
                "approved": bool(self.approval), "can_resume": self.can_resume}


def _prefix(store: RunStore, arm: str, index: int) -> str:
    return "%s/%s" % (arm, store.round_dir(index))


def round_phase(store: RunStore, arm: str, index: int) -> RoundPhase:
    prefix = _prefix(store, arm, index)
    present = [name for name, filename in _STEP_ARTIFACTS
               if store.exists("%s/%s" % (prefix, filename))]
    approval = load_approval(store, arm, index)
    pending = (store.read_json("%s/%s" % (prefix, PENDING_FILE))
               if store.exists("%s/%s" % (prefix, PENDING_FILE)) else None)

    decision_blocked = False
    if "decision" in present:
        try:
            decision = store.read_json("%s/09_decision.json" % prefix)
            decision_blocked = decision.get("status") == "BLOCKED"
        except (OSError, ValueError):
            decision_blocked = False

    if "proposal" in present:
        phase = "complete"
    elif "decision" in present:
        phase = "decided"
    elif "evaluation" in present:
        phase = "evaluated"
    elif "training" in present:
        phase = "trained"
    elif "validation" in present and approval:
        phase = "approved"
    elif pending is not None:
        phase = "awaiting_approval"
    elif "validation" in present:
        phase = "validated"
    elif "design" in present:
        phase = "designed"
    else:
        phase = "not_started"

    return RoundPhase(arm=arm, index=index, prefix=prefix, present=present,
                      phase=phase, blocked=decision_blocked, approval=approval,
                      pending=pending)


def pending_rounds(store: RunStore) -> List[RoundPhase]:
    """Every round waiting for a human, oldest first."""
    out: List[RoundPhase] = []
    root = store.root
    for arm_dir in sorted(p for p in root.glob("*") if p.is_dir()):
        arm = arm_dir.name
        if arm in ("report",):
            continue
        for round_dir in sorted(arm_dir.glob("round_*")):
            try:
                index = int(round_dir.name.split("_")[1])
            except (IndexError, ValueError):
                continue
            state = round_phase(store, arm, index)
            if state.phase in ("awaiting_approval", "approved"):
                out.append(state)
    return out


# --------------------------------------------------------------------------
# the pending artifact
# --------------------------------------------------------------------------

def write_pending(store: RunStore, arm: str, index: int, *,
                  dataset_digest: str, validation_digest: str,
                  preregistration_digest: str, parent_state_id: str,
                  student_state: Mapping[str, Any],
                  size: int, composition: Mapping[str, int],
                  difficulty: Mapping[str, int],
                  validation_stats: Mapping[str, Any],
                  dataset_source: str = "cooperative",
                  clock=None) -> Dict[str, Any]:
    payload = {
        "status": "AWAITING_APPROVAL",
        "arm": arm,
        "round": index,
        "dataset_file": "dataset.jsonl",
        "dataset_source": dataset_source,
        "dataset_digest": dataset_digest,
        "validation_digest": validation_digest,
        "preregistration_digest": preregistration_digest,
        "parent_state_id": parent_state_id,
        "student_state": dict(student_state),
        "size": int(size),
        "composition": dict(composition),
        "difficulty": dict(difficulty),
        "validation_stats": dict(validation_stats),
        "created_at": (clock or (lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                      time.gmtime())))(),
        "how_to_continue": [
            "inspect %s/%s/dataset.jsonl and 06_validation.json"
            % (arm, store.round_dir(index)),
            "python run.py approve <run-dir> --arm %s --round %d" % (arm, index),
            "python run.py resume <run-dir>",
        ],
    }
    store.write_json("%s/%s" % (_prefix(store, arm, index), PENDING_FILE), payload,
                     note="step 8 gate: waiting for a human")
    return payload


# --------------------------------------------------------------------------
# approval
# --------------------------------------------------------------------------

@dataclass
class Approval:
    arm: str
    index: int
    dataset_digest: str
    validation_digest: str
    preregistration_digest: str
    parent_state_id: str
    approved_at: str
    approved_by: str = "human"
    student_state: Dict[str, Any] = field(default_factory=dict)
    note: str = ""
    status: str = "APPROVED"

    def as_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status, "arm": self.arm, "round": self.index,
            "dataset_digest": self.dataset_digest,
            "validation_digest": self.validation_digest,
            "preregistration_digest": self.preregistration_digest,
            "parent_state_id": self.parent_state_id,
            "student_state": self.student_state,
            "approved_at": self.approved_at, "approved_by": self.approved_by,
            "note": self.note,
        }


def load_approval(store: RunStore, arm: str, index: int) -> Optional[Dict[str, Any]]:
    relative = "%s/%s" % (_prefix(store, arm, index), APPROVAL_FILE)
    if not store.exists(relative):
        return None
    try:
        return store.read_json(relative)
    except (OSError, ValueError):
        return None


def grant_approval(store: RunStore, arm: str, index: int, *,
                   approved_by: str = "human", note: str = "",
                   clock=None) -> Dict[str, Any]:
    """Bind an approval to what is actually on disk right now."""
    state = round_phase(store, arm, index)
    if state.pending is None:
        raise ApprovalError(
            "%s round %d is not waiting for approval (phase: %s). Only a round "
            "that reached the gate can be approved." % (arm, index, state.phase))
    if state.approval is not None:
        return state.approval

    prefix = state.prefix
    dataset_digest = _dataset_digest(store, prefix)
    validation_digest = _validation_digest(store, prefix)
    pending = state.pending
    problems: List[str] = []
    if dataset_digest != pending.get("dataset_digest"):
        problems.append("dataset.jsonl changed since the gate was reached")
    if validation_digest != pending.get("validation_digest"):
        problems.append("06_validation.json changed since the gate was reached")
    if problems:
        raise ApprovalError(
            "refusing to approve %s round %d: %s. Regenerate the round instead of "
            "approving a dataset that is not the one that was reviewed."
            % (arm, index, "; ".join(problems)))

    approval = Approval(
        arm=arm, index=index,
        dataset_digest=dataset_digest,
        validation_digest=validation_digest,
        preregistration_digest=str(pending.get("preregistration_digest") or ""),
        parent_state_id=str(pending.get("parent_state_id") or ""),
        student_state=dict(pending.get("student_state") or {}),
        approved_at=(clock or (lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                     time.gmtime())))(),
        approved_by=approved_by, note=note)
    store.write_json("%s/%s" % (prefix, APPROVAL_FILE), approval.as_dict(),
                     note="human approval, bound to the reviewed dataset")
    return approval.as_dict()


def _dataset_digest(store: RunStore, prefix: str) -> str:
    rows = store.read_jsonl("%s/dataset.jsonl" % prefix)
    return sha256_json([{k: row.get(k) for k in ("instruction", "input", "output")}
                        for row in rows])


def _validation_digest(store: RunStore, prefix: str) -> str:
    if not store.exists("%s/06_validation.json" % prefix):
        return ""
    return sha256_json(store.read_json("%s/06_validation.json" % prefix))


def verify_approval(store: RunStore, arm: str, index: int, *,
                    preregistration_digest: Optional[str] = None,
                    parent_state_id: Optional[str] = None) -> Dict[str, Any]:
    """Is the approval still valid for what is on disk and for the live state?"""
    state = round_phase(store, arm, index)
    approval = state.approval
    if approval is None:
        return {"ok": False, "reason": "no approval artifact", "problems":
                ["%s round %d has not been approved" % (arm, index)]}
    problems: List[str] = []
    live_dataset = _dataset_digest(store, state.prefix)
    if live_dataset != approval.get("dataset_digest"):
        problems.append("dataset digest changed: approved %s, on disk %s"
                        % (str(approval.get("dataset_digest"))[:12],
                           live_dataset[:12]))
    live_validation = _validation_digest(store, state.prefix)
    if live_validation != approval.get("validation_digest"):
        problems.append("validation report changed since approval")
    if (preregistration_digest is not None
            and approval.get("preregistration_digest")
            and preregistration_digest != approval.get("preregistration_digest")):
        problems.append("pre-registration changed since approval: approved %s, "
                        "live %s" % (str(approval.get("preregistration_digest"))[:12],
                                     preregistration_digest[:12]))
    if (parent_state_id is not None and approval.get("parent_state_id")
            and parent_state_id != approval.get("parent_state_id")):
        problems.append("student state changed since approval: approved against "
                        "%s, now %s" % (str(approval.get("parent_state_id"))[:20],
                                        parent_state_id[:20]))
    return {"ok": not problems, "problems": problems, "approval": approval,
            "reason": "" if not problems else "approval no longer matches the run"}


# --------------------------------------------------------------------------
# resume
# --------------------------------------------------------------------------

def resume_plan(store: RunStore, arm: str, index: int) -> Dict[str, Any]:
    """What to replay from disk and what to execute.

    The steps before the gate are *replayed*, meaning: read back from the stored
    artifacts.  They are never re-executed, which is both a cost argument (no
    second round of 30B teacher calls) and a correctness argument (the approved
    dataset is the one that gets trained, not a freshly generated look-alike).
    """
    state = round_phase(store, arm, index)
    replay = [name for name in ("diagnosis", "design", "review", "revision",
                                "validation") if name in state.present]
    execute = [name for name in ("training", "evaluation", "decision", "proposal")
               if name not in state.present]
    return {
        "arm": arm, "round": index, "phase": state.phase,
        "replay_from_disk": replay,
        "execute": execute,
        "approved": bool(state.approval),
        "blocked": state.blocked,
        "note": ("teacher calls are not repeated on resume; the approved dataset "
                 "is trained exactly as reviewed"),
    }
