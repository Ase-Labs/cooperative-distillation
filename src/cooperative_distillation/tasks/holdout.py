"""A holdout that is actually held out.

The defect this module exists for: the hidden pool was evaluated after every
round, and its numbers fed the next proposal.  A test set whose results steer
the strategy is a development set with a misleading name -- by the last round
the "held-out" measurement has been adapted to dozens of times, and the final
number says as much about the adaptation as about the student.

The split, fixed before round 1 and frozen by digest:

``diagnosis``          full use, any time -- it exists to find weaknesses
``round development``  evaluated every round, drives adaptation, says so
``rotating transfer``  disjoint slices of the hidden pool; each slice feeds
                       **at most one** adaptive decision, then it is spent
``sealed final``       never evaluated during development, never shown to a
                       teacher, run once after every round and decision is
                       closed -- and it may not trigger another round

The statistical power the plan needs comes from *more, separated evaluation
tasks*, not from bigger training sets: the micro-datasets stay small.

Everything here is bookkeeping with teeth: the ledger refuses a spent slice,
the sealed set refuses to be read while the run is open, and every evidence
row is labelled with the class it belongs to.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ..artifacts import sha256_json
from .model import Task, pool_digest

__all__ = ["HoldoutPlan", "HoldoutLedger", "SealedHoldoutError", "split_holdout",
           "EVIDENCE_CLASSES"]

#: the three kinds of evidence a report must keep apart
EVIDENCE_CLASSES = ("adaptive_development_evidence", "one_use_transfer_evidence",
                    "sealed_final_evidence")


class SealedHoldoutError(RuntimeError):
    """The sealed set was about to be touched while the run is still open."""


def _stable_order(tasks: Sequence[Task], seed: str) -> List[Task]:
    """A deterministic shuffle keyed by content, not by list order."""
    return sorted(tasks, key=lambda t: sha256_json({"id": t.task_id, "seed": seed}))


@dataclass
class HoldoutPlan:
    """The frozen split.  Built once, before round 1, digested into the run."""

    seed: str
    rotating: List[List[Task]] = field(default_factory=list)
    sealed: List[Task] = field(default_factory=list)
    sealed_open: bool = False

    # ------------------------------------------------------------------ access
    def rotating_slice(self, index: int) -> List[Task]:
        if not (0 <= index < len(self.rotating)):
            raise IndexError(
                "transfer slice %d does not exist; the plan has %d slices. More "
                "adaptive rounds than slices means the later rounds run without "
                "a fresh transfer measurement -- that is a planning decision, "
                "not something to paper over by reusing a spent slice."
                % (index, len(self.rotating)))
        return list(self.rotating[index])

    def sealed_tasks(self) -> List[Task]:
        """Only after :meth:`unseal`; during development this raises."""
        if not self.sealed_open:
            raise SealedHoldoutError(
                "the sealed final holdout may not be evaluated while the "
                "experiment is open. Close every round and decision first, then "
                "unseal(run_complete=True). Nothing that follows the sealed "
                "measurement may start another training round.")
        return list(self.sealed)

    def unseal(self, *, run_complete: bool) -> None:
        if not run_complete:
            raise SealedHoldoutError(
                "refusing to unseal: the caller states the run is not complete")
        self.sealed_open = True

    # ---------------------------------------------------------------- manifest
    def manifest(self) -> Dict[str, Any]:
        return {
            "schema": "cooperative-distillation-holdout-plan-v1",
            "seed": self.seed,
            "rotating_slices": len(self.rotating),
            "rotating_sizes": [len(s) for s in self.rotating],
            "rotating_digests": [pool_digest(s) for s in self.rotating],
            "sealed_size": len(self.sealed),
            "sealed_digest": pool_digest(self.sealed),
            "evidence_classes": list(EVIDENCE_CLASSES),
            "rules": [
                "each rotating slice feeds at most one adaptive decision",
                "the sealed set is never evaluated during development",
                "sealed results are not shown to the teachers",
                "the sealed measurement may not trigger another training round",
            ],
        }


def split_holdout(tasks: Sequence[Task], *, slices: int = 3,
                  sealed_share: float = 0.5, seed: str = "holdout-v1"
                  ) -> HoldoutPlan:
    """Partition the hidden pool into one-use slices and a sealed remainder.

    Deterministic in ``seed`` and in the task *contents*: rebuilding the plan
    from the same pool yields the same split, so a resumed run can verify it
    against the frozen manifest.  Disjointness is by construction -- every task
    lands in exactly one slice or in the sealed set.
    """
    if slices < 1:
        raise ValueError("at least one rotating slice is needed")
    ordered = _stable_order(tasks, seed)
    sealed_count = int(round(len(ordered) * sealed_share))
    sealed_count = min(max(sealed_count, 0), len(ordered))
    sealed = ordered[:sealed_count]
    remainder = ordered[sealed_count:]
    rotating: List[List[Task]] = [[] for _ in range(slices)]
    for position, task in enumerate(remainder):
        rotating[position % slices].append(task)
    return HoldoutPlan(seed=seed, rotating=rotating, sealed=sealed)


@dataclass
class HoldoutLedger:
    """Which slice fed which decision.  A spent slice stays spent."""

    used: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def use(self, slice_index: int, *, round_id: str,
            purpose: str = "adaptive_decision", scope: str = "") -> Dict[str, Any]:
        """Spend a slice.  ``scope`` separates arms: each arm adapts its own
        student, so the same slice may serve the same round of two arms -- but
        never two decisions of one arm."""
        key = "%s:%d" % (scope, int(slice_index)) if scope else str(int(slice_index))
        if key in self.used:
            previous = self.used[key]
            raise SealedHoldoutError(
                "transfer slice %d was already spent on %s (%s). A slice feeds "
                "at most one adaptive decision; reusing it would turn the "
                "transfer measurement back into a development set."
                % (slice_index, previous["round_id"], previous["purpose"]))
        entry = {"slice": int(slice_index), "round_id": round_id,
                 "purpose": purpose,
                 "evidence_class": "one_use_transfer_evidence"}
        self.used[key] = entry
        return entry

    def is_spent(self, slice_index: int, *, scope: str = "") -> bool:
        key = "%s:%d" % (scope, int(slice_index)) if scope else str(int(slice_index))
        return key in self.used

    def as_dict(self) -> Dict[str, Any]:
        return {"used": {k: dict(v) for k, v in sorted(self.used.items())},
                "note": "each rotating transfer slice feeds at most one "
                        "adaptive decision"}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "HoldoutLedger":
        ledger = cls()
        for key, value in (payload.get("used") or {}).items():
            ledger.used[str(key)] = dict(value)
        return ledger


def classify_evidence(*, pool: str, spent_slice: Optional[int] = None,
                      sealed: bool = False) -> str:
    """Which evidence class a measurement belongs to, for the report."""
    if sealed:
        return "sealed_final_evidence"
    if spent_slice is not None:
        return "one_use_transfer_evidence"
    if pool in ("development", "diagnosis", "train_fit"):
        return "adaptive_development_evidence"
    return "adaptive_development_evidence"
