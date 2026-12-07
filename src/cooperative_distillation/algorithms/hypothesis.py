"""The hypothesis contract a confirmation round is bound to.

The defect this module exists for: a confirmation round could produce a fresh
diagnosis and a fresh teaching strategy, and then "confirm" the candidate with
an intervention that tests a different hypothesis.  Whatever such a round
measures, it does not measure whether the original effect replicates.

A candidate therefore freezes its hypothesis into a contract at the moment it
becomes a candidate.  The confirmation round may vary what makes a replication
a replication -- the seed, the concrete task phrasings, the individual examples
inside the agreed ranges.  It may not vary what makes the hypothesis *this*
hypothesis: the target skill, the failure category, the teaching strategy, the
structural training configuration, the primary success definition.  Changing
one of those is a new experiment and needs a new human decision, not a quiet
drift.  The violation is loud: ``HYPOTHESIS_CONTRACT_VIOLATION``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ..artifacts import sha256_json

__all__ = ["HypothesisContract", "HypothesisContractViolation", "FROZEN_FIELDS",
           "REPLICATION_CHANGES"]

#: what a confirmation may change without touching the hypothesis
REPLICATION_CHANGES = ("random_seed", "task_phrasings", "individual_examples")

#: what only a new human decision may change
FROZEN_FIELDS = ("target_skill", "failure_category", "teaching_strategy",
                 "structural_training_config", "primary_success_definition")


class HypothesisContractViolation(RuntimeError):
    code = "HYPOTHESIS_CONTRACT_VIOLATION"


@dataclass(frozen=True)
class HypothesisContract:
    """What the candidate's hypothesis is, frozen at candidate time."""

    hypothesis_id: str
    target_skill: str
    failure_category: str
    teaching_strategy: str
    allowed_example_types: Tuple[str, ...] = ()
    difficulty_range: Tuple[float, float] = (1.0, 4.0)
    dataset_size_range: Tuple[int, int] = (8, 60)
    structural_training_config: Mapping[str, Any] = field(default_factory=dict)
    primary_success_definition: str = "item_solved pass rate on the target slice"
    allowed_replication_changes: Tuple[str, ...] = REPLICATION_CHANGES

    @classmethod
    def from_round(cls, *, round_id: str, target_skill: str,
                   failure_category: str, teaching_strategy: str,
                   example_types: Sequence[str],
                   difficulty_center: float, difficulty_spread: float,
                   dataset_size: int,
                   structural_config: Mapping[str, Any]) -> "HypothesisContract":
        """Freeze the round that produced the candidate into its contract.

        The ranges are deliberately bands around what the round actually did:
        a replication of "40 examples at difficulty 2.5" may use 36 or 44, but
        not 12 and not 80.
        """
        low = max(1.0, difficulty_center - 2.0 * difficulty_spread)
        high = min(4.0, difficulty_center + 2.0 * difficulty_spread)
        size_low = max(4, int(round(dataset_size * 0.75)))
        size_high = int(round(dataset_size * 1.25))
        payload = {
            "round_id": round_id, "target_skill": target_skill,
            "failure_category": failure_category,
            "teaching_strategy": teaching_strategy,
            "example_types": sorted(example_types),
            "difficulty_range": [low, high],
            "dataset_size_range": [size_low, size_high],
            "structural_training_config": dict(structural_config),
        }
        return cls(
            hypothesis_id="hyp:" + sha256_json(payload)[:24],
            target_skill=target_skill, failure_category=failure_category,
            teaching_strategy=teaching_strategy,
            allowed_example_types=tuple(sorted(example_types)),
            difficulty_range=(low, high),
            dataset_size_range=(size_low, size_high),
            structural_training_config=dict(structural_config))

    # ------------------------------------------------------------------ check
    def check_confirmation(self, *, target_skill: str, failure_category: str,
                           teaching_strategy: str,
                           example_types: Sequence[str],
                           difficulty_center: float, dataset_size: int,
                           structural_config: Mapping[str, Any],
                           primary_success_definition: str = "") -> Dict[str, Any]:
        """May this round call itself a confirmation of this contract?

        Raises :class:`HypothesisContractViolation` naming every frozen field
        that moved.  Variation inside the agreed ranges passes silently -- that
        is the point of a replication.
        """
        violations: List[str] = []
        if target_skill != self.target_skill:
            violations.append("target_skill: contract %r, round %r"
                              % (self.target_skill, target_skill))
        if failure_category != self.failure_category:
            violations.append("failure_category: contract %r, round %r"
                              % (self.failure_category, failure_category))
        if teaching_strategy != self.teaching_strategy:
            violations.append("teaching_strategy: contract %r, round %r"
                              % (self.teaching_strategy, teaching_strategy))
        if (primary_success_definition
                and primary_success_definition != self.primary_success_definition):
            violations.append("primary_success_definition changed")

        unknown = sorted(set(example_types) - set(self.allowed_example_types))
        if self.allowed_example_types and unknown:
            violations.append("example types outside the contract: %s"
                              % ", ".join(unknown))
        low, high = self.difficulty_range
        if not (low - 1e-9 <= float(difficulty_center) <= high + 1e-9):
            violations.append("difficulty %.2f outside the contract band "
                              "[%.2f, %.2f]" % (difficulty_center, low, high))
        size_low, size_high = self.dataset_size_range
        if not (size_low <= int(dataset_size) <= size_high):
            violations.append("dataset size %d outside the contract range "
                              "[%d, %d]" % (dataset_size, size_low, size_high))

        frozen = dict(self.structural_training_config)
        for name, value in frozen.items():
            actual = structural_config.get(name)
            if isinstance(value, (list, tuple)):
                same = sorted(map(str, value)) == sorted(map(str, actual or []))
            elif isinstance(value, float) or isinstance(actual, float):
                same = actual is not None and abs(float(value)
                                                  - float(actual)) < 1e-9
            else:
                same = value == actual
            if not same:
                violations.append("structural %s: contract %r, round %r"
                                  % (name, value, actual))

        if violations:
            raise HypothesisContractViolation(
                "%s: this round does not test the candidate's hypothesis (%s). "
                "A confirmation may change the seed, the phrasings and the "
                "individual examples -- nothing else without a new human "
                "decision." % (HypothesisContractViolation.code,
                               "; ".join(violations)))
        return {"ok": True, "hypothesis_id": self.hypothesis_id,
                "checked": list(FROZEN_FIELDS),
                "allowed_changes": list(self.allowed_replication_changes)}

    def as_dict(self) -> Dict[str, Any]:
        return {
            "hypothesis_id": self.hypothesis_id,
            "target_skill": self.target_skill,
            "failure_category": self.failure_category,
            "teaching_strategy": self.teaching_strategy,
            "allowed_example_types": list(self.allowed_example_types),
            "difficulty_range": list(self.difficulty_range),
            "dataset_size_range": list(self.dataset_size_range),
            "structural_training_config": dict(self.structural_training_config),
            "primary_success_definition": self.primary_success_definition,
            "allowed_replication_changes": list(self.allowed_replication_changes),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "HypothesisContract":
        return cls(
            hypothesis_id=str(payload.get("hypothesis_id") or ""),
            target_skill=str(payload.get("target_skill") or ""),
            failure_category=str(payload.get("failure_category") or ""),
            teaching_strategy=str(payload.get("teaching_strategy") or ""),
            allowed_example_types=tuple(payload.get("allowed_example_types") or ()),
            difficulty_range=tuple(payload.get("difficulty_range")
                                   or (1.0, 4.0))[:2],
            dataset_size_range=tuple(payload.get("dataset_size_range")
                                     or (8, 60))[:2],
            structural_training_config=dict(
                payload.get("structural_training_config") or {}),
            primary_success_definition=str(
                payload.get("primary_success_definition")
                or "item_solved pass rate on the target slice"),
            allowed_replication_changes=tuple(
                payload.get("allowed_replication_changes")
                or REPLICATION_CHANGES))
