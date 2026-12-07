"""The gate between the teachers and the optimiser.

Section 7.5 lists eight conditions a micro-dataset must satisfy before it is
trained on.  This module is the executable form of that list, and it is the
component the whole design leans on: the teachers are allowed to be wrong,
because nothing they produce reaches the optimiser without passing here.

Checks, in the order they run:

1.  **Schema** -- every example has the required fields with the right types.
2.  **Syntax** -- every target answer parses as Python.
3.  **Execution** -- if the example names an entry point, the target answer is
    executed against the example's own self-test in the sandbox.  An answer that
    cannot satisfy its own stated behaviour is not a teaching example.
4.  **Length** -- instruction plus answer within the configured budget, so a
    single essay cannot dominate a 40-example run.
5.  **Duplicates and diversity** -- exact, structural and near-duplicate
    detection; largest-cluster share and effective sample size.
6.  **Difficulty spread** -- at least the configured number of distinct levels.
7.  **Hypothesis fit** -- examples must carry the round's target skill.
8.  **Contamination** -- nothing that overlaps the protected pools.

Failing examples are *dropped with a reason* rather than silently patched, and
if too few survive the round is blocked instead of trained on a thin set.
"""

from __future__ import annotations

import ast
import json
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from ..algorithms.contamination import ContaminationChecker, ContaminationReport
from ..algorithms.dedup import DiversityReport, diversity_report
from ..algorithms.fingerprint import signature_of
from ..jsonschema_lite import validate_lite
from .quality import MINIMUM_CHECKS, augment_self_tests
from ..sandbox.runner import SandboxRunner

__all__ = ["ExampleVerdict", "ValidationReport", "DatasetValidator", "EXAMPLE_SCHEMA"]

EXAMPLE_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": ["example_id", "instruction", "target_answer", "skill",
                 "difficulty", "example_type", "teaching_reason", "source_teacher",
                 "review_status"],
    "properties": {
        "example_id": {"type": "string", "minLength": 1},
        "instruction": {"type": "string", "minLength": 8},
        "input": {"type": "string"},
        "target_answer": {"type": "string", "minLength": 1},
        "skill": {"type": "string", "minLength": 1},
        "difficulty": {"type": "integer", "minimum": 1, "maximum": 5},
        "example_type": {"type": "string", "enum": [
            "direct_solution", "error_correction", "counterexample", "comparison",
            "edge_case", "transfer", "minimal_variation", "combination"]},
        "teaching_reason": {"type": "string", "minLength": 4},
        "source_teacher": {"type": "string", "minLength": 1},
        "review_status": {"type": "string"},
        "review_notes": {"type": "string"},
        "entry_point": {"type": "string"},
        "self_test": {"type": "object"},
    },
}


@dataclass
class ExampleVerdict:
    example_id: str
    accepted: bool
    reasons: List[str] = field(default_factory=list)
    checks: Dict[str, bool] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return {"example_id": self.example_id, "accepted": self.accepted,
                "reasons": self.reasons, "checks": self.checks}


@dataclass
class ValidationReport:
    accepted: List[Dict[str, Any]]
    rejected: List[ExampleVerdict]
    verdicts: List[ExampleVerdict]
    diversity: Optional[DiversityReport]
    contamination: Optional[ContaminationReport]
    difficulty_levels: Dict[str, int]
    type_counts: Dict[str, int]
    blocked: bool
    block_reasons: List[str]
    stats: Dict[str, Any]
    #: True only when contamination itself blocked the round (verbatim copy or
    #: systemic overlap).  Individual dropped examples do not set this: they were
    #: removed, so the trained set is clean.
    contamination_blocking: bool = False

    @property
    def passed(self) -> bool:
        return not self.blocked

    def as_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "blocked": self.blocked,
            "block_reasons": self.block_reasons,
            "accepted_count": len(self.accepted),
            "rejected_count": len(self.rejected),
            "rejected": [v.as_dict() for v in self.rejected],
            "difficulty_levels": self.difficulty_levels,
            "type_counts": self.type_counts,
            "contamination_blocking": self.contamination_blocking,
            "diversity": self.diversity.as_dict() if self.diversity else None,
            "contamination": self.contamination.as_dict() if self.contamination else None,
            "stats": self.stats,
        }


class DatasetValidator:
    def __init__(
        self,
        *,
        runner: Optional[SandboxRunner] = None,
        contamination: Optional[ContaminationChecker] = None,
        max_chars: int = 4000,
        min_accepted: int = 16,
        max_cluster_share: float = 0.25,
        near_duplicate_threshold: float = 0.80,
        max_mean_similarity: float = 0.45,
        min_distinct_difficulties: int = 2,
        require_execution: bool = True,
        require_check_suite: bool = False,
        target_skill: str = "",
        contamination_block_share: float = 0.25,
    ) -> None:
        self.runner = runner or SandboxRunner(timeout_seconds=8.0)
        self.contamination = contamination
        self.max_chars = int(max_chars)
        self.min_accepted = int(min_accepted)
        self.max_cluster_share = float(max_cluster_share)
        self.near_duplicate_threshold = float(near_duplicate_threshold)
        self.max_mean_similarity = float(max_mean_similarity)
        self.min_distinct_difficulties = int(min_distinct_difficulties)
        self.require_execution = bool(require_execution)
        #: for the first real run: an accepted example needs several independent
        #: checks, not one.  Off in simulation, where the point is the pipeline.
        self.require_check_suite = bool(require_check_suite)
        self.target_skill = target_skill
        self.contamination_block_share = float(contamination_block_share)

    # ------------------------------------------------------------- per example
    def _check_one(self, example: Mapping[str, Any]) -> ExampleVerdict:
        eid = str(example.get("example_id") or "?")
        verdict = ExampleVerdict(example_id=eid, accepted=True)

        errors = validate_lite(dict(example), EXAMPLE_SCHEMA)
        verdict.checks["schema"] = not errors
        if errors:
            verdict.accepted = False
            verdict.reasons.append("schema: %s" % "; ".join(errors[:3]))
            return verdict

        answer = str(example.get("target_answer") or "")
        parses = True
        try:
            ast.parse(answer)
        except (SyntaxError, ValueError) as exc:
            parses = False
            verdict.reasons.append("target answer does not parse: %s" % exc)
        verdict.checks["syntax"] = parses
        if not parses:
            verdict.accepted = False
            return verdict

        length = len(str(example.get("instruction") or "")) + len(answer) \
            + len(str(example.get("input") or ""))
        verdict.checks["length"] = length <= self.max_chars
        if length > self.max_chars:
            verdict.accepted = False
            verdict.reasons.append("example is %d characters, limit is %d"
                                   % (length, self.max_chars))
            return verdict

        entry = str(example.get("entry_point") or "")
        self_test = example.get("self_test")
        if self.require_execution and entry:
            defines = any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                          and node.name == entry
                          for node in ast.walk(ast.parse(answer)))
            verdict.checks["defines_entry_point"] = defines
            if not defines:
                verdict.accepted = False
                verdict.reasons.append("target answer does not define %r" % entry)
                return verdict
            tests: List[Dict[str, Any]] = []
            if isinstance(self_test, Mapping) and self_test:
                # one self-test is a thin claim; derive edge, error and
                # variation checks from the reference so a wrong answer has to
                # be wrong several independent ways at once
                suite = augment_self_tests(example)
                tests = suite["tests"]
                verdict.checks["independent_checks"] = len(tests)
                verdict.checks["check_suite_sufficient"] = suite["sufficient"]
                if self.require_check_suite and suite["unhandled_errors"]:
                    verdict.accepted = False
                    verdict.checks["execution"] = False
                    verdict.reasons.append(
                        "the target answer itself raises on the error probe "
                        "(%s) -- a wrong label for an exception-handling "
                        "example, however many designer checks it passes"
                        % suite["unhandled_errors"][0]["raises"])
                    return verdict
                if self.require_check_suite and not suite["sufficient"]:
                    verdict.accepted = False
                    verdict.reasons.append(
                        "only %d independent check(s); a real run requires at "
                        "least %d (normal, edge/error, variation)"
                        % (len(tests), MINIMUM_CHECKS))
                    return verdict
            if tests:
                result = self.runner.run(answer, entry, tests)
                verdict.checks["execution"] = result.all_passed
                if not result.all_passed:
                    verdict.accepted = False
                    verdict.reasons.append(
                        "target answer fails its checks (%s)"
                        % (result.error or "; ".join(
                            o.detail for o in result.outcomes if not o.passed))[:200])
                    return verdict
            else:
                # no self-test: at least prove the module imports and the entry
                # point is callable
                result = self.runner.run(answer, entry, [{"id": "smoke",
                                                          "args": [], "check": "True"}])
                verdict.checks["imports"] = result.status != "error"
                if result.status == "error" and "is not defined" not in result.error:
                    verdict.accepted = False
                    verdict.reasons.append("target answer does not import: %s"
                                           % result.error[:200])
                    return verdict

        if self.target_skill and str(example.get("skill")) != self.target_skill:
            verdict.accepted = False
            verdict.checks["skill_matches_round"] = False
            verdict.reasons.append("skill %r does not match the round target %r"
                                   % (example.get("skill"), self.target_skill))
            return verdict
        verdict.checks["skill_matches_round"] = True

        status = str(example.get("review_status") or "").lower()
        reviewed = status in ("accepted", "revised", "accept", "corrected",
                             "added_by_reviewer_request")
        verdict.checks["reviewed"] = reviewed
        if not reviewed:
            verdict.accepted = False
            verdict.reasons.append("review status %r: the critic has neither accepted "
                                   "nor revised this example" % status)
        return verdict

    # -------------------------------------------------------------- full pass
    def validate(self, examples: Sequence[Mapping[str, Any]], *,
                 require_review: bool = True) -> ValidationReport:
        verdicts: List[ExampleVerdict] = []
        for example in examples:
            verdict = self._check_one(example)
            if not require_review and verdict.checks.get("reviewed") is False:
                # single-teacher arm: no critic exists, so review status is moot
                verdict.accepted = all(v for k, v in verdict.checks.items()
                                       if k != "reviewed")
                verdict.reasons = [r for r in verdict.reasons
                                   if "review status" not in r]
            verdicts.append(verdict)

        surviving = [dict(e) for e, v in zip(examples, verdicts) if v.accepted]

        signatures = [signature_of(str(e.get("example_id")),
                                   "%s\n%s" % (e.get("instruction") or "",
                                               e.get("input") or ""),
                                   str(e.get("target_answer") or ""))
                      for e in surviving]
        diversity = diversity_report(
            signatures, threshold=self.near_duplicate_threshold,
            max_cluster_share=self.max_cluster_share,
            max_mean_similarity=self.max_mean_similarity,
            min_effective_size=max(8, self.min_accepted // 2)) if signatures else None

        # drop all but the first member of each near-duplicate cluster
        dropped_dupes: List[str] = []
        if diversity is not None:
            keep = {s.key for s in signatures}
            for cluster in diversity.clusters:
                for member in cluster.members[1:]:
                    keep.discard(member)
                    dropped_dupes.append(member)
            if dropped_dupes:
                for verdict in verdicts:
                    if verdict.example_id in dropped_dupes:
                        verdict.accepted = False
                        verdict.reasons.append("near-duplicate of another example in "
                                               "this dataset")
                surviving = [e for e in surviving
                             if str(e.get("example_id")) in keep]
                signatures = [s for s in signatures if s.key in keep]

        contamination: Optional[ContaminationReport] = None
        if self.contamination is not None and surviving:
            contamination = self.contamination.check(
                [(str(e.get("example_id")),
                  "%s\n%s" % (e.get("instruction") or "", e.get("input") or ""),
                  str(e.get("target_answer") or "")) for e in surviving])
            if contamination.blocked_keys:
                blocked = set(contamination.blocked_keys)
                for verdict in verdicts:
                    if verdict.example_id in blocked:
                        verdict.accepted = False
                        verdict.reasons.append("overlaps a protected evaluation item")
                surviving = [e for e in surviving
                             if str(e.get("example_id")) not in blocked]

        difficulty_levels: Dict[str, int] = {}
        type_counts: Dict[str, int] = {}
        for example in surviving:
            key = str(example.get("difficulty"))
            difficulty_levels[key] = difficulty_levels.get(key, 0) + 1
            kind = str(example.get("example_type"))
            type_counts[kind] = type_counts.get(kind, 0) + 1

        block_reasons: List[str] = []
        contamination_blocking = False
        if len(surviving) < self.min_accepted:
            block_reasons.append("only %d valid examples, minimum is %d"
                                 % (len(surviving), self.min_accepted))
        if len(difficulty_levels) < self.min_distinct_difficulties:
            block_reasons.append("examples cover %d difficulty level(s), minimum is %d"
                                 % (len(difficulty_levels),
                                    self.min_distinct_difficulties))
        if contamination is not None and not contamination.clean:
            # A single structurally identical example is dropped and recorded --
            # a teacher that never saw the pool can still land on the canonical
            # fix.  The round is only blocked when the overlap is systemic (a
            # sign the pool is in fact visible) or verbatim (a sign it was
            # copied).
            share = (len(contamination.blocked_keys) / float(len(examples))
                     if examples else 0.0)
            verbatim = [h for h in contamination.hits
                        if h.blocking and h.detector == "exact"]
            if verbatim:
                contamination_blocking = True
                block_reasons.append(
                    "%d example(s) are verbatim copies of protected items (%s)"
                    % (len(verbatim), ", ".join(h.protected_key for h in verbatim[:3])))
            elif share > self.contamination_block_share:
                contamination_blocking = True
                block_reasons.append(
                    "%.0f%% of the submitted examples overlap the protected pools, "
                    "above the %.0f%% ceiling: the pool separation itself is suspect"
                    % (100.0 * share, 100.0 * self.contamination_block_share))
        if diversity is not None:
            recomputed = diversity_report(
                signatures, threshold=self.near_duplicate_threshold,
                max_cluster_share=self.max_cluster_share,
                max_mean_similarity=self.max_mean_similarity,
                min_effective_size=max(8, self.min_accepted // 2)) if signatures else None
            if recomputed is not None:
                diversity = recomputed
                if not recomputed.passed:
                    block_reasons.extend(recomputed.violations)

        rejected = [v for v in verdicts if not v.accepted]
        return ValidationReport(
            accepted=surviving,
            rejected=rejected,
            verdicts=verdicts,
            diversity=diversity,
            contamination=contamination,
            difficulty_levels=dict(sorted(difficulty_levels.items())),
            type_counts=dict(sorted(type_counts.items())),
            blocked=bool(block_reasons),
            block_reasons=block_reasons,
            contamination_blocking=contamination_blocking,
            stats={
                "submitted": len(examples),
                "schema_failures": sum(1 for v in verdicts
                                       if v.checks.get("schema") is False),
                "syntax_failures": sum(1 for v in verdicts
                                       if v.checks.get("syntax") is False),
                "execution_failures": sum(1 for v in verdicts
                                          if v.checks.get("execution") is False),
                "unreviewed": sum(1 for v in verdicts
                                  if v.checks.get("reviewed") is False),
                "near_duplicates_dropped": len(dropped_dupes),
                "contaminated_dropped": len(contamination.blocked_keys)
                if contamination else 0,
                "acceptance_rate": round(len(surviving) / len(examples), 4)
                if examples else 0.0,
            },
        )
