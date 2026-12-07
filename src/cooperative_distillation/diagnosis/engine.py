"""Diagnosis: what is the student actually bad at?

Order of authority is fixed and matters: **execution first, teacher second.**

1. The sandbox says which items failed, which tests failed inside them, and
   which exception escaped.  That is ground truth.
2. Those failures are turned into feature vectors and clustered
   (:mod:`..algorithms.clustering`), then ranked by an optimistic failure rate
   times severity times novelty.  This produces a shortlist with evidence
   attached, entirely without a language model.
3. Only then is a teacher asked to interpret the shortlist and name a
   mechanism.  Its answer is checked against the clusters: a claimed weakness
   whose failure category does not appear in the measured failures is dropped
   and recorded as unsupported.
4. The teacher's own verdicts are scored against execution
   (:func:`..algorithms.quality.judge_calibration`), producing a weight that
   decides how much its interpretation counts in later rounds.

The result is that a teacher can shape *how* the weakness is described, and
never *whether* it exists.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence

from ..algorithms.clustering import (FailureCluster, FailureRecord, cluster_failures,
                                     rank_clusters)
from ..algorithms.quality import CalibrationReport, judge_calibration
from ..evaluation.engine import PoolResult
from ..tasks.model import Task

__all__ = ["Diagnosis", "DiagnosisEngine"]


@dataclass
class Diagnosis:
    clusters: List[FailureCluster]
    findings: List[Dict[str, Any]]
    unsupported_claims: List[Dict[str, Any]]
    primary_cluster: Optional[FailureCluster]
    primary_category: str
    category_scores: Dict[str, float]
    calibration: Optional[CalibrationReport]
    teacher_raw: Optional[Dict[str, Any]]
    teacher_weight: float
    failure_count: int
    total_cases: int

    def as_dict(self) -> Dict[str, Any]:
        return {
            "total_cases": self.total_cases,
            "failure_count": self.failure_count,
            "primary_category": self.primary_category,
            "primary_cluster": (self.primary_cluster.as_dict()
                                if self.primary_cluster else None),
            "clusters": [c.as_dict() for c in self.clusters],
            "findings": self.findings,
            "unsupported_claims": self.unsupported_claims,
            "category_scores": self.category_scores,
            "teacher_calibration": (self.calibration.as_dict()
                                    if self.calibration else None),
            "teacher_weight": round(self.teacher_weight, 4),
            "teacher_raw": self.teacher_raw,
        }

    def evidence_for_prompt(self, limit: int = 5) -> List[Dict[str, Any]]:
        """Cluster summaries that are safe to show a teacher."""
        return [{
            "cluster_id": c.cluster_id,
            "size": c.size,
            "dominant_category": c.dominant_category,
            "mean_severity": round(c.mean_severity, 2),
            "mean_difficulty": round(c.mean_difficulty, 2),
            "exception_types": c.exception_types,
            "priority": round(c.priority, 4),
            "evidence": c.evidence(),
            "members": c.members[:6],
        } for c in self.clusters[:limit]]


class DiagnosisEngine:
    def __init__(self, *, distance_threshold: float = 0.55,
                 severity_by_category: Optional[Mapping[str, int]] = None):
        self.distance_threshold = float(distance_threshold)
        self.severity_by_category = dict(severity_by_category or {})

    # ------------------------------------------------------------- execution
    def failures_from(self, result: PoolResult, tasks: Mapping[str, Task],
                      *, seed: Optional[int] = None) -> List[FailureRecord]:
        seeds = sorted(result.per_seed)
        chosen = seed if seed is not None else (seeds[0] if seeds else 0)
        records: List[FailureRecord] = []
        for record in result.records:
            if record.seed != chosen or record.passed:
                continue
            task = tasks.get(record.task_id)
            if task is None:
                continue
            severity = self.severity_by_category.get(
                task.failure_category, min(3, max(1, task.difficulty)))
            records.append(FailureRecord(
                case_id=record.task_id,
                skill=task.skill,
                failure_category=task.failure_category or task.family,
                severity=severity,
                exception_type=(record.exception_types[0]
                                if record.exception_types else ""),
                failed_tests=record.failed_tests,
                student_code=record.code,
                reference_code=task.reference_solution,
                difficulty=task.difficulty,
            ))
        return records

    # -------------------------------------------------------------- diagnose
    def diagnose(
        self,
        result: PoolResult,
        tasks: Mapping[str, Task],
        *,
        round_index: int = 1,
        coverage: Optional[Mapping[str, float]] = None,
        saturation: Optional[Mapping[str, float]] = None,
        last_seen_round: Optional[Mapping[str, int]] = None,
        teacher_response: Optional[Mapping[str, Any]] = None,
        teacher_case_verdicts: Optional[Mapping[str, bool]] = None,
    ) -> Diagnosis:
        records = self.failures_from(result, tasks)
        clusters = cluster_failures(records, distance_threshold=self.distance_threshold)
        clusters = rank_clusters(clusters, total_cases=len(result.task_ids),
                                 coverage=coverage, saturation=saturation,
                                 last_seen_round=last_seen_round,
                                 current_round=round_index)
        measured_categories = {c.dominant_category for c in clusters}
        for c in clusters:
            measured_categories.update(c.categories)

        findings: List[Dict[str, Any]] = []
        unsupported: List[Dict[str, Any]] = []
        raw = dict(teacher_response or {})
        for finding in (raw.get("findings") or []):
            category = str(finding.get("failure_category") or "")
            evidence = list(finding.get("evidence") or [])
            if not evidence:
                unsupported.append({"finding": finding,
                                    "reason": "no evidence cited"})
                continue
            if category and category not in measured_categories:
                unsupported.append({
                    "finding": finding,
                    "reason": ("claimed category %r does not occur in the measured "
                               "failures" % category)})
                continue
            case_id = str(finding.get("case_id") or "")
            if case_id and case_id not in {r.case_id for r in records}:
                unsupported.append({
                    "finding": finding,
                    "reason": "cited case %r did not fail in this run" % case_id})
                continue
            findings.append(dict(finding))

        calibration: Optional[CalibrationReport] = None
        weight = 0.0
        if teacher_case_verdicts:
            truth: Dict[str, bool] = {}
            for record in result.records:
                if record.seed == min(result.per_seed):
                    truth[record.task_id] = record.passed
            shared = [tid for tid in teacher_case_verdicts if tid in truth]
            if shared:
                calibration = judge_calibration(
                    [bool(teacher_case_verdicts[tid]) for tid in shared],
                    [truth[tid] for tid in shared])
                weight = calibration.weight

        primary = clusters[0] if clusters else None
        primary_category = ""
        if findings and primary is not None:
            claimed = str(findings[0].get("failure_category") or "")
            primary_category = claimed if claimed in measured_categories \
                else primary.dominant_category
        elif primary is not None:
            primary_category = primary.dominant_category

        return Diagnosis(
            clusters=clusters,
            findings=findings,
            unsupported_claims=unsupported,
            primary_cluster=primary,
            primary_category=primary_category,
            category_scores=result.category_scores(tasks),
            calibration=calibration,
            teacher_raw=raw or None,
            teacher_weight=weight,
            failure_count=len(records),
            total_cases=len(result.task_ids),
        )
