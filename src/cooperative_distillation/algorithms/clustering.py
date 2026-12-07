"""Failure clustering and target selection.

Step 3 of the micro-cycle asks a teacher to name *the* primary weakness.  Left
to a language model that question is answered by whatever failure it read last.
This module answers it from the data first, and hands the teacher a ranked,
evidence-backed shortlist instead of a blank page.

Clustering.  Each failure becomes a sparse feature vector built from the
categorised failure class, the raised exception type, which tests failed, and
the AST node profile difference between the student's answer and the reference
solution.  Average-linkage agglomerative clustering on cosine distance, cut at
a fixed threshold.  Agglomerative rather than k-means because the number of
distinct failure modes is exactly what we do not know in advance.

Ranking.  Clusters are scored with an upper-confidence-bound flavour:

    priority = wilson_upper(failure_rate) * severity * (1 - coverage)
               * recency * (1 - saturation)

``wilson_upper`` instead of the raw rate so a cluster seen twice out of three
attempts is not treated as a certainty; ``coverage`` and ``saturation`` come
from the learning history so the loop stops re-teaching what it already taught
and what has stopped responding.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .fingerprint import node_profile
from .stats import wilson_interval

__all__ = ["FailureRecord", "FailureCluster", "cluster_failures", "rank_clusters"]


@dataclass
class FailureRecord:
    case_id: str
    skill: str
    failure_category: str
    severity: int = 2
    exception_type: str = ""
    failed_tests: Sequence[str] = ()
    student_code: str = ""
    reference_code: str = ""
    difficulty: int = 2
    round_seen: int = 0

    def features(self) -> Dict[str, float]:
        f: Dict[str, float] = {
            "cat:" + (self.failure_category or "unknown"): 2.0,
            "skill:" + (self.skill or "unknown"): 1.0,
        }
        if self.exception_type:
            f["exc:" + self.exception_type] = 1.5
        for t in self.failed_tests:
            f["test:" + str(t)] = 0.7
        prof_s = node_profile(self.student_code)
        prof_r = node_profile(self.reference_code)
        keys = set(prof_s) | set(prof_r)
        for k in keys:
            diff = prof_s.get(k, 0) - prof_r.get(k, 0)
            if diff:
                f["ast:" + k] = 0.6 * (1.0 if diff > 0 else -1.0) * min(3.0, abs(diff)) / 3.0
        return f


def _cosine(a: Mapping[str, float], b: Mapping[str, float]) -> float:
    if not a or not b:
        return 0.0
    keys = set(a) & set(b)
    dot = math.fsum(a[k] * b[k] for k in keys)
    na = math.sqrt(math.fsum(v * v for v in a.values()))
    nb = math.sqrt(math.fsum(v * v for v in b.values()))
    if na <= 0 or nb <= 0:
        return 0.0
    return dot / (na * nb)


@dataclass
class FailureCluster:
    cluster_id: str
    members: List[str]
    skill: str
    dominant_category: str
    categories: Dict[str, int]
    mean_severity: float
    mean_difficulty: float
    exception_types: Dict[str, int]
    size: int
    representative: str
    priority: float = 0.0
    priority_parts: Dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, object]:
        return {
            "cluster_id": self.cluster_id,
            "size": self.size,
            "skill": self.skill,
            "dominant_category": self.dominant_category,
            "categories": self.categories,
            "exception_types": self.exception_types,
            "mean_severity": round(self.mean_severity, 3),
            "mean_difficulty": round(self.mean_difficulty, 3),
            "representative": self.representative,
            "members": self.members,
            "priority": round(self.priority, 5),
            "priority_parts": {k: round(v, 4) for k, v in self.priority_parts.items()},
        }

    def evidence(self, limit: int = 3) -> List[str]:
        out = ["%d failing case(s), dominant class '%s'" % (self.size, self.dominant_category)]
        if self.exception_types:
            top = sorted(self.exception_types.items(), key=lambda kv: -kv[1])[:2]
            out.append("exceptions observed: " + ", ".join("%s x%d" % (k, v) for k, v in top))
        out.append("mean severity %.1f at mean difficulty %.1f"
                   % (self.mean_severity, self.mean_difficulty))
        return out[:limit]


def cluster_failures(records: Sequence[FailureRecord], *, distance_threshold: float = 0.55
                     ) -> List[FailureCluster]:
    """Average-linkage agglomerative clustering on cosine distance."""
    n = len(records)
    if n == 0:
        return []
    feats = [r.features() for r in records]
    dist = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            d = 1.0 - _cosine(feats[i], feats[j])
            dist[i][j] = dist[j][i] = d

    clusters: List[List[int]] = [[i] for i in range(n)]
    while len(clusters) > 1:
        best = (None, None, 1e18)
        for a in range(len(clusters)):
            for b in range(a + 1, len(clusters)):
                pairs = [(i, j) for i in clusters[a] for j in clusters[b]]
                avg = math.fsum(dist[i][j] for i, j in pairs) / len(pairs)
                if avg < best[2]:
                    best = (a, b, avg)
        if best[0] is None or best[2] > distance_threshold:
            break
        a, b, _ = best
        clusters[a] = clusters[a] + clusters[b]
        clusters.pop(b)

    out: List[FailureCluster] = []
    clusters.sort(key=lambda members: (-len(members), min(members)))
    for idx, members in enumerate(clusters):
        cats: Dict[str, int] = {}
        excs: Dict[str, int] = {}
        skills: Dict[str, int] = {}
        for m in members:
            r = records[m]
            cats[r.failure_category] = cats.get(r.failure_category, 0) + 1
            skills[r.skill] = skills.get(r.skill, 0) + 1
            if r.exception_type:
                excs[r.exception_type] = excs.get(r.exception_type, 0) + 1
        dominant = max(cats.items(), key=lambda kv: (kv[1], kv[0]))[0] if cats else "unknown"
        skill = max(skills.items(), key=lambda kv: (kv[1], kv[0]))[0] if skills else "unknown"
        out.append(FailureCluster(
            cluster_id="FC-%03d" % (idx + 1),
            members=[records[m].case_id for m in sorted(members)],
            skill=skill,
            dominant_category=dominant,
            categories=dict(sorted(cats.items())),
            mean_severity=math.fsum(records[m].severity for m in members) / len(members),
            mean_difficulty=math.fsum(records[m].difficulty for m in members) / len(members),
            exception_types=dict(sorted(excs.items())),
            size=len(members),
            representative=records[sorted(members)[0]].case_id,
        ))
    return out


def rank_clusters(
    clusters: Sequence[FailureCluster],
    *,
    total_cases: int,
    coverage: Optional[Mapping[str, float]] = None,
    saturation: Optional[Mapping[str, float]] = None,
    last_seen_round: Optional[Mapping[str, int]] = None,
    current_round: int = 1,
    recency_halflife: float = 3.0,
    confidence: float = 0.90,
) -> List[FailureCluster]:
    """Score clusters by optimistic failure rate x severity x novelty."""
    coverage = dict(coverage or {})
    saturation = dict(saturation or {})
    last_seen = dict(last_seen_round or {})
    scored: List[FailureCluster] = []
    for c in clusters:
        _, upper = wilson_interval(c.size, max(1, total_cases), confidence)
        sev = min(1.0, c.mean_severity / 3.0)
        cov = min(1.0, max(0.0, float(coverage.get(c.dominant_category,
                                                   coverage.get(c.skill, 0.0)))))
        sat = min(1.0, max(0.0, float(saturation.get(c.dominant_category,
                                                     saturation.get(c.skill, 0.0)))))
        age = max(0, current_round - int(last_seen.get(c.dominant_category, current_round)))
        recency = 0.5 ** (age / max(0.5, recency_halflife))
        priority = upper * sev * (1.0 - cov) * (1.0 - sat) * recency
        c.priority = priority
        c.priority_parts = {
            "failure_rate_upper": upper,
            "severity": sev,
            "novelty": 1.0 - cov,
            "unsaturated": 1.0 - sat,
            "recency": recency,
        }
        scored.append(c)
    scored.sort(key=lambda c: (-c.priority, c.cluster_id))
    return scored
