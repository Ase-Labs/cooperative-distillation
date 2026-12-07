"""Near-duplicate detection and dataset diversity.

The failure mode this guards against is the most common one in synthetic data
generation: ask a model for forty examples of one idea and it will hand back
four ideas in ten wordings each.  Training on that produces a loss curve that
looks excellent and a model that learned one thing by heart.

Two levels:

* :func:`find_duplicate_clusters` -- banded LSH over MinHash signatures plus
  exact and structural equality, union-find to merge, so cost is roughly
  linear rather than quadratic in the dataset size.
* :func:`diversity_report` -- the aggregate numbers the validator gates on:
  mean pairwise distance, largest cluster share, effective sample size.

``effective_size`` is the number the round report should quote instead of the
raw example count: 48 examples in 6 clusters do not teach 48 things.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .fingerprint import Signature, jaccard_from_minhash, signature_of

__all__ = ["DuplicateCluster", "DiversityReport", "find_duplicate_clusters",
           "diversity_report", "greedy_deduplicate"]


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, a: int) -> int:
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


@dataclass
class DuplicateCluster:
    members: List[str]
    representative: str
    max_similarity: float
    reason: str

    def as_dict(self) -> Dict[str, object]:
        return {"members": self.members, "representative": self.representative,
                "max_similarity": round(self.max_similarity, 4), "reason": self.reason}


@dataclass
class DiversityReport:
    count: int
    clusters: List[DuplicateCluster]
    duplicate_pairs: List[Dict[str, object]]
    largest_cluster_share: float
    duplicate_share: float
    mean_pairwise_similarity: float
    effective_size: float
    unique_ast_share: float
    passed: bool
    violations: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, object]:
        return {
            "count": self.count,
            "clusters": [c.as_dict() for c in self.clusters],
            "duplicate_pairs": self.duplicate_pairs[:40],
            "duplicate_pair_count": len(self.duplicate_pairs),
            "largest_cluster_share": round(self.largest_cluster_share, 4),
            "duplicate_share": round(self.duplicate_share, 4),
            "mean_pairwise_similarity": round(self.mean_pairwise_similarity, 4),
            "effective_size": round(self.effective_size, 2),
            "unique_ast_share": round(self.unique_ast_share, 4),
            "passed": self.passed,
            "violations": self.violations,
        }


def _bands(sig: Sequence[int], bands: int, rows: int) -> List[Tuple[int, Tuple[int, ...]]]:
    out: List[Tuple[int, Tuple[int, ...]]] = []
    for b in range(bands):
        chunk = tuple(sig[b * rows:(b + 1) * rows])
        if chunk:
            out.append((b, chunk))
    return out


def find_duplicate_clusters(
    signatures: Sequence[Signature],
    *,
    threshold: float = 0.80,
    bands: int = 16,
) -> Tuple[List[DuplicateCluster], List[Dict[str, object]]]:
    """Cluster near-duplicates.  Returns ``(clusters, pairs)``.

    Only clusters with more than one member are returned.
    """
    n = len(signatures)
    if n < 2:
        return [], []
    perms = len(signatures[0].minhash)
    rows = max(1, perms // max(1, bands))
    buckets: Dict[Tuple[int, Tuple[int, ...]], List[int]] = {}
    for idx, sig in enumerate(signatures):
        for band in _bands(sig.minhash, bands, rows):
            buckets.setdefault(band, []).append(idx)

    candidates: Set[Tuple[int, int]] = set()
    for members in buckets.values():
        if len(members) < 2 or len(members) > 64:
            continue
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                candidates.add((members[i], members[j]))
    # exact and structural equality never rely on LSH
    by_exact: Dict[str, List[int]] = {}
    by_ast: Dict[str, List[int]] = {}
    for idx, sig in enumerate(signatures):
        by_exact.setdefault(sig.exact_hash, []).append(idx)
        if sig.ast_hash:
            by_ast.setdefault(sig.ast_hash, []).append(idx)
    for group in list(by_exact.values()) + list(by_ast.values()):
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                candidates.add((group[i], group[j]))

    uf = _UnionFind(n)
    pairs: List[Dict[str, object]] = []
    for i, j in sorted(candidates):
        score = signatures[i].score(signatures[j])
        if score >= threshold:
            sim = signatures[i].similarity(signatures[j])
            reason = ("exact" if sim["exact_identical"] else
                      "ast" if sim["ast_identical"] else "surface")
            pairs.append({"a": signatures[i].key, "b": signatures[j].key,
                          "similarity": round(score, 4), "reason": reason})
            uf.union(i, j)

    groups: Dict[int, List[int]] = {}
    for idx in range(n):
        groups.setdefault(uf.find(idx), []).append(idx)

    clusters: List[DuplicateCluster] = []
    for root, members in groups.items():
        if len(members) < 2:
            continue
        worst = 0.0
        reason = "surface"
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                s = signatures[members[i]].score(signatures[members[j]])
                if s > worst:
                    worst = s
                    sim = signatures[members[i]].similarity(signatures[members[j]])
                    reason = ("exact" if sim["exact_identical"] else
                              "ast" if sim["ast_identical"] else "surface")
        clusters.append(DuplicateCluster(
            members=[signatures[m].key for m in sorted(members)],
            representative=signatures[sorted(members)[0]].key,
            max_similarity=worst,
            reason=reason,
        ))
    clusters.sort(key=lambda c: (-len(c.members), c.representative))
    return clusters, pairs


def _mean_pairwise(signatures: Sequence[Signature], sample_cap: int = 120) -> float:
    n = len(signatures)
    if n < 2:
        return 0.0
    idx = list(range(n))
    if n > sample_cap:
        step = n / float(sample_cap)
        idx = [int(i * step) for i in range(sample_cap)]
    total = 0.0
    count = 0
    for a in range(len(idx)):
        for b in range(a + 1, len(idx)):
            total += jaccard_from_minhash(signatures[idx[a]].minhash,
                                          signatures[idx[b]].minhash)
            count += 1
    return total / count if count else 0.0


def diversity_report(
    signatures: Sequence[Signature],
    *,
    threshold: float = 0.80,
    max_cluster_share: float = 0.25,
    max_mean_similarity: float = 0.45,
    min_effective_size: int = 12,
) -> DiversityReport:
    n = len(signatures)
    clusters, pairs = find_duplicate_clusters(signatures, threshold=threshold)
    in_clusters = sum(len(c.members) for c in clusters)
    largest = max((len(c.members) for c in clusters), default=0)
    mean_sim = _mean_pairwise(signatures)
    # effective size: every duplicate cluster collapses to one item
    effective = float(n - (in_clusters - len(clusters))) if n else 0.0
    ast_hashes = {s.ast_hash for s in signatures if s.ast_hash}
    with_ast = sum(1 for s in signatures if s.ast_hash)
    unique_ast = (len(ast_hashes) / float(with_ast)) if with_ast else 1.0

    violations: List[str] = []
    if n and largest / float(n) > max_cluster_share:
        violations.append("largest duplicate cluster covers %.0f%% of the dataset "
                          "(limit %.0f%%)" % (100.0 * largest / n,
                                              100.0 * max_cluster_share))
    if mean_sim > max_mean_similarity:
        violations.append("mean pairwise similarity %.2f above limit %.2f"
                          % (mean_sim, max_mean_similarity))
    if effective < min_effective_size:
        violations.append("effective sample size %.0f below minimum %d"
                          % (effective, min_effective_size))
    exact = [p for p in pairs if p["reason"] == "exact"]
    if exact:
        violations.append("%d exact duplicate pairs present" % len(exact))

    return DiversityReport(
        count=n,
        clusters=clusters,
        duplicate_pairs=pairs,
        largest_cluster_share=(largest / float(n)) if n else 0.0,
        duplicate_share=((in_clusters - len(clusters)) / float(n)) if n else 0.0,
        mean_pairwise_similarity=mean_sim,
        effective_size=effective,
        unique_ast_share=unique_ast,
        passed=not violations,
        violations=violations,
    )


def greedy_deduplicate(signatures: Sequence[Signature], *, threshold: float = 0.80
                       ) -> List[str]:
    """Keep the first member of every near-duplicate group, drop the rest."""
    kept: List[int] = []
    for idx in range(len(signatures)):
        if all(signatures[idx].score(signatures[k]) < threshold for k in kept):
            kept.append(idx)
    return [signatures[i].key for i in kept]
