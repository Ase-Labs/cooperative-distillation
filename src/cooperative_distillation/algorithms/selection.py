"""Choosing which examples actually go into the micro-dataset.

The cooperative loop typically produces more accepted candidates than the round
budget allows, and the naive answer -- take the first N -- throws away the one
lever that reliably matters at this dataset size: what the set covers.

The objective is a weighted sum of three monotone submodular terms:

``representativeness``  facility location, sum over all candidates of the
                        similarity to their nearest selected item.  Pushes the
                        selection to cover the candidate space instead of
                        clustering in one corner.
``difficulty coverage`` square-root saturating coverage of the difficulty
                        levels, weighted toward the requested centre band.
``cluster coverage``    square-root saturating coverage of the diagnosed
                        failure clusters, so the set actually addresses the
                        weaknesses that were measured.

Greedy maximisation of a monotone submodular function under a partition
matroid -- here: the per-type quotas from the round configuration -- is a
1/2-approximation, and with a candidate pool of a few hundred items the greedy
pass costs nothing.  Guarantees aside, the practical value is that the
selection is *explainable*: every pick logs its marginal gain.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .fingerprint import Signature, jaccard_from_minhash

__all__ = ["Candidate", "SelectionResult", "select_examples", "curriculum_order",
           "max_min_diversify"]


@dataclass
class Candidate:
    key: str
    bucket: str                       # example type -> partition of the matroid
    difficulty: int
    signature: Signature
    cluster: str = ""
    quality: float = 1.0              # reviewer confidence, in [0, 1]


@dataclass
class SelectionResult:
    selected: List[str]
    per_bucket: Dict[str, int]
    trace: List[Dict[str, object]]
    objective: float
    coverage: Dict[str, object]
    shortfall: Dict[str, int]

    def as_dict(self) -> Dict[str, object]:
        return {
            "selected": self.selected,
            "per_bucket": self.per_bucket,
            "objective": round(self.objective, 4),
            "coverage": self.coverage,
            "shortfall": self.shortfall,
            "trace": self.trace[:80],
        }


def _sim(a: Candidate, b: Candidate) -> float:
    """Conservative similarity: the strongest of the surface and structural signals.

    Raw MinHash alone is blind to "same program, different names", which is the
    dominant redundancy in generated examples, so the selection would happily
    fill a quota with structural clones.
    """
    return a.signature.score(b.signature)


def select_examples(
    candidates: Sequence[Candidate],
    quotas: Mapping[str, int],
    *,
    difficulty_center: float = 2.5,
    difficulty_spread: float = 0.5,
    w_representative: float = 1.0,
    w_difficulty: float = 0.6,
    w_cluster: float = 0.8,
    w_quality: float = 0.3,
    redundancy_penalty: float = 1.2,
) -> SelectionResult:
    """Greedy submodular selection under per-bucket quotas."""
    if not candidates:
        return SelectionResult([], {}, [], 0.0, {}, dict(quotas))

    n = len(candidates)
    remaining = {b: int(q) for b, q in quotas.items()}
    budget = sum(remaining.values())

    sim_cache: List[List[float]] = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            s = _sim(candidates[i], candidates[j])
            sim_cache[i][j] = s
            sim_cache[j][i] = s

    # difficulty desirability: a triangular weight around the requested centre
    half = max(0.5, 1.0 + 2.0 * difficulty_spread)

    def diff_weight(level: int) -> float:
        return max(0.15, 1.0 - abs(level - difficulty_center) / half)

    selected: List[int] = []
    nearest = [0.0] * n                      # best similarity to the selection
    diff_counts: Dict[int, int] = {}
    cluster_counts: Dict[str, int] = {}
    trace: List[Dict[str, object]] = []
    objective = 0.0

    def coverage_term(counts: Mapping[object, int], weights: Optional[Mapping[object, float]] = None
                      ) -> float:
        total = 0.0
        for key, c in counts.items():
            w = 1.0 if weights is None else float(weights.get(key, 1.0))
            total += w * math.sqrt(c)
        return total

    while len(selected) < budget:
        best_idx = -1
        best_gain = -1e18
        best_parts: Dict[str, float] = {}
        for idx, cand in enumerate(candidates):
            if idx in selected:
                continue
            if remaining.get(cand.bucket, 0) <= 0:
                continue
            # facility location marginal gain
            gain_rep = 0.0
            for v in range(n):
                new = max(nearest[v], sim_cache[v][idx] if v != idx else 1.0)
                gain_rep += new - nearest[v]
            # redundancy: how close is this to what we already have
            closest = max((sim_cache[idx][s] for s in selected), default=0.0)
            d_counts = dict(diff_counts)
            before_d = coverage_term(d_counts, {k: diff_weight(k) for k in d_counts})
            d_counts[cand.difficulty] = d_counts.get(cand.difficulty, 0) + 1
            after_d = coverage_term(d_counts, {k: diff_weight(k) for k in d_counts})
            c_counts = dict(cluster_counts)
            before_c = coverage_term(c_counts)
            if cand.cluster:
                c_counts[cand.cluster] = c_counts.get(cand.cluster, 0) + 1
            after_c = coverage_term(c_counts)
            gain = (w_representative * gain_rep
                    + w_difficulty * (after_d - before_d)
                    + w_cluster * (after_c - before_c)
                    + w_quality * cand.quality
                    - redundancy_penalty * closest)
            if gain > best_gain:
                best_gain = gain
                best_idx = idx
                best_parts = {
                    "representativeness": round(gain_rep, 4),
                    "difficulty_coverage": round(after_d - before_d, 4),
                    "cluster_coverage": round(after_c - before_c, 4),
                    "redundancy": round(closest, 4),
                }
        if best_idx < 0:
            break
        cand = candidates[best_idx]
        selected.append(best_idx)
        remaining[cand.bucket] = remaining.get(cand.bucket, 0) - 1
        for v in range(n):
            nearest[v] = max(nearest[v], sim_cache[v][best_idx] if v != best_idx else 1.0)
        diff_counts[cand.difficulty] = diff_counts.get(cand.difficulty, 0) + 1
        if cand.cluster:
            cluster_counts[cand.cluster] = cluster_counts.get(cand.cluster, 0) + 1
        objective += best_gain
        trace.append({"step": len(selected), "key": cand.key, "bucket": cand.bucket,
                      "difficulty": cand.difficulty, "cluster": cand.cluster,
                      "marginal_gain": round(best_gain, 4), **best_parts})

    per_bucket: Dict[str, int] = {}
    for idx in selected:
        b = candidates[idx].bucket
        per_bucket[b] = per_bucket.get(b, 0) + 1
    return SelectionResult(
        selected=[candidates[i].key for i in selected],
        per_bucket=per_bucket,
        trace=trace,
        objective=objective,
        coverage={"difficulty": {str(k): v for k, v in sorted(diff_counts.items())},
                  "clusters": dict(sorted(cluster_counts.items()))},
        shortfall={b: q for b, q in remaining.items() if q > 0},
    )


def max_min_diversify(candidates: Sequence[Candidate], k: int) -> List[str]:
    """Farthest-point traversal: maximise the minimum pairwise distance.

    Alternative to facility location when the goal is explicitly "no two
    examples alike" rather than "cover the space".  Kept because it is the
    right choice when the candidate pool is already known to be redundant.
    """
    if not candidates or k <= 0:
        return []
    chosen = [0]
    while len(chosen) < min(k, len(candidates)):
        best, best_d = -1, -1.0
        for idx in range(len(candidates)):
            if idx in chosen:
                continue
            d = min(1.0 - _sim(candidates[idx], candidates[c]) for c in chosen)
            if d > best_d:
                best_d, best = d, idx
        if best < 0:
            break
        chosen.append(best)
    return [candidates[i].key for i in chosen]


def curriculum_order(items: Sequence[Mapping[str, object]], *,
                     interleave_key: str = "example_type",
                     difficulty_key: str = "difficulty",
                     revisit_hard: bool = True) -> List[int]:
    """Deterministic training order: easy-to-hard in blocks, types interleaved.

    Two effects are worth having even in a 40-example run: blocked difficulty
    progression, and interleaving of example types inside each block, which is
    the standard finding on interleaved practice.  ``revisit_hard`` appends one
    spaced repetition of the hardest tier at the end.
    """
    indexed = list(enumerate(items))
    levels = sorted({int(it.get(difficulty_key, 2) or 2) for _, it in indexed})
    order: List[int] = []
    for level in levels:
        tier = [(i, it) for i, it in indexed if int(it.get(difficulty_key, 2) or 2) == level]
        groups: Dict[str, List[int]] = {}
        for i, it in tier:
            groups.setdefault(str(it.get(interleave_key, "other")), []).append(i)
        keys = sorted(groups)
        pos = {k: 0 for k in keys}
        while any(pos[k] < len(groups[k]) for k in keys):
            for k in keys:
                if pos[k] < len(groups[k]):
                    order.append(groups[k][pos[k]])
                    pos[k] += 1
    if revisit_hard and levels:
        hardest = levels[-1]
        order.extend(i for i, it in indexed
                     if int(it.get(difficulty_key, 2) or 2) == hardest)
    return order
