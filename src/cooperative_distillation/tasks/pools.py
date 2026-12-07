"""Pool separation: proving the four benches do not overlap.

Section 8 requires the pools to be separated before anything starts, and
section 18 makes "the pools do not overlap" an acceptance criterion for phase
2.  A claim like that needs a number, not an intention.

Two different notions of overlap are reported, and only one of them is a
violation:

*   **Item overlap** -- the same task, or a near-paraphrase of it, in two
    pools.  This is a hard violation: it makes the held-out score partly a
    re-measurement of the diagnosis score.
*   **Shared structure** -- two pools containing tasks with the same
    canonical AST but different names and values.  This is *expected and
    wanted*: it is what makes them the same skill.  It is reported as a
    statistic so the separation report cannot be mistaken for a claim of
    structural novelty.

The distinction matters again later, in the opposite direction: a *training
example* that is structurally identical to a held-out task is treated as
contamination (see :mod:`..algorithms.contamination`), because 40 examples of
one AST is exactly how a small model memorises.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from ..algorithms.fingerprint import Signature
from ..artifacts import sha256_json
from .model import Task, pool_digest

__all__ = ["SeparationReport", "check_separation", "pool_summary", "blind_split"]


@dataclass
class SeparationReport:
    pools: Dict[str, int]
    digests: Dict[str, str]
    violations: List[Dict[str, object]]
    shared_structure: List[Dict[str, object]]
    duplicate_ids: List[str]
    max_cross_similarity: float
    threshold: float
    clean: bool

    def as_dict(self) -> Dict[str, object]:
        return {
            "pools": self.pools,
            "digests": self.digests,
            "clean": self.clean,
            "threshold": self.threshold,
            "max_cross_similarity": round(self.max_cross_similarity, 4),
            "violation_count": len(self.violations),
            "violations": self.violations[:40],
            "duplicate_ids": self.duplicate_ids,
            "shared_structure_note": (
                "shared canonical structure across pools is expected: it is what "
                "makes two items instances of the same skill. It is a violation "
                "only for training examples against the hidden pool."),
            "shared_structure": self.shared_structure[:40],
        }


def check_separation(pools: Mapping[str, Sequence[Task]], *,
                     threshold: float = 0.75) -> SeparationReport:
    names = sorted(pools)
    sigs: Dict[str, List[Tuple[Task, Signature]]] = {
        name: [(t, t.signature()) for t in pools[name]] for name in names
    }
    seen_ids: Dict[str, str] = {}
    duplicate_ids: List[str] = []
    for name in names:
        for task, _ in sigs[name]:
            if task.task_id in seen_ids:
                duplicate_ids.append("%s (in %s and %s)"
                                     % (task.task_id, seen_ids[task.task_id], name))
            seen_ids[task.task_id] = name

    violations: List[Dict[str, object]] = []
    shared: List[Dict[str, object]] = []
    worst = 0.0
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            for ta, sa in sigs[a]:
                for tb, sb in sigs[b]:
                    sim = sa.similarity(sb)
                    surface = max(sim["minhash_jaccard"], sim["shingle_jaccard"])
                    worst = max(worst, surface)
                    if sim["exact_identical"] or surface >= threshold:
                        violations.append({
                            "pool_a": a, "task_a": ta.task_id,
                            "pool_b": b, "task_b": tb.task_id,
                            "surface_similarity": round(surface, 4),
                            "exact": bool(sim["exact_identical"]),
                        })
                    elif sim["ast_identical"]:
                        shared.append({
                            "pool_a": a, "task_a": ta.task_id, "family_a": ta.family,
                            "pool_b": b, "task_b": tb.task_id, "family_b": tb.family,
                        })
    return SeparationReport(
        pools={name: len(pools[name]) for name in names},
        digests={name: pool_digest(pools[name]) for name in names},
        violations=violations,
        shared_structure=shared,
        duplicate_ids=duplicate_ids,
        max_cross_similarity=worst,
        threshold=threshold,
        clean=not violations and not duplicate_ids,
    )


def pool_summary(tasks: Sequence[Task]) -> Dict[str, object]:
    families: Dict[str, int] = {}
    categories: Dict[str, int] = {}
    difficulties: Dict[str, int] = {}
    shapes: Dict[str, int] = {}
    slices: Dict[str, int] = {}
    for t in tasks:
        families[t.family] = families.get(t.family, 0) + 1
        categories[t.failure_category] = categories.get(t.failure_category, 0) + 1
        difficulties[str(t.difficulty)] = difficulties.get(str(t.difficulty), 0) + 1
        shapes[t.shape] = shapes.get(t.shape, 0) + 1
        slices[t.slice] = slices.get(t.slice, 0) + 1
    return {
        "count": len(tasks),
        "families": dict(sorted(families.items())),
        "failure_categories": dict(sorted(categories.items())),
        "difficulty": dict(sorted(difficulties.items())),
        "shapes": dict(sorted(shapes.items())),
        "slices": dict(sorted(slices.items())),
        "mean_tests_per_task": round(
            sum(len(t.tests) for t in tasks) / len(tasks), 2) if tasks else 0.0,
        "digest": pool_digest(tasks),
    }


def blind_split(tasks: Sequence[Task], *, seed: str = "cdist-v0.1.0",
                fractions: Mapping[str, float] = None) -> Dict[str, List[Task]]:
    """Deterministic content-addressed split, for regenerated task banks.

    Ordering comes from a stable hash of ``(seed, task digest)``, never from
    ``random``, so the same bank always splits the same way on any machine and
    a later addition does not reshuffle the existing assignment beyond its own
    insertion point.
    """
    fractions = dict(fractions or {"diagnosis": 0.25, "development": 0.2,
                                   "hidden_test": 0.4, "retention": 0.15})
    ordered = sorted(tasks, key=lambda t: sha256_json([seed, t.digest()]))
    out: Dict[str, List[Task]] = {k: [] for k in fractions}
    total = len(ordered)
    start = 0
    keys = list(fractions)
    for i, key in enumerate(keys):
        take = total - start if i == len(keys) - 1 else int(round(total * fractions[key]))
        out[key] = ordered[start:start + take]
        start += take
    return out
