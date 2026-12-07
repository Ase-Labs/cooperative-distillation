"""Contamination detection and the hidden-pool tripwire.

Two different jobs, both aimed at the single largest risk in this experiment:
a result that looks like learning and is actually leakage.

1. :class:`ContaminationChecker` compares a candidate training set against the
   protected pools (held-out test and, optionally, development).  Four
   detectors run in parallel because they fail in different ways:
   exact match, structural (AST) match, MinHash/shingle similarity, and
   asymmetric containment -- the last one catches a short training example that
   sits verbatim inside a longer held-out task, where the Jaccard index stays
   low and would wave it through.

2. :class:`LeakGuard` is a *tripwire*, not a metric.  Every string that is
   about to be sent to a teacher model passes through
   :meth:`LeakGuard.assert_clean`.  If it contains an n-gram that only occurs
   in the hidden pool, the call raises before the request leaves the process.
   Section 17 rule 1 says the teachers never see the hidden pool; this makes
   that a mechanical guarantee instead of a promise about prompt-building code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from .fingerprint import (Signature, containment, jaccard, jaccard_from_minhash,
                          signature_of, shingles, stable_hash)

__all__ = ["ContaminationHit", "ContaminationReport", "ContaminationChecker",
           "HiddenPoolLeak", "LeakGuard"]


@dataclass
class ContaminationHit:
    train_key: str
    protected_key: str
    pool: str
    detector: str
    score: float
    blocking: bool = True

    def as_dict(self) -> Dict[str, object]:
        return {"train_key": self.train_key, "protected_key": self.protected_key,
                "pool": self.pool, "detector": self.detector,
                "score": round(self.score, 4), "blocking": self.blocking}


@dataclass
class ContaminationReport:
    checked: int
    protected: int
    hits: List[ContaminationHit]
    blocked_keys: List[str]
    worst_score: float
    thresholds: Dict[str, float]
    clean: bool
    advisory_keys: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, object]:
        by_detector: Dict[str, int] = {}
        for h in self.hits:
            by_detector[h.detector] = by_detector.get(h.detector, 0) + 1
        return {
            "checked_examples": self.checked,
            "protected_items": self.protected,
            "clean": self.clean,
            "hit_count": len(self.hits),
            "blocking_hit_count": sum(1 for h in self.hits if h.blocking),
            "advisory_hit_count": sum(1 for h in self.hits if not h.blocking),
            "hits_by_detector": by_detector,
            "blocked_keys": self.blocked_keys,
            "advisory_keys": self.advisory_keys,
            "worst_score": round(self.worst_score, 4),
            "thresholds": self.thresholds,
            "note": ("Overlap with the hidden pool invalidates a round. Overlap with "
                     "the development pool is advisory: the teachers are allowed to "
                     "see development results, so an overlap there costs that pool its "
                     "value as an independent check but does not invalidate the "
                     "held-out measurement."),
            "hits": [h.as_dict() for h in self.hits[:60]],
        }


class ContaminationChecker:
    """Compare candidate training examples against protected pools."""

    def __init__(self, *, similarity_threshold: float = 0.55,
                 containment_threshold: float = 0.70,
                 shingle_k: int = 5, bands: int = 16):
        self.similarity_threshold = float(similarity_threshold)
        self.containment_threshold = float(containment_threshold)
        self.shingle_k = int(shingle_k)
        self.bands = int(bands)
        self._protected: List[Tuple[str, str, Signature]] = []
        self._blocking: Dict[str, bool] = {}
        self._by_exact: Dict[str, List[int]] = {}
        self._by_ast: Dict[str, List[int]] = {}
        self._buckets: Dict[Tuple[int, Tuple[int, ...]], List[int]] = {}

    def add_pool(self, pool: str, items: Iterable[Tuple[str, str, str]],
                 *, blocking: bool = True) -> "ContaminationChecker":
        """``items`` are ``(key, text, code)`` triples.

        ``blocking=False`` registers a pool whose overlap is recorded and shown
        but does not stop the round.
        """
        self._blocking[pool] = bool(blocking)
        for key, text, code in items:
            sig = signature_of(key, text, code, k=self.shingle_k)
            idx = len(self._protected)
            self._protected.append((pool, key, sig))
            self._by_exact.setdefault(sig.exact_hash, []).append(idx)
            if sig.ast_hash:
                self._by_ast.setdefault(sig.ast_hash, []).append(idx)
            perms = len(sig.minhash)
            rows = max(1, perms // max(1, self.bands))
            for b in range(self.bands):
                chunk = tuple(sig.minhash[b * rows:(b + 1) * rows])
                if chunk:
                    self._buckets.setdefault((b, chunk), []).append(idx)
        return self

    def check(self, candidates: Sequence[Tuple[str, str, str]]) -> ContaminationReport:
        hits: List[ContaminationHit] = []
        blocked: Set[str] = set()
        advisory: Set[str] = set()
        worst = 0.0
        for key, text, code in candidates:
            sig = signature_of(key, text, code, k=self.shingle_k)
            checked: Set[int] = set()
            checked.update(self._by_exact.get(sig.exact_hash, []))
            if sig.ast_hash:
                checked.update(self._by_ast.get(sig.ast_hash, []))
            perms = len(sig.minhash)
            rows = max(1, perms // max(1, self.bands))
            for b in range(self.bands):
                chunk = tuple(sig.minhash[b * rows:(b + 1) * rows])
                checked.update(self._buckets.get((b, chunk), []))
            for idx in sorted(checked):
                pool, pkey, psig = self._protected[idx]
                sim = sig.similarity(psig)
                found: List[Tuple[str, float]] = []
                if sim["exact_identical"]:
                    found.append(("exact", 1.0))
                if sim["ast_identical"]:
                    found.append(("ast", 1.0))
                surface = max(sim["minhash_jaccard"], sim["shingle_jaccard"])
                if surface >= self.similarity_threshold:
                    found.append(("similarity", surface))
                if sim["containment"] >= self.containment_threshold:
                    found.append(("containment", sim["containment"]))
                blocking = self._blocking.get(pool, True)
                for detector, score in found:
                    hits.append(ContaminationHit(key, pkey, pool, detector, score,
                                                 blocking=blocking))
                    if blocking:
                        blocked.add(key)
                        worst = max(worst, score)
                    else:
                        advisory.add(key)
        return ContaminationReport(
            checked=len(candidates),
            protected=len(self._protected),
            hits=hits,
            blocked_keys=sorted(blocked),
            worst_score=worst,
            thresholds={"similarity": self.similarity_threshold,
                        "containment": self.containment_threshold},
            clean=not blocked,
            advisory_keys=sorted(advisory - blocked),
        )


# --------------------------------------------------------------------------
# tripwire
# --------------------------------------------------------------------------

class HiddenPoolLeak(RuntimeError):
    """Raised when protected content is about to leave the process."""

    def __init__(self, matches: Sequence[str], destination: str) -> None:
        self.matches = list(matches)
        self.destination = destination
        super().__init__(
            "refused to send %d protected n-gram(s) to %s: %s"
            % (len(self.matches), destination, ", ".join(self.matches[:3]))
        )


class LeakGuard:
    """N-gram tripwire between the experiment and the teacher models.

    Built from the hidden pool, then subtracted by the n-grams that also occur
    in the pools the teachers *are* allowed to see.  Without that subtraction
    common boilerplate ("def solve(items):") would trigger constantly and the
    guard would be turned off within a day, which is how safety rails die.
    """

    def __init__(self, n: int = 8, *, min_alert: int = 1):
        self.n = int(n)
        self.min_alert = int(min_alert)
        self._protected: Set[int] = set()
        self._allowed: Set[int] = set()
        self._samples: Dict[int, str] = {}
        self.enabled = False

    # ----------------------------------------------------------------- build
    def _grams(self, text: str) -> List[Tuple[int, str]]:
        toks = (text or "").split()
        if len(toks) < self.n:
            return []
        out = []
        for i in range(len(toks) - self.n + 1):
            gram = " ".join(toks[i:i + self.n])
            out.append((stable_hash(gram.lower(), salt=11), gram))
        return out

    def protect(self, texts: Iterable[str]) -> "LeakGuard":
        for text in texts:
            for h, gram in self._grams(text):
                self._protected.add(h)
                if len(self._samples) < 40000:
                    self._samples[h] = gram
        self.enabled = bool(self._protected)
        return self

    def allow(self, texts: Iterable[str]) -> "LeakGuard":
        for text in texts:
            for h, _ in self._grams(text):
                self._allowed.add(h)
        return self

    def finalise(self) -> "LeakGuard":
        self._protected -= self._allowed
        self.enabled = bool(self._protected)
        return self

    # ----------------------------------------------------------------- check
    def scan(self, text: str) -> List[str]:
        if not self.enabled:
            return []
        found: List[str] = []
        for h, gram in self._grams(text):
            if h in self._protected:
                found.append(self._samples.get(h, gram))
                if len(found) >= 5:
                    break
        return found

    def assert_clean(self, text: str, destination: str = "teacher") -> None:
        matches = self.scan(text)
        if len(matches) >= self.min_alert:
            raise HiddenPoolLeak(matches, destination)

    def stats(self) -> Dict[str, object]:
        return {"enabled": self.enabled, "n": self.n,
                "protected_grams": len(self._protected),
                "allowed_grams": len(self._allowed)}
