"""Anti-self-deception measurements.

Three numbers that decide whether a measured improvement is worth believing:

:func:`memorisation_report`
    How much of the student's answer is lifted from the training targets.
    Maximum n-gram overlap plus structural (AST) identity, per item.  A model
    that reproduces a training target verbatim on a held-out task has not
    generalised; it has recalled.  This is the single most useful guard because
    it fires on exactly the cases where the score looks best.

:func:`judge_calibration`
    Agreement between teacher judgements and actual program execution
    (Cohen's kappa, balanced accuracy, Brier score when confidences exist).
    Plan section 17 rule 5 says teacher verdicts never replace executable
    results; this quantifies how far a teacher may be trusted where execution
    is impossible, and produces a weight that the diagnosis engine applies.

:func:`decisive_items`
    How concentrated the score change is.  If removing three items erases the
    entire delta, the round measured three items, not a skill.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .fingerprint import ast_fingerprint, containment, shingles, tokenize
from .stats import cohen_kappa, mean

__all__ = ["MemorisationReport", "memorisation_report", "CalibrationReport",
           "judge_calibration", "decisive_items"]


# --------------------------------------------------------------------------
# memorisation
# --------------------------------------------------------------------------

@dataclass
class MemorisationReport:
    score: float
    copy_rate: float
    structural_copy_rate: float
    per_item: List[Dict[str, object]]
    n: int
    ngram: int
    threshold: float

    def as_dict(self) -> Dict[str, object]:
        worst = sorted(self.per_item, key=lambda r: -float(r["overlap"]))[:10]
        return {
            "score": round(self.score, 4),
            "copy_rate": round(self.copy_rate, 4),
            "structural_copy_rate": round(self.structural_copy_rate, 4),
            "items": self.n,
            "ngram": self.ngram,
            "threshold": self.threshold,
            "worst_items": worst,
        }


def _ngrams(text: str, n: int) -> set:
    toks = [t.lower() for t in tokenize(text)]
    if len(toks) < n:
        return {" ".join(toks)} if toks else set()
    return {" ".join(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def memorisation_report(
    responses: Sequence[Mapping[str, str]],
    training_targets: Sequence[str],
    *,
    ngram: int = 8,
    threshold: float = 0.5,
) -> MemorisationReport:
    """``responses`` are ``{"item_id": ..., "text": ..., "code": ...}`` mappings."""
    target_grams = [_ngrams(t, ngram) for t in training_targets]
    target_asts = {a for a in (ast_fingerprint(t) for t in training_targets) if a}
    per_item: List[Dict[str, object]] = []
    overlaps: List[float] = []
    copied = 0
    structural = 0
    for row in responses:
        text = str(row.get("text") or "")
        code = str(row.get("code") or "")
        blob = text if not code else code
        grams = _ngrams(blob, ngram)
        best = 0.0
        best_idx = -1
        for i, tg in enumerate(target_grams):
            if not tg or not grams:
                continue
            c = containment(grams, tg)
            if c > best:
                best, best_idx = c, i
        fp = ast_fingerprint(code) if code else None
        struct = bool(fp and fp in target_asts)
        if struct:
            structural += 1
        if best >= threshold or struct:
            copied += 1
        overlaps.append(best)
        per_item.append({
            "item_id": row.get("item_id", ""),
            "overlap": round(best, 4),
            "structural_match": struct,
            "matched_target_index": best_idx,
        })
    return MemorisationReport(
        score=mean(overlaps),
        copy_rate=(copied / len(responses)) if responses else 0.0,
        structural_copy_rate=(structural / len(responses)) if responses else 0.0,
        per_item=per_item,
        n=len(responses),
        ngram=ngram,
        threshold=threshold,
    )


# --------------------------------------------------------------------------
# teacher calibration
# --------------------------------------------------------------------------

@dataclass
class CalibrationReport:
    n: int
    kappa: float
    balanced_accuracy: float
    accuracy: float
    brier: Optional[float]
    false_positive_rate: float
    false_negative_rate: float
    weight: float
    trustworthy: bool
    note: str = ""

    def as_dict(self) -> Dict[str, object]:
        return {
            "n": self.n,
            "cohen_kappa": round(self.kappa, 4),
            "balanced_accuracy": round(self.balanced_accuracy, 4),
            "accuracy": round(self.accuracy, 4),
            "brier_score": None if self.brier is None else round(self.brier, 4),
            "false_positive_rate": round(self.false_positive_rate, 4),
            "false_negative_rate": round(self.false_negative_rate, 4),
            "weight": round(self.weight, 4),
            "trustworthy": self.trustworthy,
            "note": self.note,
        }


def judge_calibration(
    judgements: Sequence[bool],
    execution: Sequence[bool],
    *,
    confidences: Optional[Sequence[float]] = None,
    min_kappa: float = 0.20,
    min_n: int = 10,
) -> CalibrationReport:
    n = min(len(judgements), len(execution))
    if n == 0:
        return CalibrationReport(0, 0.0, 0.0, 0.0, None, 0.0, 0.0, 0.0, False,
                                 "no paired judgements")
    j = [bool(x) for x in judgements[:n]]
    e = [bool(x) for x in execution[:n]]
    tp = sum(1 for i in range(n) if j[i] and e[i])
    tn = sum(1 for i in range(n) if not j[i] and not e[i])
    fp = sum(1 for i in range(n) if j[i] and not e[i])
    fn = sum(1 for i in range(n) if not j[i] and e[i])
    tpr = tp / (tp + fn) if (tp + fn) else 0.0
    tnr = tn / (tn + fp) if (tn + fp) else 0.0
    k = cohen_kappa(j, e)
    brier = None
    if confidences is not None and len(confidences) >= n:
        brier = mean([(float(confidences[i]) - (1.0 if e[i] else 0.0)) ** 2
                      for i in range(n)])
    weight = max(0.0, min(1.0, k))
    note = ""
    if n < min_n:
        note = "only %d paired judgements; weight is provisional" % n
    elif k < min_kappa:
        note = ("kappa %.2f below %.2f: this teacher's verdicts are not used as "
                "evidence, only its proposals" % (k, min_kappa))
    return CalibrationReport(
        n=n, kappa=k,
        balanced_accuracy=0.5 * (tpr + tnr),
        accuracy=(tp + tn) / n,
        brier=brier,
        false_positive_rate=fp / (fp + tn) if (fp + tn) else 0.0,
        false_negative_rate=fn / (fn + tp) if (fn + tp) else 0.0,
        weight=weight,
        trustworthy=bool(k >= min_kappa and n >= min_n),
        note=note,
    )


# --------------------------------------------------------------------------
# concentration of the effect
# --------------------------------------------------------------------------

def decisive_items(before: Sequence[float], after: Sequence[float],
                   item_ids: Optional[Sequence[str]] = None,
                   *, fraction_of_delta: float = 0.8) -> Dict[str, object]:
    """How few items carry most of the change.

    Returns the smallest set of items whose removal drops the delta below
    ``1 - fraction_of_delta`` of its value, plus that set's share of the pool.
    A share above roughly a quarter means the headline number is an artefact of
    a handful of tasks.
    """
    n = min(len(before), len(after))
    if n == 0:
        return {"decisive_count": 0, "decisive_share": 0.0, "delta": 0.0,
                "items": []}
    diffs = [(float(after[i]) - float(before[i]), i) for i in range(n)]
    total = math.fsum(d for d, _ in diffs)
    ordered = sorted(diffs, key=lambda t: -abs(t[0]))
    target = abs(total) * fraction_of_delta
    acc = 0.0
    chosen: List[int] = []
    for d, i in ordered:
        if abs(d) < 1e-12:
            break
        acc += abs(d)
        chosen.append(i)
        if acc >= target:
            break
    ids = [str(item_ids[i]) if item_ids and i < len(item_ids) else str(i) for i in chosen]
    return {
        "decisive_count": len(chosen),
        "decisive_share": round(len(chosen) / float(n), 4),
        "delta": round(total / n, 6),
        "items": ids[:15],
        "fraction_of_delta": fraction_of_delta,
    }
