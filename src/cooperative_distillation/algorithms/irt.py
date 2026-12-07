"""Ability and difficulty estimation, and the zone of proximal development.

Raw pass rates conflate two things: how good the student is and how hard the
items happen to be.  That matters here because the pools are fixed while the
student changes, and because the next round has to choose a difficulty level.
"48% correct" gives no guidance; "ability -0.3 logits, and the items that would
teach the most sit at +0.4" does.

Implemented:

* **Rasch / 1PL** joint maximum likelihood with a ridge penalty toward
  ``b = 0`` and Newton steps -- stable with a handful of respondents, which is
  the regime here (one respondent per student version).
* **2PL** with a log-normal prior on the discrimination, enabled only once
  ``min_respondents_for_2pl`` distinct student versions exist; before that the
  discrimination is unidentifiable and estimating it invents structure.
* **Anchoring**: item difficulties can be frozen from an earlier calibration so
  that ability estimates across rounds live on one scale.  Without an anchor,
  a "+0.4 logit improvement" between rounds means nothing.
* **Zone of proximal development**: the difficulty band where the current
  ability implies a success probability inside ``[p_low, p_high]``.  This is
  what the proposal engine uses as its difficulty target.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

__all__ = ["IrtFit", "fit_rasch", "fit_2pl", "ability_only", "zpd_band",
           "difficulty_to_level", "level_to_difficulty"]

_MAX_LOGIT = 6.0


def _sigmoid(x: float) -> float:
    if x < -60.0:
        return 0.0
    if x > 60.0:
        return 1.0
    return 1.0 / (1.0 + math.exp(-x))


def _clamp(x: float, lo: float = -_MAX_LOGIT, hi: float = _MAX_LOGIT) -> float:
    return max(lo, min(hi, x))


@dataclass
class IrtFit:
    model: str
    theta: Dict[str, float]
    difficulty: Dict[str, float]
    discrimination: Dict[str, float]
    theta_se: Dict[str, float]
    log_likelihood: float
    iterations: int
    converged: bool
    n_respondents: int
    n_items: int
    anchored_items: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def probability(self, respondent: str, item: str) -> float:
        a = self.discrimination.get(item, 1.0)
        b = self.difficulty.get(item, 0.0)
        t = self.theta.get(respondent, 0.0)
        return _sigmoid(a * (t - b))

    def as_dict(self) -> Dict[str, object]:
        return {
            "model": self.model,
            "theta": {k: round(v, 4) for k, v in self.theta.items()},
            "theta_se": {k: round(v, 4) for k, v in self.theta_se.items()},
            "difficulty": {k: round(v, 4) for k, v in sorted(self.difficulty.items())},
            "discrimination": {k: round(v, 4) for k, v in sorted(self.discrimination.items())},
            "log_likelihood": round(self.log_likelihood, 4),
            "iterations": self.iterations,
            "converged": self.converged,
            "n_respondents": self.n_respondents,
            "n_items": self.n_items,
            "anchored_items": self.anchored_items,
            "notes": self.notes,
        }


def _matrix(responses: Mapping[str, Mapping[str, float]]
            ) -> Tuple[List[str], List[str], Dict[Tuple[int, int], float]]:
    respondents = sorted(responses)
    items = sorted({it for row in responses.values() for it in row})
    ridx = {r: i for i, r in enumerate(respondents)}
    iidx = {it: j for j, it in enumerate(items)}
    cells: Dict[Tuple[int, int], float] = {}
    for r, row in responses.items():
        for it, v in row.items():
            cells[(ridx[r], iidx[it])] = 1.0 if float(v) >= 0.5 else 0.0
    return respondents, items, cells


def fit_rasch(
    responses: Mapping[str, Mapping[str, float]],
    *,
    anchor: Optional[Mapping[str, float]] = None,
    ridge: float = 0.05,
    max_iter: int = 600,
    tol: float = 1e-5,
) -> IrtFit:
    """Joint MLE for the 1PL model.  ``responses[respondent][item] -> 0/1``."""
    respondents, items, cells = _matrix(responses)
    if not respondents or not items:
        return IrtFit("rasch", {}, {}, {}, {}, 0.0, 0, True, 0, 0,
                      notes=["empty response matrix"])
    anchor = dict(anchor or {})
    theta = [0.0] * len(respondents)
    beta = [float(anchor.get(it, 0.0)) for it in items]
    frozen = [it in anchor for it in items]
    by_r: Dict[int, List[Tuple[int, float]]] = {}
    by_i: Dict[int, List[Tuple[int, float]]] = {}
    for (i, j), v in cells.items():
        by_r.setdefault(i, []).append((j, v))
        by_i.setdefault(j, []).append((i, v))

    notes: List[str] = []
    converged = False
    it_count = 0
    for it_count in range(1, max_iter + 1):
        delta = 0.0
        # ability step
        for i in range(len(respondents)):
            g = h = 0.0
            for (j, v) in by_r.get(i, []):
                p = _sigmoid(theta[i] - beta[j])
                g += v - p
                h += p * (1.0 - p)
            g -= ridge * theta[i]
            h += ridge
            if h > 1e-12:
                step = max(-1.0, min(1.0, g / h))
                theta[i] = _clamp(theta[i] + step)
                delta = max(delta, abs(step))
        # difficulty step
        for j in range(len(items)):
            if frozen[j]:
                continue
            g = h = 0.0
            for (i, v) in by_i.get(j, []):
                p = _sigmoid(theta[i] - beta[j])
                g += p - v
                h += p * (1.0 - p)
            g -= ridge * beta[j]
            h += ridge
            if h > 1e-12:
                step = max(-1.0, min(1.0, g / h))
                beta[j] = _clamp(beta[j] + step)
                delta = max(delta, abs(step))
        if not any(frozen):
            # identify the scale: mean difficulty zero
            shift = math.fsum(beta) / len(beta)
            beta = [b - shift for b in beta]
            theta = [t - shift for t in theta]
        if delta < tol:
            converged = True
            break

    ll = 0.0
    for (i, j), v in cells.items():
        p = min(1.0 - 1e-9, max(1e-9, _sigmoid(theta[i] - beta[j])))
        ll += v * math.log(p) + (1.0 - v) * math.log(1.0 - p)

    se: Dict[str, float] = {}
    for i, r in enumerate(respondents):
        info = math.fsum(_sigmoid(theta[i] - beta[j]) * (1.0 - _sigmoid(theta[i] - beta[j]))
                         for (j, _) in by_r.get(i, []))
        se[r] = 1.0 / math.sqrt(info) if info > 1e-9 else float("inf")

    perfect = [r for i, r in enumerate(respondents)
               if all(v >= 0.5 for (_, v) in by_r.get(i, []))
               or all(v < 0.5 for (_, v) in by_r.get(i, []))]
    if perfect:
        notes.append("extreme response pattern for %s: ability is bounded, not "
                     "estimated" % ", ".join(perfect))
    return IrtFit(
        model="rasch",
        theta={r: theta[i] for i, r in enumerate(respondents)},
        difficulty={it: beta[j] for j, it in enumerate(items)},
        discrimination={it: 1.0 for it in items},
        theta_se=se,
        log_likelihood=ll,
        iterations=it_count,
        converged=converged,
        n_respondents=len(respondents),
        n_items=len(items),
        anchored_items=sorted(anchor),
        notes=notes,
    )


def fit_2pl(
    responses: Mapping[str, Mapping[str, float]],
    *,
    anchor: Optional[Mapping[str, float]] = None,
    min_respondents: int = 5,
    ridge_b: float = 0.05,
    prior_log_a_sd: float = 0.5,
    max_iter: int = 300,
    tol: float = 1e-6,
) -> IrtFit:
    """2PL with a log-normal prior on discrimination.

    Falls back to :func:`fit_rasch` when there are too few respondents, and
    says so in ``notes`` rather than silently producing an unidentified fit.
    """
    respondents, items, cells = _matrix(responses)
    if len(respondents) < min_respondents:
        fit = fit_rasch(responses, anchor=anchor, ridge=ridge_b, max_iter=max_iter, tol=tol)
        fit.notes.append("2PL requested but only %d respondent(s) available; "
                         "discrimination is not identifiable, used Rasch"
                         % len(respondents))
        return fit

    base = fit_rasch(responses, anchor=anchor, ridge=ridge_b)
    theta = [base.theta[r] for r in respondents]
    beta = [base.difficulty[it] for it in items]
    log_a = [0.0] * len(items)
    by_r: Dict[int, List[Tuple[int, float]]] = {}
    by_i: Dict[int, List[Tuple[int, float]]] = {}
    for (i, j), v in cells.items():
        by_r.setdefault(i, []).append((j, v))
        by_i.setdefault(j, []).append((i, v))

    converged = False
    it_count = 0
    for it_count in range(1, max_iter + 1):
        delta = 0.0
        for i in range(len(respondents)):
            g = h = 0.0
            for (j, v) in by_r.get(i, []):
                a = math.exp(log_a[j])
                p = _sigmoid(a * (theta[i] - beta[j]))
                g += a * (v - p)
                h += a * a * p * (1.0 - p)
            if h > 1e-12:
                step = max(-1.0, min(1.0, g / h))
                theta[i] = _clamp(theta[i] + step)
                delta = max(delta, abs(step))
        for j in range(len(items)):
            a = math.exp(log_a[j])
            gb = hb = ga = ha = 0.0
            for (i, v) in by_i.get(j, []):
                p = _sigmoid(a * (theta[i] - beta[j]))
                w = p * (1.0 - p)
                gb += a * (p - v)
                hb += a * a * w
                d = theta[i] - beta[j]
                ga += a * d * (v - p)
                ha += (a * d) ** 2 * w
            gb -= ridge_b * beta[j]
            hb += ridge_b
            ga -= log_a[j] / (prior_log_a_sd ** 2)
            ha += 1.0 / (prior_log_a_sd ** 2)
            if hb > 1e-12:
                step = max(-1.0, min(1.0, gb / hb))
                beta[j] = _clamp(beta[j] + step)
                delta = max(delta, abs(step))
            if ha > 1e-12:
                step = max(-0.5, min(0.5, ga / ha))
                log_a[j] = max(-1.5, min(1.5, log_a[j] + step))
                delta = max(delta, abs(step))
        if delta < tol:
            converged = True
            break

    ll = 0.0
    for (i, j), v in cells.items():
        a = math.exp(log_a[j])
        p = min(1.0 - 1e-9, max(1e-9, _sigmoid(a * (theta[i] - beta[j]))))
        ll += v * math.log(p) + (1.0 - v) * math.log(1.0 - p)
    se: Dict[str, float] = {}
    for i, r in enumerate(respondents):
        info = 0.0
        for (j, _) in by_r.get(i, []):
            a = math.exp(log_a[j])
            p = _sigmoid(a * (theta[i] - beta[j]))
            info += a * a * p * (1.0 - p)
        se[r] = 1.0 / math.sqrt(info) if info > 1e-9 else float("inf")
    return IrtFit(
        model="2pl",
        theta={r: theta[i] for i, r in enumerate(respondents)},
        difficulty={it: beta[j] for j, it in enumerate(items)},
        discrimination={it: math.exp(log_a[j]) for j, it in enumerate(items)},
        theta_se=se,
        log_likelihood=ll,
        iterations=it_count,
        converged=converged,
        n_respondents=len(respondents),
        n_items=len(items),
        anchored_items=sorted(dict(anchor or {})),
    )


def ability_only(outcomes: Mapping[str, float], difficulty: Mapping[str, float],
                 *, discrimination: Optional[Mapping[str, float]] = None,
                 ridge: float = 0.05) -> Tuple[float, float]:
    """Estimate one ability with the item parameters held fixed.

    This is the per-round path: the item bank was calibrated once, so a new
    student version only needs its own theta, on the same scale as before.
    Returns ``(theta, standard_error)``.
    """
    disc = dict(discrimination or {})
    theta = 0.0
    for _ in range(100):
        g = h = 0.0
        for item, v in outcomes.items():
            b = float(difficulty.get(item, 0.0))
            a = float(disc.get(item, 1.0))
            p = _sigmoid(a * (theta - b))
            g += a * ((1.0 if float(v) >= 0.5 else 0.0) - p)
            h += a * a * p * (1.0 - p)
        g -= ridge * theta
        h += ridge
        if h <= 1e-12:
            break
        step = max(-1.0, min(1.0, g / h))
        theta = _clamp(theta + step)
        if abs(step) < 1e-7:
            break
    info = 0.0
    for item, _ in outcomes.items():
        b = float(difficulty.get(item, 0.0))
        a = float(disc.get(item, 1.0))
        p = _sigmoid(a * (theta - b))
        info += a * a * p * (1.0 - p)
    return theta, (1.0 / math.sqrt(info) if info > 1e-9 else float("inf"))


def zpd_band(theta: float, *, p_low: float = 0.25, p_high: float = 0.55
             ) -> Tuple[float, float]:
    """Difficulty interval where success probability lies in ``[p_low, p_high]``.

    Items the student almost always solves teach nothing; items it never
    solves teach nothing either.  The band in between is where a small
    intervention can move the needle.  Returned in logits.
    """
    lo = theta - math.log(p_high / (1.0 - p_high))
    hi = theta - math.log(p_low / (1.0 - p_low))
    return (min(lo, hi), max(lo, hi))


def difficulty_to_level(logit: float, *, levels: int = 4,
                        span: float = 2.0) -> float:
    """Map a logit difficulty onto the 1..4 authoring scale used in prompts."""
    mid = (levels + 1) / 2.0
    return max(1.0, min(float(levels), mid + logit * (levels - 1) / (2.0 * span)))


def level_to_difficulty(level: float, *, levels: int = 4,
                        span: float = 2.0) -> float:
    mid = (levels + 1) / 2.0
    return (float(level) - mid) * (2.0 * span) / (levels - 1)
