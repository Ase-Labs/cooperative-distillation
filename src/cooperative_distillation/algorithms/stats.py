"""Statistical primitives for round assessment.

Everything here is dependency-free and deterministic: every resampling
procedure takes an explicit integer ``seed`` so that a decision can be
recomputed byte-for-byte from the stored artifacts.

The module deliberately works on *item-level* outcome vectors instead of
aggregate scores.  Paired item outcomes are what make the difference between
"the score went up" and "the score went up more than measurement noise".

References for the estimators used here are collected in
``docs/ALGORITHMEN.md``.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "normal_cdf",
    "normal_pdf",
    "normal_ppf",
    "mean",
    "variance",
    "stddev",
    "quantile",
    "wilson_interval",
    "PairedResult",
    "paired_bootstrap",
    "mcnemar",
    "noninferiority",
    "holm_bonferroni",
    "required_n_paired",
    "mde_paired",
    "bayesian_paired_delta",
    "discordance",
    "stability",
    "cohen_kappa",
    "spearman",
]

_SQRT2 = math.sqrt(2.0)
_SQRT2PI = math.sqrt(2.0 * math.pi)


# --------------------------------------------------------------------------
# elementary distribution helpers
# --------------------------------------------------------------------------

def normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / _SQRT2))


def normal_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / _SQRT2PI


# Acklam's rational approximation, refined by one Halley step.
# Absolute error < 1e-15 over the open interval (0, 1).
_A = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
      1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00)
_B = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
      6.680131188771972e+01, -1.328068155288572e+01)
_C = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
      -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00)
_D = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
      3.754408661907416e+00)
_P_LOW = 0.02425


def normal_ppf(p: float) -> float:
    """Inverse standard normal CDF."""
    if not 0.0 < p < 1.0:
        raise ValueError("normal_ppf requires 0 < p < 1, got %r" % (p,))
    if p < _P_LOW:
        q = math.sqrt(-2.0 * math.log(p))
        x = (((((_C[0] * q + _C[1]) * q + _C[2]) * q + _C[3]) * q + _C[4]) * q + _C[5]) / \
            ((((_D[0] * q + _D[1]) * q + _D[2]) * q + _D[3]) * q + 1.0)
    elif p <= 1.0 - _P_LOW:
        q = p - 0.5
        r = q * q
        x = (((((_A[0] * r + _A[1]) * r + _A[2]) * r + _A[3]) * r + _A[4]) * r + _A[5]) * q / \
            (((((_B[0] * r + _B[1]) * r + _B[2]) * r + _B[3]) * r + _B[4]) * r + 1.0)
    else:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        x = -(((((_C[0] * q + _C[1]) * q + _C[2]) * q + _C[3]) * q + _C[4]) * q + _C[5]) / \
            ((((_D[0] * q + _D[1]) * q + _D[2]) * q + _D[3]) * q + 1.0)
    # one Halley refinement
    e = 0.5 * math.erfc(-x / _SQRT2) - p
    u = e * _SQRT2PI * math.exp(x * x / 2.0)
    return x - u / (1.0 + x * u / 2.0)


def mean(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return math.fsum(values) / len(values)


def variance(values: Sequence[float], ddof: int = 1) -> float:
    n = len(values)
    if n - ddof <= 0:
        return 0.0
    m = mean(values)
    return math.fsum((v - m) ** 2 for v in values) / (n - ddof)


def stddev(values: Sequence[float], ddof: int = 1) -> float:
    return math.sqrt(variance(values, ddof))


def quantile(sorted_values: Sequence[float], q: float) -> float:
    """Linear-interpolation quantile of an already sorted sequence."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    q = min(1.0, max(0.0, q))
    pos = q * (len(sorted_values) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = pos - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


# --------------------------------------------------------------------------
# proportion interval
# --------------------------------------------------------------------------

def wilson_interval(successes: float, n: int, confidence: float = 0.95) -> Tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    Preferred over the Wald interval because the pools in this experiment are
    small (40-100 items) and pass rates can sit close to 0 or 1, where Wald
    intervals leave the unit interval.
    """
    if n <= 0:
        return (0.0, 1.0)
    z = normal_ppf(0.5 + confidence / 2.0)
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
    return (max(0.0, centre - half), min(1.0, centre + half))


# --------------------------------------------------------------------------
# paired comparison
# --------------------------------------------------------------------------

@dataclass
class PairedResult:
    """Outcome of comparing two paired measurement vectors."""

    n: int
    mean_before: float
    mean_after: float
    delta: float
    ci_low: float
    ci_high: float
    ci_low_one_sided: float
    p_value: float
    sd_diff: float
    method: str
    seed: int
    iterations: int
    extra: Dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, object]:
        d = {
            "n": self.n,
            "mean_before": round(self.mean_before, 6),
            "mean_after": round(self.mean_after, 6),
            "delta": round(self.delta, 6),
            "ci_low": round(self.ci_low, 6),
            "ci_high": round(self.ci_high, 6),
            "ci_low_one_sided": round(self.ci_low_one_sided, 6),
            "p_value": round(self.p_value, 6),
            "sd_diff": round(self.sd_diff, 6),
            "method": self.method,
            "seed": self.seed,
            "iterations": self.iterations,
        }
        d.update({k: round(v, 6) for k, v in self.extra.items()})
        return d


def paired_bootstrap(
    before: Sequence[float],
    after: Sequence[float],
    *,
    iterations: int = 4000,
    seed: int = 20260730,
    confidence: float = 0.95,
) -> PairedResult:
    """Percentile bootstrap over paired per-item differences.

    The unit of resampling is the *item*, not the response, so correlation
    between the before and after measurement of the same task is preserved.
    """
    if len(before) != len(after):
        raise ValueError("paired vectors must have equal length")
    n = len(before)
    if n == 0:
        return PairedResult(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
                            "paired_bootstrap", seed, 0)
    diffs = [float(a) - float(b) for a, b in zip(after, before)]
    observed = mean(diffs)
    rng = random.Random(seed)
    draws: List[float] = []
    randrange = rng.randrange
    for _ in range(iterations):
        total = 0.0
        for _ in range(n):
            total += diffs[randrange(n)]
        draws.append(total / n)
    draws.sort()
    alpha = 1.0 - confidence
    ci_low = quantile(draws, alpha / 2.0)
    ci_high = quantile(draws, 1.0 - alpha / 2.0)
    ci_low_one = quantile(draws, alpha)
    # two-sided bootstrap p-value for H0: delta == 0
    le = sum(1 for d in draws if d <= 0.0)
    ge = sum(1 for d in draws if d >= 0.0)
    p = 2.0 * min(le, ge) / float(iterations)
    p = min(1.0, max(1.0 / (iterations + 1), p))
    return PairedResult(
        n=n,
        mean_before=mean([float(x) for x in before]),
        mean_after=mean([float(x) for x in after]),
        delta=observed,
        ci_low=ci_low,
        ci_high=ci_high,
        ci_low_one_sided=ci_low_one,
        p_value=p,
        sd_diff=stddev(diffs),
        method="paired_bootstrap_percentile",
        seed=seed,
        iterations=iterations,
    )


def discordance(before: Sequence[float], after: Sequence[float],
                threshold: float = 0.5) -> Tuple[int, int, int]:
    """Return ``(losses, gains, ties)`` of a paired binary comparison.

    ``losses`` = passed before, failed after.  ``gains`` = the reverse.
    Continuous scores are dichotomised at ``threshold``.
    """
    losses = gains = ties = 0
    for b, a in zip(before, after):
        pb = float(b) >= threshold
        pa = float(a) >= threshold
        if pb and not pa:
            losses += 1
        elif pa and not pb:
            gains += 1
        else:
            ties += 1
    return losses, gains, ties


def mcnemar(losses: int, gains: int) -> Dict[str, float]:
    """Exact (binomial) McNemar test on the discordant pairs.

    ``losses``/``gains`` are the off-diagonal cells of the 2x2 table.  With
    40-100 items the discordant count is often below 25, which is exactly the
    regime where the chi-square approximation misleads; the exact test is used
    for the decision and the corrected chi-square is reported alongside.
    """
    n = losses + gains
    out: Dict[str, float] = {
        "losses": float(losses),
        "gains": float(gains),
        "discordant": float(n),
    }
    if n == 0:
        out.update({"p_value": 1.0, "p_mid": 1.0, "chi2": 0.0, "chi2_p": 1.0})
        return out
    k = min(losses, gains)
    tail = math.fsum(math.comb(n, i) for i in range(0, k + 1)) / float(2 ** n)
    point = math.comb(n, k) / float(2 ** n)
    out["p_value"] = min(1.0, 2.0 * tail)
    out["p_mid"] = min(1.0, 2.0 * (tail - 0.5 * point))
    chi2 = (abs(losses - gains) - 1.0) ** 2 / n if n > 0 else 0.0
    out["chi2"] = chi2
    # survival of chi-square with 1 df
    out["chi2_p"] = 2.0 * (1.0 - normal_cdf(math.sqrt(max(0.0, chi2))))
    return out


def noninferiority(
    before: Sequence[float],
    after: Sequence[float],
    margin: float,
    *,
    iterations: int = 4000,
    seed: int = 20260730,
    alpha: float = 0.05,
) -> Dict[str, object]:
    """One-sided non-inferiority test, ``H0: delta <= -margin``.

    Retention must not be judged with a two-sided "is it different" test: the
    question is whether the loss stays inside a pre-registered margin.  This
    is the standard non-inferiority framing and it is the only correct way to
    turn "maximum allowed retention loss" into a decision.
    """
    if margin < 0:
        raise ValueError("margin must be non-negative")
    res = paired_bootstrap(before, after, iterations=iterations, seed=seed,
                           confidence=1.0 - 2.0 * alpha)
    n = len(before)
    if n == 0:
        return {"established": False, "delta": 0.0, "margin": margin,
                "ci_low_one_sided": 0.0, "p_value": 1.0, "n": 0,
                "reason": "empty_pool"}
    diffs = [float(a) - float(b) for a, b in zip(after, before)]
    rng = random.Random(seed + 1)
    worse = 0
    for _ in range(iterations):
        total = 0.0
        for _ in range(n):
            total += diffs[rng.randrange(n)]
        if total / n <= -margin:
            worse += 1
    p = max(1.0 / (iterations + 1), worse / float(iterations))
    return {
        "established": bool(res.ci_low_one_sided > -margin),
        "delta": round(res.delta, 6),
        "margin": margin,
        "ci_low_one_sided": round(res.ci_low_one_sided, 6),
        "p_value": round(p, 6),
        "n": n,
        "alpha": alpha,
    }


# --------------------------------------------------------------------------
# multiplicity
# --------------------------------------------------------------------------

def holm_bonferroni(p_values: Mapping[str, float], alpha: float = 0.05
                    ) -> Dict[str, Dict[str, object]]:
    """Holm step-down correction.

    A round is judged on several families at once (target, transfer,
    retention).  Without correction the chance of one of them crossing the
    line by luck is materially higher than the nominal alpha, and this
    experiment's whole purpose is to not fool itself.
    """
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    out: Dict[str, Dict[str, object]] = {}
    running_max = 0.0
    still_rejecting = True
    for i, (name, p) in enumerate(items):
        threshold = alpha / float(m - i) if m - i > 0 else alpha
        adjusted = min(1.0, max(running_max, (m - i) * p))
        running_max = adjusted
        reject = still_rejecting and p <= threshold
        if not reject:
            still_rejecting = False
        out[name] = {
            "p_value": round(p, 6),
            "threshold": round(threshold, 6),
            "adjusted_p": round(adjusted, 6),
            "reject": bool(reject),
            "rank": i + 1,
            "family_size": m,
        }
    return out


# --------------------------------------------------------------------------
# power
# --------------------------------------------------------------------------

def required_n_paired(effect: float, sd_diff: float, *, alpha: float = 0.05,
                      power: float = 0.8) -> int:
    """Sample size for a paired mean difference (normal approximation)."""
    if effect <= 0 or sd_diff <= 0:
        return 0
    z_a = normal_ppf(1.0 - alpha / 2.0)
    z_b = normal_ppf(power)
    return int(math.ceil(((z_a + z_b) * sd_diff / effect) ** 2))


def mde_paired(n: int, sd_diff: float, *, alpha: float = 0.05,
               power: float = 0.8) -> float:
    """Minimal detectable effect for ``n`` paired items."""
    if n <= 0 or sd_diff <= 0:
        return float("inf")
    z_a = normal_ppf(1.0 - alpha / 2.0)
    z_b = normal_ppf(power)
    return (z_a + z_b) * sd_diff / math.sqrt(n)


def sd_diff_from_discordance(losses: int, gains: int, n: int) -> float:
    """Estimate the SD of paired binary differences from the 2x2 table.

    ``d_i`` takes values in {-1, 0, +1}; its variance is
    ``pi_d - delta^2`` with ``pi_d`` the discordance rate.  Used to give the
    power calculation a usable SD before any large sample exists.
    """
    if n <= 0:
        return 0.0
    pi_d = (losses + gains) / float(n)
    delta = (gains - losses) / float(n)
    return math.sqrt(max(1e-9, pi_d - delta * delta))


# --------------------------------------------------------------------------
# Bayesian view on the same paired table
# --------------------------------------------------------------------------

def bayesian_paired_delta(
    losses: int,
    gains: int,
    ties: int,
    *,
    margin: float = 0.0,
    draws: int = 8000,
    seed: int = 20260730,
    prior: float = 1.0,
) -> Dict[str, float]:
    """Posterior over the paired difference via a Dirichlet on the 2x2 table.

    Gives ``P(delta > margin)`` directly, which is the quantity a human
    actually wants when deciding whether to keep an adapter.  Reported next
    to the frequentist test, never instead of it.
    """
    rng = random.Random(seed)
    samples: List[float] = []
    a1, a2, a3 = losses + prior, gains + prior, ties + prior
    for _ in range(draws):
        g1 = rng.gammavariate(a1, 1.0)
        g2 = rng.gammavariate(a2, 1.0)
        g3 = rng.gammavariate(a3, 1.0)
        s = g1 + g2 + g3
        samples.append((g2 - g1) / s if s > 0 else 0.0)
    samples.sort()
    above = sum(1 for x in samples if x > margin)
    return {
        "posterior_mean": round(mean(samples), 6),
        "hdi_low": round(quantile(samples, 0.025), 6),
        "hdi_high": round(quantile(samples, 0.975), 6),
        "prob_gt_margin": round(above / float(draws), 6),
        "prob_gt_zero": round(sum(1 for x in samples if x > 0.0) / float(draws), 6),
        "margin": margin,
        "draws": draws,
        "seed": seed,
    }


# --------------------------------------------------------------------------
# repeat-run stability
# --------------------------------------------------------------------------

def stability(runs: Sequence[Sequence[float]], threshold: float = 0.5
              ) -> Dict[str, float]:
    """Agreement of the same student across repeated sampling runs.

    ``runs`` is a list of per-item score vectors, one per repeat.  A high
    score variance with low item agreement means the measurement, not the
    model, moved.
    """
    if not runs:
        return {"pass_rate_mean": 0.0, "pass_rate_sd": 0.0,
                "item_agreement": 1.0, "flip_rate": 0.0, "repeats": 0}
    rates = [mean([float(v) for v in r]) for r in runs]
    n_items = min(len(r) for r in runs)
    agree_num = 0
    agree_den = 0
    flips = 0
    for i in range(n_items):
        column = [float(r[i]) >= threshold for r in runs]
        k = sum(1 for c in column if c)
        m = len(column)
        if m > 1:
            # proportion of concordant pairs for this item
            same = k * (k - 1) + (m - k) * (m - k - 1)
            agree_num += same
            agree_den += m * (m - 1)
            if 0 < k < m:
                flips += 1
    return {
        "pass_rate_mean": round(mean(rates), 6),
        "pass_rate_sd": round(stddev(rates), 6) if len(rates) > 1 else 0.0,
        "pass_rate_min": round(min(rates), 6),
        "pass_rate_max": round(max(rates), 6),
        "item_agreement": round(agree_num / agree_den, 6) if agree_den else 1.0,
        "flip_rate": round(flips / n_items, 6) if n_items else 0.0,
        "repeats": len(runs),
        "items": n_items,
    }


# --------------------------------------------------------------------------
# agreement between a judge and ground truth
# --------------------------------------------------------------------------

def cohen_kappa(a: Sequence[bool], b: Sequence[bool]) -> float:
    """Cohen's kappa for two binary raters."""
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    both = sum(1 for i in range(n) if a[i] and b[i])
    neither = sum(1 for i in range(n) if not a[i] and not b[i])
    po = (both + neither) / float(n)
    pa1 = sum(1 for i in range(n) if a[i]) / float(n)
    pb1 = sum(1 for i in range(n) if b[i]) / float(n)
    pe = pa1 * pb1 + (1.0 - pa1) * (1.0 - pb1)
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if po >= 1.0 - 1e-12 else 0.0
    return (po - pe) / (1.0 - pe)


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    """Spearman rank correlation (ties averaged)."""
    n = min(len(x), len(y))
    if n < 2:
        return 0.0

    def ranks(values: Sequence[float]) -> List[float]:
        order = sorted(range(len(values)), key=lambda i: values[i])
        out = [0.0] * len(values)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                out[order[k]] = avg
            i = j + 1
        return out

    rx = ranks(list(x[:n]))
    ry = ranks(list(y[:n]))
    mx, my = mean(rx), mean(ry)
    num = math.fsum((rx[i] - mx) * (ry[i] - my) for i in range(n))
    dx = math.sqrt(math.fsum((rx[i] - mx) ** 2 for i in range(n)))
    dy = math.sqrt(math.fsum((ry[i] - my) ** 2 for i in range(n)))
    if dx == 0 or dy == 0:
        return 0.0
    return num / (dx * dy)
