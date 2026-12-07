"""Cause attribution for a round that did not deliver.

Section 11 of the project plan names four causes -- data, training,
measurement, capacity -- and lists the symptoms of each.  This module turns
that prose into an estimator so that "we think the data was the problem" is
never asserted without the numbers that support it.

Mechanics.  Each cause owns a list of weighted *soft indicators*.  An
indicator maps one measured signal through a logistic on a pre-registered
threshold, so a value just past the line contributes a little and a value far
past it contributes almost fully -- no cliff edges.  The weighted sums are
turned into a posterior with a tempered softmax.

Two deliberate properties:

* **It can refuse.**  If the top two causes are within ``min_margin`` the
  verdict is ``undetermined`` and the controller must widen the measurement
  rather than act on a coin flip.
* **Every claim ships its evidence.**  ``evidence`` lists the individual
  indicator activations with their contributions, mirroring the rule from
  section 7.1 that no weakness may be asserted without stated evidence.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

__all__ = ["CAUSES", "Indicator", "AttributionResult", "CauseAttributor",
           "DEFAULT_WEIGHTS"]

CAUSES = ("data", "training", "measurement", "capacity")


def _logistic(x: float) -> float:
    if x < -60.0:
        return 0.0
    if x > 60.0:
        return 1.0
    return 1.0 / (1.0 + math.exp(-x))


@dataclass(frozen=True)
class Indicator:
    """One piece of soft evidence for one cause.

    ``signal``     key in the signal dictionary
    ``threshold``  the value at which the indicator is half active
    ``scale``      width of the transition band (smaller = sharper)
    ``above``      True if large values support the cause, False if small do
    ``weight``     contribution weight
    ``label``      human-readable statement used in reports
    """

    signal: str
    threshold: float
    scale: float
    above: bool
    weight: float
    label: str

    def activation(self, signals: Mapping[str, float]) -> Optional[float]:
        if self.signal not in signals or signals[self.signal] is None:
            return None
        x = float(signals[self.signal])
        z = (x - self.threshold) / max(1e-9, self.scale)
        return _logistic(z if self.above else -z)


# --------------------------------------------------------------------------
# pre-registered indicator set
# --------------------------------------------------------------------------

DEFAULT_WEIGHTS: Dict[str, Tuple[Indicator, ...]] = {
    "data": (
        Indicator("train_fit_delta", 0.12, 0.06, True, 1.2,
                  "the training examples themselves are solved much better afterwards"),
        Indicator("train_loss_drop", 0.15, 0.08, True, 0.8,
                  "training loss fell clearly, so the optimisation worked"),
        Indicator("transfer_delta", 0.02, 0.025, False, 1.3,
                  "unseen variants did not profit"),
        Indicator("dev_minus_hidden", 0.06, 0.04, True, 1.0,
                  "development items improved much more than held-out items"),
        Indicator("memorisation", 0.30, 0.12, True, 1.4,
                  "answers reuse wording from the training targets"),
        Indicator("duplicate_share", 0.20, 0.10, True, 0.7,
                  "the dataset is dominated by near-identical variants"),
    ),
    "training": (
        Indicator("train_loss_drop", 0.05, 0.035, False, 1.6,
                  "training loss barely moved"),
        Indicator("train_fit_delta", 0.04, 0.035, False, 1.5,
                  "even the training examples are not solved better"),
        Indicator("grad_norm_cv", 0.60, 0.25, True, 0.8,
                  "gradient norms were unstable across steps"),
        Indicator("target_delta", 0.02, 0.03, False, 0.6,
                  "the target skill did not move"),
        Indicator("val_loss_delta", 0.05, 0.05, True, 0.5,
                  "validation loss rose while training loss did not fall"),
    ),
    "measurement": (
        Indicator("pass_rate_sd", 0.045, 0.02, True, 1.4,
                  "the pass rate swings between repeat runs"),
        Indicator("flip_rate", 0.22, 0.10, True, 1.2,
                  "many individual items flip between runs"),
        Indicator("mde_ratio", 1.0, 0.35, True, 1.5,
                  "the pools are too small to detect the required effect"),
        Indicator("teacher_execution_kappa", 0.25, 0.15, False, 0.9,
                  "teacher judgements disagree with actual program execution"),
        Indicator("decisive_item_share", 0.25, 0.12, True, 0.8,
                  "a handful of items determine the whole score"),
    ),
    "capacity": (
        Indicator("distinct_data_strategies", 2.5, 0.8, True, 1.3,
                  "several genuinely different data strategies were already tried"),
        Indicator("distinct_training_configs", 2.5, 0.8, True, 1.1,
                  "several genuinely different training configurations were already tried"),
        Indicator("consecutive_failures", 2.5, 0.8, True, 1.2,
                  "consecutive rounds failed to produce stable transfer"),
        Indicator("subskill_advantage", 0.10, 0.06, True, 1.4,
                  "simpler sub-skills improve while the target combination does not"),
        Indicator("train_fit_delta", 0.10, 0.06, True, 0.5,
                  "the model can fit the examples but cannot generalise them"),
    ),
}


@dataclass
class AttributionResult:
    posterior: Dict[str, float]
    scores: Dict[str, float]
    cause: str
    margin: float
    confident: bool
    evidence: Dict[str, List[Dict[str, object]]]
    missing_signals: List[str]
    temperature: float

    def as_dict(self) -> Dict[str, object]:
        return {
            "cause": self.cause,
            "confident": self.confident,
            "margin": round(self.margin, 4),
            "posterior": {k: round(v, 4) for k, v in self.posterior.items()},
            "scores": {k: round(v, 4) for k, v in self.scores.items()},
            "evidence": self.evidence,
            "missing_signals": self.missing_signals,
            "temperature": self.temperature,
        }

    def top_evidence(self, limit: int = 4) -> List[str]:
        rows = self.evidence.get(self.cause, [])
        return [r["statement"] for r in rows[:limit]]


class CauseAttributor:
    def __init__(self, weights: Optional[Mapping[str, Sequence[Indicator]]] = None,
                 *, temperature: float = 0.55, min_margin: float = 0.15,
                 min_active_indicators: int = 2):
        self.weights = dict(weights or DEFAULT_WEIGHTS)
        self.temperature = float(temperature)
        self.min_margin = float(min_margin)
        self.min_active_indicators = int(min_active_indicators)

    def attribute(self, signals: Mapping[str, float]) -> AttributionResult:
        scores: Dict[str, float] = {}
        evidence: Dict[str, List[Dict[str, object]]] = {}
        missing: List[str] = []
        active_counts: Dict[str, int] = {}

        for cause, indicators in self.weights.items():
            total = 0.0
            weight_seen = 0.0
            rows: List[Dict[str, object]] = []
            active = 0
            for ind in indicators:
                act = ind.activation(signals)
                if act is None:
                    if ind.signal not in missing:
                        missing.append(ind.signal)
                    continue
                weight_seen += ind.weight
                contribution = ind.weight * act
                total += contribution
                if act >= 0.5:
                    active += 1
                rows.append({
                    "signal": ind.signal,
                    "value": round(float(signals[ind.signal]), 6),
                    "threshold": ind.threshold,
                    "direction": "above" if ind.above else "below",
                    "activation": round(act, 4),
                    "weight": ind.weight,
                    "contribution": round(contribution, 4),
                    "statement": ind.label,
                })
            rows.sort(key=lambda r: -float(r["contribution"]))
            evidence[cause] = rows
            active_counts[cause] = active
            # normalise by observed weight so that a cause is not punished for
            # a signal the run could not produce
            scores[cause] = total / weight_seen if weight_seen > 0 else 0.0

        # tempered softmax
        mx = max(scores.values()) if scores else 0.0
        exps = {c: math.exp((s - mx) / max(1e-6, self.temperature)) for c, s in scores.items()}
        z = math.fsum(exps.values()) or 1.0
        posterior = {c: v / z for c, v in exps.items()}

        ordered = sorted(posterior.items(), key=lambda kv: -kv[1])
        top, second = ordered[0], (ordered[1] if len(ordered) > 1 else (None, 0.0))
        margin = top[1] - second[1]
        confident = (margin >= self.min_margin
                     and active_counts.get(top[0], 0) >= self.min_active_indicators)
        return AttributionResult(
            posterior=posterior,
            scores=scores,
            cause=top[0] if confident else "undetermined",
            margin=margin,
            confident=confident,
            evidence=evidence,
            missing_signals=missing,
            temperature=self.temperature,
        )


def build_signals(
    *,
    target_delta: float,
    transfer_delta: float,
    retention_delta: float,
    dev_delta: Optional[float] = None,
    train_fit_delta: Optional[float] = None,
    train_loss_first: Optional[float] = None,
    train_loss_final: Optional[float] = None,
    val_loss_first: Optional[float] = None,
    val_loss_final: Optional[float] = None,
    grad_norm_cv: Optional[float] = None,
    pass_rate_sd: Optional[float] = None,
    flip_rate: Optional[float] = None,
    mde: Optional[float] = None,
    minimum_target_gain: float = 0.05,
    memorisation: Optional[float] = None,
    duplicate_share: Optional[float] = None,
    teacher_execution_kappa: Optional[float] = None,
    decisive_item_share: Optional[float] = None,
    subskill_max_delta: Optional[float] = None,
    distinct_data_strategies: int = 0,
    distinct_training_configs: int = 0,
    consecutive_failures: int = 0,
) -> Dict[str, float]:
    """Assemble the signal dictionary the attributor consumes.

    Kept as a free function so the controller has exactly one place that
    decides how a raw measurement becomes an attribution signal.
    """
    signals: Dict[str, float] = {
        "target_delta": float(target_delta),
        "transfer_delta": float(transfer_delta),
        "retention_delta": float(retention_delta),
        "distinct_data_strategies": float(distinct_data_strategies),
        "distinct_training_configs": float(distinct_training_configs),
        "consecutive_failures": float(consecutive_failures),
    }
    if train_loss_first is not None and train_loss_final is not None and train_loss_first > 0:
        signals["train_loss_drop"] = (train_loss_first - train_loss_final) / train_loss_first
    if val_loss_first is not None and val_loss_final is not None:
        signals["val_loss_delta"] = val_loss_final - val_loss_first
    if train_fit_delta is not None:
        signals["train_fit_delta"] = float(train_fit_delta)
    if grad_norm_cv is not None:
        signals["grad_norm_cv"] = float(grad_norm_cv)
    if pass_rate_sd is not None:
        signals["pass_rate_sd"] = float(pass_rate_sd)
    if flip_rate is not None:
        signals["flip_rate"] = float(flip_rate)
    if mde is not None and minimum_target_gain > 0:
        signals["mde_ratio"] = float(mde) / float(minimum_target_gain)
    if memorisation is not None:
        signals["memorisation"] = float(memorisation)
    if duplicate_share is not None:
        signals["duplicate_share"] = float(duplicate_share)
    if teacher_execution_kappa is not None:
        signals["teacher_execution_kappa"] = float(teacher_execution_kappa)
    if decisive_item_share is not None:
        signals["decisive_item_share"] = float(decisive_item_share)
    if dev_delta is not None:
        signals["dev_delta"] = float(dev_delta)
        signals["dev_minus_hidden"] = float(dev_delta) - float(target_delta)
    if subskill_max_delta is not None:
        signals["subskill_advantage"] = float(subskill_max_delta) - float(target_delta)
    return signals
