"""The round decision: a deterministic, ordered rule cascade.

Section 10 of the plan demands that a round is not judged by feeling.  This
module is the implementation of that demand.  It takes item-level paired
outcomes plus training telemetry and returns one of the six statuses together
with the reason codes that produced it.

Properties that matter more than the individual thresholds:

* **Ordered, first-match-wins.**  Integrity beats regression, regression beats
  power, power beats everything else.  A round can never be accepted because a
  later rule liked the numbers.
* **Statistical, not arithmetic.**  A delta above the threshold is necessary
  but not sufficient; it must also survive a paired test with Holm correction
  across the metric family, and retention is judged with a one-sided
  non-inferiority test against the pre-registered margin, which is the only
  correct framing for "must not drop by more than x".
* **Underpowered is a verdict, not a gap.**  If the minimal detectable effect
  exceeds the required gain, the round returns ``INCONCLUSIVE`` with
  ``UNDERPOWERED`` instead of a coin flip dressed up as a result.
* **Pure function.**  ``assess`` has no I/O and no clock; the same inputs
  always yield the same decision, which is what makes the stored history
  auditable.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from . import stats as st
from .attribution import AttributionResult

__all__ = ["STATUSES", "DISPOSITIONS", "CHAINS", "Thresholds", "MetricSample",
           "MetricAssessment", "RoundDecision", "assess"]

STATUSES = ("ACCEPT", "REPEAT", "REVISE_DATA", "REVISE_TRAINING", "ROLLBACK",
            "INCONCLUSIVE")

#: What happened to the adapter, as distinct from what the statistics said.
#: A round can be statistically inconclusive and still have produced something
#: worth one more look -- that is a *candidate*, not a success, and the report
#: must not blur the two.
DISPOSITIONS = ("ACCEPTED", "CANDIDATE", "REJECTED", "ROLLED_BACK")

#: Which chain the adapter belongs to.  The accepted chain carries only
#: confirmed rounds; the candidate branch is isolated and is either promoted by a
#: confirmation round or discarded.
CHAINS = ("accepted", "candidate", "none")


@dataclass
class Thresholds:
    """Pre-registered success criteria.  Frozen before the run starts.

    The teachers are never allowed to see or change these values during a run
    (plan section 17, rule 9); :mod:`cooperative_distillation.preregistration`
    enforces that with a hash.
    """

    minimum_target_gain: float = 0.05
    minimum_transfer_gain: float = 0.03
    maximum_retention_loss: float = 0.02
    alpha: float = 0.05
    power: float = 0.80
    require_significance: bool = True
    max_pass_rate_sd: float = 0.05
    max_flip_rate: float = 0.25
    max_memorisation: float = 0.35
    max_duplicate_share: float = 0.25
    min_teacher_kappa: float = 0.20
    bootstrap_iterations: int = 4000
    bootstrap_seed: int = 20260730

    def as_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass
class MetricSample:
    """Paired per-item scores for one metric family."""

    name: str
    before: Sequence[float]
    after: Sequence[float]
    threshold: float = 0.0          # required gain (or allowed loss for retention)
    kind: str = "gain"              # "gain" | "noninferiority"

    def __post_init__(self) -> None:
        if len(self.before) != len(self.after):
            raise ValueError("metric %r: paired vectors of unequal length" % self.name)


@dataclass
class MetricAssessment:
    name: str
    n: int
    before: float
    after: float
    delta: float
    ci_low: float
    ci_high: float
    p_value: float
    mcnemar: Dict[str, float]
    bayes: Dict[str, float]
    wilson_before: Tuple[float, float]
    wilson_after: Tuple[float, float]
    mde: float
    sd_diff: float
    required_n: int
    meets_threshold: bool
    significant: bool = False
    adjusted_p: Optional[float] = None
    noninferior: Optional[bool] = None

    def as_dict(self) -> Dict[str, object]:
        return {
            "name": self.name,
            "n": self.n,
            "score_before": round(self.before, 6),
            "score_after": round(self.after, 6),
            "delta": round(self.delta, 6),
            "ci95": [round(self.ci_low, 6), round(self.ci_high, 6)],
            "p_value": round(self.p_value, 6),
            "adjusted_p": None if self.adjusted_p is None else round(self.adjusted_p, 6),
            "significant": self.significant,
            "meets_threshold": self.meets_threshold,
            "noninferior": self.noninferior,
            "mcnemar": {k: round(v, 6) for k, v in self.mcnemar.items()},
            "bayes": self.bayes,
            "wilson_before": [round(self.wilson_before[0], 4), round(self.wilson_before[1], 4)],
            "wilson_after": [round(self.wilson_after[0], 4), round(self.wilson_after[1], 4)],
            "minimal_detectable_effect": round(self.mde, 6),
            "sd_diff": round(self.sd_diff, 6),
            "required_n_for_threshold": self.required_n,
        }


@dataclass
class RoundDecision:
    status: str
    reason_codes: List[str]
    explanation: List[str]
    metrics: Dict[str, Dict[str, object]]
    holm: Dict[str, Dict[str, object]]
    thresholds: Dict[str, object]
    attribution: Optional[Dict[str, object]]
    recommended_actions: List[str]
    keep_adapter: bool
    rollback: bool
    invalidated: bool
    integrity: Dict[str, object]
    stability: Dict[str, float]
    signals: Dict[str, float]
    inputs_digest: str
    evidence_class: str = "REAL"
    disposition: str = "REJECTED"
    chain: str = "none"
    candidate_adapter: bool = False
    confirms_round: str = ""
    hypothesis_digest: str = ""

    def as_dict(self) -> Dict[str, object]:
        return {
            "status": self.status,
            "disposition": self.disposition,
            "chain": self.chain,
            "candidate_adapter": self.candidate_adapter,
            "confirms_round": self.confirms_round,
            "hypothesis_digest": self.hypothesis_digest,
            "reason_codes": self.reason_codes,
            "explanation": self.explanation,
            "metrics": self.metrics,
            "holm": self.holm,
            "thresholds": self.thresholds,
            "attribution": self.attribution,
            "recommended_actions": self.recommended_actions,
            "keep_adapter": self.keep_adapter,
            "rollback": self.rollback,
            "invalidated": self.invalidated,
            "integrity": self.integrity,
            "stability": self.stability,
            "signals": {k: round(v, 6) for k, v in self.signals.items()},
            "inputs_digest": self.inputs_digest,
            "evidence_class": self.evidence_class,
        }


def _digest(payload: object) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _assess_metric(sample: MetricSample, th: Thresholds) -> MetricAssessment:
    paired = st.paired_bootstrap(sample.before, sample.after,
                                 iterations=th.bootstrap_iterations,
                                 seed=th.bootstrap_seed, confidence=1.0 - th.alpha)
    losses, gains, ties = st.discordance(sample.before, sample.after)
    mc = st.mcnemar(losses, gains)
    bayes_margin = (-sample.threshold if sample.kind == "noninferiority"
                    else sample.threshold)
    bayes = st.bayesian_paired_delta(losses, gains, ties, margin=bayes_margin,
                                     seed=th.bootstrap_seed)
    n = len(sample.before)
    sd = paired.sd_diff or st.sd_diff_from_discordance(losses, gains, n)
    mde = st.mde_paired(n, sd, alpha=th.alpha, power=th.power)
    need = max(1e-6, abs(sample.threshold) if sample.threshold else th.minimum_target_gain)
    required = st.required_n_paired(need, sd, alpha=th.alpha, power=th.power)
    if sample.kind == "noninferiority":
        meets = paired.delta >= -sample.threshold
    else:
        meets = paired.delta >= sample.threshold
    return MetricAssessment(
        name=sample.name,
        n=n,
        before=paired.mean_before,
        after=paired.mean_after,
        delta=paired.delta,
        ci_low=paired.ci_low,
        ci_high=paired.ci_high,
        p_value=mc.get("p_value", 1.0),
        mcnemar=mc,
        bayes=bayes,
        wilson_before=st.wilson_interval(math.fsum(sample.before), n, 1.0 - th.alpha),
        wilson_after=st.wilson_interval(math.fsum(sample.after), n, 1.0 - th.alpha),
        mde=mde,
        sd_diff=sd,
        required_n=required,
        meets_threshold=bool(meets),
    )


def assess(
    *,
    target: MetricSample,
    transfer: MetricSample,
    retention: MetricSample,
    thresholds: Optional[Thresholds] = None,
    attribution: Optional[AttributionResult] = None,
    stability: Optional[Mapping[str, float]] = None,
    signals: Optional[Mapping[str, float]] = None,
    leakage_detected: bool = False,
    leakage_detail: Optional[Mapping[str, object]] = None,
    preregistration_ok: bool = True,
    preregistration_detail: Optional[Mapping[str, object]] = None,
    dev: Optional[MetricSample] = None,
    evidence_class: str = "REAL",
    confirms_round: str = "",
    hypothesis_digest: str = "",
) -> RoundDecision:
    """Evaluate one completed round and return its status."""
    th = thresholds or Thresholds()
    sig = dict(signals or {})
    stab = dict(stability or {})

    samples: Dict[str, MetricSample] = {
        "target": MetricSample("target", target.before, target.after,
                               th.minimum_target_gain, "gain"),
        "transfer": MetricSample("transfer", transfer.before, transfer.after,
                                 th.minimum_transfer_gain, "gain"),
        "retention": MetricSample("retention", retention.before, retention.after,
                                  th.maximum_retention_loss, "noninferiority"),
    }
    if dev is not None:
        samples["development"] = MetricSample("development", dev.before, dev.after,
                                              th.minimum_target_gain, "gain")

    assessed = {name: _assess_metric(s, th) for name, s in samples.items()}

    # multiplicity correction over the improvement family only; retention is a
    # gate, not a claim of improvement
    family = {k: assessed[k].p_value for k in ("target", "transfer")}
    holm = st.holm_bonferroni(family, alpha=th.alpha)
    for name, row in holm.items():
        assessed[name].significant = bool(row["reject"])
        assessed[name].adjusted_p = float(row["adjusted_p"])

    ni = st.noninferiority(retention.before, retention.after, th.maximum_retention_loss,
                           iterations=th.bootstrap_iterations, seed=th.bootstrap_seed,
                           alpha=th.alpha)
    assessed["retention"].noninferior = bool(ni["established"])

    tgt, xfer, ret = assessed["target"], assessed["transfer"], assessed["retention"]

    codes: List[str] = []
    why: List[str] = []
    actions: List[str] = []
    status: Optional[str] = None
    invalidated = False

    integrity = {
        "leakage_detected": bool(leakage_detected),
        "leakage_detail": dict(leakage_detail or {}),
        "preregistration_ok": bool(preregistration_ok),
        "preregistration_detail": dict(preregistration_detail or {}),
        "retention_noninferiority": ni,
    }

    # ---- rule 0: integrity -------------------------------------------------
    if leakage_detected:
        status = "REVISE_DATA"
        invalidated = True
        codes.append("DATA_LEAKAGE")
        why.append("Training data overlaps the held-out pool; the measured gain "
                   "cannot be attributed to learning.")
        actions += ["invalidate_round", "regenerate_dataset", "audit_pool_separation"]
    elif not preregistration_ok:
        status = "REVISE_DATA"
        invalidated = True
        codes.append("PREREGISTRATION_MISMATCH")
        why.append("The success criteria in use do not match the pre-registered "
                   "hash; the round cannot be scored.")
        actions += ["invalidate_round", "restore_preregistration"]

    # ---- rule 1: regression ------------------------------------------------
    if status is None:
        if not ni["established"] and ret.delta < -th.maximum_retention_loss:
            status = "ROLLBACK"
            codes.append("RETENTION_LOSS")
            why.append("Retention fell by %.3f, past the allowed %.3f, and "
                       "non-inferiority could not be established."
                       % (-ret.delta, th.maximum_retention_loss))
            actions += ["rollback_adapter", "reduce_learning_rate", "broaden_dataset"]
        elif tgt.ci_high < 0.0:
            status = "ROLLBACK"
            codes.append("TARGET_REGRESSION")
            why.append("The target skill got worse (upper bound of the 95%% "
                       "interval is %.3f)." % tgt.ci_high)
            actions += ["rollback_adapter", "reduce_learning_rate"]

    # ---- rule 2: power -----------------------------------------------------
    if status is None:
        if tgt.mde > th.minimum_target_gain and abs(tgt.delta) < tgt.mde:
            status = "INCONCLUSIVE"
            codes.append("UNDERPOWERED")
            why.append("With %d items the smallest detectable effect is %.3f, "
                       "larger than the required %.3f; the observed %.3f cannot "
                       "be distinguished from noise."
                       % (tgt.n, tgt.mde, th.minimum_target_gain, tgt.delta))
            actions += ["enlarge_evaluation_pools",
                        "increase_repeat_runs",
                        "narrow_skill_definition"]

    # ---- rule 3: measurement stability ------------------------------------
    if status is None:
        sd = float(stab.get("pass_rate_sd", 0.0))
        flip = float(stab.get("flip_rate", 0.0))
        if sd > th.max_pass_rate_sd or flip > th.max_flip_rate:
            status = "INCONCLUSIVE"
            codes.append("UNSTABLE_MEASUREMENT")
            why.append("Repeat runs disagree (pass-rate sd %.3f, item flip rate "
                       "%.3f); the measurement moved, not necessarily the model."
                       % (sd, flip))
            actions += ["increase_repeat_runs", "fix_decoding_parameters",
                        "harden_scoring"]

    # ---- rule 4: memorisation ---------------------------------------------
    if status is None:
        mem = float(sig.get("memorisation", 0.0))
        dup = float(sig.get("duplicate_share", 0.0))
        if mem > th.max_memorisation:
            status = "REVISE_DATA"
            codes.append("MEMORISATION")
            why.append("Student answers reuse training wording (overlap %.2f > "
                       "%.2f); the gain is recall, not skill."
                       % (mem, th.max_memorisation))
            actions += ["increase_diversity", "shorten_target_answers",
                        "add_counterexamples"]
        elif dup > th.max_duplicate_share:
            status = "REVISE_DATA"
            codes.append("DATASET_REDUNDANCY")
            why.append("Near-identical variants make up %.2f of the dataset, "
                       "above the allowed %.2f." % (dup, th.max_duplicate_share))
            actions += ["increase_diversity", "tighten_duplicate_ceiling"]

    # ---- rule 5: accept ----------------------------------------------------
    if status is None:
        sig_ok = (tgt.significant and xfer.significant) if th.require_significance else True
        if (tgt.meets_threshold and xfer.meets_threshold
                and ret.noninferior and sig_ok):
            status = "ACCEPT"
            codes.append("TARGET_AND_TRANSFER_GAIN")
            why.append("Target +%.3f and transfer +%.3f both clear the "
                       "pre-registered thresholds and survive Holm correction; "
                       "retention is non-inferior within %.3f."
                       % (tgt.delta, xfer.delta, th.maximum_retention_loss))
            actions += ["keep_adapter", "confirm_by_repetition", "advance_curriculum"]
        elif tgt.meets_threshold and ret.noninferior and not xfer.meets_threshold:
            codes.append("NO_TRANSFER")
            why.append("The target skill improved by %.3f but unseen variants only "
                       "by %.3f (required %.3f)."
                       % (tgt.delta, xfer.delta, th.minimum_transfer_gain))
        elif tgt.meets_threshold and not sig_ok:
            codes.append("NOT_SIGNIFICANT")
            why.append("Target delta %.3f clears the threshold but not the "
                       "significance test after correction (adjusted p = %s)."
                       % (tgt.delta, tgt.adjusted_p))

    # ---- rule 6: positive but insufficient -> repeat -----------------------
    if status is None:
        val_delta = float(sig.get("val_loss_delta", -1.0))
        trending = tgt.delta > 0.0 and xfer.delta >= 0.0
        cause = attribution.cause if attribution else "undetermined"
        if trending and val_delta < 0.0 and cause not in ("data",):
            status = "REPEAT"
            codes.append("POSITIVE_TREND_UNDERDOSED")
            why.append("Direction is right (target +%.3f, transfer +%.3f) and "
                       "validation loss is still falling; the intervention was "
                       "probably too short." % (tgt.delta, xfer.delta))
            actions += ["extend_training", "keep_dataset", "keep_adapter_provisionally"]

    # ---- rule 7: cause-driven revision ------------------------------------
    if status is None:
        cause = attribution.cause if attribution else "undetermined"
        if cause == "data":
            status = "REVISE_DATA"
            codes.append("CAUSE_DATA")
            why.append("Attribution points at the dataset (p = %.2f)."
                       % attribution.posterior.get("data", 0.0))
            actions += ["increase_diversity", "add_counterexamples",
                        "rebalance_difficulty"]
        elif cause == "training":
            status = "REVISE_TRAINING"
            codes.append("CAUSE_TRAINING")
            why.append("Attribution points at the training configuration (p = %.2f)."
                       % attribution.posterior.get("training", 0.0))
            actions += ["adjust_learning_rate", "adjust_lora_rank",
                        "check_sequence_length"]
        elif cause == "measurement":
            status = "INCONCLUSIVE"
            codes.append("CAUSE_MEASUREMENT")
            why.append("Attribution points at the measurement (p = %.2f)."
                       % attribution.posterior.get("measurement", 0.0))
            actions += ["enlarge_evaluation_pools", "increase_repeat_runs"]
        elif cause == "capacity":
            status = "INCONCLUSIVE"
            codes.append("CAUSE_CAPACITY")
            why.append("Repeated valid strategies did not produce transfer; a "
                       "capacity limit of this student is the leading explanation "
                       "(p = %.2f)." % attribution.posterior.get("capacity", 0.0))
            actions += ["decompose_skill", "build_intermediate_curriculum",
                        "compare_other_student", "document_negative_result"]

    # ---- fallback ----------------------------------------------------------
    if status is None:
        status = "INCONCLUSIVE"
        codes.append("NO_DOMINANT_CAUSE")
        why.append("No rule matched decisively; the round yields no directive "
                   "conclusion.")
        actions += ["increase_repeat_runs", "enlarge_evaluation_pools"]

    keep = status in ("ACCEPT", "REPEAT")
    rollback = status == "ROLLBACK"

    # ---- disposition: what happens to the adapter -------------------------
    # A positive but underpowered round is the situation micro-training exists
    # for: too small to claim, too promising to throw away.  It becomes an
    # isolated candidate -- kept out of the accepted chain, no success claimed,
    # and only promoted by a confirmation round that re-tests the *same*
    # pre-registered hypothesis.
    positive_direction = (tgt.delta > 0.0 and xfer.delta >= 0.0)
    integrity_ok = not invalidated and not leakage_detected and preregistration_ok
    memorisation_ok = float(sig.get("memorisation", 0.0)) <= th.max_memorisation
    candidate = False
    if status == "ACCEPT":
        disposition, chain = "ACCEPTED", "accepted"
    elif status == "ROLLBACK":
        disposition, chain = "ROLLED_BACK", "none"
    elif (status == "INCONCLUSIVE" and "UNDERPOWERED" in codes
            and positive_direction and bool(ret.noninferior)
            and integrity_ok and memorisation_ok):
        disposition, chain, candidate = "CANDIDATE", "candidate", True
        codes.append("POSITIVE_BUT_UNDERPOWERED")
        why.append("Direction is right (target %+.3f, transfer %+.3f) and retention "
                   "holds, but the effect is below what %d items can resolve. Kept "
                   "as an isolated candidate, not as a success: a confirmation "
                   "round must re-test the same pre-registered hypothesis before "
                   "anything is claimed." % (tgt.delta, xfer.delta, tgt.n))
        actions = ["retain_candidate_adapter", "run_confirmation_round",
                   "keep_hypothesis_unchanged", "enlarge_evaluation_pools"] + actions
    elif status == "REPEAT":
        disposition, chain, candidate = "CANDIDATE", "candidate", True
        actions = ["retain_candidate_adapter", "run_confirmation_round"] + actions
    else:
        disposition, chain = "REJECTED", "none"

    if confirms_round and disposition == "ACCEPTED":
        why.append("This round confirmed candidate %s under the same hypothesis; "
                   "the candidate is promoted into the accepted chain."
                   % confirms_round)
        codes.append("CANDIDATE_CONFIRMED")
    elif confirms_round and disposition != "CANDIDATE":
        why.append("This round was the confirmation of candidate %s and did not "
                   "confirm it; the candidate is discarded." % confirms_round)
        codes.append("CANDIDATE_NOT_CONFIRMED")
        actions = ["discard_candidate_adapter"] + actions

    payload = {
        "thresholds": th.as_dict(),
        "metrics": {k: v.as_dict() for k, v in assessed.items()},
        "stability": stab,
        "signals": sig,
        "integrity": {k: v for k, v in integrity.items() if k != "leakage_detail"},
        "attribution": attribution.as_dict() if attribution else None,
    }

    # de-duplicate actions, preserve order
    seen = set()
    ordered_actions = [a for a in actions if not (a in seen or seen.add(a))]

    return RoundDecision(
        status=status,
        reason_codes=codes,
        explanation=why,
        metrics={k: v.as_dict() for k, v in assessed.items()},
        holm=holm,
        thresholds=th.as_dict(),
        attribution=attribution.as_dict() if attribution else None,
        recommended_actions=ordered_actions,
        keep_adapter=keep,
        rollback=rollback,
        invalidated=invalidated,
        integrity=integrity,
        stability=stab,
        signals=sig,
        inputs_digest=_digest(payload),
        evidence_class=evidence_class,
        disposition=disposition,
        chain=chain,
        candidate_adapter=candidate,
        confirms_round=confirms_round,
        hypothesis_digest=hypothesis_digest,
    )
