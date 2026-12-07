"""The decision cascade and the cause attribution.

The cascade is the component with the most ways to be quietly wrong, so these
tests pin the *order* of the rules as much as their individual behaviour: a
regression must beat a gain, an integrity failure must beat everything, and an
underpowered comparison must never be reported as a result.
"""

from __future__ import annotations

import pytest

from cooperative_distillation.algorithms.attribution import CauseAttributor, build_signals
from cooperative_distillation.algorithms.decision import (MetricSample, Thresholds,
                                                          assess)

FAST = Thresholds(bootstrap_iterations=800)


def vec(passing: int, total: int) -> list:
    return [1.0] * passing + [0.0] * (total - passing)


def test_a_clear_win_is_accepted():
    out = assess(
        target=MetricSample("target", vec(30, 300), vec(120, 300)),
        transfer=MetricSample("transfer", vec(30, 300), vec(90, 300)),
        retention=MetricSample("retention", vec(240, 300), vec(240, 300)),
        thresholds=FAST,
        stability={"pass_rate_sd": 0.01, "flip_rate": 0.05},
        signals={"memorisation": 0.05, "val_loss_delta": -0.1})
    assert out.status == "ACCEPT"
    assert "TARGET_AND_TRANSFER_GAIN" in out.reason_codes
    assert out.keep_adapter is True
    assert out.rollback is False


def test_retention_damage_forces_rollback_even_with_a_large_target_gain():
    out = assess(
        target=MetricSample("target", vec(30, 300), vec(150, 300)),
        transfer=MetricSample("transfer", vec(30, 300), vec(120, 300)),
        retention=MetricSample("retention", vec(240, 300), vec(150, 300)),
        thresholds=FAST,
        stability={"pass_rate_sd": 0.01, "flip_rate": 0.05})
    assert out.status == "ROLLBACK"
    assert "RETENTION_LOSS" in out.reason_codes
    assert out.rollback is True
    assert "rollback_adapter" in out.recommended_actions


def test_target_regression_forces_rollback():
    out = assess(
        target=MetricSample("target", vec(200, 300), vec(60, 300)),
        transfer=MetricSample("transfer", vec(100, 300), vec(100, 300)),
        retention=MetricSample("retention", vec(240, 300), vec(240, 300)),
        thresholds=FAST,
        stability={"pass_rate_sd": 0.01, "flip_rate": 0.05})
    assert out.status == "ROLLBACK"
    assert "TARGET_REGRESSION" in out.reason_codes


def test_leakage_beats_everything_including_a_perfect_result():
    out = assess(
        target=MetricSample("target", vec(30, 300), vec(280, 300)),
        transfer=MetricSample("transfer", vec(30, 300), vec(270, 300)),
        retention=MetricSample("retention", vec(240, 300), vec(250, 300)),
        thresholds=FAST, leakage_detected=True,
        leakage_detail={"hit_count": 3},
        stability={"pass_rate_sd": 0.01, "flip_rate": 0.02})
    assert out.status == "REVISE_DATA"
    assert out.reason_codes == ["DATA_LEAKAGE"]
    assert out.invalidated is True
    assert out.keep_adapter is False


def test_preregistration_mismatch_invalidates_the_round():
    out = assess(
        target=MetricSample("target", vec(30, 300), vec(280, 300)),
        transfer=MetricSample("transfer", vec(30, 300), vec(270, 300)),
        retention=MetricSample("retention", vec(240, 300), vec(250, 300)),
        thresholds=FAST, preregistration_ok=False,
        preregistration_detail={"differences": [{"field": "thresholds.alpha"}]})
    assert out.status == "REVISE_DATA"
    assert "PREREGISTRATION_MISMATCH" in out.reason_codes
    assert out.invalidated is True


def test_a_small_pool_yields_underpowered_not_a_verdict():
    out = assess(
        target=MetricSample("target", vec(4, 12), vec(6, 12)),
        transfer=MetricSample("transfer", vec(4, 12), vec(5, 12)),
        retention=MetricSample("retention", vec(9, 12), vec(9, 12)),
        thresholds=FAST, stability={"pass_rate_sd": 0.01, "flip_rate": 0.05})
    assert out.status == "INCONCLUSIVE"
    assert "UNDERPOWERED" in out.reason_codes
    assert out.metrics["target"]["minimal_detectable_effect"] > 0.05
    assert "enlarge_evaluation_pools" in out.recommended_actions


def test_unstable_repeats_yield_inconclusive():
    out = assess(
        target=MetricSample("target", vec(30, 300), vec(120, 300)),
        transfer=MetricSample("transfer", vec(30, 300), vec(90, 300)),
        retention=MetricSample("retention", vec(240, 300), vec(240, 300)),
        thresholds=FAST,
        stability={"pass_rate_sd": 0.14, "flip_rate": 0.45})
    assert out.status == "INCONCLUSIVE"
    assert "UNSTABLE_MEASUREMENT" in out.reason_codes


def test_memorisation_blocks_an_otherwise_perfect_round():
    out = assess(
        target=MetricSample("target", vec(30, 300), vec(200, 300)),
        transfer=MetricSample("transfer", vec(30, 300), vec(150, 300)),
        retention=MetricSample("retention", vec(240, 300), vec(240, 300)),
        thresholds=FAST,
        stability={"pass_rate_sd": 0.01, "flip_rate": 0.05},
        signals={"memorisation": 0.72})
    assert out.status == "REVISE_DATA"
    assert "MEMORISATION" in out.reason_codes
    assert "increase_diversity" in out.recommended_actions


def test_target_gain_without_transfer_is_not_accepted():
    out = assess(
        target=MetricSample("target", vec(30, 300), vec(150, 300)),
        transfer=MetricSample("transfer", vec(100, 300), vec(100, 300)),
        retention=MetricSample("retention", vec(240, 300), vec(240, 300)),
        thresholds=FAST,
        stability={"pass_rate_sd": 0.01, "flip_rate": 0.05},
        signals={"val_loss_delta": 0.2, "train_loss_drop": 0.4,
                 "train_fit_delta": 0.5, "transfer_delta": 0.0,
                 "dev_minus_hidden": 0.2, "memorisation": 0.2})
    assert out.status != "ACCEPT"
    assert "NO_TRANSFER" in out.reason_codes


def test_positive_trend_with_falling_validation_loss_asks_for_a_repeat():
    out = assess(
        target=MetricSample("target", vec(90, 300), vec(99, 300)),
        transfer=MetricSample("transfer", vec(90, 300), vec(96, 300)),
        retention=MetricSample("retention", vec(240, 300), vec(240, 300)),
        thresholds=FAST,
        stability={"pass_rate_sd": 0.01, "flip_rate": 0.05},
        signals={"val_loss_delta": -0.2})
    assert out.status == "REPEAT"
    assert "POSITIVE_TREND_UNDERDOSED" in out.reason_codes
    assert out.keep_adapter is True


def test_decision_is_a_pure_function_of_its_inputs():
    kwargs = dict(
        target=MetricSample("target", vec(30, 300), vec(120, 300)),
        transfer=MetricSample("transfer", vec(30, 300), vec(90, 300)),
        retention=MetricSample("retention", vec(240, 300), vec(240, 300)),
        thresholds=FAST, stability={"pass_rate_sd": 0.01, "flip_rate": 0.05})
    first, second = assess(**kwargs), assess(**kwargs)
    assert first.inputs_digest == second.inputs_digest
    assert first.as_dict() == second.as_dict()


def test_holm_correction_is_applied_to_the_improvement_family():
    out = assess(
        target=MetricSample("target", vec(30, 300), vec(120, 300)),
        transfer=MetricSample("transfer", vec(30, 300), vec(90, 300)),
        retention=MetricSample("retention", vec(240, 300), vec(240, 300)),
        thresholds=FAST, stability={"pass_rate_sd": 0.01, "flip_rate": 0.05})
    assert set(out.holm) == {"target", "transfer"}
    for row in out.holm.values():
        assert row["adjusted_p"] >= row["p_value"]


# --------------------------------------------------------------------------
# attribution
# --------------------------------------------------------------------------

def test_attribution_recognises_a_data_problem():
    result = CauseAttributor().attribute(build_signals(
        target_delta=0.18, transfer_delta=0.00, retention_delta=-0.01,
        dev_delta=0.22, train_fit_delta=0.45,
        train_loss_first=2.0, train_loss_final=1.1,
        memorisation=0.55, duplicate_share=0.32,
        pass_rate_sd=0.01, flip_rate=0.04, mde=0.03,
        teacher_execution_kappa=0.7, decisive_item_share=0.08))
    assert result.cause == "data"
    assert result.posterior["data"] > result.posterior["training"]
    assert result.top_evidence()


def test_attribution_recognises_a_training_problem():
    result = CauseAttributor().attribute(build_signals(
        target_delta=0.00, transfer_delta=0.00, retention_delta=0.00,
        train_fit_delta=0.01,
        train_loss_first=1.9, train_loss_final=1.88,
        val_loss_first=1.9, val_loss_final=1.95,
        grad_norm_cv=0.9, pass_rate_sd=0.01, flip_rate=0.03, mde=0.03,
        teacher_execution_kappa=0.7, decisive_item_share=0.05))
    assert result.cause == "training"


def test_attribution_recognises_a_measurement_problem():
    result = CauseAttributor().attribute(build_signals(
        target_delta=0.02, transfer_delta=0.02, retention_delta=0.0,
        train_fit_delta=0.09, train_loss_first=2.0, train_loss_final=1.6,
        pass_rate_sd=0.13, flip_rate=0.48, mde=0.22,
        memorisation=0.05, duplicate_share=0.05,
        teacher_execution_kappa=0.05, decisive_item_share=0.4))
    assert result.cause == "measurement"
    assert result.posterior["measurement"] > result.posterior["data"]


def test_attribution_recognises_a_capacity_limit():
    result = CauseAttributor().attribute(build_signals(
        target_delta=0.01, transfer_delta=0.0, retention_delta=0.0,
        train_fit_delta=0.4, train_loss_first=2.0, train_loss_final=1.0,
        pass_rate_sd=0.01, flip_rate=0.05, mde=0.03,
        subskill_max_delta=0.22,
        distinct_data_strategies=4, distinct_training_configs=4,
        consecutive_failures=4,
        teacher_execution_kappa=0.7, decisive_item_share=0.08,
        memorisation=0.05, duplicate_share=0.05))
    assert result.cause == "capacity"


def test_attribution_refuses_when_the_evidence_is_ambiguous():
    result = CauseAttributor(min_margin=0.9).attribute(build_signals(
        target_delta=0.05, transfer_delta=0.03, retention_delta=0.0))
    assert result.cause == "undetermined"
    assert result.confident is False


def test_attribution_reports_missing_signals_instead_of_inventing_them():
    result = CauseAttributor().attribute(build_signals(
        target_delta=0.05, transfer_delta=0.03, retention_delta=0.0))
    assert "train_loss_drop" in result.missing_signals
    assert "memorisation" in result.missing_signals
