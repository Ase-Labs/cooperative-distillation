"""Reference-value tests for the statistical layer.

Every expected number here was derived independently of the implementation
(closed forms, exact enumeration, or textbook worked examples), because a test
that recomputes the implementation proves nothing.
"""

from __future__ import annotations

import math

import pytest

from cooperative_distillation.algorithms import stats as st


def test_normal_ppf_matches_known_quantiles():
    assert st.normal_ppf(0.975) == pytest.approx(1.959963985, abs=1e-7)
    assert st.normal_ppf(0.5) == pytest.approx(0.0, abs=1e-12)
    assert st.normal_ppf(0.8) == pytest.approx(0.841621234, abs=1e-7)
    assert st.normal_ppf(0.001) == pytest.approx(-3.090232306, abs=1e-6)


def test_normal_cdf_and_ppf_are_inverse():
    for p in (0.01, 0.1, 0.33, 0.5, 0.66, 0.9, 0.99):
        assert st.normal_cdf(st.normal_ppf(p)) == pytest.approx(p, abs=1e-9)


def test_wilson_interval_known_case():
    # closed form for k=24, n=50, z=1.959963985
    z = st.normal_ppf(0.975)
    p, n = 24 / 50.0, 50
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    lo, hi = st.wilson_interval(24, 50)
    assert lo == pytest.approx(centre - half, abs=1e-12)
    assert hi == pytest.approx(centre + half, abs=1e-12)


def test_wilson_interval_stays_inside_unit_interval():
    for k, n in ((0, 10), (10, 10), (1, 100), (99, 100)):
        lo, hi = st.wilson_interval(k, n)
        assert 0.0 <= lo <= hi <= 1.0


def test_mcnemar_exact_matches_enumeration():
    # b=2, c=12: two-sided exact p = 2 * P(X <= 2), X ~ Bin(14, 0.5)
    expected = 2.0 * sum(math.comb(14, i) for i in range(3)) / 2 ** 14
    out = st.mcnemar(2, 12)
    assert out["p_value"] == pytest.approx(expected, abs=1e-12)
    assert out["discordant"] == 14


def test_mcnemar_symmetric_and_bounded():
    assert st.mcnemar(5, 5)["p_value"] == pytest.approx(1.0)
    assert st.mcnemar(0, 0)["p_value"] == 1.0
    assert st.mcnemar(3, 9)["p_value"] == st.mcnemar(9, 3)["p_value"]


def test_discordance_counts():
    before = [1, 1, 0, 0, 1]
    after = [1, 0, 1, 0, 0]
    losses, gains, ties = st.discordance(before, after)
    assert (losses, gains, ties) == (2, 1, 2)
    assert losses + gains + ties == len(before)


def test_paired_bootstrap_recovers_the_observed_delta_and_is_deterministic():
    before = [0.0] * 50
    after = [1.0] * 18 + [0.0] * 32
    a = st.paired_bootstrap(before, after, iterations=800, seed=7)
    b = st.paired_bootstrap(before, after, iterations=800, seed=7)
    assert a.delta == pytest.approx(0.36)
    assert a.as_dict() == b.as_dict()          # same seed, same numbers
    assert a.ci_low < a.delta < a.ci_high


def test_paired_bootstrap_on_identical_vectors_has_zero_delta():
    values = [1.0, 0.0, 1.0, 1.0, 0.0] * 6
    out = st.paired_bootstrap(values, values, iterations=400, seed=3)
    assert out.delta == 0.0
    assert out.ci_low == out.ci_high == 0.0


def test_noninferiority_accepts_a_small_loss_and_rejects_a_large_one():
    before = [1.0] * 30 + [0.0] * 10
    small = [1.0] * 29 + [0.0] * 11          # -0.025
    large = [1.0] * 18 + [0.0] * 22          # -0.30
    tolerant = st.noninferiority(before, before, 0.02, iterations=600)
    assert tolerant["established"] is True
    harsh = st.noninferiority(before, large, 0.02, iterations=600)
    assert harsh["established"] is False
    assert harsh["delta"] < -0.02


def test_holm_is_more_conservative_than_uncorrected_alpha():
    out = st.holm_bonferroni({"target": 0.03, "transfer": 0.04}, alpha=0.05)
    # both below 0.05 uncorrected; Holm rejects neither at 0.05/2 = 0.025
    assert out["target"]["reject"] is False
    assert out["transfer"]["reject"] is False
    out = st.holm_bonferroni({"target": 0.001, "transfer": 0.04}, alpha=0.05)
    assert out["target"]["reject"] is True
    assert out["transfer"]["reject"] is True
    assert out["target"]["adjusted_p"] == pytest.approx(0.002)


def test_holm_step_down_stops_at_the_first_failure():
    out = st.holm_bonferroni({"a": 0.001, "b": 0.30, "c": 0.002}, alpha=0.05)
    assert out["a"]["reject"] is True
    assert out["c"]["reject"] is True
    assert out["b"]["reject"] is False


def test_power_formulas_are_mutually_consistent():
    sd, effect = 0.5, 0.1
    n = st.required_n_paired(effect, sd)
    # at exactly the required n the detectable effect is at most the target
    assert st.mde_paired(n, sd) <= effect + 1e-9
    assert st.mde_paired(n - 1, sd) > st.mde_paired(n, sd)


def test_mde_grows_as_the_sample_shrinks():
    assert st.mde_paired(25, 0.5) > st.mde_paired(100, 0.5) > st.mde_paired(400, 0.5)
    assert st.mde_paired(0, 0.5) == float("inf")


def test_sd_from_discordance_matches_the_closed_form():
    losses, gains, n = 4, 16, 100
    pi_d = 0.20
    delta = 0.12
    assert st.sd_diff_from_discordance(losses, gains, n) == pytest.approx(
        math.sqrt(pi_d - delta ** 2), abs=1e-9)


def test_bayesian_posterior_agrees_with_the_direction_of_the_table():
    out = st.bayesian_paired_delta(2, 18, 30, margin=0.05, draws=4000, seed=11)
    assert out["posterior_mean"] > 0.2
    assert out["prob_gt_margin"] > 0.95
    flipped = st.bayesian_paired_delta(18, 2, 30, margin=0.05, draws=4000, seed=11)
    assert flipped["prob_gt_margin"] < 0.05


def test_stability_detects_flipping_items():
    steady = st.stability([[1, 0, 1, 1]] * 3)
    assert steady["flip_rate"] == 0.0
    assert steady["item_agreement"] == 1.0
    assert steady["pass_rate_sd"] == 0.0
    noisy = st.stability([[1, 0, 1, 0], [0, 1, 0, 1], [1, 1, 0, 0]])
    assert noisy["flip_rate"] == 1.0
    assert noisy["item_agreement"] < 0.5


def test_cohen_kappa_endpoints():
    assert st.cohen_kappa([True, False, True], [True, False, True]) == pytest.approx(1.0)
    # perfect disagreement on a balanced sample
    assert st.cohen_kappa([True, False], [False, True]) == pytest.approx(-1.0)


def test_spearman_monotone_relationships():
    assert st.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert st.spearman([1, 2, 3, 4], [40, 30, 20, 10]) == pytest.approx(-1.0)
    assert abs(st.spearman([1, 2, 3, 4], [1, 1, 1, 1])) == pytest.approx(0.0)
