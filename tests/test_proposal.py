"""The adaptive proposal engine: does the search actually adapt?"""

from __future__ import annotations

import math

import pytest

from cooperative_distillation.algorithms.gp import GaussianProcess, cholesky, cho_solve
from cooperative_distillation.algorithms.proposal import (DesignSpace, Observation,
                                                         ProposalEngine, RoundConfig,
                                                         StrategyBandit,
                                                         TrustRegionState, halton)


def test_design_space_roundtrip_is_stable():
    space = DesignSpace()
    for cfg in (RoundConfig(),
                RoundConfig(dataset_size=24, learning_rate=2e-4, epochs=3,
                            lora_rank=8, lora_alpha=16,
                            composition={"direct_solution": 0.1,
                                         "error_correction": 0.6,
                                         "counterexample": 0.2, "transfer": 0.1})):
        back = space.decode(space.encode(cfg))
        assert back.dataset_size == cfg.dataset_size
        assert back.epochs == cfg.epochs
        assert back.lora_rank == cfg.lora_rank
        assert back.learning_rate == pytest.approx(cfg.learning_rate, rel=0.02)
        for key, value in cfg.normalised().composition.items():
            assert back.composition[key] == pytest.approx(value, abs=0.01)


def test_counts_sum_exactly_to_the_dataset_size():
    for size in range(20, 61):
        cfg = RoundConfig(dataset_size=size)
        assert sum(cfg.counts().values()) == size


def test_bounds_are_respected_for_every_halton_point():
    space = DesignSpace(size_min=20, size_max=60, epochs_min=1, epochs_max=4)
    for point in halton(64, space.dim):
        cfg = space.decode(point)
        assert 20 <= cfg.dataset_size <= 60
        assert 1 <= cfg.epochs <= 4
        assert 4 <= cfg.lora_rank <= 32
        assert space.lr_min * 0.99 <= cfg.learning_rate <= space.lr_max * 1.01
        assert cfg.lora_alpha >= cfg.lora_rank


def test_the_first_proposal_comes_from_the_ladder_not_a_surrogate():
    proposal = ProposalEngine().propose([], seed=1)
    assert proposal.source == "ladder"
    assert proposal.acquisition is None


def test_cause_gates_which_coordinates_may_move():
    engine = ProposalEngine()
    blocks, _ = engine.blocks_for("REVISE_TRAINING", "training")
    assert blocks == ["training"]
    blocks, _ = engine.blocks_for("REVISE_DATA", "data")
    assert blocks == ["data"]
    blocks, _ = engine.blocks_for("INCONCLUSIVE", "measurement")
    assert blocks == []


def test_a_measurement_problem_freezes_the_configuration_and_adds_repeats():
    engine = ProposalEngine()
    base = RoundConfig(repeat_runs=3)
    observations = [Observation(config=base, target_delta=0.01, transfer_delta=0.0,
                               retention_delta=0.0, decision="INCONCLUSIVE")]
    engine.register(observations[0])
    proposal = engine.propose(observations, last_decision="INCONCLUSIVE",
                              cause="measurement", seed=2)
    assert proposal.searched_blocks == []
    assert proposal.config.repeat_runs > base.repeat_runs
    assert proposal.config.dataset_size == base.dataset_size
    assert proposal.config.learning_rate == base.learning_rate


def test_a_flat_training_loss_raises_the_learning_rate_and_the_rank():
    engine = ProposalEngine()
    base = RoundConfig(learning_rate=5e-5, lora_rank=8, lora_alpha=16)
    obs = [Observation(config=base, target_delta=0.0, transfer_delta=0.0,
                       retention_delta=0.0, decision="REVISE_TRAINING")]
    engine.register(obs[0])
    proposal = engine.propose(obs, last_decision="REVISE_TRAINING", cause="training",
                              signals={"train_loss_drop": 0.01}, seed=3)
    assert proposal.config.learning_rate > base.learning_rate
    assert proposal.config.lora_rank >= base.lora_rank


def test_a_data_problem_shifts_composition_toward_counterexamples_and_transfer():
    engine = ProposalEngine()
    base = RoundConfig()
    obs = [Observation(config=base, target_delta=0.15, transfer_delta=0.0,
                       retention_delta=0.0, decision="REVISE_DATA")]
    engine.register(obs[0])
    proposal = engine.propose(obs, last_decision="REVISE_DATA", cause="data", seed=4)
    before = base.normalised().composition
    after = proposal.config.composition
    assert after["counterexample"] + after["transfer"] > \
        before["counterexample"] + before["transfer"]
    assert proposal.config.max_cluster_share <= base.max_cluster_share


def test_repeat_extends_training_and_keeps_the_dataset():
    engine = ProposalEngine()
    base = RoundConfig(epochs=2)
    obs = [Observation(config=base, target_delta=0.03, transfer_delta=0.02,
                       retention_delta=0.0, decision="REPEAT")]
    engine.register(obs[0])
    proposal = engine.propose(obs, last_decision="REPEAT", cause="", seed=5)
    assert proposal.config.epochs == 3
    assert proposal.config.dataset_size == base.dataset_size


def test_the_surrogate_takes_over_once_enough_rounds_exist():
    engine = ProposalEngine(min_observations=3)
    space = engine.space
    observations = []
    for i, point in enumerate(halton(6, space.dim, skip=3)):
        cfg = space.decode(point)
        # a smooth, learnable response so the surrogate can pass its own LOO gate
        utility = 0.3 - abs(space.encode(cfg)[6] - 0.5)
        observations.append(Observation(config=cfg, target_delta=utility,
                                        transfer_delta=utility,
                                        retention_delta=-0.001,
                                        decision="ACCEPT"))
        engine.register(observations[-1])
    proposal = engine.propose(observations, last_decision="ACCEPT", cause="", seed=9)
    assert proposal.source == "constrained_bayesian_optimisation"
    assert proposal.acquisition is not None and proposal.acquisition >= 0.0
    assert 0.0 <= proposal.feasibility <= 1.0
    assert proposal.surrogate["observations_used"] == len(observations)


def test_the_surrogate_avoids_configurations_that_break_retention():
    engine = ProposalEngine(min_observations=3, retention_margin=0.02)
    space = engine.space
    observations = []
    for i, point in enumerate(halton(8, space.dim, skip=11)):
        cfg = space.decode(point)
        high_lr = space.encode(cfg)[6]
        observations.append(Observation(
            config=cfg,
            target_delta=0.05 + 0.2 * high_lr,       # high lr looks great...
            transfer_delta=0.05 + 0.2 * high_lr,
            retention_delta=0.01 - 0.25 * high_lr,   # ...and destroys retention
            decision="ACCEPT" if high_lr < 0.4 else "ROLLBACK"))
        engine.register(observations[-1])
    proposal = engine.propose(observations, last_decision="ACCEPT", cause="", seed=13)
    if proposal.source == "constrained_bayesian_optimisation":
        assert proposal.predicted_retention is not None
        # the feasibility factor must have pulled the choice away from the top lr
        assert space.encode(proposal.config)[6] < 0.95


def test_trust_region_expands_on_success_and_shrinks_on_failure():
    tr = TrustRegionState(radius=0.4, success_tolerance=2, failure_tolerance=2)
    assert tr.update(True) == "kept"
    assert tr.update(True) == "expanded"
    assert tr.radius > 0.4
    radius = tr.radius
    assert tr.update(False) == "kept"
    assert tr.update(False) == "shrunk"
    assert tr.radius < radius


def test_trust_region_restarts_instead_of_collapsing():
    tr = TrustRegionState(radius=0.06, radius_min=0.05, failure_tolerance=1)
    tr.update(False)
    action = tr.update(False)
    assert action in ("shrunk", "restarted")
    assert tr.radius >= tr.radius_min


def test_the_bandit_prefers_the_strategy_that_worked():
    bandit = StrategyBandit()
    for _ in range(6):
        bandit.observe("contrastive_correction", 0.25)
        bandit.observe("worked_examples", -0.05)
    wins = 0
    for seed in range(40):
        choice, _ = bandit.choose(seed=seed)
        wins += 1 if choice == "contrastive_correction" else 0
    assert wins >= 20
    assert bandit.summary()["contrastive_correction"]["pulls"] == 6


def test_the_bandit_still_explores_an_untried_strategy():
    bandit = StrategyBandit()
    bandit.observe("contrastive_correction", 0.02)
    picks = {bandit.choose(seed=s)[0] for s in range(60)}
    assert len(picks) > 1


def test_gp_interpolates_its_training_points():
    xs = [[0.0], [0.25], [0.5], [0.75], [1.0]]
    ys = [0.0, 0.4, 0.8, 0.4, 0.0]
    gp = GaussianProcess(1, noise_grid=(1e-6,)).fit(xs, ys)
    for x, y in zip(xs, ys):
        mu, var = gp.predict(x)
        assert mu == pytest.approx(y, abs=0.05)
        assert var >= 0.0


def test_gp_variance_grows_away_from_the_data():
    gp = GaussianProcess(1).fit([[0.0], [0.1], [0.2]], [0.0, 0.1, 0.2])
    _, near = gp.predict([0.15])
    _, far = gp.predict([0.95])
    assert far > near


def test_cholesky_solves_a_known_system():
    matrix = [[4.0, 2.0], [2.0, 3.0]]
    low = cholesky(matrix)
    solution = cho_solve(low, [10.0, 8.0])
    # verify by substitution rather than by recomputing the solver
    assert matrix[0][0] * solution[0] + matrix[0][1] * solution[1] == pytest.approx(10.0)
    assert matrix[1][0] * solution[0] + matrix[1][1] * solution[1] == pytest.approx(8.0)


def test_cholesky_rejects_a_non_positive_definite_matrix():
    with pytest.raises(ValueError):
        cholesky([[1.0, 2.0], [2.0, 1.0]])


def test_halton_is_deterministic_and_inside_the_unit_cube():
    a, b = halton(16, 4), halton(16, 4)
    assert a == b
    assert all(0.0 <= v < 1.0 for row in a for v in row)
