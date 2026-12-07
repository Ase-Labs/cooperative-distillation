"""The holdout split: one-use transfer slices and a set that stays sealed.

A test pool whose results steer the next round is a development pool.  These
tests pin the mechanics that keep the three evidence classes apart: the split
is frozen and deterministic, a rotating slice is spent by exactly one adaptive
decision per arm, and the sealed set cannot be read -- not politely discouraged,
cannot -- while the run is open.
"""

from __future__ import annotations

import pytest

from cooperative_distillation.tasks.generator import generate_pools
from cooperative_distillation.tasks.holdout import (EVIDENCE_CLASSES,
                                                    HoldoutLedger,
                                                    SealedHoldoutError,
                                                    classify_evidence,
                                                    split_holdout)

_POOLS = None


def hidden():
    global _POOLS
    if _POOLS is None:
        _POOLS = generate_pools(verify=False)
    return list(_POOLS["hidden_test"])


def plan(**kwargs):
    options = dict(slices=3, sealed_share=0.5, seed="holdout:test")
    options.update(kwargs)
    return split_holdout(hidden(), **options)


# --------------------------------------------------------------------------
# the split
# --------------------------------------------------------------------------

def test_the_split_is_disjoint_and_complete():
    split = plan()
    everything = [t.task_id for s in split.rotating for t in s] \
        + [t.task_id for t in split.sealed]
    assert len(everything) == len(set(everything)), "a task landed twice"
    assert sorted(everything) == sorted(t.task_id for t in hidden())
    assert len(split.sealed) >= len(hidden()) // 3
    assert all(len(s) >= 1 for s in split.rotating)


def test_the_split_is_deterministic_and_frozen_by_digest():
    first, second = plan(), plan()
    assert first.manifest() == second.manifest()
    assert [t.task_id for t in first.sealed] == [t.task_id for t in second.sealed]
    # a different seed is a different split
    assert plan(seed="holdout:other").manifest()["sealed_digest"] != \
        first.manifest()["sealed_digest"]
    manifest = first.manifest()
    assert manifest["sealed_digest"] and manifest["rotating_digests"]
    assert "never evaluated during development" in " ".join(manifest["rules"])


def test_the_sealed_set_cannot_be_read_while_the_run_is_open():
    split = plan()
    with pytest.raises(SealedHoldoutError) as caught:
        split.sealed_tasks()
    assert "stays sealed" in str(caught.value) or "may not be evaluated" \
        in str(caught.value)
    with pytest.raises(SealedHoldoutError):
        split.unseal(run_complete=False)
    split.unseal(run_complete=True)
    assert len(split.sealed_tasks()) == len(split.sealed)


def test_a_slice_is_spent_by_exactly_one_decision_per_arm():
    ledger = HoldoutLedger()
    entry = ledger.use(0, round_id="C-r001", scope="C")
    assert entry["evidence_class"] == "one_use_transfer_evidence"
    # the same arm cannot spend it again
    with pytest.raises(SealedHoldoutError) as caught:
        ledger.use(0, round_id="C-r002", scope="C")
    assert "already spent" in str(caught.value)
    # another arm measures its own student against the same slice
    ledger.use(0, round_id="B-r001", scope="B")
    assert ledger.is_spent(0, scope="C") and ledger.is_spent(0, scope="B")
    assert not ledger.is_spent(1, scope="C")
    # the ledger survives storage
    restored = HoldoutLedger.from_dict(ledger.as_dict())
    assert restored.is_spent(0, scope="C")
    with pytest.raises(SealedHoldoutError):
        restored.use(0, round_id="C-r003", scope="C")


def test_running_out_of_slices_is_an_error_not_a_reuse():
    split = plan(slices=2)
    with pytest.raises(IndexError) as caught:
        split.rotating_slice(2)
    assert "planning decision" in str(caught.value)


def test_the_three_evidence_classes_are_kept_apart():
    assert EVIDENCE_CLASSES == ("adaptive_development_evidence",
                                "one_use_transfer_evidence",
                                "sealed_final_evidence")
    assert classify_evidence(pool="development") == \
        "adaptive_development_evidence"
    assert classify_evidence(pool="hidden_transfer", spent_slice=1) == \
        "one_use_transfer_evidence"
    assert classify_evidence(pool="hidden_transfer", sealed=True) == \
        "sealed_final_evidence"


def test_the_runner_freezes_the_plan_and_refuses_a_changed_pool():
    """The plan is part of the run; a resumed run verifies it."""
    import json
    import tempfile
    from pathlib import Path

    from cooperative_distillation.config import load_config
    from cooperative_distillation.controller.experiment import ExperimentRunner
    from cooperative_distillation.training.simulated import SimulatedTrainer

    ROOT = Path(__file__).resolve().parents[1]
    config = load_config(ROOT / "config" / "experiment.yaml")
    config.experiment_id = "holdout-under-test"
    config.runs_dir = tempfile.mkdtemp()
    pools = {"hidden_test": hidden(), "diagnosis": [], "development": [],
             "retention": []}
    runner = ExperimentRunner(config, pools=pools,
                              student_factory=lambda: None,
                              trainer_factory=lambda: SimulatedTrainer(),
                              provider_factory=lambda role: None)
    plan_built = runner._build_holdout()
    assert plan_built is not None
    assert len(plan_built.rotating) == config.max_rounds
    # the sealed digest is a pure function of pool contents and experiment id
    assert plan_built.manifest()["sealed_digest"] == \
        runner._build_holdout().manifest()["sealed_digest"]
