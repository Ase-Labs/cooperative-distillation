"""Small positive effects survive as candidates, not as claims.

The defect these tests exist for: the cascade checks ``UNDERPOWERED`` before
``REPEAT``, so a positive but statistically unresolved round came back as
``INCONCLUSIVE`` with ``keep_adapter = false``.  The adapter stayed on disk but
was never used again -- which defeats the purpose of micro-training, where the
expected effects are small by construction and the point is to investigate them
further rather than to declare them.

A candidate is explicitly *not* a success: it lives on its own branch, makes no
claim, and is only promoted by a confirmation round that re-tests the same
pre-registered hypothesis.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import List, Sequence

import pytest

from cooperative_distillation.algorithms.decision import (CHAINS, DISPOSITIONS,
                                                          MetricSample, Thresholds,
                                                          assess)

#: enough items that the cascade is not refusing for a trivial reason, but far
#: fewer than the power analysis says a 5-point effect needs
N = 60


def paired(before_rate: float, after_rate: float, n: int = N) -> tuple:
    """Two aligned binary vectors realising the given pass rates."""
    solved_before = int(round(before_rate * n))
    solved_after = int(round(after_rate * n))
    before = [1.0 if index < solved_before else 0.0 for index in range(n)]
    after = list(before)
    for index in range(min(solved_before, solved_after),
                       min(n, max(solved_before, solved_after))):
        after[index] = 1.0 if solved_after > solved_before else 0.0
    return before, after


def decision(target=(0.50, 0.55), transfer=(0.50, 0.51), retention=(0.70, 0.70),
             **kwargs):
    tb, ta = paired(*target)
    xb, xa = paired(*transfer)
    rb, ra = paired(*retention)
    return assess(
        target=MetricSample("target", tb, ta),
        transfer=MetricSample("transfer", xb, xa),
        retention=MetricSample("retention", rb, ra),
        thresholds=Thresholds(bootstrap_iterations=400),
        evidence_class="SIMULATION", **kwargs)


# --------------------------------------------------------------------------
# the candidate branch
# --------------------------------------------------------------------------

def test_the_four_dispositions_are_the_documented_ones():
    assert DISPOSITIONS == ("ACCEPTED", "CANDIDATE", "REJECTED", "ROLLED_BACK")
    assert CHAINS == ("accepted", "candidate", "none")


def test_a_positive_underpowered_round_becomes_a_candidate():
    result = decision(target=(0.50, 0.57))
    assert result.status == "INCONCLUSIVE"
    assert "UNDERPOWERED" in result.reason_codes
    assert result.disposition == "CANDIDATE"
    assert result.chain == "candidate"
    assert result.candidate_adapter is True
    assert "POSITIVE_BUT_UNDERPOWERED" in result.reason_codes


def test_a_candidate_is_not_a_success_claim():
    result = decision(target=(0.50, 0.57))
    assert result.status != "ACCEPT"
    assert result.keep_adapter is False, \
        "a candidate must not enter the accepted chain"
    text = " ".join(result.explanation).lower()
    assert "not as a success" in text or "candidate" in text
    assert "run_confirmation_round" in result.recommended_actions
    assert "keep_hypothesis_unchanged" in result.recommended_actions


def test_a_negative_round_is_not_a_candidate():
    result = decision(target=(0.50, 0.45))
    assert result.disposition in ("REJECTED", "ROLLED_BACK")
    assert result.candidate_adapter is False
    assert result.chain == "none"


def test_a_round_that_loses_retention_is_not_a_candidate():
    """The direction being right is not enough if the student forgot."""
    result = decision(target=(0.50, 0.57), retention=(0.70, 0.55))
    assert result.disposition != "CANDIDATE"


def test_a_leaking_round_is_never_a_candidate():
    result = decision(target=(0.50, 0.57), leakage_detected=True,
                      leakage_detail={"pool": "hidden_test"})
    assert result.disposition != "CANDIDATE"
    assert result.invalidated is True


def test_a_memorising_round_is_never_a_candidate():
    result = decision(target=(0.50, 0.57), signals={"memorisation": 0.9})
    assert result.disposition != "CANDIDATE"


def test_a_changed_preregistration_is_never_a_candidate():
    result = decision(target=(0.50, 0.57), preregistration_ok=False,
                      preregistration_detail={"expected": "a", "found": "b"})
    assert result.disposition != "CANDIDATE"
    assert result.invalidated is True


# --------------------------------------------------------------------------
# confirmation
# --------------------------------------------------------------------------

def test_a_confirmation_round_carries_the_same_hypothesis():
    first = decision(target=(0.50, 0.57), hypothesis_digest="hyp-abc")
    assert first.disposition == "CANDIDATE"
    assert first.hypothesis_digest == "hyp-abc"

    confirming = decision(target=(0.50, 0.80), transfer=(0.50, 0.62),
                          hypothesis_digest="hyp-abc", confirms_round="B-r001")
    assert confirming.confirms_round == "B-r001"
    assert confirming.hypothesis_digest == "hyp-abc"


def test_a_confirmed_candidate_is_promoted():
    result = decision(target=(0.50, 0.80), transfer=(0.50, 0.62),
                      hypothesis_digest="hyp-abc", confirms_round="B-r001")
    assert result.status == "ACCEPT"
    assert result.disposition == "ACCEPTED"
    assert "CANDIDATE_CONFIRMED" in result.reason_codes
    assert result.chain == "accepted"


def test_an_unconfirmed_candidate_is_discarded():
    result = decision(target=(0.50, 0.45), hypothesis_digest="hyp-abc",
                      confirms_round="B-r001")
    assert result.disposition in ("REJECTED", "ROLLED_BACK")
    assert "CANDIDATE_NOT_CONFIRMED" in result.reason_codes
    assert "discard_candidate_adapter" in result.recommended_actions


def test_a_confirmation_round_that_is_again_underpowered_stays_a_candidate():
    result = decision(target=(0.50, 0.57), hypothesis_digest="hyp-abc",
                      confirms_round="B-r001")
    assert result.disposition == "CANDIDATE"
    assert "CANDIDATE_NOT_CONFIRMED" not in result.reason_codes


# --------------------------------------------------------------------------
# how it is reported
# --------------------------------------------------------------------------

def test_the_decision_record_names_the_disposition_and_the_chain():
    payload = decision(target=(0.50, 0.57)).as_dict()
    assert payload["disposition"] == "CANDIDATE"
    assert payload["chain"] == "candidate"
    assert payload["candidate_adapter"] is True
    assert payload["status"] == "INCONCLUSIVE"


def test_every_disposition_is_reachable_and_distinct():
    seen = {
        decision(target=(0.50, 0.80),
                 transfer=(0.50, 0.62)).disposition,        # clearly positive
        decision(target=(0.50, 0.57)).disposition,          # small positive
        decision(target=(0.50, 0.50)).disposition,          # flat
        decision(target=(0.50, 0.30),
                 retention=(0.70, 0.40)).disposition,       # harmful
    }
    assert "ACCEPTED" in seen
    assert "CANDIDATE" in seen
    assert seen & {"REJECTED", "ROLLED_BACK"}
    for disposition in seen:
        assert disposition in DISPOSITIONS
