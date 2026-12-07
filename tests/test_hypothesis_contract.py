"""A confirmation confirms *this* hypothesis, or it is not a confirmation.

The defect these tests exist for: a confirmation round could run a fresh
diagnosis and pick a fresh teaching strategy, then report that it "confirmed"
the candidate -- while testing something else entirely.  The contract freezes
what makes the hypothesis this hypothesis; a replication varies only the seed,
the phrasings and the individual examples.
"""

from __future__ import annotations

import pytest

from cooperative_distillation.algorithms.hypothesis import (FROZEN_FIELDS,
                                                            REPLICATION_CHANGES,
                                                            HypothesisContract,
                                                            HypothesisContractViolation)

STRUCTURE = {"lora_rank": 16, "lora_alpha": 32, "lora_dropout": 0.05,
             "target_modules": ["q_proj", "v_proj"]}


def contract() -> HypothesisContract:
    return HypothesisContract.from_round(
        round_id="C-r002", target_skill="python_exception_handling",
        failure_category="wrong_handler",
        teaching_strategy="contrastive_correction",
        example_types=["error_correction", "counterexample"],
        difficulty_center=2.5, difficulty_spread=0.5,
        dataset_size=40, structural_config=STRUCTURE)


def confirmation(bound: HypothesisContract, **overrides):
    payload = dict(
        target_skill="python_exception_handling",
        failure_category="wrong_handler",
        teaching_strategy="contrastive_correction",
        example_types=["error_correction", "counterexample"],
        difficulty_center=2.5, dataset_size=40,
        structural_config=dict(STRUCTURE))
    payload.update(overrides)
    return bound.check_confirmation(**payload)


# --------------------------------------------------------------------------
# the four required tests
# --------------------------------------------------------------------------

def test_candidate_confirmation_uses_same_hypothesis_contract():
    bound = contract()
    check = confirmation(bound)
    assert check["ok"] is True
    assert check["hypothesis_id"] == bound.hypothesis_id
    assert check["hypothesis_id"].startswith("hyp:")
    assert set(check["checked"]) == set(FROZEN_FIELDS)
    # the contract stores everything the order names
    payload = bound.as_dict()
    for key in ("hypothesis_id", "target_skill", "failure_category",
                "teaching_strategy", "allowed_example_types", "difficulty_range",
                "dataset_size_range", "structural_training_config",
                "allowed_replication_changes"):
        assert key in payload, key
    # and it survives storage
    assert HypothesisContract.from_dict(payload).hypothesis_id == \
        bound.hypothesis_id


def test_confirmation_may_use_new_examples():
    bound = contract()
    # a replication: different seed, different concrete examples, sizes and
    # difficulties inside the agreed bands
    assert confirmation(bound, dataset_size=36)["ok"] is True
    assert confirmation(bound, dataset_size=48)["ok"] is True
    assert confirmation(bound, difficulty_center=2.1)["ok"] is True
    assert confirmation(bound, example_types=["error_correction"])["ok"] is True
    assert set(REPLICATION_CHANGES) == {"random_seed", "task_phrasings",
                                        "individual_examples"}
    # but not sizes that change the experiment
    with pytest.raises(HypothesisContractViolation):
        confirmation(bound, dataset_size=12)
    with pytest.raises(HypothesisContractViolation):
        confirmation(bound, difficulty_center=4.0)


def test_confirmation_cannot_change_target_skill():
    bound = contract()
    with pytest.raises(HypothesisContractViolation) as caught:
        confirmation(bound, target_skill="python_string_formatting")
    message = str(caught.value)
    assert "HYPOTHESIS_CONTRACT_VIOLATION" in message
    assert "target_skill" in message
    assert "new human decision" in message


def test_confirmation_cannot_change_teaching_strategy():
    bound = contract()
    with pytest.raises(HypothesisContractViolation) as caught:
        confirmation(bound, teaching_strategy="worked_examples")
    assert "teaching_strategy" in str(caught.value)
    # the structural training configuration is equally frozen
    with pytest.raises(HypothesisContractViolation) as caught:
        confirmation(bound, structural_config={**STRUCTURE, "lora_rank": 32})
    assert "structural lora_rank" in str(caught.value)
    with pytest.raises(HypothesisContractViolation):
        confirmation(bound, structural_config={**STRUCTURE,
                                               "target_modules": ["q_proj"]})
    # and so is the failure category and the success definition
    with pytest.raises(HypothesisContractViolation):
        confirmation(bound, failure_category="bare_except")
    with pytest.raises(HypothesisContractViolation):
        confirmation(bound,
                     primary_success_definition="partial credit on development")


# --------------------------------------------------------------------------
# determinism
# --------------------------------------------------------------------------

def test_the_same_round_freezes_to_the_same_contract():
    assert contract().hypothesis_id == contract().hypothesis_id
    other = HypothesisContract.from_round(
        round_id="C-r002", target_skill="python_exception_handling",
        failure_category="wrong_handler", teaching_strategy="worked_examples",
        example_types=["error_correction"], difficulty_center=2.5,
        difficulty_spread=0.5, dataset_size=40, structural_config=STRUCTURE)
    assert other.hypothesis_id != contract().hypothesis_id
