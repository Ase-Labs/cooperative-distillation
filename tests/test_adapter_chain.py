"""Structural LoRA parameters are frozen inside a chain, or the run stops.

The defect these tests exist for: when a parent adapter exists, PEFT is asked
for ``PeftModel.from_pretrained(..., is_trainable=True)`` and keeps training the
*parent's* modules.  A newly proposed rank, alpha, dropout or target-module set
is silently ignored.  The report then says "round 2: LoRA rank 32" while a
rank-16 adapter from round 1 was trained -- which corrupts both the learning
profile and the cause attribution that reads it.

v0.1.1 freezes the four structural fields inside a cumulative chain and refuses
loudly on a mismatch.  Adaptive changes are limited to learning rate, epochs,
dataset size, composition, difficulty and teaching strategy.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Dict

import pytest

from cooperative_distillation.algorithms.proposal import (DesignSpace, ProposalEngine,
                                                          RoundConfig)
from cooperative_distillation.student.identity import AdapterRef, StudentState
from cooperative_distillation.training.base import TrainingConfig
from cooperative_distillation.training.lora_peft import (StructuralAdapterMismatch,
                                                         check_parent_structure)

PARENT = {"r": 16, "lora_alpha": 32, "lora_dropout": 0.05,
          "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj",
                             "gate_proj", "up_proj", "down_proj"]}


def parent_adapter(**overrides: Any) -> Path:
    directory = Path(tempfile.mkdtemp()) / "parent"
    directory.mkdir(parents=True)
    payload = {**PARENT, **overrides}
    (directory / "adapter_config.json").write_text(json.dumps(payload),
                                                   encoding="utf-8")
    (directory / "adapter_model.safetensors").write_bytes(b"parent-weights")
    return directory


# --------------------------------------------------------------------------
# the refusal
# --------------------------------------------------------------------------

def test_a_matching_structure_is_accepted():
    report = check_parent_structure(parent_adapter(), TrainingConfig())
    assert report["differences"] == []
    assert report["parent"]["lora_rank"] == 16
    assert report["requested"]["lora_rank"] == 16


def test_a_changed_rank_inside_a_chain_is_refused():
    with pytest.raises(StructuralAdapterMismatch) as caught:
        check_parent_structure(parent_adapter(),
                               TrainingConfig(lora_rank=32, lora_alpha=32))
    message = str(caught.value)
    assert "STRUCTURAL_ADAPTER_CONFIG_MISMATCH" in message
    assert "lora_rank" in message
    assert "16" in message and "32" in message      # both values are named


def test_a_changed_alpha_inside_a_chain_is_refused():
    with pytest.raises(StructuralAdapterMismatch) as caught:
        check_parent_structure(parent_adapter(), TrainingConfig(lora_alpha=64))
    assert "lora_alpha" in str(caught.value)


def test_a_changed_dropout_inside_a_chain_is_refused():
    with pytest.raises(StructuralAdapterMismatch) as caught:
        check_parent_structure(parent_adapter(), TrainingConfig(lora_dropout=0.17))
    assert "lora_dropout" in str(caught.value)


def test_dropping_a_target_module_is_refused():
    """PEFT can only train what the parent already wraps."""
    with pytest.raises(StructuralAdapterMismatch) as caught:
        check_parent_structure(parent_adapter(),
                               TrainingConfig(target_modules=("q_proj", "v_proj")))
    assert "target_modules" in str(caught.value)


def test_a_parent_without_a_config_is_refused_rather_than_assumed():
    directory = Path(tempfile.mkdtemp()) / "headless"
    directory.mkdir(parents=True)
    (directory / "adapter_model.safetensors").write_bytes(b"weights-only")
    with pytest.raises(StructuralAdapterMismatch) as caught:
        check_parent_structure(directory, TrainingConfig())
    message = str(caught.value)
    assert "adapter_config.json" in message
    assert "blind" in message


def test_an_unreadable_parent_config_is_refused():
    directory = parent_adapter()
    (directory / "adapter_config.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(StructuralAdapterMismatch):
        check_parent_structure(directory, TrainingConfig())


def test_the_learning_rate_and_epochs_may_still_change_inside_a_chain():
    """The freeze is structural only; the adaptive dimensions stay open."""
    report = check_parent_structure(
        parent_adapter(), TrainingConfig(learning_rate=5e-5, epochs=4, seed=99))
    assert report["differences"] == []


# --------------------------------------------------------------------------
# the proposal space
# --------------------------------------------------------------------------

def test_rank_and_alpha_leave_the_search_space_once_a_parent_exists():
    engine = ProposalEngine(DesignSpace(size_min=8, size_max=30))
    proposal = engine.propose([], last_decision="", cause="", signals={}, seed=1,
                              structural_frozen=True,
                              frozen_structure={"lora_rank": 16, "lora_alpha": 32})
    assert proposal.config.lora_rank == 16
    assert proposal.config.lora_alpha == 32
    assert proposal.structural_frozen is True
    assert "lora_rank" not in proposal.changed
    assert "lora_alpha" not in proposal.changed
    assert any("structur" in line.lower() or "frozen" in line.lower()
               for line in proposal.rationale), proposal.rationale


def test_the_frozen_structure_is_pinned_to_the_parents_values_not_the_defaults():
    engine = ProposalEngine(DesignSpace(size_min=8, size_max=30))
    proposal = engine.propose([], last_decision="", cause="", signals={}, seed=3,
                              structural_frozen=True,
                              frozen_structure={"lora_rank": 8, "lora_alpha": 16})
    assert (proposal.config.lora_rank, proposal.config.lora_alpha) == (8, 16)


def test_without_a_parent_the_structure_is_free_again():
    engine = ProposalEngine(DesignSpace(size_min=8, size_max=30))
    seen = {engine.propose([], last_decision="", cause="", signals={}, seed=seed,
                           structural_frozen=False).config.lora_rank
            for seed in range(1, 12)}
    assert len(seen) >= 1
    proposal = engine.propose([], last_decision="", cause="", signals={}, seed=1,
                              structural_frozen=False)
    assert proposal.structural_frozen is False


# --------------------------------------------------------------------------
# the chain as identity
# --------------------------------------------------------------------------

def test_a_chain_reports_the_structure_of_its_tip():
    state = StudentState.from_chain("base:abc", [
        AdapterRef(adapter_id="r001", digest="a", lora_rank=16, lora_alpha=32,
                   lora_dropout=0.05, target_modules=("q_proj", "v_proj")),
    ])
    signature = state.structural_signature()
    assert signature is not None
    assert signature["lora_rank"] == 16
    assert signature["target_modules"] == ["q_proj", "v_proj"]


def test_a_base_state_has_no_structure_to_freeze():
    assert StudentState.from_chain("base:abc", []).structural_signature() is None
