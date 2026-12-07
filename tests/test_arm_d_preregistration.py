"""Arm D: pre-registered, order-independent, and honest about its budget.

The residue these tests close out: arm D worked, but only if the user happened
to type the arms in the right order, and the budget report said "comparable"
where it should have shown numbers.  A control arm's schedule is fixed before
the experiment; its content never reacts to its own results; and a claim of
equal budgets is replaced by the actual values, their differences and the
tolerance they were judged against.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from cooperative_distillation.controller.experiment import (ARM_PRECEDENCE,
                                                            canonical_arm_order)
from cooperative_distillation.tasks.generic_control import (GenericBank,
                                                            compare_training_budgets)

ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------
# the five required tests
# --------------------------------------------------------------------------

def test_arm_d_order_is_deterministic():
    assert ARM_PRECEDENCE == ("A", "B", "C", "D")
    # whatever the user types, the execution order is the same
    assert canonical_arm_order(["D", "A", "B", "C"]) == ["A", "B", "C", "D"]
    assert canonical_arm_order(["C", "D", "B"]) == ["B", "C", "D"]
    assert canonical_arm_order(["d", "b"]) == ["B", "D"]
    assert canonical_arm_order(["A", "B"]) == ["A", "B"]
    # D never runs before the arms it is matched against
    for typed in (["D", "B"], ["B", "D"], ["D", "C", "B", "A"]):
        ordered = canonical_arm_order(typed)
        assert ordered.index("D") == len(ordered) - 1
    with pytest.raises(ValueError):
        canonical_arm_order(["E"])


def test_arm_d_cannot_run_unmatched():
    for typed in (["D"], ["A", "D"], ["D", "A"]):
        with pytest.raises(ValueError) as caught:
            canonical_arm_order(typed)
        message = str(caught.value)
        assert "cannot run unmatched" in message
        assert "B or C" in message


def test_arm_d_schedule_is_frozen_before_training():
    """The runner registers D's whole strategy at prepare time."""
    import inspect

    from cooperative_distillation.controller.experiment import ExperimentRunner
    source = inspect.getsource(ExperimentRunner.prepare_new_experiment)
    assert "generic_control_schedule.json" in source
    # the schedule is written inside prepare, i.e. before any round runs
    assert source.index("generic_control_schedule.json") > \
        source.index("preregistration")

    # and it freezes what the order names
    schedule_block = source[source.index("generic_control_schedule.json"):]
    for key in ("examples_per_round", "token_budget_range", "difficulty_center",
                "example_types", "training_config", "never_adapts_to"):
        assert key in schedule_block, key


def test_arm_d_does_not_adapt_content_to_student_outcomes():
    """No parameter of the draw can carry a result back into arm D's content."""
    import inspect

    parameters = set(inspect.signature(GenericBank.draw).parameters)
    assert parameters == {"self", "counts", "difficulty_center",
                          "difficulty_spread", "seed", "surplus"}, \
        "GenericBank.draw grew a parameter that could carry student outcomes"

    # the budget matching reads the *cooperative* arms' realised counts, and
    # explicitly not arm D's own results
    from cooperative_distillation.controller import experiment as module
    source = inspect.getsource(module)
    marker = source.index("realised_examples.setdefault")
    context = source[marker - 400:marker + 200]
    assert 'arm != "D"' in context, \
        "arm D's own realised counts feed the matching"


def test_budget_comparison_requires_at_least_two_arms():
    lone = compare_training_budgets({"D": {"examples": 32, "tokens": 4500,
                                           "difficulty_histogram": {"2": 32},
                                           "type_histogram": {"transfer": 32}}})
    assert lone["comparable"] is False
    assert lone["reason"] == "fewer_than_two_arms"
    assert "never matched" in lone["note"]
    assert compare_training_budgets({})["comparable"] is False


# --------------------------------------------------------------------------
# the report shows numbers, not adjectives
# --------------------------------------------------------------------------

def test_the_budget_report_shows_actual_values_and_differences():
    report = compare_training_budgets({
        "B": {"examples": 32, "tokens": 4522,
              "difficulty_histogram": {"2": 16, "3": 16},
              "type_histogram": {"error_correction": 32}},
        "D": {"examples": 32, "tokens": 4866,
              "difficulty_histogram": {"2": 14, "3": 18},
              "type_histogram": {"error_correction": 20,
                                 "direct_solution": 12}},
    })
    for arm in ("B", "D"):
        row = report["arms"][arm]
        # the actual values are in the report, next to the tolerance
        assert row["examples"] in (32, 32.0)
        assert row["tokens"] > 0
        assert "token_ratio_vs_median" in row
    assert report["tolerances"] == {"count": 0.25, "tokens": 0.4,
                                    "histogram": 0.35}
    # "within_tolerance" is a judgement against those stated numbers -- the raw
    # difference stays visible so nobody has to take the adjective's word
    assert report["arms"]["D"]["token_ratio_vs_median"] != 1.0
