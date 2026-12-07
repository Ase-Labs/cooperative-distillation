"""One self-test is a claim; several independent checks are evidence.

The risk these tests close: a wrong target answer that happens to pass its one
designer-written check enters the real training signal as truth.  Derived edge,
error and variation checks make a wrong answer need to be wrong several
uncorrelated ways at once -- without building a verification empire.
"""

from __future__ import annotations

import pytest

from cooperative_distillation.dataset.quality import (MINIMUM_CHECKS,
                                                      augment_self_tests)
from cooperative_distillation.dataset.validator import DatasetValidator
from cooperative_distillation.sandbox.runner import SandboxRunner

GOOD = ("def handle(raw):\n"
        "    try:\n"
        "        value = int(raw)\n"
        "    except (TypeError, ValueError):\n"
        "        value = 0\n"
        "    return value\n")

#: passes the single designer check ("3" -> 3) but crashes on None input --
#: exactly the wrong answer a single self-test waves through
FRAGILE = ("def handle(raw):\n"
           "    try:\n"
           "        value = int(raw)\n"
           "    except ValueError:\n"
           "        value = 0\n"
           "    return value\n")


def example(answer: str, **overrides):
    base = {
        "example_id": "T-001", "example_type": "error_correction",
        "skill": "python_exception_handling", "difficulty": 2,
        "instruction": "Fix the exception handling.",
        "input": "def handle(raw):\n    return int(raw)\n",
        "target_answer": answer, "entry_point": "handle",
        "self_test": {"id": "self", "args": ["3"], "expect_equals": 3},
        "review_status": "accepted", "teaching_reason": "coverage",
        "source_teacher": "teacher_a",
    }
    base.update(overrides)
    return base


def validator(**kwargs) -> DatasetValidator:
    return DatasetValidator(runner=SandboxRunner(timeout_seconds=10.0),
                            min_accepted=1,
                            target_skill="python_exception_handling", **kwargs)


# --------------------------------------------------------------------------

def test_the_suite_covers_normal_edge_error_and_variation():
    suite = augment_self_tests(example(GOOD))
    ids = [t["id"] for t in suite["tests"]]
    assert ids[0] == "self"                       # the normal case stays first
    assert "derived_edge" in ids
    assert "derived_error" in ids
    assert "derived_variation" in ids
    assert suite["sufficient"] is True
    assert len(suite["tests"]) >= MINIMUM_CHECKS
    assert "independent" in suite["note"]


def test_a_fragile_answer_passes_one_check_and_fails_the_suite():
    """The exact failure mode: right on the chosen input, wrong on others."""
    single = validator(require_check_suite=False)
    strict = validator(require_check_suite=True)

    # under the old regime the fragile answer would be accepted...
    fragile_suite = augment_self_tests(example(FRAGILE))
    normal_only = [t for t in fragile_suite["tests"] if t["id"] == "self"]
    result = strict.runner.run(FRAGILE, "handle", normal_only)
    assert result.all_passed, "the designer's own check does pass"

    # ...and under the derived suite it is rejected: None raises TypeError,
    # which the reference converts to 0 but the fragile answer does not
    verdict = strict._check_one(example(FRAGILE))
    assert verdict.accepted is False
    assert verdict.checks.get("execution") is False

    good = strict._check_one(example(GOOD))
    assert good.accepted is True, good.reasons
    assert good.checks["independent_checks"] >= MINIMUM_CHECKS


def test_derived_checks_never_contradict_the_reference():
    """Expectations come from executing the reference, so it always passes."""
    runner = SandboxRunner(timeout_seconds=10.0)
    suite = augment_self_tests(example(GOOD))
    result = runner.run(GOOD, "handle", suite["tests"])
    assert result.all_passed, [o.as_dict() for o in result.outcomes
                               if not o.passed]


def test_an_unexecutable_reference_yields_no_padding():
    suite = augment_self_tests(example("def handle(raw:\n    return 0\n"))
    assert suite["derived"] == 0
    assert suite["sufficient"] is False


def test_the_requirement_is_strict_for_real_runs_and_advisory_in_simulation():
    lax = validator(require_check_suite=False)
    verdict = lax._check_one(example(GOOD))
    assert verdict.accepted is True
    assert "independent_checks" in verdict.checks    # measured either way

    # a strict validator refuses an example whose suite cannot be built
    strict = validator(require_check_suite=True)
    broken = strict._check_one(example("def handle(raw:\n    return 0\n"))
    assert broken.accepted is False

    # and the experiment runner turns strictness on exactly for real evidence
    import inspect

    from cooperative_distillation.controller import experiment
    source = inspect.getsource(experiment.ExperimentRunner._engines)
    assert 'self.evidence_class == "REAL"' in source
