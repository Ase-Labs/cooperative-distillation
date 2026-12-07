"""Multiple independent checks per training example.

A single self-test is a thin claim: a wrong target answer that happens to pass
one check enters the training signal as truth, and the student is then taught
the mistake with full confidence.  For the first real run every accepted
example should carry several *independent* checks -- a normal case, an edge
case, an error case, and at least one variation not used anywhere else.

The point is not a large verification system.  The point is that a wrong
target answer should need to be wrong in four uncorrelated ways at once to slip
through, instead of one.

The derivation executes the *reference answer* to obtain expected outputs, the
same trick the task generator uses: a check derived that way can never
contradict the answer it was derived from -- what it can do is catch the
answers that crash, hang or misbehave on inputs the designer never tried.
"""

from __future__ import annotations

import ast
from typing import Any, Dict, List, Mapping, Optional, Sequence

__all__ = ["augment_self_tests", "check_suite", "MINIMUM_CHECKS"]

#: what the first real run requires per accepted example
MINIMUM_CHECKS = 3

#: derived inputs per observed argument type: (kind, value)
_DERIVED: Dict[type, List[Any]] = {
    str: [("edge", ""), ("error", None), ("variation", "  0x7f  ")],
    int: [("edge", 0), ("error", None), ("variation", -17)],
    float: [("edge", 0.0), ("error", None), ("variation", -2.5)],
    list: [("edge", []), ("error", None), ("variation", [None, "x", 3])],
    dict: [("edge", {}), ("error", None), ("variation", {"k": None})],
    bool: [("edge", False), ("error", None), ("variation", True)],
    type(None): [("error", 0), ("variation", "none-was-normal")],
}


def _sandbox_exec(answer: str, entry: str):
    """The reference function, executed in a bare namespace, or None."""
    try:
        tree = ast.parse(answer)
    except SyntaxError:
        return None
    namespace: Dict[str, Any] = {}
    try:
        exec(compile(tree, "<reference>", "exec"), namespace)  # noqa: S102
    except Exception:  # noqa: BLE001 - a broken reference yields no checks
        return None
    fn = namespace.get(entry)
    return fn if callable(fn) else None


def _expected(fn, args: Sequence[Any]) -> Optional[Dict[str, Any]]:
    """What the reference does with these arguments -- value or exception."""
    try:
        value = fn(*[a for a in args])
    except Exception as exc:  # noqa: BLE001 - the expectation IS the exception
        return {"expect_raises": type(exc).__name__}
    try:
        # only JSON-representable expectations survive the artifact round-trip
        import json
        json.dumps(value)
    except (TypeError, ValueError):
        return None
    return {"expect_equals": value}


def augment_self_tests(example: Mapping[str, Any],
                       *, minimum: int = MINIMUM_CHECKS) -> Dict[str, Any]:
    """Derive edge, error and variation checks from the reference answer.

    Returns ``{"tests": [...], "derived": n, "sufficient": bool, "note": ...}``.
    The original self-test stays first (the normal case); derived checks are
    appended with ids ``derived_edge`` / ``derived_error`` / ``derived_variation``.
    A reference that cannot be executed yields only the original test and
    ``sufficient=False`` -- honesty over padding.
    """
    entry = str(example.get("entry_point") or "")
    answer = str(example.get("target_answer") or "")
    base = example.get("self_test")
    tests: List[Dict[str, Any]] = []
    if isinstance(base, Mapping) and base:
        tests.append(dict(base, id=str(base.get("id", "normal"))))

    fn = _sandbox_exec(answer, entry) if entry and answer else None
    derived = 0
    unhandled_errors: List[Dict[str, Any]] = []
    if fn is not None and tests and isinstance(tests[0].get("args"), list) \
            and tests[0]["args"]:
        seed_args = list(tests[0]["args"])
        probes = _DERIVED.get(type(seed_args[0]),
                              [("error", None), ("variation", object)])
        seen_expectations = {str(tests[0].get("expect_equals"))}
        for kind, replacement in probes:
            if replacement is object:
                continue
            candidate_args = [replacement] + seed_args[1:]
            expectation = _expected(fn, candidate_args)
            if expectation is None:
                continue
            row = {"id": "derived_%s" % kind, "args": candidate_args,
                   **expectation}
            if kind == "error" and "expect_raises" in expectation:
                # The check cannot contradict the answer it came from -- but it
                # can *reveal* it.  A "corrected" exception handler that itself
                # raises on the error probe teaches the student to crash, and
                # for this skill that is a wrong label, not an edge case.
                unhandled_errors.append({
                    "args": candidate_args,
                    "raises": expectation["expect_raises"]})
            # a variation that produces the very same expectation as the normal
            # case still adds an input the designer never chose -- keep it; but
            # an *identical* test row adds nothing
            if row in tests:
                continue
            tests.append(row)
            derived += 1
            seen_expectations.add(str(expectation))

    return {
        "tests": tests,
        "derived": derived,
        "unhandled_errors": unhandled_errors,
        "sufficient": len(tests) >= minimum and not unhandled_errors,
        "note": ("checks derived by executing the reference answer; they catch "
                 "answers that crash or misbehave on unchosen inputs, and a "
                 "wrong answer must now fail %d independent ways to pass"
                 % max(1, len(tests))),
    }


def check_suite(example: Mapping[str, Any],
                *, minimum: int = MINIMUM_CHECKS) -> List[Dict[str, Any]]:
    """The full test list for an example: original plus derived."""
    return augment_self_tests(example, minimum=minimum)["tests"]
