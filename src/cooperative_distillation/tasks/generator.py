"""Deterministic generation of the four evaluation pools.

Design decisions that matter for the validity of the experiment:

*   **Tests are derived from the reference implementation by executing it.**
    A hand-written expected value is a second place for a bug to hide.  Here
    the reference function is executed at generation time and its outputs
    become the assertions, so a task can only be inconsistent if the reference
    itself is wrong -- and every generated task is then re-checked: the
    reference must pass all of its tests and the broken version must fail at
    least one.  Generation aborts otherwise.

*   **A task is a (family, shape, domain, variation) tuple.**  ``family`` is the
    defect (which exception is mishandled), ``shape`` is the surrounding code
    structure, ``domain`` renames and revalues everything, ``variation`` adds a
    structural detail.  This gives pools that differ on several axes at once
    rather than forty rewordings of one idea.

*   **The pools are separated along the axes, not by shuffling.**

    ==================  ====================  ==============================
    pool                shapes                families
    ==================  ====================  ==============================
    diagnosis           single, loop          training families
    development         single, loop          training families (other domains)
    hidden / target     single, loop          training families (other domains,
                                              plus a structural variation)
    hidden / transfer   dict, helper          training + four held-out families
    retention           general              general Python families only
    ==================  ====================  ==============================

    So "transfer" has a defensible meaning: code shapes and failure categories
    that never appear in anything the teachers get to look at.
"""

from __future__ import annotations

import json
import textwrap
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from .model import Task

__all__ = ["ValueDefect", "BespokeDefect", "generate_pools", "TRAINING_FAMILIES",
           "HOLDOUT_FAMILIES", "GENERAL_FAMILIES", "GenerationError"]


class GenerationError(RuntimeError):
    pass


# --------------------------------------------------------------------------
# domains: the renaming / revaluing axis
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Domain:
    """One renaming *and revaluing* of a defect.

    Renaming the function alone is not enough: a family whose preamble declares
    a lookup table produces near-identical items across pools if only the
    function name changes, and the pool separation check flags that -- rightly,
    because two items with the same test inputs are the same item.  So a domain
    also supplies its own identifier prefix, its own keys and its own numbers,
    and the expected outputs are re-derived by execution.
    """

    key: str
    noun: str            # used in the function name
    item: str            # variable name for one element
    subject: str         # used in the instruction text
    const: str           # prefix for module-level names
    keys: Tuple[str, str, str]
    numbers: Tuple[int, int, int, int]


DOMAINS: Tuple[Domain, ...] = (
    Domain("price", "price", "raw_price", "price strings from a price list",
           "PRICE", ("retail", "wholesale", "clearance"), (10, 20, 30, 40)),
    Domain("setting", "setting", "raw_setting", "settings read from a config file",
           "SETTING", ("host", "region", "mode"), (3, 6, 9, 12)),
    Domain("quantity", "quantity", "raw_quantity", "quantities from a stock feed",
           "STOCK", ("pallet", "case", "single"), (24, 48, 72, 96)),
    Domain("sensor", "sensor_value", "raw_reading", "readings from a sensor log",
           "SENSOR", ("north", "south", "east"), (5, 15, 25, 35)),
    Domain("score", "score", "raw_score", "scores submitted by users",
           "SCORE", ("novice", "regular", "expert"), (7, 14, 21, 28)),
    Domain("offset", "offset", "raw_offset", "byte offsets from an index file",
           "INDEX", ("header", "body", "footer"), (16, 32, 64, 128)),
    Domain("weight", "weight", "raw_weight", "package weights from a shipping list",
           "SHIP", ("light", "medium", "heavy"), (2, 4, 8, 11)),
    Domain("code", "code", "raw_code", "product codes from an import file",
           "CATALOG", ("book", "disc", "poster"), (13, 26, 39, 52)),
    Domain("delay", "delay", "raw_delay", "retry delays from a queue config",
           "QUEUE", ("fast", "normal", "slow"), (1, 3, 5, 9)),
    Domain("volume", "volume", "raw_volume", "trade volumes from a market feed",
           "MARKET", ("open", "midday", "close"), (100, 250, 500, 750)),
    Domain("angle", "angle", "raw_angle", "angles from a calibration table",
           "CALIB", ("yaw", "pitch", "roll"), (45, 90, 135, 180)),
    Domain("depth", "depth", "raw_depth", "depth values from a survey file",
           "SURVEY", ("shelf", "slope", "abyssal"), (6, 18, 54, 162)),
)


def _vocab(domain: Domain) -> Dict[str, Any]:
    """Placeholders available inside a defect's preamble, core and inputs."""
    return {
        "C": domain.const,
        "K0": domain.keys[0], "K1": domain.keys[1], "K2": domain.keys[2],
        "N0": domain.numbers[0], "N1": domain.numbers[1],
        "N2": domain.numbers[2], "N3": domain.numbers[3],
        "NOUN": domain.noun,
    }


def _localise(text: str, domain: Domain) -> str:
    try:
        return text.format(**_vocab(domain))
    except (KeyError, IndexError, ValueError):
        return text


# --------------------------------------------------------------------------
# families
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class ValueDefect:
    """A defect expressible as "convert one value, handle the failure"."""

    family: str
    failure_category: str
    difficulty: int
    what: str
    buggy: str                       # uses {x}; must bind ``value``
    fixed: str
    ok_inputs: Tuple[Any, ...]
    bad_inputs: Tuple[Any, ...]
    preamble: str = ""
    skill: str = "python_exception_handling"


@dataclass(frozen=True)
class BespokeDefect:
    """A defect that needs a whole hand-written function."""

    family: str
    failure_category: str
    difficulty: int
    what: str
    buggy: str                       # uses {name}
    fixed: str
    tests: Tuple[Dict[str, Any], ...]
    skill: str = "python_exception_handling"
    entry_suffix: str = ""


# ---- value defects: the training families ---------------------------------

TRAINING_FAMILIES: Tuple[ValueDefect, ...] = (
    ValueDefect(
        family="int_parse_valueerror",
        failure_category="wrong_exception_type",
        difficulty=1,
        what="turn a decimal string into an int, falling back to 0",
        buggy="try:\n    value = int({x})\nexcept TypeError:\n    value = 0",
        fixed="try:\n    value = int({x})\nexcept (TypeError, ValueError):\n    value = 0",
        ok_inputs=("12", "0", "-4"),
        bad_inputs=("abc", "", "3.5", None),
    ),
    ValueDefect(
        family="dict_lookup_keyerror",
        failure_category="wrong_exception_type",
        difficulty=1,
        what="look a name up in the lookup table, falling back to -1",
        preamble='{C}_TABLE = {{"{K0}": {N0}, "{K1}": {N1}, "{K2}": {N2}}}\n\n\n',
        buggy="try:\n    value = {C}_TABLE[{x}]\nexcept IndexError:\n    value = -1",
        fixed="try:\n    value = {C}_TABLE[{x}]\nexcept KeyError:\n    value = -1",
        ok_inputs=("{K0}", "{K2}"),
        bad_inputs=("{K0}_missing", "{K1}X"),
    ),
    ValueDefect(
        family="index_access_indexerror",
        failure_category="wrong_exception_type",
        difficulty=1,
        what="read position n of the sequence, falling back to 0",
        preamble="{C}_SEQUENCE = [{N0}, {N1}, {N2}, {N3}]\n\n\n",
        buggy="try:\n    value = {C}_SEQUENCE[{x}]\nexcept KeyError:\n    value = 0",
        fixed="try:\n    value = {C}_SEQUENCE[{x}]\nexcept IndexError:\n    value = 0",
        ok_inputs=(0, 2, -1),
        bad_inputs=(7, 99),
    ),
    ValueDefect(
        family="division_zerodivision",
        failure_category="missing_exception_handler",
        difficulty=1,
        what="divide 100 by the value, falling back to 0.0",
        buggy="try:\n    value = 100 / {x}\nexcept ValueError:\n    value = 0.0",
        fixed="try:\n    value = 100 / {x}\nexcept (ValueError, ZeroDivisionError):\n"
              "    value = 0.0",
        ok_inputs=(4, 5, -2),
        bad_inputs=(0,),
    ),
    ValueDefect(
        family="attribute_strip_attributeerror",
        failure_category="wrong_exception_type",
        difficulty=1,
        what="strip surrounding whitespace, falling back to an empty string",
        buggy="try:\n    value = {x}.strip()\nexcept TypeError:\n    value = \"\"",
        fixed="try:\n    value = {x}.strip()\nexcept AttributeError:\n    value = \"\"",
        ok_inputs=("  ok  ", "clean"),
        bad_inputs=(5, None, 2.5),
    ),
    ValueDefect(
        family="length_bare_except",
        failure_category="bare_except",
        difficulty=2,
        what="return the length of the registry entry, using -1 when the entry is "
             "not sizeable; an unknown key must still raise",
        preamble='{C}_REGISTRY = {{"{K0}": [{N0}, {N1}], "{K1}": [], "{K2}": {N2}}}'
                 "\n\n\n",
        buggy="try:\n    value = len({C}_REGISTRY[{x}])\nexcept:\n    value = -1",
        fixed="try:\n    value = len({C}_REGISTRY[{x}])\nexcept TypeError:\n"
              "    value = -1",
        ok_inputs=("{K0}", "{K1}"),
        bad_inputs=("{K2}", "{K0}_unknown"),
    ),
    ValueDefect(
        family="float_conversion_overflow",
        failure_category="incomplete_exception_tuple",
        difficulty=3,
        what="parse a float string and truncate it to an int, falling back to 0",
        buggy="try:\n    value = int(float({x}))\nexcept ValueError:\n    value = 0",
        fixed="try:\n    value = int(float({x}))\nexcept (ValueError, OverflowError, "
              "TypeError):\n    value = 0",
        ok_inputs=("3.9", "-2.2", "0.0"),
        bad_inputs=("inf", "nan", "oops", None),
    ),
    ValueDefect(
        family="bytes_decode_unicode",
        failure_category="incomplete_exception_tuple",
        difficulty=3,
        what="re-decode a latin-1 mis-read as UTF-8, falling back to an empty string",
        buggy="try:\n    value = {x}.encode(\"latin-1\").decode(\"utf-8\")\n"
              "except AttributeError:\n    value = \"\"",
        fixed="try:\n    value = {x}.encode(\"latin-1\").decode(\"utf-8\")\n"
              "except (AttributeError, UnicodeDecodeError):\n    value = \"\"",
        ok_inputs=("hello", "ok"),
        bad_inputs=("ÿþ", 7, None),
    ),
    ValueDefect(
        family="next_stopiteration",
        failure_category="wrong_exception_type",
        difficulty=2,
        what="return the first element, falling back to 0",
        buggy="try:\n    value = next(iter({x}))\nexcept IndexError:\n    value = 0",
        fixed="try:\n    value = next(iter({x}))\nexcept (StopIteration, TypeError):\n"
              "    value = 0",
        ok_inputs=([3, 4], "xy"),
        bad_inputs=([], "", 5),
    ),
    ValueDefect(
        family="custom_exception_base",
        failure_category="wrong_exception_scope",
        difficulty=3,
        what="read a config entry, falling back to 'default' on any config error",
        preamble=(
            "class {C}Error(Exception):\n    pass\n\n\n"
            "class {C}MissingKey({C}Error):\n    pass\n\n\n"
            "class {C}BadValue({C}Error):\n    pass\n\n\n"
            "{C}_ENTRIES = {{\"{K0}\": \"set\", \"{K1}\": \"\", "
            "\"{K2}\": \"ready\"}}\n\n\n"
            "def read_{NOUN}(key):\n"
            "    if key not in {C}_ENTRIES:\n        raise {C}MissingKey(key)\n"
            "    if not {C}_ENTRIES[key]:\n        raise {C}BadValue(key)\n"
            "    return {C}_ENTRIES[key]\n\n\n"
        ),
        buggy="try:\n    value = read_{NOUN}({x})\nexcept {C}MissingKey:\n"
              "    value = \"default\"",
        fixed="try:\n    value = read_{NOUN}({x})\nexcept {C}Error:\n"
              "    value = \"default\"",
        ok_inputs=("{K0}", "{K2}"),
        bad_inputs=("{K1}", "{K0}_absent"),
    ),
    ValueDefect(
        family="multiple_exception_types",
        failure_category="undifferentiated_handling",
        difficulty=4,
        what="divide 100 by the parsed value; unparseable input yields 0 and "
             "division by zero yields -1",
        buggy="try:\n    value = 100 // int({x})\nexcept (ValueError, "
              "ZeroDivisionError):\n    value = 0",
        fixed="try:\n    value = 100 // int({x})\nexcept ValueError:\n    value = 0\n"
              "except ZeroDivisionError:\n    value = -1",
        ok_inputs=("4", "25"),
        bad_inputs=("0", "nope", ""),
    ),
    ValueDefect(
        family="exception_scope_too_wide",
        failure_category="wrong_exception_scope",
        difficulty=4,
        what="parse an index and look it up in TABLE; a bad number yields -1 and "
             "an unknown index yields -2",
        preamble="{C}_NAMES = {{{N0}: \"{K0}\", {N1}: \"{K1}\", "
                 "{N2}: \"{K2}\"}}\n\n\n",
        buggy="try:\n    parsed = int({x})\n    value = {C}_NAMES[parsed]\nexcept "
              "Exception:\n    value = -1",
        fixed="try:\n    parsed = int({x})\nexcept (TypeError, ValueError):\n"
              "    value = -1\nelse:\n    try:\n        value = {C}_NAMES[parsed]\n"
              "    except KeyError:\n        value = -2",
        ok_inputs=("{N0}", "{N2}"),
        bad_inputs=("x", "9999", None),
    ),
)

# ---- value defects held out for the transfer slice ------------------------

HOLDOUT_FAMILIES: Tuple[ValueDefect, ...] = (
    ValueDefect(
        family="unpack_valueerror",
        failure_category="incomplete_exception_tuple",
        difficulty=3,
        what="unpack a pair and return its difference, falling back to 0",
        buggy="try:\n    left, right = {x}\n    value = left - right\nexcept "
              "TypeError:\n    value = 0",
        fixed="try:\n    left, right = {x}\n    value = left - right\nexcept "
              "(TypeError, ValueError):\n    value = 0",
        ok_inputs=([9, 4], (2, 2)),
        bad_inputs=([1, 2, 3], [1], 7, None),
    ),
    ValueDefect(
        family="slice_typeerror",
        failure_category="wrong_exception_type",
        difficulty=2,
        what="return the second and third character, falling back to an empty string",
        buggy="try:\n    value = {x}[1:3]\nexcept IndexError:\n    value = \"\"",
        fixed="try:\n    value = {x}[1:3]\nexcept TypeError:\n    value = \"\"",
        ok_inputs=("abcdef", "xy"),
        bad_inputs=(42, None),
    ),
    ValueDefect(
        family="json_decode_error",
        failure_category="incomplete_exception_tuple",
        difficulty=3,
        what="parse a JSON object and return its 'n' field, falling back to 0",
        preamble="import json\n\n\n",
        buggy="try:\n    value = json.loads({x})[\"{K0}\"]\nexcept KeyError:\n"
              "    value = 0",
        fixed="try:\n    value = json.loads({x})[\"{K0}\"]\nexcept (KeyError, "
              "TypeError, ValueError):\n    value = 0",
        ok_inputs=('{{"{K0}": {N0}}}', '{{"{K0}": -1, "{K1}": {N1}}}'),
        bad_inputs=("{{oops", "[]", None),
    ),
    ValueDefect(
        family="math_domain_overflow",
        failure_category="incomplete_exception_tuple",
        difficulty=4,
        what="return the natural logarithm rounded to three digits, falling back to -1.0",
        preamble="import math\n\n\n",
        buggy="try:\n    value = round(math.log({x}), 3)\nexcept ValueError:\n"
              "    value = -1.0",
        fixed="try:\n    value = round(math.log({x}), 3)\nexcept (ValueError, "
              "TypeError, OverflowError):\n    value = -1.0",
        ok_inputs=(1, 10, 2.5),
        bad_inputs=(0, -3, None, "8"),
    ),
)

# ---- bespoke exception defects -------------------------------------------

BESPOKE_FAMILIES: Tuple[BespokeDefect, ...] = (
    BespokeDefect(
        family="finally_overrides_return",
        failure_category="finally_swallows_result",
        difficulty=3,
        what="a finally block must not replace the returned value",
        buggy=(
            "def {name}(values):\n"
            "    total = 0\n"
            "    try:\n"
            "        for item in values:\n"
            "            total += int(item)\n"
            "        return total\n"
            "    except ValueError:\n"
            "        return -1\n"
            "    finally:\n"
            "        return 0\n"
        ),
        fixed=(
            "def {name}(values):\n"
            "    total = 0\n"
            "    try:\n"
            "        for item in values:\n"
            "            total += int(item)\n"
            "        return total\n"
            "    except ValueError:\n"
            "        return -1\n"
            "    finally:\n"
            "        pass\n"
        ),
        tests=(
            {"id": "sum", "args": [["1", "2", "3"]], "expect_equals": 6},
            {"id": "bad", "args": [["1", "x"]], "expect_equals": -1},
            {"id": "empty", "args": [[]], "expect_equals": 0},
        ),
    ),
    BespokeDefect(
        family="reraise_preserve_type",
        failure_category="exception_type_lost",
        difficulty=4,
        what="re-raising must keep the original exception type and chain the cause",
        buggy=(
            "def {name}(text):\n"
            "    try:\n"
            "        return int(text)\n"
            "    except ValueError as exc:\n"
            "        raise Exception(\"bad input: %s\" % exc)\n"
        ),
        fixed=(
            "def {name}(text):\n"
            "    try:\n"
            "        return int(text)\n"
            "    except ValueError as exc:\n"
            "        raise ValueError(\"bad input: %s\" % text) from exc\n"
        ),
        tests=(
            {"id": "ok", "args": ["7"], "expect_equals": 7},
            {"id": "type", "args": ["x"], "expect_raises": "ValueError"},
            {"id": "chained", "args": ["y"],
             "check": "True", "expect_raises": "ValueError"},
        ),
    ),
    BespokeDefect(
        family="retry_then_raise",
        failure_category="retry_swallows_final_error",
        difficulty=4,
        what="after the last attempt the original error must reach the caller",
        buggy=(
            "ATTEMPTS = {{\"count\": 0}}\n\n\n"
            "def flaky(fail_times):\n"
            "    ATTEMPTS[\"count\"] += 1\n"
            "    if ATTEMPTS[\"count\"] <= fail_times:\n"
            "        raise ConnectionError(\"attempt %d\" % ATTEMPTS[\"count\"])\n"
            "    return ATTEMPTS[\"count\"]\n\n\n"
            "def {name}(fail_times, retries=3):\n"
            "    ATTEMPTS[\"count\"] = 0\n"
            "    for _ in range(retries):\n"
            "        try:\n"
            "            return flaky(fail_times)\n"
            "        except ConnectionError:\n"
            "            continue\n"
            "    return None\n"
        ),
        fixed=(
            "ATTEMPTS = {{\"count\": 0}}\n\n\n"
            "def flaky(fail_times):\n"
            "    ATTEMPTS[\"count\"] += 1\n"
            "    if ATTEMPTS[\"count\"] <= fail_times:\n"
            "        raise ConnectionError(\"attempt %d\" % ATTEMPTS[\"count\"])\n"
            "    return ATTEMPTS[\"count\"]\n\n\n"
            "def {name}(fail_times, retries=3):\n"
            "    ATTEMPTS[\"count\"] = 0\n"
            "    last = None\n"
            "    for _ in range(retries):\n"
            "        try:\n"
            "            return flaky(fail_times)\n"
            "        except ConnectionError as exc:\n"
            "            last = exc\n"
            "    raise last\n"
        ),
        tests=(
            {"id": "first_try", "args": [0], "expect_equals": 1},
            {"id": "recovers", "args": [2], "expect_equals": 3},
            {"id": "exhausted", "args": [5], "expect_raises": "ConnectionError"},
        ),
    ),
    BespokeDefect(
        family="cleanup_in_finally",
        failure_category="missing_cleanup",
        difficulty=3,
        what="the resource must be released even when the body raises",
        buggy=(
            "STATE = {{\"open\": 0, \"closed\": 0}}\n\n\n"
            "class Handle:\n"
            "    def __enter__(self):\n        return self\n"
            "    def __exit__(self, *args):\n        STATE[\"closed\"] += 1\n"
            "        return False\n\n\n"
            "def acquire():\n    STATE[\"open\"] += 1\n    return Handle()\n\n\n"
            "def release(handle):\n    STATE[\"closed\"] += 1\n\n\n"
            "def {name}(divisor):\n"
            "    STATE[\"open\"] = 0\n    STATE[\"closed\"] = 0\n"
            "    handle = acquire()\n"
            "    result = 10 // divisor\n"
            "    release(handle)\n"
            "    return [result, STATE[\"closed\"]]\n"
        ),
        fixed=(
            "STATE = {{\"open\": 0, \"closed\": 0}}\n\n\n"
            "class Handle:\n"
            "    def __enter__(self):\n        return self\n"
            "    def __exit__(self, *args):\n        STATE[\"closed\"] += 1\n"
            "        return False\n\n\n"
            "def acquire():\n    STATE[\"open\"] += 1\n    return Handle()\n\n\n"
            "def release(handle):\n    STATE[\"closed\"] += 1\n\n\n"
            "def {name}(divisor):\n"
            "    STATE[\"open\"] = 0\n    STATE[\"closed\"] = 0\n"
            "    handle = acquire()\n"
            "    try:\n"
            "        result = 10 // divisor\n"
            "    except ZeroDivisionError:\n"
            "        result = 0\n"
            "    finally:\n"
            "        release(handle)\n"
            "    return [result, STATE[\"closed\"]]\n"
        ),
        tests=(
            {"id": "ok", "args": [2], "expect_equals": [5, 1]},
            {"id": "zero", "args": [0], "expect_equals": [0, 1]},
        ),
    ),
    BespokeDefect(
        family="collect_errors_not_swallow",
        failure_category="errors_swallowed",
        difficulty=3,
        what="failures must be reported, not silently dropped",
        buggy=(
            "def {name}(values):\n"
            "    parsed = []\n"
            "    for item in values:\n"
            "        try:\n"
            "            parsed.append(int(item))\n"
            "        except ValueError:\n"
            "            pass\n"
            "    return [parsed, []]\n"
        ),
        fixed=(
            "def {name}(values):\n"
            "    parsed = []\n"
            "    failures = []\n"
            "    for item in values:\n"
            "        try:\n"
            "            parsed.append(int(item))\n"
            "        except ValueError:\n"
            "            failures.append(item)\n"
            "    return [parsed, failures]\n"
        ),
        tests=(
            {"id": "mixed", "args": [["1", "x", "3"]], "expect_equals": [[1, 3], ["x"]]},
            {"id": "clean", "args": [["4"]], "expect_equals": [[4], []]},
            {"id": "all_bad", "args": [["a", "b"]], "expect_equals": [[], ["a", "b"]]},
        ),
    ),
    BespokeDefect(
        family="validate_with_raise_not_assert",
        failure_category="assert_used_for_validation",
        difficulty=2,
        what="input validation must raise, not assert (asserts vanish under -O)",
        buggy=(
            "def {name}(count):\n"
            "    assert isinstance(count, int), \"count must be an int\"\n"
            "    assert count >= 0, \"count must not be negative\"\n"
            "    return count * 2\n"
        ),
        fixed=(
            "def {name}(count):\n"
            "    if not isinstance(count, int):\n"
            "        raise TypeError(\"count must be an int\")\n"
            "    if count < 0:\n"
            "        raise ValueError(\"count must not be negative\")\n"
            "    return count * 2\n"
        ),
        tests=(
            {"id": "ok", "args": [3], "expect_equals": 6},
            {"id": "type", "args": ["3"], "expect_raises": "TypeError"},
            {"id": "value", "args": [-1], "expect_raises": "ValueError"},
        ),
    ),
    BespokeDefect(
        family="else_clause_on_success",
        failure_category="success_path_inside_try",
        difficulty=3,
        what="only the risky conversion belongs in the try block, so a bug on the "
             "success path is not silently turned into a fallback",
        buggy=(
            "LABELS = {{\"parsed\": \"ok\", \"cached\": \"hit\"}}\n\n\n"
            "def {name}(text, label=\"parsed\"):\n"
            "    try:\n"
            "        number = int(text)\n"
            "        return [number, LABELS[label]]\n"
            "    except (ValueError, KeyError):\n"
            "        return [0, \"failed\"]\n"
        ),
        fixed=(
            "LABELS = {{\"parsed\": \"ok\", \"cached\": \"hit\"}}\n\n\n"
            "def {name}(text, label=\"parsed\"):\n"
            "    try:\n"
            "        number = int(text)\n"
            "    except ValueError:\n"
            "        return [0, \"failed\"]\n"
            "    else:\n"
            "        return [number, LABELS[label]]\n"
        ),
        tests=(
            {"id": "ok", "args": ["5"], "expect_equals": [5, "ok"]},
            {"id": "cached", "args": ["2", "cached"], "expect_equals": [2, "hit"]},
            {"id": "bad_number", "args": ["x"], "expect_equals": [0, "failed"]},
            {"id": "bug_must_surface", "args": ["5", "missing"],
             "expect_raises": "KeyError"},
        ),
    ),
    BespokeDefect(
        family="nested_try_inner_handles",
        failure_category="wrong_handler_level",
        difficulty=4,
        what="the inner handler must deal with the inner failure",
        buggy=(
            "RATES = {{\"eur\": 2, \"usd\": 4}}\n\n\n"
            "def {name}(currency, amount):\n"
            "    try:\n"
            "        rate = RATES[currency]\n"
            "        try:\n"
            "            return int(amount) * rate\n"
            "        except KeyError:\n"
            "            return 0\n"
            "    except (KeyError, ValueError):\n"
            "        return -1\n"
        ),
        fixed=(
            "RATES = {{\"eur\": 2, \"usd\": 4}}\n\n\n"
            "def {name}(currency, amount):\n"
            "    try:\n"
            "        rate = RATES[currency]\n"
            "    except KeyError:\n"
            "        return -1\n"
            "    try:\n"
            "        return int(amount) * rate\n"
            "    except (TypeError, ValueError):\n"
            "        return 0\n"
        ),
        tests=(
            {"id": "ok", "args": ["eur", "3"], "expect_equals": 6},
            {"id": "bad_amount", "args": ["usd", "x"], "expect_equals": 0},
            {"id": "bad_currency", "args": ["gbp", "3"], "expect_equals": -1},
        ),
    ),
)

# ---- general Python families for the retention pool ----------------------

GENERAL_FAMILIES: Tuple[BespokeDefect, ...] = (
    BespokeDefect(
        family="mutable_default_argument",
        failure_category="shared_default_state",
        difficulty=2,
        what="a fresh list per call instead of a shared default",
        skill="general_python",
        buggy=("def {name}(item, bucket=[]):\n    bucket.append(item)\n    return bucket\n"),
        fixed=("def {name}(item, bucket=None):\n    if bucket is None:\n"
               "        bucket = []\n    bucket.append(item)\n    return bucket\n"),
        tests=({"id": "first", "args": [1], "expect_equals": [1]},
               {"id": "given", "args": [2, [9]], "expect_equals": [9, 2]},
               {"id": "fresh", "args": [3], "expect_equals": [3]}),
    ),
    BespokeDefect(
        family="off_by_one_slice",
        failure_category="off_by_one",
        difficulty=1,
        what="return the last n elements",
        skill="general_python",
        buggy=("def {name}(values, n):\n    return values[len(values) - n - 1:]\n"),
        fixed=("def {name}(values, n):\n    if n <= 0:\n        return []\n"
               "    return values[max(0, len(values) - n):]\n"),
        tests=({"id": "two", "args": [[1, 2, 3, 4], 2], "expect_equals": [3, 4]},
               {"id": "all", "args": [[1, 2], 5], "expect_equals": [1, 2]},
               {"id": "none", "args": [[1, 2], 0], "expect_equals": []}),
    ),
    BespokeDefect(
        family="dict_mutation_during_iteration",
        failure_category="mutation_during_iteration",
        difficulty=2,
        what="remove entries without mutating the dict while iterating it",
        skill="general_python",
        buggy=("def {name}(mapping):\n    for key in mapping:\n"
               "        if mapping[key] is None:\n            del mapping[key]\n"
               "    return mapping\n"),
        fixed=("def {name}(mapping):\n    for key in list(mapping):\n"
               "        if mapping[key] is None:\n            del mapping[key]\n"
               "    return mapping\n"),
        tests=({"id": "drop", "args": [{"a": 1, "b": None, "c": 3}],
                "expect_equals": {"a": 1, "c": 3}},
               {"id": "keep", "args": [{"a": 1}], "expect_equals": {"a": 1}},
               {"id": "two", "args": [{"a": None, "b": None}], "expect_equals": {}}),
    ),
    BespokeDefect(
        family="join_non_strings",
        failure_category="type_coercion_missing",
        difficulty=1,
        what="join mixed values with a comma",
        skill="general_python",
        buggy=("def {name}(values):\n    return \",\".join(values)\n"),
        fixed=("def {name}(values):\n    return \",\".join(str(v) for v in values)\n"),
        tests=({"id": "mixed", "args": [["a", 1, 2.5]], "expect_equals": "a,1,2.5"},
               {"id": "strings", "args": [["x", "y"]], "expect_equals": "x,y"},
               {"id": "empty", "args": [[]], "expect_equals": ""}),
    ),
    BespokeDefect(
        family="integer_division_expected",
        failure_category="wrong_operator",
        difficulty=1,
        what="how many full boxes fit",
        skill="general_python",
        buggy=("def {name}(items, per_box):\n    return items / per_box\n"),
        fixed=("def {name}(items, per_box):\n    return items // per_box\n"),
        tests=({"id": "exact", "args": [10, 5], "expect_equals": 2},
               {"id": "rest", "args": [11, 5], "expect_equals": 2},
               {"id": "small", "args": [3, 5], "expect_equals": 0}),
    ),
    BespokeDefect(
        family="shallow_copy_alias",
        failure_category="aliasing",
        difficulty=3,
        what="copy nested rows so the original stays untouched",
        skill="general_python",
        buggy=("def {name}(rows):\n    copy = list(rows)\n    copy[0].append(99)\n"
               "    return [rows[0], copy[0]]\n"),
        fixed=("def {name}(rows):\n    copy = [list(row) for row in rows]\n"
               "    copy[0].append(99)\n    return [rows[0], copy[0]]\n"),
        tests=({"id": "isolated", "args": [[[1], [2]]],
                "expect_equals": [[1], [1, 99]]},
               {"id": "single", "args": [[[]]], "expect_equals": [[], [99]]}),
    ),
    BespokeDefect(
        family="sort_by_key",
        failure_category="wrong_sort_key",
        difficulty=2,
        what="sort pairs by their second element, then their first",
        skill="general_python",
        buggy=("def {name}(pairs):\n    return sorted(pairs)\n"),
        fixed=("def {name}(pairs):\n    return sorted(pairs, key=lambda p: (p[1], p[0]))\n"),
        tests=({"id": "basic", "args": [[["b", 1], ["a", 2]]],
                "expect_equals": [["b", 1], ["a", 2]]},
               {"id": "ties", "args": [[["b", 1], ["a", 1]]],
                "expect_equals": [["a", 1], ["b", 1]]}),
    ),
    BespokeDefect(
        family="enumerate_start_index",
        failure_category="off_by_one",
        difficulty=1,
        what="number the lines starting at one",
        skill="general_python",
        buggy=("def {name}(lines):\n    return [\"%d:%s\" % (i, line) for i, line "
               "in enumerate(lines)]\n"),
        fixed=("def {name}(lines):\n    return [\"%d:%s\" % (i, line) for i, line "
               "in enumerate(lines, start=1)]\n"),
        tests=({"id": "two", "args": [["a", "b"]], "expect_equals": ["1:a", "2:b"]},
               {"id": "empty", "args": [[]], "expect_equals": []}),
    ),
    BespokeDefect(
        family="reverse_range_step",
        failure_category="wrong_range_bounds",
        difficulty=2,
        what="count down from n to one",
        skill="general_python",
        buggy=("def {name}(n):\n    return list(range(n, 0))\n"),
        fixed=("def {name}(n):\n    return list(range(n, 0, -1))\n"),
        tests=({"id": "three", "args": [3], "expect_equals": [3, 2, 1]},
               {"id": "one", "args": [1], "expect_equals": [1]},
               {"id": "zero", "args": [0], "expect_equals": []}),
    ),
    BespokeDefect(
        family="identity_vs_equality",
        failure_category="identity_comparison",
        difficulty=2,
        what="compare values, not object identity",
        skill="general_python",
        buggy=("def {name}(values, wanted):\n    return [v for v in values if v is wanted]\n"),
        fixed=("def {name}(values, wanted):\n    return [v for v in values if v == wanted]\n"),
        tests=({"id": "big", "args": [[1000, 1000, 2], 1000], "expect_equals": [1000, 1000]},
               {"id": "small", "args": [[1, 2], 1], "expect_equals": [1]},
               {"id": "text", "args": [["ab", "cd"], "ab"], "expect_equals": ["ab"]}),
    ),
    BespokeDefect(
        family="float_rounding",
        failure_category="float_precision",
        difficulty=2,
        what="sum floats and round to two digits",
        skill="general_python",
        buggy=("def {name}(values):\n    return sum(values)\n"),
        fixed=("def {name}(values):\n    return round(sum(values), 2)\n"),
        tests=({"id": "cents", "args": [[1.005, 2.675, 3.14159]], "expect_equals": 6.82},
               {"id": "many", "args": [[0.7, 0.1, 0.2049]], "expect_equals": 1.0}),
    ),
    BespokeDefect(
        family="recursion_base_case",
        failure_category="missing_base_case",
        difficulty=3,
        what="factorial with a correct base case",
        skill="general_python",
        buggy=("def {name}(n):\n    return n * {name}(n - 1)\n"),
        fixed=("def {name}(n):\n    if n <= 1:\n        return 1\n"
               "    return n * {name}(n - 1)\n"),
        tests=({"id": "five", "args": [5], "expect_equals": 120},
               {"id": "one", "args": [1], "expect_equals": 1},
               {"id": "zero", "args": [0], "expect_equals": 1}),
    ),
    BespokeDefect(
        family="zip_uneven",
        failure_category="silent_truncation",
        difficulty=3,
        what="pair up two lists, padding the shorter one with None",
        skill="general_python",
        buggy=("def {name}(left, right):\n    return [list(p) for p in zip(left, right)]\n"),
        fixed=("import itertools\n\n\ndef {name}(left, right):\n"
               "    return [list(p) for p in itertools.zip_longest(left, right)]\n"),
        tests=({"id": "even", "args": [[1, 2], ["a", "b"]],
                "expect_equals": [[1, "a"], [2, "b"]]},
               {"id": "uneven", "args": [[1, 2, 3], ["a"]],
                "expect_equals": [[1, "a"], [2, None], [3, None]]}),
    ),
    BespokeDefect(
        family="stable_unique",
        failure_category="order_not_preserved",
        difficulty=2,
        what="remove duplicates but keep the first-seen order",
        skill="general_python",
        buggy=("def {name}(values):\n    return sorted(set(values))\n"),
        fixed=("def {name}(values):\n    seen = set()\n    out = []\n"
               "    for v in values:\n        if v not in seen:\n"
               "            seen.add(v)\n            out.append(v)\n    return out\n"),
        tests=({"id": "order", "args": [[3, 1, 3, 2]], "expect_equals": [3, 1, 2]},
               {"id": "text", "args": [["b", "a", "b"]], "expect_equals": ["b", "a"]}),
    ),
)


# --------------------------------------------------------------------------
# shapes
# --------------------------------------------------------------------------

def _indent(text: str, spaces: int) -> str:
    pad = " " * spaces
    return "\n".join(pad + line if line.strip() else "" for line in text.splitlines())


SHAPES = ("single", "loop", "dict", "helper")


def _build_value_task(defect: ValueDefect, domain: Domain, shape: str,
                      variation: str) -> Tuple[str, str, str, List[Dict[str, Any]], str]:
    """Return ``(entry_point, buggy_code, fixed_code, tests, instruction)``."""
    name_map = {
        "single": "normalise_%s" % domain.noun,
        "loop": "normalise_%s_list" % domain.noun,
        "dict": "normalise_%s_table" % domain.noun,
        "helper": "normalise_%s_batch" % domain.noun,
    }
    entry = name_map[shape]
    param = domain.item                 # the name the value arrives under
    expr = param                        # the name the defect core operates on
    prefix = _localise(defect.preamble, domain)

    # A semantics-preserving structural variation: the value is bound to a local
    # alias first.  Same behaviour, different AST, so the held-out items are not
    # structural copies of the diagnosis items.
    alias = variation == "prenormalise"
    if alias:
        expr = "payload"

    def core_for(snippet: str, indent: int) -> str:
        prelude = (" " * indent + "%s = %s\n" % (expr, param)) if alias else ""
        localised = _localise(snippet.replace("{x}", expr), domain)
        return prelude + _indent(localised, indent)

    if shape == "single":
        head = "%sdef %s(%s):\n" % (prefix, entry, param)
        tail = "\n    return value\n"
        buggy = head + core_for(defect.buggy, 4) + tail
        fixed = head + core_for(defect.fixed, 4) + tail
    elif shape == "loop":
        head = "%sdef %s(items):\n    out = []\n    for %s in items:\n" % (
            prefix, entry, param)
        tail = "\n        out.append(value)\n    return out\n"
        buggy = head + core_for(defect.buggy, 8) + tail
        fixed = head + core_for(defect.fixed, 8) + tail
    elif shape == "dict":
        head = "%sdef %s(pairs):\n    out = {}\n    for key, %s in pairs:\n" % (
            prefix, entry, param)
        tail = "\n        out[key] = value\n    return out\n"
        buggy = head + core_for(defect.buggy, 8) + tail
        fixed = head + core_for(defect.fixed, 8) + tail
    elif shape == "helper":
        inner = "def _convert(%s):\n%%s\n    return value\n" % param
        outer = ("\n\ndef %s(items):\n    return [_convert(%s) for %s in items]\n"
                 % (entry, param, param))
        buggy = prefix + (inner % core_for(defect.buggy, 4)) + outer
        fixed = prefix + (inner % core_for(defect.fixed, 4)) + outer
    else:  # pragma: no cover
        raise GenerationError("unknown shape %r" % shape)

    # ---- tests, derived by executing the reference ------------------------
    reference = _load_callable(fixed, entry)
    tests: List[Dict[str, Any]] = []
    ok = [_localise(v, domain) if isinstance(v, str) else v
          for v in defect.ok_inputs]
    bad = [_localise(v, domain) if isinstance(v, str) else v
           for v in defect.bad_inputs]
    if shape == "single":
        for i, value in enumerate(ok):
            tests.append(_probe("ok%d" % i, reference, [value]))
        for i, value in enumerate(bad):
            tests.append(_probe("bad%d" % i, reference, [value]))
    elif shape in ("loop", "helper"):
        batches: List[List[Any]] = [[ok[0], bad[0]] + ([ok[1]] if len(ok) > 1 else [])]
        if len(ok) > 1:
            batches.append(list(ok))
        batches.append([])
        for value in bad:
            batches.append([ok[0], value])
        for i, batch in enumerate(batches):
            tests.append(_probe("batch%d" % i, reference, [batch]))
    else:  # dict
        variants: List[List[List[Any]]] = [[["first", ok[0]], ["second", bad[0]]]]
        if len(ok) > 1:
            variants[0].append(["third", ok[1]])
        variants.append([])
        for i, value in enumerate(bad):
            variants.append([["k%d" % i, value]])
        for i, batch in enumerate(variants):
            tests.append(_probe("table%d" % i, reference, [batch]))

    if shape == "single":
        subject = "one of the %s" % domain.subject
    elif shape == "loop":
        subject = "a list of %s" % domain.subject
    elif shape == "dict":
        subject = "(key, value) pairs of %s" % domain.subject
    else:
        subject = "a batch of %s" % domain.subject
    instruction = (
        "The function below processes %s. It should %s. "
        "The exception handling is wrong, so some inputs crash instead of "
        "producing the fallback." % (subject, defect.what)
    )
    return entry, buggy, fixed, tests, instruction


def _probe(test_id: str, reference: Callable[..., Any],
           args: Sequence[Any]) -> Dict[str, Any]:
    """Run the reference once and turn its behaviour into an assertion.

    A reference that legitimately raises (an unknown key must not be swallowed)
    produces an ``expect_raises`` case, which is what makes "the handler is too
    wide" an executable defect rather than a style opinion.
    """
    import copy as _copy

    call_args = _copy.deepcopy(list(args))
    try:
        result = reference(*call_args)
    except BaseException as exc:  # noqa: BLE001 - intentional: the outcome is data
        return {"id": test_id, "args": _copy.deepcopy(list(args)),
                "expect_raises": type(exc).__name__}
    return {"id": test_id, "args": _copy.deepcopy(list(args)),
            "expect_equals": result}


def _load_callable(code: str, entry: str) -> Callable[..., Any]:
    namespace: Dict[str, Any] = {"__name__": "reference"}
    exec(compile(code, "<reference>", "exec"), namespace)  # noqa: S102
    fn = namespace.get(entry)
    if not callable(fn):
        raise GenerationError("reference for %r is not callable" % entry)
    return fn


def _wrap_bespoke(inner_code: str, inner_name: str, entry: str,
                  variant: str) -> str:
    """Wrap a hand-written defect in a structurally different envelope.

    The three envelopes -- ``plain``, ``mapped``, ``tabled`` -- carry the same
    defect through completely different surrounding code.  That is what lets the
    diagnosis pool, the development pool and the held-out target slice contain
    the *same failure category* without containing near-copies of each other,
    which the pool separation check would otherwise flag (correctly).
    """
    if variant == "plain":
        return inner_code.replace(inner_name, entry)
    body = inner_code.replace(inner_name, "_step")
    if variant == "mapped":
        outer = ("\n\ndef %s(cases):\n    return [_step(*case) for case in cases]\n"
                 % entry)
    else:  # tabled
        outer = ("\n\ndef %s(cases):\n"
                 "    return {key: _step(*args) for key, args in cases}\n" % entry)
    return body.rstrip() + "\n" + outer


_BESPOKE_GLOBALS = ("ATTEMPTS", "STATE", "LOG", "LABELS", "RATES", "Handle",
                    "flaky", "acquire", "release")


def _rename_globals(code: str, domain: Domain) -> str:
    """Give a hand-written defect's module-level names a domain-specific prefix.

    Without this, two pools holding the same bespoke family differ only in the
    function name, which the separation check reports as an overlap.
    """
    import re as _re

    for name in _BESPOKE_GLOBALS:
        replacement = ("%s_%s" % (domain.const, name) if name.isupper()
                       else "%s_%s" % (name, domain.noun))
        code = _re.sub(r"\b%s\b" % _re.escape(name), replacement, code)
    return code


def _build_bespoke_task(defect: BespokeDefect, domain: Domain,
                        variant: str = "plain"
                        ) -> Tuple[str, str, str, List[Dict[str, Any]], str]:
    inner_name = "%s_%s" % (defect.family.split("_")[0], domain.noun)
    suffix = {"plain": "", "mapped": "_batch", "tabled": "_table"}[variant]
    entry = inner_name + suffix
    raw_buggy = _rename_globals(defect.buggy.replace("{name}", inner_name)
                                .replace("{{", "{").replace("}}", "}"), domain)
    raw_fixed = _rename_globals(defect.fixed.replace("{name}", inner_name)
                                .replace("{{", "{").replace("}}", "}"), domain)
    buggy = _wrap_bespoke(raw_buggy, inner_name, entry, variant)
    fixed = _wrap_bespoke(raw_fixed, inner_name, entry, variant)

    if variant == "plain":
        tests = [dict(t) for t in defect.tests]
        subject = domain.subject
    else:
        reference = _load_callable(fixed, entry)
        authored = [list(t.get("args", []) or []) for t in defect.tests]
        tests = []
        if variant == "mapped":
            batches: List[List[Any]] = [authored]
            for i, case in enumerate(authored):
                batches.append([case])
            batches.append([])
            for i, batch in enumerate(batches):
                tests.append(_probe("batch%d" % i, reference, [batch]))
            subject = "batches of %s" % domain.subject
        else:
            tables: List[List[List[Any]]] = [
                [["c%d" % i, case] for i, case in enumerate(authored)]]
            for i, case in enumerate(authored):
                tables.append([["only", case]])
            tables.append([])
            for i, table in enumerate(tables):
                tests.append(_probe("table%d" % i, reference, [table]))
            subject = "keyed tables of %s" % domain.subject

    verb = {"plain": "The function below works on",
            "mapped": "The functions below process a list of argument tuples for",
            "tabled": "The functions below build a keyed table from"}[variant]
    instruction = ("%s %s. Requirement: %s. The current implementation does not "
                   "satisfy it." % (verb, subject, defect.what))
    return entry, buggy, fixed, tests, instruction


# --------------------------------------------------------------------------
# assembly
# --------------------------------------------------------------------------

def _verify(runner, entry: str, buggy: str, fixed: str,
            tests: Sequence[Dict[str, Any]], label: str) -> None:
    ref = runner.run(fixed, entry, tests)
    if not ref.all_passed:
        raise GenerationError(
            "%s: reference does not pass its own tests (%d/%d, status=%s, %s)"
            % (label, ref.passed_tests, ref.total_tests, ref.status,
               (ref.error or "; ".join(o.detail for o in ref.outcomes if not o.passed))[:300]))
    broken = runner.run(buggy, entry, tests)
    if broken.all_passed:
        raise GenerationError("%s: the broken version passes all tests" % label)


@dataclass
class PoolPlan:
    pool: str
    slice: str
    shapes: Tuple[str, ...]
    domain_range: Tuple[int, int]
    variation: str
    size: int
    families: str          # "training" | "training+holdout" | "general"
    bespoke: int = 0       # how many of ``size`` come from the bespoke defects
    bespoke_variant: str = "plain"   # plain | mapped | tabled


DEFAULT_PLAN: Tuple[PoolPlan, ...] = (
    PoolPlan("diagnosis", "target", ("single", "loop"), (0, 3), "plain", 50,
             "training", bespoke=8, bespoke_variant="plain"),
    PoolPlan("development", "target", ("single", "loop"), (3, 6), "plain", 40,
             "training", bespoke=6, bespoke_variant="mapped"),
    PoolPlan("hidden_test", "target", ("single", "loop"), (6, 9), "prenormalise", 60,
             "training", bespoke=8, bespoke_variant="tabled"),
    # transfer: shapes and failure categories that appear nowhere the teachers look
    PoolPlan("hidden_test", "transfer", ("dict", "helper"), (9, 12), "plain", 40,
             "training+holdout", bespoke=0),
    PoolPlan("retention", "general", ("general",), (0, 12), "plain", 40, "general"),
)


def generate_pools(runner=None, plan: Sequence[PoolPlan] = DEFAULT_PLAN,
                   *, verify: bool = True) -> Dict[str, List[Task]]:
    """Build every pool.  Deterministic: no RNG anywhere."""
    if runner is None and verify:
        from ..sandbox.runner import SandboxRunner
        runner = SandboxRunner(timeout_seconds=12.0)

    pools: Dict[str, List[Task]] = {}
    counters: Dict[str, int] = {}

    for spec in plan:
        rows: List[Task] = []
        if spec.families == "general":
            combos: List[Tuple[Any, Domain, str]] = []
            d_lo, d_hi = spec.domain_range
            for i, defect in enumerate(GENERAL_FAMILIES):
                for j in range(3):
                    domain = DOMAINS[(d_lo + (i * 3 + j)) % len(DOMAINS)]
                    combos.append((defect, domain, "general"))
            combos = combos[:spec.size]
        else:
            families: List[ValueDefect] = list(TRAINING_FAMILIES)
            if spec.families == "training+holdout":
                families = families + list(HOLDOUT_FAMILIES)
            combos = []
            d_lo, d_hi = spec.domain_range
            span = max(1, d_hi - d_lo)
            bespoke_quota = max(0, min(len(BESPOKE_FAMILIES), spec.bespoke))
            value_quota = max(0, spec.size - bespoke_quota)
            index = 0
            # round-robin over (family, shape) so no family dominates a pool
            while len(combos) < value_quota and index < 600:
                fam = families[index % len(families)]
                shape = spec.shapes[(index // len(families)) % len(spec.shapes)]
                domain = DOMAINS[(d_lo + (index // (len(families) * len(spec.shapes)))
                                  % span) % len(DOMAINS)]
                combos.append((fam, domain, shape))
                index += 1
            for i in range(bespoke_quota):
                defect = BESPOKE_FAMILIES[i % len(BESPOKE_FAMILIES)]
                domain = DOMAINS[(d_lo + i) % len(DOMAINS)]
                combos.append((defect, domain, "bespoke"))

        for defect, domain, shape in combos:
            if isinstance(defect, ValueDefect):
                entry, buggy, fixed, tests, instruction = _build_value_task(
                    defect, domain, shape, spec.variation)
            else:
                entry, buggy, fixed, tests, instruction = _build_bespoke_task(
                    defect, domain, spec.bespoke_variant)
                shape = "bespoke_" + spec.bespoke_variant
            prefix = {"diagnosis": "DIAG", "development": "DEV",
                      "hidden_test": "HID", "retention": "RET"}[spec.pool]
            counters[prefix] = counters.get(prefix, 0) + 1
            task_id = "%s-%04d" % (prefix, counters[prefix])
            if verify:
                _verify(runner, entry, buggy, fixed, tests, task_id)
            rows.append(Task(
                task_id=task_id,
                pool=spec.pool,
                skill=defect.skill,
                slice=spec.slice,
                instruction=instruction,
                buggy_code=buggy.rstrip() + "\n",
                entry_point=entry,
                tests=tests,
                reference_solution=fixed.rstrip() + "\n",
                failure_category=defect.failure_category,
                difficulty=defect.difficulty,
                family=defect.family,
                shape=shape,
                domain=domain.key,
                tags=[spec.slice, shape, defect.failure_category],
            ))
        pools.setdefault(spec.pool, []).extend(rows)
    return pools
