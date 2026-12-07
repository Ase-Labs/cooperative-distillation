"""The frozen generic candidate bank — the substance of control arm D.

Arm D exists to separate two claims that are easy to confuse:

* "a dataset tailored to *this student's measured weakness* helps", and
* "some exception-handling data of the same size helps".

For that separation to mean anything, arm D must not touch the student's
diagnosis at any point.  Not the failure clusters, not the primary weakness, not
the round hypothesis of arm B or C, and not the ability estimate that drives the
difficulty target.  A control arm that quietly re-uses the diagnosis is not a
control; it is arm B with a different label, and the earlier version of this
project made exactly that mistake.

So the bank is built **once, before the experiment**, from a broad catalogue
covering the whole target skill rather than any part of it, and it is frozen:
the manifest records its digest, its size, the fact that no diagnosis was used,
and the moment it was created.  A round of arm D draws from it, matching only
the *budget* -- example count per type and difficulty band -- so the arms remain
comparable in what they cost the student without arm D learning anything about
the student.

Contamination against the protected pools is checked at build time, once, and
offenders are dropped there rather than discovered per round.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from ..artifacts import sha256_json
from ..algorithms.fingerprint import signature_of, stable_hash

__all__ = ["GenericControlMissing", "GenericBank", "build_generic_bank",
           "write_generic_bank", "load_generic_bank", "compare_training_budgets",
           "EXAMPLES_FILE", "MANIFEST_FILE", "PROVENANCE"]

EXAMPLES_FILE = "examples.jsonl"
MANIFEST_FILE = "manifest.json"
PROVENANCE = "generic_control"

_BUCKETS = ("direct_solution", "error_correction", "counterexample", "transfer")


class GenericControlMissing(RuntimeError):
    """Raised when arm D is requested but no frozen generic bank exists."""


# --------------------------------------------------------------------------
# the catalogue
# --------------------------------------------------------------------------

#: (expression, wrong handler, right handler, fallback, failing input, ok input)
#: Deliberately broad: the point of a generic control is coverage of the skill,
#: not depth on one failure mode.
_OPERATIONS: Tuple[Tuple[str, str, str, str, str, str], ...] = (
    ("int({v})", "TypeError", "(TypeError, ValueError)", "0", "'n/a'", "'42'"),
    ("float({v})", "TypeError", "(TypeError, ValueError)", "0.0", "'x'", "'2.5'"),
    ("{v}.strip()", "TypeError", "AttributeError", "''", "9", "' a '"),
    ("{v}.lower()", "TypeError", "AttributeError", "''", "None", "'AB'"),
    ("len({v})", "ValueError", "TypeError", "-1", "5", "'abc'"),
    ("100 // {v}", "ValueError", "(ValueError, ZeroDivisionError)", "0", "0", "5"),
    ("100 % {v}", "ValueError", "(ValueError, ZeroDivisionError)", "0", "0", "7"),
    ("abs({v})", "ValueError", "TypeError", "0", "'q'", "-3"),
    ("round({v}, 2)", "ValueError", "TypeError", "0.0", "'q'", "1.239"),
    ("sorted({v})", "KeyError", "TypeError", "[]", "3", "[2, 1]"),
    ("sum({v})", "ValueError", "TypeError", "0", "'ab'", "[1, 2]"),
    ("max({v})", "IndexError", "(ValueError, TypeError)", "0", "[]", "[4, 9]"),
    ("min({v})", "IndexError", "(ValueError, TypeError)", "0", "[]", "[4, 9]"),
    ("next(iter({v}))", "IndexError", "(StopIteration, TypeError)", "0", "[]",
     "[8, 1]"),
    ("list({v})", "ValueError", "TypeError", "[]", "4", "'ab'"),
    ("dict({v})", "KeyError", "(TypeError, ValueError)", "{}", "5", "[['a', 1]]"),
    ("{v}.split(',')", "IndexError", "AttributeError", "[]", "6", "'a,b'"),
    ("{v}[0]", "KeyError", "(IndexError, TypeError)", "None", "[]", "[3]"),
    ("{v}[1:3]", "IndexError", "TypeError", "''", "12", "'abcd'"),
    ("int({v}, 16)", "ValueError", "(TypeError, ValueError)", "0", "'zz'", "'1f'"),
)

#: Surrounding code shapes.  Four rather than one so a generic draw can match
#: another arm's structural spread instead of being one shape repeated.
_SHAPES = ("single", "loop", "table", "helper")

_NOUNS = ("record", "entry", "field", "cell", "token", "item", "slot", "row",
          "value", "unit", "chunk", "label", "batch", "packet", "sample")

#: What each bucket asks the model to do.  Same target answer, different framing
#: -- which is what makes the buckets comparable to the other arms' buckets.
#: The wording carries the noun and the shape.  Identical instruction text across
#: forty examples is itself a form of redundancy: the near-duplicate detector sees
#: it, drops most of the set, and arm D would train on half of what the other arms
#: got -- breaking the comparison from the other side.
_FRAMINGS = {
    "direct_solution": "Write {name} so that it converts each {noun} with "
                       "{operation} and returns {fallback} for any {noun} it cannot "
                       "handle.",
    "error_correction": "The {shape} routine below processes each {noun} with "
                        "{operation}. Its exception handling is wrong. Return the "
                        "corrected function.",
    "counterexample": "This handler around {operation} catches the wrong exception "
                      "for a {noun}. Give the corrected function and nothing else.",
    "transfer": "Apply the same exception-handling rule to this {shape} variant "
                "over {noun} values using {operation}, and return the corrected "
                "function.",
}


def _render_core(expression: str, handler: str, fallback: str, var: str,
                 indent: int) -> str:
    pad = " " * indent
    clause = "except:" if not handler else "except %s:" % handler
    return ("%stry:\n%s    value = %s\n%s%s\n%s    value = %s\n"
            % (pad, pad, expression.format(v=var), pad, clause, pad, fallback))


def _build_function(name: str, shape: str, expression: str, handler: str,
                    fallback: str) -> str:
    if shape == "single":
        return ("def %s(raw):\n%s    return value\n"
                % (name, _render_core(expression, handler, fallback, "raw", 4)))
    if shape == "loop":
        return ("def %s(items):\n    out = []\n    for raw in items:\n"
                "%s        out.append(value)\n    return out\n"
                % (name, _render_core(expression, handler, fallback, "raw", 8)))
    if shape == "table":
        return ("def %s(pairs):\n    out = {}\n    for key, raw in pairs:\n"
                "%s        out[key] = value\n    return out\n"
                % (name, _render_core(expression, handler, fallback, "raw", 8)))
    return ("def _step(raw):\n%s    return value\n\n\ndef %s(items):\n"
            "    return [_step(raw) for raw in items]\n"
            % (_render_core(expression, handler, fallback, "raw", 4), name))


def _self_test(fixed: str, name: str, shape: str, failing: str) -> Dict[str, Any]:
    """Execute the corrected function once so the test can never contradict it."""
    namespace: Dict[str, Any] = {}
    try:
        exec(compile(fixed, "<generic>", "exec"), namespace)  # noqa: S102
        fn = namespace[name]
        literal = eval(failing, {"__builtins__": {}}, {})     # noqa: S307
        if shape == "single":
            args: List[Any] = [literal]
        elif shape in ("loop", "helper"):
            args = [[literal]]
        else:
            args = [[["only", literal]]]
        return {"id": "self", "args": args, "expect_equals": fn(*args)}
    except BaseException as exc:  # noqa: BLE001 - the outcome is data
        return {"id": "self", "args": [], "expect_raises": type(exc).__name__}


def build_generic_bank(
    *,
    size: int = 500,
    target_skill: str = "python_exception_handling",
    contamination: Optional[Any] = None,
    created_at: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Enumerate the catalogue into a frozen bank.  No RNG, no diagnosis."""
    examples: List[Dict[str, Any]] = []
    index = 0
    while len(examples) < size and index < size * 6:
        op, wrong, right, fallback, failing, ok = _OPERATIONS[index % len(_OPERATIONS)]
        shape = _SHAPES[(index // len(_OPERATIONS)) % len(_SHAPES)]
        bucket = _BUCKETS[(index // (len(_OPERATIONS) * len(_SHAPES))) % len(_BUCKETS)]
        noun = _NOUNS[index % len(_NOUNS)]
        index += 1
        name = "handle_%s_%03d" % (noun, index)
        broken = _build_function(name, shape, op, wrong, fallback)
        fixed = _build_function(name, shape, op, right, fallback)
        test = _self_test(fixed, name, shape, failing)
        if "expect_raises" in test:
            continue                      # unusable pair, drop it at build time
        difficulty = 1 + (index + len(right)) % 4
        framing = _FRAMINGS[bucket].format(name=name, fallback=fallback, shape=shape,
                                           noun=noun,
                                           operation=op.format(v="the value"))
        examples.append({
            "example_id": "GEN-%04d" % len(examples),
            "instruction": framing,
            "input": "" if bucket == "direct_solution" else broken,
            "target_answer": fixed,
            "skill": target_skill,
            "difficulty": difficulty,
            "example_type": bucket,
            "teaching_reason": ("generic coverage of exception handling: the handler "
                               "%s does not cover what %s produces; %s does"
                               % (wrong or "bare except", failing, right)),
            "source_teacher": PROVENANCE,
            "review_status": "accepted",
            "review_notes": "frozen generic control bank, no reviewer involved",
            "entry_point": name,
            "self_test": test,
            "provenance": PROVENANCE,
            "shape": shape,
        })

    dropped: List[str] = []
    if contamination is not None and examples:
        report = contamination.check(
            [(str(e["example_id"]),
              "%s\n%s" % (e["instruction"], e["input"]),
              str(e["target_answer"])) for e in examples])
        blocked = set(report.blocked_keys)
        if blocked:
            dropped = sorted(blocked)
            examples = [e for e in examples if e["example_id"] not in blocked]

    difficulty_histogram: Dict[str, int] = {}
    type_histogram: Dict[str, int] = {}
    shape_histogram: Dict[str, int] = {}
    for example in examples:
        difficulty_histogram[str(example["difficulty"])] = \
            difficulty_histogram.get(str(example["difficulty"]), 0) + 1
        type_histogram[example["example_type"]] = \
            type_histogram.get(example["example_type"], 0) + 1
        shape_histogram[example["shape"]] = shape_histogram.get(example["shape"], 0) + 1

    manifest = {
        "schema": "cooperative-distillation-generic-control-v1",
        "purpose": PROVENANCE,
        "generated_before_experiment": True,
        "target_skill": target_skill,
        "student_diagnosis_used": False,
        "diagnosis_inputs": [],
        "examples": len(examples),
        "digest": sha256_json([{k: e[k] for k in
                                ("instruction", "input", "target_answer")}
                               for e in examples]),
        "difficulty_histogram": dict(sorted(difficulty_histogram.items())),
        "type_histogram": dict(sorted(type_histogram.items())),
        "shape_histogram": dict(sorted(shape_histogram.items())),
        "contamination_checked": contamination is not None,
        "contamination_dropped": dropped,
        "created_at": created_at or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "note": ("Built by enumeration from a fixed catalogue. No student "
                 "diagnosis, no failure clusters, no round hypothesis of any "
                 "other arm entered this bank."),
    }
    return examples, manifest


def write_generic_bank(directory: str | Path, examples: Sequence[Mapping[str, Any]],
                       manifest: Mapping[str, Any]) -> Path:
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    with (root / EXAMPLES_FILE).open("w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(json.dumps(example, ensure_ascii=False, sort_keys=True) + "\n")
    (root / MANIFEST_FILE).write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8")
    return root


# --------------------------------------------------------------------------
# the bank
# --------------------------------------------------------------------------

@dataclass
class GenericBank:
    examples: List[Dict[str, Any]]
    manifest: Dict[str, Any]
    path: str = ""

    # ---------------------------------------------------------------- checks
    def verify(self) -> Dict[str, Any]:
        recomputed = sha256_json([{k: e[k] for k in
                                   ("instruction", "input", "target_answer")}
                                  for e in self.examples])
        stored = str(self.manifest.get("digest") or "")
        problems: List[str] = []
        if recomputed != stored:
            problems.append("digest mismatch: the bank was edited after freezing")
        if self.manifest.get("purpose") != PROVENANCE:
            problems.append("manifest purpose is %r, expected %r"
                            % (self.manifest.get("purpose"), PROVENANCE))
        if not self.manifest.get("generated_before_experiment"):
            problems.append("manifest does not assert generated_before_experiment")
        if self.manifest.get("student_diagnosis_used"):
            problems.append("manifest admits the student diagnosis was used; this "
                            "bank cannot serve as a generic control")
        return {"intact": not problems, "problems": problems,
                "digest": stored, "recomputed": recomputed,
                "examples": len(self.examples)}

    def provenance(self) -> Dict[str, Any]:
        return {
            "source": PROVENANCE,
            "manifest_digest": self.manifest.get("digest"),
            "bank_size": len(self.examples),
            "generated_before_experiment": bool(
                self.manifest.get("generated_before_experiment")),
            "student_diagnosis_used": bool(
                self.manifest.get("student_diagnosis_used")),
            "created_at": self.manifest.get("created_at"),
            "path": self.path,
        }

    # ------------------------------------------------------------------ draw
    def draw(self, counts: Mapping[str, int], *, difficulty_center: float = 2.5,
             difficulty_spread: float = 0.5, seed: int = 0,
             surplus: float = 2.5) -> List[Dict[str, Any]]:
        """Deterministically draw a budget-matched, *diverse* subset.

        Matched on: number of examples per type and the difficulty band.  *Not*
        matched on anything derived from the student -- the caller passes a
        budget, never a diagnosis.

        Diversity is part of matching the budget, not a refinement of it.  Taking
        the items closest to the difficulty centre yields near-duplicates (same
        operation, different noun), the validator then drops them, and arm D ends
        up training on half of what the other arms got -- which would make the
        comparison meaningless in the opposite direction.  So the draw is a
        farthest-point traversal, and it remembers what it already took *across*
        buckets: the same operation can appear as a direct solution and as an
        error correction, and a per-bucket traversal cannot see that.
        """
        half = max(0.5, 1.0 + 2.0 * difficulty_spread)

        def rank(example: Mapping[str, Any]) -> Tuple[float, int]:
            distance = abs(float(example["difficulty"]) - difficulty_center) / half
            # a content-addressed tiebreak keeps the draw stable and spread out
            tie = stable_hash("%s|%d" % (example["example_id"], seed), salt=7)
            return (round(distance, 4), tie)

        by_bucket: Dict[str, List[Dict[str, Any]]] = {}
        for example in self.examples:
            by_bucket.setdefault(str(example["example_type"]), []).append(dict(example))
        for bucket in by_bucket:
            by_bucket[bucket].sort(key=rank)

        cache: Dict[str, Any] = {}

        def signature(example: Mapping[str, Any]):
            key = str(example["example_id"])
            if key not in cache:
                cache[key] = signature_of(
                    key, "%s\n%s" % (example["instruction"], example["input"]),
                    str(example["target_answer"]))
            return cache[key]

        # every signature taken so far, in every bucket
        taken_signatures: List[Any] = []

        def diversify(pool: Sequence[Mapping[str, Any]], wanted: int
                      ) -> List[Dict[str, Any]]:
            if wanted <= 0 or not pool:
                return []
            # The difficulty band is a preference, not a filter.  A hard band
            # around the requested centre offers the traversal nothing but
            # near-duplicates, the validator drops them, and arm D ends up with
            # both a smaller realised budget and a narrower difficulty range than
            # the arms it is meant to control for.  The window is therefore wide
            # enough to contain genuinely distinct items; the rank ordering still
            # pulls the draw towards the requested centre.
            band = list(pool[:max(wanted * 8, wanted + 24)]) or list(pool)
            picked: List[int] = []
            while len(picked) < min(wanted, len(band)):
                best, best_distance = -1, -1.0
                for index in range(len(band)):
                    if index in picked:
                        continue
                    candidate = signature(band[index])
                    distance = (min(1.0 - candidate.score(other)
                                    for other in taken_signatures)
                                if taken_signatures else 1.0)
                    if distance > best_distance:
                        best_distance, best = distance, index
                if best < 0:
                    break
                picked.append(best)
                taken_signatures.append(signature(band[best]))
            return [dict(band[i]) for i in picked]

        # Draw a surplus and let the dataset builder select the exact quota from
        # the survivors -- the same path the cooperative arms take, where the
        # validator drops examples and the builder then fills the quota.  Drawing
        # exactly the quota would hand the validator no slack and leave arm D with
        # a smaller training budget than the other arms.
        drawn: List[Dict[str, Any]] = []
        shortfall: Dict[str, int] = {}
        for bucket, wanted in sorted(counts.items()):
            available = by_bucket.get(bucket, [])
            target = max(int(wanted), int(round(int(wanted) * max(1.0, surplus))))
            take = diversify(available, target)
            if len(take) < int(wanted):
                shortfall[bucket] = int(wanted) - len(take)
            drawn.extend(take)
        if shortfall:
            # fill from whatever the bank has, so the *budget* still matches
            taken = {str(e["example_id"]) for e in drawn}
            spare = [e for bucket, rows in sorted(by_bucket.items())
                     for e in rows if str(e["example_id"]) not in taken]
            spare.sort(key=rank)
            missing = sum(shortfall.values())
            drawn.extend(diversify(spare, missing))
        for position, example in enumerate(drawn, start=1):
            example["review_status"] = "accepted"
            example["source_teacher"] = PROVENANCE
            example["provenance"] = PROVENANCE
            example["draw_position"] = position
        return drawn


def load_generic_bank(directory: str | Path) -> GenericBank:
    """Load and verify the frozen bank.  Raises rather than degrading."""
    root = Path(directory)
    examples_path = root / EXAMPLES_FILE
    manifest_path = root / MANIFEST_FILE
    if not examples_path.is_file() or not manifest_path.is_file():
        raise GenericControlMissing(
            "arm D needs a frozen generic control bank at %s (%s and %s).\n"
            "Build it once, before the experiment:\n"
            "    python run.py init-generic-control\n"
            "Arm D must not fall back to the single-teacher path: that would make "
            "it a copy of arm B and the comparison meaningless."
            % (root, EXAMPLES_FILE, MANIFEST_FILE))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    examples: List[Dict[str, Any]] = []
    for line in examples_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            examples.append(json.loads(line))
    bank = GenericBank(examples=examples, manifest=manifest, path=str(root))
    check = bank.verify()
    if not check["intact"]:
        raise GenericControlMissing(
            "the generic control bank at %s is not usable: %s"
            % (root, "; ".join(check["problems"])))
    return bank


# --------------------------------------------------------------------------
# budget comparability
# --------------------------------------------------------------------------

def compare_training_budgets(per_arm: Mapping[str, Mapping[str, Any]], *,
                             count_tolerance: float = 0.25,
                             token_tolerance: float = 0.40,
                             histogram_tolerance: float = 0.35
                             ) -> Dict[str, Any]:
    """Are the arms comparable in what they cost the student?

    Compared: accepted example count, training tokens, difficulty histogram and
    type histogram.  Reported as a ratio against the median arm, with explicit
    tolerances, because "comparable" without a number is an opinion.  This does
    not force the arms to match -- forcing would mean arm D copying arm C's
    shape, which would leak the diagnosis.  It measures and states the gap.
    """
    arms = sorted(per_arm)
    if len(arms) < 2:
        return {"comparable": False, "outliers": [], "reference_arm": arms[0]
                if arms else "", "arms": {a: {"examples": per_arm[a].get("examples"),
                                              "tokens": per_arm[a].get("tokens"),
                                              "within_tolerance": None}
                                          for a in arms},
                "tolerances": {"count": count_tolerance, "tokens": token_tolerance,
                               "histogram": histogram_tolerance},
                "reason": "fewer_than_two_arms",
                "note": ("a budget comparison needs at least two arms; a single "
                         "arm has nothing to be comparable *to*, and reporting "
                         "comparable=true here would let a D-only run claim a "
                         "matched budget that was never matched")}

    def median(values: Sequence[float]) -> float:
        rows = sorted(values)
        n = len(rows)
        if not n:
            return 0.0
        return rows[n // 2] if n % 2 else 0.5 * (rows[n // 2 - 1] + rows[n // 2])

    counts = {a: float(per_arm[a].get("examples") or 0) for a in arms}
    tokens = {a: float(per_arm[a].get("tokens") or 0) for a in arms}
    ref_count = median(list(counts.values())) or 1.0
    ref_tokens = median(list(tokens.values())) or 1.0

    def histogram_distance(a: Mapping[str, Any], b: Mapping[str, Any]) -> float:
        keys = set(a) | set(b)
        total_a = sum(float(v) for v in a.values()) or 1.0
        total_b = sum(float(v) for v in b.values()) or 1.0
        return 0.5 * sum(abs(float(a.get(k, 0)) / total_a
                             - float(b.get(k, 0)) / total_b) for k in keys)

    reference = arms[0]
    rows: Dict[str, Any] = {}
    problems: List[str] = []
    for arm in arms:
        count_ratio = counts[arm] / ref_count
        token_ratio = tokens[arm] / ref_tokens if ref_tokens else 1.0
        diff_distance = histogram_distance(
            per_arm[arm].get("difficulty_histogram") or {},
            per_arm[reference].get("difficulty_histogram") or {})
        type_distance = histogram_distance(
            per_arm[arm].get("type_histogram") or {},
            per_arm[reference].get("type_histogram") or {})
        # An L1 histogram distance over n items moves in steps of ~1/n and
        # carries sampling noise of roughly sqrt(bins/n) even when both arms
        # draw from the same distribution.  Judging a 9-example round against a
        # flat 0.35 would flag noise as a design difference, so the effective
        # tolerance carries the sampling term -- and both numbers are reported,
        # so nobody has to take "within tolerance" on faith.
        pair_n = max(1.0, min(float(counts[arm]), float(ref_count) or 1.0))
        bins = max(len(per_arm[arm].get("difficulty_histogram") or {}),
                   len(per_arm[reference].get("difficulty_histogram") or {}), 2)
        effective_histogram = histogram_tolerance + (bins / pair_n) ** 0.5
        ok = (abs(count_ratio - 1.0) <= count_tolerance
              and abs(token_ratio - 1.0) <= token_tolerance
              and diff_distance <= effective_histogram
              and type_distance <= effective_histogram)
        rows[arm] = {
            "examples": counts[arm], "tokens": tokens[arm],
            "count_ratio_vs_median": round(count_ratio, 3),
            "token_ratio_vs_median": round(token_ratio, 3),
            "difficulty_distance_vs_%s" % reference: round(diff_distance, 3),
            "type_distance_vs_%s" % reference: round(type_distance, 3),
            "histogram_tolerance_effective": round(effective_histogram, 3),
            "histogram_sampling_note": (
                "L1 distance over %d items; sampling noise ~%.2f is added to "
                "the base tolerance %.2f" % (int(pair_n),
                                             (bins / pair_n) ** 0.5,
                                             histogram_tolerance)),
            "within_tolerance": bool(ok),
        }
        if not ok:
            problems.append(arm)
    return {
        "comparable": not problems,
        "outliers": problems,
        "reference_arm": reference,
        "median_examples": ref_count,
        "median_tokens": ref_tokens,
        "tolerances": {"count": count_tolerance, "tokens": token_tolerance,
                       "histogram": histogram_tolerance},
        "arms": rows,
    }
