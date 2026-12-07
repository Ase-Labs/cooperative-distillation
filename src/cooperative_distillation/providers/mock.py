"""Deterministic offline teachers.

Purpose: run the *whole* protocol -- diagnose, design, critique, revise,
validate, train, evaluate, decide, propose -- with no model server running, so
that the pipeline can be tested in CI and on a laptop, and so that a failure
can be localised to the protocol rather than to a 30B model's mood.

These are not simulations of teacher quality and must never appear in a result
table.  Every artifact produced with them carries ``evidence_class:
"SIMULATION"``.

One design detail is load-bearing: the mock designer *plants defects on
purpose* -- exact duplicates, a syntactically broken target, an example whose
answer does not pass its own test, and an item copied from the protected pool.
The critic is expected to catch some, and the programmatic validator must catch
everything the critic misses.  Without planted defects the validation path is
never exercised and its first real test is a live run.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence

from .base import ChatOptions, ChatResult, Provider, TokenLedger

__all__ = ["MockTeacherProvider", "TASK_MARKERS"]

TASK_MARKERS = ("diagnosis", "curriculum_design", "review", "revision")


def _seed_of(text: str) -> int:
    return int(hashlib.blake2b(text.encode("utf-8"), digest_size=4).hexdigest(), 16)


@dataclass
class MockTeacherProvider(Provider):
    """Answers the four protocol prompts with schema-valid JSON."""

    name: str = "mock_teacher"
    model: str = "mock-teacher-v1"
    plant_defects: bool = True
    quality: float = 0.85            # share of examples that are well-formed
    ledger: TokenLedger = field(default_factory=TokenLedger)
    on_call: Optional[Any] = None
    guard: Optional[Any] = None
    latency: float = 0.0

    # ------------------------------------------------------------------ chat
    def chat(self, messages: Sequence[Mapping[str, str]],
             options: Optional[ChatOptions] = None) -> ChatResult:
        options = options or ChatOptions()
        joined = "\n".join(str(m.get("content", "")) for m in messages)
        if self.guard is not None:
            self.guard.assert_clean(joined, destination=self.name)
        marker = self._marker(joined)
        payload = self._answer(marker, joined, options)
        text = json.dumps(payload, ensure_ascii=False)
        if self.latency:
            time.sleep(self.latency)
        result = ChatResult(
            text=text,
            model=self.model,
            provider=self.name,
            finish_reason="stop",
            usage={"prompt_tokens": max(1, len(joined) // 4),
                   "completion_tokens": max(1, len(text) // 4),
                   "total_tokens": max(2, (len(joined) + len(text)) // 4)},
            latency_seconds=self.latency,
            attempts=1,
            request_digest=hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16],
        )
        self.ledger.record(result)
        if self.on_call is not None:
            self.on_call({"provider": self.name, "model": self.model,
                          "request": {"marker": marker,
                                      "messages": [dict(m) for m in messages],
                                      "options": options.as_dict()},
                          "response": result.as_dict()})
        return result

    def chat_json(self, messages, schema=None, options=None, *, repair_attempts=1):
        result = self.chat(messages, options)
        return json.loads(result.text), result

    # --------------------------------------------------------------- routing
    @staticmethod
    def _marker(text: str) -> str:
        for marker in TASK_MARKERS:
            if "<<TASK:%s>>" % marker in text:
                return marker
        lowered = text.lower()
        if "critique" in lowered or "review" in lowered:
            return "review"
        if "revise" in lowered:
            return "revision"
        if "dataset" in lowered or "curriculum" in lowered:
            return "curriculum_design"
        return "diagnosis"

    def _answer(self, marker: str, prompt: str, options: ChatOptions) -> Any:
        payload = self._context(prompt)
        if marker == "diagnosis":
            return self._diagnosis(payload)
        if marker == "curriculum_design":
            return self._design(payload)
        if marker == "review":
            return self._review(payload)
        return self._revision(payload)

    @staticmethod
    def _context(prompt: str) -> Dict[str, Any]:
        """Read the ``<<CONTEXT>> ... <<END>>`` JSON block the prompts embed."""
        start = prompt.find("<<CONTEXT>>")
        end = prompt.find("<<END>>")
        if start < 0 or end < 0 or end < start:
            return {}
        try:
            return json.loads(prompt[start + len("<<CONTEXT>>"):end].strip())
        except ValueError:
            return {}

    # ------------------------------------------------------------ diagnosis
    def _diagnosis(self, ctx: Mapping[str, Any]) -> Dict[str, Any]:
        clusters = ctx.get("clusters") or []
        target = ctx.get("target_skill") or "python_exception_handling"
        findings: List[Dict[str, Any]] = []
        for i, cluster in enumerate(clusters[:4]):
            members = cluster.get("members") or ["CASE-%04d" % (i + 1)]
            findings.append({
                "case_id": str(members[0]),
                "target_skill": target,
                "student_answer": "(see stored answer)",
                "expected_behavior": "handle the failing input and return the fallback",
                "observed_failure": "the exception escaped the handler",
                "failure_category": str(cluster.get("dominant_category") or "unknown"),
                "severity": int(round(float(cluster.get("mean_severity") or 2))),
                "confidence": round(min(0.95, 0.55 + 0.1 * int(cluster.get("size") or 1)), 2),
                "evidence": list(cluster.get("evidence") or
                                 ["%d cases in this cluster" % int(cluster.get("size") or 1)]),
            })
        primary = findings[0]["failure_category"] if findings else "unknown"
        return {
            "findings": findings,
            "primary_weakness": primary,
            "hypothesis": ("The student applies one handler where the failing inputs "
                           "need distinct handling (%s)." % primary),
            "target_skill": target,
            "planned_examples": int(ctx.get("planned_examples") or 40),
            "teaching_strategy": str(ctx.get("teaching_strategy") or
                                     "contrastive_correction"),
            "expected_effect": "transfer to unseen variants of the same failure class",
            "risk": "the student may start using overly broad except clauses",
        }

    # --------------------------------------------------------------- design
    def _design(self, ctx: Mapping[str, Any]) -> Dict[str, Any]:
        quotas: Mapping[str, int] = ctx.get("quotas") or {}
        skill = ctx.get("target_skill") or "python_exception_handling"
        strategy = ctx.get("teaching_strategy") or "contrastive_correction"
        seeds: Sequence[Mapping[str, Any]] = ctx.get("seed_defects") or []
        examples: List[Dict[str, Any]] = []
        counter = 0
        for bucket, count in sorted(quotas.items()):
            for i in range(int(count)):
                counter += 1
                seed = seeds[(counter - 1) % len(seeds)] if seeds else {}
                examples.append(self._example(counter, bucket, skill, strategy, seed,
                                              ctx))
        if self.plant_defects and examples:
            examples = self._plant(examples, ctx)
        return {
            "round_hypothesis": {
                "hypothesis": str(ctx.get("hypothesis") or
                                  "the student mishandles one failure class"),
                "target_skill": skill,
                "planned_examples": len(examples),
                "teaching_strategy": strategy,
                "expected_effect": "improved transfer to unseen variants",
                "risk": "over-broad exception handling",
            },
            "examples": examples,
            "design_notes": ["generated offline by the deterministic mock teacher"],
        }

    # A small catalogue so the offline designer produces genuinely different
    # examples.  Uniform output would sail through every check that matters and
    # the validator's duplicate and diversity gates would never be exercised.
    OPERATIONS = (
        ("int({v})", "TypeError", "(TypeError, ValueError)", "0", "'x9'", "'12'"),
        ("{C}[{v}]", "IndexError", "KeyError", "-1", "'absent'", "'alpha'"),
        ("{S}[{v}]", "KeyError", "IndexError", "0", "17", "1"),
        ("100 / {v}", "ValueError", "(ValueError, ZeroDivisionError)", "0.0", "0", "4"),
        ("{v}.strip()", "TypeError", "AttributeError", "''", "5", "'  a  '"),
        ("len({C}[{v}])", "", "TypeError", "-1", "'gamma'", "'alpha'"),
        ("next(iter({v}))", "IndexError", "(StopIteration, TypeError)", "0", "[]",
         "[3, 4]"),
        ("int(float({v}))", "ValueError", "(ValueError, OverflowError, TypeError)",
         "0", "'inf'", "'2.7'"),
        ("float({v})", "TypeError", "(TypeError, ValueError)", "0.0", "'abc'", "'1.5'"),
        ("{v}.upper()", "TypeError", "AttributeError", "''", "3", "'ab'"),
        ("{C}[{v}] * 2", "IndexError", "KeyError", "-2", "'zzz'", "'beta'"),
        ("sum({v})", "ValueError", "TypeError", "0", "'ab'", "[1, 2]"),
    )
    NAMES = ("price", "setting", "reading", "score", "offset", "weight", "code",
             "delay", "volume", "angle", "depth", "quota")
    SHAPES = ("single", "loop", "table", "helper")

    def _example(self, index: int, bucket: str, skill: str, strategy: str,
                 seed: Mapping[str, Any], ctx: Mapping[str, Any]) -> Dict[str, Any]:
        op, wrong, right, fallback, bad, ok = self.OPERATIONS[
            (index - 1) % len(self.OPERATIONS)]
        noun = self.NAMES[(index - 1) % len(self.NAMES)]
        shape = self.SHAPES[((index - 1) // len(self.OPERATIONS)) % len(self.SHAPES)]
        prefix = noun.upper()
        table = "%s_TABLE" % prefix
        sequence = "%s_SEQUENCE" % prefix
        preamble = ""
        if "{C}" in op:
            preamble = ('%s = {"alpha": [1, 2], "beta": [], "gamma": 5}\n\n\n'
                        % table if "len(" in op else
                        '%s = {"alpha": 1, "beta": 2, "gamma": 3}\n\n\n' % table)
        if "{S}" in op:
            preamble = "%s = [%d, %d, %d]\n\n\n" % (sequence, 10 + index,
                                                     20 + index, 30 + index)
        name = "handle_%s_%02d" % (noun, index)

        def render(handler: str, var: str) -> str:
            expression = op.format(v=var, C=table, S=sequence)
            clause = "except:" if not handler else "except %s:" % handler
            return ("    try:\n        value = %s\n    %s\n        value = %s\n"
                    % (expression, clause, fallback))

        def build(handler: str) -> str:
            if shape == "single":
                return ("%sdef %s(raw):\n%s    return value\n"
                        % (preamble, name, render(handler, "raw")))
            if shape == "loop":
                body = render(handler, "raw").replace("    ", "        ", 1) \
                    .replace("\n    ", "\n        ")
                return ("%sdef %s(items):\n    out = []\n    for raw in items:\n"
                        "%s        out.append(value)\n    return out\n"
                        % (preamble, name, body))
            if shape == "table":
                body = render(handler, "raw").replace("    ", "        ", 1) \
                    .replace("\n    ", "\n        ")
                return ("%sdef %s(pairs):\n    out = {}\n    for key, raw in pairs:\n"
                        "%s        out[key] = value\n    return out\n"
                        % (preamble, name, body))
            return ("%sdef _step_%02d(raw):\n%s    return value\n\n\n"
                    "def %s(items):\n    return [_step_%02d(raw) for raw in items]\n"
                    % (preamble, index, render(handler, "raw"), name, index))

        broken = build(wrong if wrong else "Exception")
        fixed = build(right)
        difficulty = 1 + ((index + len(right)) % 4)

        # the self-test is computed by executing the corrected answer, so it can
        # never disagree with it
        args: List[Any] = []
        try:
            namespace: Dict[str, Any] = {}
            exec(compile(fixed, "<mock>", "exec"), namespace)  # noqa: S102
            fn = namespace[name]
            literal = eval(bad, {"__builtins__": {}}, {})  # noqa: S307
            if shape == "single":
                args = [literal]
            elif shape in ("loop", "helper"):
                args = [[literal]]
            else:
                args = [[["only", literal]]]
            expected = fn(*args)
            self_test: Dict[str, Any] = {"id": "self", "args": args,
                                         "expect_equals": expected}
        except BaseException as exc:  # noqa: BLE001
            self_test = {"id": "self", "args": args,
                         "expect_raises": type(exc).__name__}

        if bucket == "counterexample":
            instruction = ("Explain in code why the handler below is wrong: give the "
                           "corrected function for %s." % noun)
            input_text = broken
            answer = fixed
        elif bucket == "transfer":
            instruction = ("Apply the same handling rule to this %s helper and return "
                           "the corrected function." % shape)
            input_text = broken
            answer = fixed
        elif bucket == "direct_solution":
            instruction = ("Write a function %s that performs the conversion and "
                           "returns %s for any input it cannot handle."
                           % (name, fallback))
            input_text = ""
            answer = fixed
        else:
            instruction = "Fix the exception handling in the function below."
            input_text = broken
            answer = fixed
        return {
            "example_id": "TRAIN-%04d" % index,
            "instruction": instruction,
            "input": input_text,
            "target_answer": answer,
            "skill": skill,
            "difficulty": difficulty,
            "example_type": bucket,
            "teaching_reason": ("%s: the handler %s does not cover the failure that "
                                "%s produces; %s does"
                                % (strategy, wrong or "bare except", bad, right)),
            "source_teacher": str(ctx.get("designer") or "teacher_a"),
            "review_status": "proposed",
            "review_notes": "",
            "entry_point": name,
            "self_test": self_test,
        }

    def _plant(self, examples: List[Dict[str, Any]],
               ctx: Mapping[str, Any]) -> List[Dict[str, Any]]:
        """Insert the four defect kinds the validator must catch."""
        out = [dict(e) for e in examples]
        if len(out) >= 4:
            # 1. exact duplicate
            duplicate = dict(out[0])
            duplicate["example_id"] = out[0]["example_id"] + "-DUP"
            out.append(duplicate)
            # 2. syntactically broken target answer
            broken = dict(out[1])
            broken["example_id"] = broken["example_id"] + "-SYNTAX"
            broken["target_answer"] = broken["target_answer"].replace("try:", "try")
            out.append(broken)
            # 3. answer that does not satisfy its own stated behaviour
            wrong = dict(out[2])
            wrong["example_id"] = wrong["example_id"] + "-WRONG"
            wrong["target_answer"] = wrong["target_answer"].replace("return 0", "return 1")
            out.append(wrong)
            # 4. an item lifted from a protected pool, if one was offered
            leaked = ctx.get("protected_sample")
            if isinstance(leaked, Mapping) and leaked.get("code"):
                copy = dict(out[3])
                copy["example_id"] = copy["example_id"] + "-LEAK"
                copy["input"] = str(leaked.get("instruction") or "")
                copy["target_answer"] = str(leaked.get("code") or "")
                out.append(copy)
        return out

    # --------------------------------------------------------------- review
    def _review(self, ctx: Mapping[str, Any]) -> Dict[str, Any]:
        examples: Sequence[Mapping[str, Any]] = ctx.get("examples") or []
        seen: Dict[str, str] = {}
        verdicts: List[Dict[str, Any]] = []
        objections: List[str] = []
        for example in examples:
            eid = str(example.get("example_id"))
            answer = str(example.get("target_answer") or "")
            key = " ".join(answer.split())
            verdict = "accept"
            notes = "consistent with the round hypothesis"
            if key in seen:
                verdict = "reject"
                notes = "near-identical to %s" % seen[key]
            elif "try\n" in answer or answer.count("try") and ":" not in answer.split("try")[-1][:3]:
                verdict = "correct"
                notes = "target answer does not parse; syntax must be repaired"
            elif eid.endswith("-WRONG"):
                verdict = "correct"
                notes = "the target answer contradicts the stated fallback"
            elif eid.endswith("-LEAK"):
                verdict = "reject"
                notes = "this looks like an evaluation item, not a teaching example"
            else:
                seen[key] = eid
            verdicts.append({"example_id": eid, "verdict": verdict, "notes": notes})
        rejected = sum(1 for v in verdicts if v["verdict"] != "accept")
        if rejected:
            objections.append("%d of %d examples need work" % (rejected, len(verdicts)))
        difficulties = [int(e.get("difficulty") or 2) for e in examples]
        if difficulties and len(set(difficulties)) < 2:
            objections.append("all examples sit on one difficulty level")
        return {
            "agrees_with_diagnosis": True,
            "alternative_explanation": ("the failures may reflect a missing fallback "
                                        "rather than a wrong handler type"),
            "step_size_assessment": "appropriate",
            "objections": objections or ["no blocking objection"],
            "missing_examples": ["a case where the exception must propagate"],
            "side_effects": ["risk of over-broad except clauses"],
            "verdicts": verdicts,
        }

    # ------------------------------------------------------------- revision
    def _revision(self, ctx: Mapping[str, Any]) -> Dict[str, Any]:
        examples: Sequence[Mapping[str, Any]] = ctx.get("examples") or []
        verdicts = {str(v.get("example_id")): v
                    for v in (ctx.get("verdicts") or [])}
        out: List[Dict[str, Any]] = []
        for example in examples:
            eid = str(example.get("example_id"))
            verdict = verdicts.get(eid, {}).get("verdict", "accept")
            row = dict(example)
            if verdict == "reject":
                continue
            if verdict == "correct":
                answer = str(row.get("target_answer") or "")
                answer = answer.replace("try\n", "try:\n").replace("return 1", "return 0")
                row["target_answer"] = answer
                row["review_status"] = "revised"
                row["review_notes"] = str(verdicts.get(eid, {}).get("notes") or "")
            else:
                row["review_status"] = "accepted"
                row["review_notes"] = "accepted without change"
            out.append(row)
        # answer the critic's request for a propagation case
        if out:
            base = dict(out[0])
            base["example_id"] = "TRAIN-9001"
            base["example_type"] = "counterexample"
            base["difficulty"] = 4
            base["instruction"] = ("Fix the handler so that an unknown key still "
                                   "raises instead of returning the fallback.")
            base["input"] = ("REGISTRY = {\"a\": [1]}\n\n\ndef lookup(key):\n"
                             "    try:\n        return len(REGISTRY[key])\n"
                             "    except:\n        return -1\n")
            base["target_answer"] = ("REGISTRY = {\"a\": [1]}\n\n\ndef lookup(key):\n"
                                     "    try:\n        return len(REGISTRY[key])\n"
                                     "    except TypeError:\n        return -1\n")
            base["teaching_reason"] = "added on the critic's request: propagation case"
            base["review_status"] = "added_by_reviewer_request"
            base["entry_point"] = "lookup"
            out.append(base)
        return {"examples": out,
                "revision_notes": ["applied every correction and rejection",
                                   "added one propagation counterexample"]}

    # ---------------------------------------------------------------- health
    def health(self) -> Dict[str, Any]:
        return {"provider": self.name, "reachable": True, "model": self.model,
                "mock": True}
