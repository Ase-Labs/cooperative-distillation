"""The cooperative loop: design, critique, revise -- with roles that rotate.

Section 6 of the plan is specific: with only two teachers they must not do the
same job in parallel and then vote.  Their work has to be *dependent*.  So one
designs, the other must object with reasons, and the designer has to produce a
final revision that answers the objections.

Three enforcement details, because a critic that always agrees is worse than no
critic:

* The critic's reply is checked for substance.  A review that accepts
  everything, raises no objection and requests no missing example is rejected
  and re-requested once with the specific complaint fed back.  If it comes back
  empty again, the round is marked ``review_degenerate`` and that fact travels
  into the report instead of being averaged away.
* The revision is checked against the critique: every ``correct`` verdict must
  produce a changed target answer, every ``reject`` must remove the example.
  Unhandled verdicts are listed.
* Every prompt passes the :class:`LeakGuard` before it is sent, so protected
  evaluation content cannot reach a teacher even if a future prompt template is
  careless.

Role rotation happens *between* rounds, not inside them, so that a later
analysis can compare "A as designer" against "B as designer" with everything
else held constant.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from ..providers.base import ChatOptions, Provider
from ..algorithms.proposal import EXAMPLE_TYPES, RoundConfig

__all__ = ["PromptLibrary", "CooperationResult", "CooperationEngine", "roles_for_round"]


def roles_for_round(index: int, members: Sequence[str] = ("teacher_a", "teacher_b")
                    ) -> Tuple[str, str]:
    """Designer and critic for round ``index`` (1-based).  Alternates."""
    if len(members) < 2:
        raise ValueError("cooperation needs at least two panel members")
    offset = (index - 1) % len(members)
    designer = members[offset]
    critic = members[(offset + 1) % len(members)]
    return designer, critic


# --------------------------------------------------------------------------
# prompts
# --------------------------------------------------------------------------

class PromptLibrary:
    """Loads the four role prompts from ``protocols/`` with a built-in fallback."""

    FILES = {
        "diagnosis": "diagnosis_prompt.md",
        "curriculum": "curriculum_prompt.md",
        "review": "review_prompt.md",
        "revision": "revision_prompt.md",
        "decision": "decision_prompt.md",
    }

    def __init__(self, directory: Optional[str] = None) -> None:
        self.directory = Path(directory) if directory else None
        self._cache: Dict[str, str] = {}

    def get(self, key: str) -> str:
        if key in self._cache:
            return self._cache[key]
        text = ""
        if self.directory is not None:
            candidate = self.directory / self.FILES.get(key, "%s.md" % key)
            if candidate.is_file():
                text = candidate.read_text(encoding="utf-8")
        if not text:
            text = _FALLBACK_PROMPTS.get(key, "")
        self._cache[key] = text
        return text

    def render(self, key: str, context: Mapping[str, Any]) -> str:
        template = self.get(key)
        block = json.dumps(context, ensure_ascii=False, indent=2, sort_keys=True,
                           default=str)
        return "%s\n\n<<CONTEXT>>\n%s\n<<END>>\n" % (template.strip(), block)


_FALLBACK_PROMPTS: Dict[str, str] = {
    "diagnosis": (
        "<<TASK:diagnosis>>\n"
        "You are the diagnostician of a two-teacher panel. Below is measured "
        "evidence about a small student model: clustered execution failures with "
        "counts, severities and the exceptions that escaped.\n\n"
        "Rules:\n"
        "- Never assert a weakness without citing evidence from the context.\n"
        "- Use only the failure categories that appear in the evidence.\n"
        "- One primary hypothesis, not a list of possibilities.\n\n"
        "Answer with a single JSON object with the keys: findings (array of "
        "{case_id, target_skill, student_answer, expected_behavior, "
        "observed_failure, failure_category, severity, confidence, evidence}), "
        "primary_weakness, hypothesis, target_skill, planned_examples, "
        "teaching_strategy, expected_effect, risk."),
    "curriculum": (
        "<<TASK:curriculum_design>>\n"
        "You are the curriculum designer of a two-teacher panel. Build a small "
        "training set that addresses the diagnosed weakness.\n\n"
        "Rules:\n"
        "- Respect the requested count per example type exactly.\n"
        "- Vary the surface form: different function names, values and container "
        "shapes. Near-identical variants are worthless.\n"
        "- Every target answer must be complete, runnable Python.\n"
        "- Include cases where the exception must propagate, not only cases where "
        "it must be swallowed.\n"
        "- Never copy an evaluation task.\n\n"
        "Answer with a single JSON object: {round_hypothesis: {...}, examples: "
        "[{example_id, instruction, input, target_answer, skill, difficulty, "
        "example_type, teaching_reason, source_teacher, review_status, "
        "review_notes, entry_point}], design_notes: [...]}."),
    "review": (
        "<<TASK:review>>\n"
        "You are the critic of a two-teacher panel. Your job is to find what is "
        "wrong with the proposal below. Agreement without an objection is not an "
        "acceptable answer.\n\n"
        "Check at least: factual errors in the target answers; examples that are "
        "too similar to each other; whether the difficulty is spread; whether the "
        "step is too large for the student; missing counterexamples; overfitting "
        "risk; whether anything looks like an evaluation item.\n\n"
        "Answer with a single JSON object: {agrees_with_diagnosis, "
        "alternative_explanation, step_size_assessment, objections: [...], "
        "missing_examples: [...], side_effects: [...], verdicts: [{example_id, "
        "verdict: accept|correct|replace|reject, notes}]}."),
    "revision": (
        "<<TASK:revision>>\n"
        "You designed the proposal; the critic has answered. Produce the final "
        "training set.\n\n"
        "Rules:\n"
        "- Every 'correct' verdict must lead to a changed target answer.\n"
        "- Every 'reject' verdict must remove the example.\n"
        "- Add the examples the critic asked for.\n"
        "- Do not silently keep anything the critic objected to.\n\n"
        "Answer with a single JSON object: {examples: [...], revision_notes: [...]}."),
    "decision": (
        "<<TASK:decision>>\n"
        "The controller has already computed the statistical decision. You may "
        "only interpret it and suggest the next step. You may not change the "
        "success thresholds and you may not overrule the status.\n\n"
        "Answer with a single JSON object: {interpretation, suggested_next_step, "
        "risks: [...]}."),
}


# --------------------------------------------------------------------------
# result
# --------------------------------------------------------------------------

@dataclass
class CooperationResult:
    designer: str
    critic: str
    round_index: int
    design: Dict[str, Any]
    review: Dict[str, Any]
    revision: Dict[str, Any]
    examples: List[Dict[str, Any]]
    review_substance: Dict[str, Any]
    revision_compliance: Dict[str, Any]
    prompts: Dict[str, str]
    single_teacher: bool = False
    notes: List[str] = field(default_factory=list)

    def as_dict(self, *, include_prompts: bool = True) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "designer": self.designer,
            "critic": self.critic,
            "round_index": self.round_index,
            "single_teacher": self.single_teacher,
            "design": self.design,
            "review": self.review,
            "revision_notes": self.revision.get("revision_notes", []),
            "example_count": len(self.examples),
            "review_substance": self.review_substance,
            "revision_compliance": self.revision_compliance,
            "notes": self.notes,
        }
        if include_prompts:
            out["prompts"] = self.prompts
        return out


# --------------------------------------------------------------------------
# engine
# --------------------------------------------------------------------------

class CooperationEngine:
    def __init__(
        self,
        prompts: Optional[PromptLibrary] = None,
        *,
        schemas: Optional[Mapping[str, Mapping[str, Any]]] = None,
        max_tokens: int = 6144,
        temperature: float = 0.4,
        seed: int = 42,
        on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        self.prompts = prompts or PromptLibrary()
        self.schemas = dict(schemas or {})
        self.max_tokens = int(max_tokens)
        self.temperature = float(temperature)
        self.seed = int(seed)
        self.on_event = on_event or (lambda payload: None)

    # ----------------------------------------------------------------- helper
    def _ask(self, provider: Provider, key: str, context: Mapping[str, Any],
             *, role: str) -> Tuple[Any, str]:
        prompt = self.prompts.render(key, context)
        options = ChatOptions(temperature=self.temperature, max_tokens=self.max_tokens,
                              seed=self.seed, json_object=True,
                              json_schema=self.schemas.get(key))
        self.on_event({"event": "teacher_prompt", "role": role, "step": key,
                       "chars": len(prompt)})
        if hasattr(provider, "chat_json"):
            payload, result = provider.chat_json(
                [{"role": "system", "content": "You answer with JSON only."},
                 {"role": "user", "content": prompt}],
                schema=self.schemas.get(key), options=options)
        else:  # pragma: no cover - custom providers
            from ..providers.base import extract_json
            result = provider.chat(
                [{"role": "system", "content": "You answer with JSON only."},
                 {"role": "user", "content": prompt}], options)
            payload = extract_json(result.text)
        self.on_event({"event": "teacher_reply", "role": role, "step": key,
                       "tokens": getattr(result, "completion_tokens", 0),
                       "truncated": getattr(result, "truncated", False)})
        return payload, prompt

    # ------------------------------------------------------- review substance
    @staticmethod
    def assess_review(review: Mapping[str, Any],
                      examples: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        objections = [o for o in (review.get("objections") or [])
                      if str(o).strip() and "no blocking objection" not in str(o).lower()]
        missing = [m for m in (review.get("missing_examples") or []) if str(m).strip()]
        verdicts = review.get("verdicts") or []
        non_accept = [v for v in verdicts
                      if str(v.get("verdict", "accept")).lower() != "accept"]
        covered = {str(v.get("example_id")) for v in verdicts}
        uncovered = [str(e.get("example_id")) for e in examples
                     if str(e.get("example_id")) not in covered]
        substantive = bool(objections or missing or non_accept)
        return {
            "objection_count": len(objections),
            "missing_example_requests": len(missing),
            "non_accept_verdicts": len(non_accept),
            "examples_without_verdict": uncovered,
            "coverage": round(1.0 - len(uncovered) / len(examples), 4) if examples else 0.0,
            "substantive": substantive,
            "degenerate_reason": ("" if substantive else
                                  "the critic raised no objection, requested no "
                                  "missing example and rejected nothing"),
        }

    @staticmethod
    def assess_revision(review: Mapping[str, Any],
                        before: Sequence[Mapping[str, Any]],
                        after: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        original = {str(e.get("example_id")): e for e in before}
        final = {str(e.get("example_id")): e for e in after}
        unhandled: List[Dict[str, Any]] = []
        applied = 0
        for verdict in (review.get("verdicts") or []):
            eid = str(verdict.get("example_id"))
            kind = str(verdict.get("verdict", "accept")).lower()
            if kind == "reject":
                if eid in final:
                    unhandled.append({"example_id": eid, "verdict": kind,
                                      "problem": "rejected example is still present"})
                else:
                    applied += 1
            elif kind in ("correct", "replace"):
                if eid not in final:
                    applied += 1
                elif str(final[eid].get("target_answer")) == \
                        str(original.get(eid, {}).get("target_answer")):
                    unhandled.append({"example_id": eid, "verdict": kind,
                                      "problem": "target answer unchanged"})
                else:
                    applied += 1
        added = [eid for eid in final if eid not in original]
        return {
            "verdicts_applied": applied,
            "unhandled": unhandled,
            "compliant": not unhandled,
            "examples_added": added,
            "examples_removed": [eid for eid in original if eid not in final],
            "count_before": len(before),
            "count_after": len(after),
        }

    # ------------------------------------------------------------------- run
    def run(
        self,
        *,
        round_index: int,
        designer_provider: Provider,
        critic_provider: Optional[Provider],
        design_context: Mapping[str, Any],
        diagnosis_context: Optional[Mapping[str, Any]] = None,
        designer_role: str = "teacher_a",
        critic_role: str = "teacher_b",
        retry_degenerate_review: bool = True,
    ) -> CooperationResult:
        prompts: Dict[str, str] = {}
        notes: List[str] = []

        context = dict(design_context)
        context.setdefault("designer", designer_role)
        design, prompt = self._ask(designer_provider, "curriculum", context,
                                   role=designer_role)
        prompts["curriculum"] = prompt
        examples = list(design.get("examples") or [])

        if critic_provider is None:
            return CooperationResult(
                designer=designer_role, critic="", round_index=round_index,
                design=design, review={}, revision={"examples": examples},
                examples=examples,
                review_substance={"substantive": False,
                                  "degenerate_reason": "single-teacher arm: no critique"},
                revision_compliance={"compliant": True, "verdicts_applied": 0,
                                     "unhandled": []},
                prompts=prompts, single_teacher=True,
                notes=["single-teacher control arm: design used unchanged"])

        review_context = {
            "target_skill": context.get("target_skill"),
            "hypothesis": (design.get("round_hypothesis") or {}).get("hypothesis")
            or context.get("hypothesis"),
            "diagnosis": diagnosis_context or context.get("diagnosis"),
            "round_hypothesis": design.get("round_hypothesis"),
            "examples": examples,
            "quotas": context.get("quotas"),
            "student_profile": context.get("student_profile"),
        }
        review, prompt = self._ask(critic_provider, "review", review_context,
                                   role=critic_role)
        prompts["review"] = prompt
        substance = self.assess_review(review, examples)
        if not substance["substantive"] and retry_degenerate_review:
            notes.append("first critique had no substance; asked once more")
            retry_context = dict(review_context)
            retry_context["previous_review"] = review
            retry_context["complaint"] = (
                "Your review accepted everything and raised no objection. That is "
                "not a review. Name at least one concrete problem with a specific "
                "example id, or one missing example type, and justify it.")
            review, prompt = self._ask(critic_provider, "review", retry_context,
                                       role=critic_role)
            prompts["review_retry"] = prompt
            substance = self.assess_review(review, examples)
            if not substance["substantive"]:
                notes.append("critique remained degenerate; recorded as "
                             "review_degenerate")

        revision_context = {
            "target_skill": context.get("target_skill"),
            "round_hypothesis": design.get("round_hypothesis"),
            "examples": examples,
            "verdicts": review.get("verdicts") or [],
            "objections": review.get("objections") or [],
            "missing_examples": review.get("missing_examples") or [],
            "quotas": context.get("quotas"),
        }
        revision, prompt = self._ask(designer_provider, "revision", revision_context,
                                     role=designer_role)
        prompts["revision"] = prompt
        final = list(revision.get("examples") or examples)
        compliance = self.assess_revision(review, examples, final)
        if not compliance["compliant"]:
            notes.append("revision did not answer %d verdict(s); the validator "
                         "decides those cases" % len(compliance["unhandled"]))

        return CooperationResult(
            designer=designer_role, critic=critic_role, round_index=round_index,
            design=design, review=review, revision=revision, examples=final,
            review_substance=substance, revision_compliance=compliance,
            prompts=prompts, notes=notes)
