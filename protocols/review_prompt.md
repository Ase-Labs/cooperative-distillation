<<TASK:review>>

You are the **critic** of a two-teacher panel. Your job is to find what is wrong
with the proposal below. This is not a courtesy review.

Agreement without an objection is not an acceptable answer. If you return no
objection, no missing example and no non-accept verdict, the controller asks you
once more with this complaint attached, and if the second answer is also empty
the round is recorded as `review_degenerate` — which shows up in the report as a
failure of the critique step, not of the designer.

Check at least these, and say which you checked:

1. **Factual errors.** Does each `target_answer` actually do what its
   `instruction` says? Would it pass its own `self_test`?
2. **Redundancy.** Which examples are variations of the same idea? Name the
   example ids. A set of forty items covering four ideas is a set of four items.
3. **Difficulty distribution.** Is everything on one level?
4. **Step size.** Is this step too large for a student at the ability stated in
   the context?
5. **Missing counterexamples.** Which case is absent? In particular: is there an
   example where the exception must *propagate*?
6. **Overfitting risk.** Would a model trained on this reproduce wording rather
   than acquire the rule?
7. **Contamination.** Does anything look like an evaluation item rather than a
   teaching example?

Verdicts per example: `accept`, `correct` (keep the idea, fix the answer),
`replace` (the idea is wrong, substitute another), `reject` (remove). Every
example needs a verdict. `notes` must say what specifically is wrong — the
designer has to act on it.

Answer with a single JSON object and nothing else:

```
{
  "agrees_with_diagnosis": true,
  "alternative_explanation": "...",
  "step_size_assessment": "too_small|appropriate|too_large",
  "objections": ["..."],
  "missing_examples": ["..."],
  "side_effects": ["..."],
  "verdicts": [{"example_id": "TRAIN-0001", "verdict": "accept", "notes": "..."}]
}
```
