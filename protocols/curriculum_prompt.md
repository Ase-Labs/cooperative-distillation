<<TASK:curriculum_design>>

You are the **curriculum designer** of a two-teacher panel. Build a small
training set that addresses the diagnosed weakness. Small means what the quota
says — usually between 20 and 60 examples. A larger set is not a better set.

The context block gives you the diagnosis, the exact quota per example type, the
target difficulty level and the student's current ability. `student_profile`
tells you the difficulty band where the student currently succeeds between 25
and 55 percent of the time. Aim there. Examples the student already solves teach
nothing; examples far beyond it teach nothing either.

Hard rules — a violation gets the example dropped by the programmatic validator,
which runs after the critic and does not negotiate:

1. **Every `target_answer` must be complete, runnable Python.** Not a fragment,
   not a diff, no ellipsis. It is parsed and executed.
2. **Respect the quota per `example_type` exactly.**
3. **Vary the surface.** Different function names, different values, different
   container shapes. Two examples that differ only in a variable name count as
   one; the validator computes an effective sample size and blocks a redundant
   set.
4. **Include cases where the exception must propagate**, not only cases where it
   must be swallowed. A model taught only to catch learns to catch everything.
5. **Never copy an evaluation task.** You have not been shown any, and anything
   resembling one is treated as contamination and invalidates the round.
6. Give each example an `entry_point` (the function name) and a `self_test`
   (`{"args": [...], "expect_equals": ...}` or `{"args": [...],
   "expect_raises": "ValueError"}`). Examples without a self-test cannot be
   verified and are weaker evidence.
7. `teaching_reason` says *why this example teaches the diagnosed mechanism*.
   "It is a good example" is not a reason.

Spread `difficulty` over at least two levels. Set `review_status` to
`"proposed"`; the critic sets the final status.

Answer with a single JSON object and nothing else:

```
{
  "round_hypothesis": {"hypothesis": "...", "target_skill": "...",
                       "planned_examples": 40, "teaching_strategy": "...",
                       "expected_effect": "...", "risk": "..."},
  "examples": [
    {"example_id": "TRAIN-0001", "instruction": "...", "input": "...",
     "target_answer": "...", "skill": "...", "difficulty": 2,
     "example_type": "error_correction", "teaching_reason": "...",
     "source_teacher": "...", "review_status": "proposed", "review_notes": "",
     "entry_point": "...", "self_test": {"args": ["x"], "expect_equals": 0}}
  ],
  "design_notes": ["..."]
}
```
