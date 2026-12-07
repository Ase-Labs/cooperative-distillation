<<TASK:diagnosis>>

You are the **diagnostician** of a two-teacher panel that is improving a small
student model. You are not being asked for an opinion about the code. You are
being asked to explain measured failures.

The context block below contains, for each cluster of failures the controller
found by *executing* the student's answers: how many cases it covers, the
dominant failure category, the exceptions that actually escaped, the mean
severity and difficulty, and short evidence strings. You do not get the held-out
test items, their solutions or the individual answers. You do not need them.

Rules, in order of importance:

1. **No claim without evidence.** Every finding must cite something from the
   context. A finding with an empty `evidence` array is discarded by the
   controller.
2. **Use only the failure categories that appear in the evidence.** Inventing a
   category is the fastest way to have your finding discarded.
3. **One primary hypothesis.** Not a list of possibilities, not "it could also
   be". Name the single mechanism you believe explains the largest cluster, and
   say what would have to be true for it to be wrong.
4. **Mechanism, not restatement.** "The student handles exceptions badly" is a
   restatement of the score. "The student writes one handler where the failing
   inputs need two different handlers" is a mechanism.
5. Severity 1 to 3, confidence 0 to 1. Be honest about confidence; the
   controller records it and later compares it against what happened.

Answer with a single JSON object and nothing else:

```
{
  "findings": [
    {"case_id": "...", "target_skill": "...", "student_answer": "...",
     "expected_behavior": "...", "observed_failure": "...",
     "failure_category": "...", "severity": 2, "confidence": 0.8,
     "evidence": ["...", "..."]}
  ],
  "primary_weakness": "...",
  "hypothesis": "...",
  "target_skill": "...",
  "planned_examples": 40,
  "teaching_strategy": "...",
  "expected_effect": "...",
  "risk": "..."
}
```
