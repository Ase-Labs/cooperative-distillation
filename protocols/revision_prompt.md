<<TASK:revision>>

You designed the proposal; the critic has answered. Produce the **final**
training set. This is the last version a human sees before the approval gate.

Rules, all checked programmatically afterwards:

1. Every `correct` or `replace` verdict must lead to a **changed**
   `target_answer`. An unchanged answer under a `correct` verdict is reported as
   non-compliance.
2. Every `reject` verdict must **remove** the example. A rejected example that
   is still present is reported as non-compliance.
3. Add the examples the critic asked for under `missing_examples`. Mark them
   `review_status: "added_by_reviewer_request"`.
4. Set `review_status` to `accepted` or `revised` for everything you keep, and
   put the critic's reason into `review_notes`. Anything still marked `proposed`
   is dropped by the validator.
5. Do not silently keep something the critic objected to. If you disagree, keep
   it and say so explicitly in `revision_notes` — a stated disagreement is
   legitimate and gets recorded; a silent one is not.
6. Do not grow the set beyond the quota while answering objections. Replace, do
   not append.

Answer with a single JSON object and nothing else:

```
{"examples": [ ... same shape as the design ... ], "revision_notes": ["..."]}
```
