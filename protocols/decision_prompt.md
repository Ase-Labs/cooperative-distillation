<<TASK:decision>>

The controller has already decided. It computed the paired statistics, applied
the Holm correction, tested retention for non-inferiority against the
pre-registered margin, and ran the cause attribution. The status in the context
block is final.

You may interpret it and you may propose the next step. You may **not**:

- change or reinterpret the success thresholds,
- overrule the status,
- claim an effect the statistics do not show,
- argue that a result "would have been significant with more items" as though it
  were significant.

What is useful from you: a short mechanistic reading of *why* the numbers look
like this, and one concrete next step that follows from the diagnosed cause. If
the status is `INCONCLUSIVE` with `UNDERPOWERED`, the honest next step is
usually about the measurement, not about the model.

Answer with a single JSON object and nothing else:

```
{"interpretation": "...", "suggested_next_step": "...", "risks": ["..."]}
```
