# A real scoring example

`position_alignment_hotpotqa.json` contains 100 measured Qwen3-8B outputs of the position-alignment
baseline on the first 100 HotpotQA questions (the earlier frozen set of 100 questions).

```bash
kva score examples/position_alignment_hotpotqa.json --track re --subset hotpotqa
```

The scorer recomputes F1 from the predictions and gold answers (mean F1 0.2740) and computes PGR against
the packaged per-question references for these 100 questions (PGR -0.1961). Its paired difference from
the packaged position-alignment reference is zero, because that reference for these 100 questions comes
from this run.

The file predates the `kva.result.v1` schema. It lacks complete cost telemetry and a method card, so
`kva validate` rejects it as a new submission. No synthetic costs were added. Runs created with
`kva run` use the current schema.
