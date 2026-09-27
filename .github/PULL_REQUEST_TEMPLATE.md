<!--
KVShareArena submission template.

`kva submit` fills this in for you. If you open the pull request by hand, replace the
angle-bracket placeholders and delete the lines that do not apply.
-->

## Submission: <method display name>

| field | value |
| --- | --- |
| method key | `<method_key>` |
| track / subset | `<re or ar>` / `<subset>` |
| receiver model | `<one of the five receiver models>` |
| backend | `<hf-transformers / vllm / ...>` |
| implementation | `<source of the implementation>` |
| samples | `<n; all questions of the subset>` |
| result file | `submissions/<method>/<file>.json` |
| method card | `submissions/<method>/method_card.md` |

### Self-reported cost axes

| axis | value |
| --- | --- |
| payload fraction recomputed at answer time | `<x%>` |
| KV bytes per sample | `<bytes>` |
| TTFT per sample | `<ms>` |

Cost numbers are self-reported and are shown as such on the leaderboard; the scorer
recomputes quality (PGR and the paired interval) from the per-sample outputs in the
result file.

### Method card

<!-- paste the method card, or point at the file added in this pull request -->

### Checklist

- [ ] fixed question set only, no sample selection after seeing results
- [ ] `build_cache` never saw the question
- [ ] `kva validate` passes locally
- [ ] method card states backend, versions, training data (if any), and how each cost number is measured

---

A maintainer re-scores the result file on CPU with `kva score` before review. Results are added to
the leaderboard only after review.
