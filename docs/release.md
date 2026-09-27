# Release notes

## 2026-09-27: paper release (arXiv:2609.10266, version 2)

This release matches version 2 of the paper. The repository starts with a fresh history.

### Included

- The evaluation package: method interface, harness, CPU scorer, and the `kva` command-line tool.
- An example generation driver for position alignment.
- The Retrieved Evidence question sets: 1,000 Qasper, 150 MultiFieldQA-en, and 1,000 HotpotQA
  questions, gzip-compressed, with checksums and construction statistics.
- Question-blind Agent Reports for the first 100 HotpotQA questions.
- Reference scores (floor, ceiling, and position alignment) for five receiver models.
- The leaderboard website with the results reported in the paper, and one scoring example.

### Not included

- Method-specific code for the evaluated methods, their per-question outputs, and model weights.
- Development history, experiment logs, scheduler scripts, and internal notes.

### Changes from the first release (2026-09-11)

- The question sets grow from 100 questions per subset to all 2,150 questions, and the reference
  scores cover five receiver models instead of Qwen3-8B alone.
- The leaderboard ranks all methods by quality and speed and compares KV-cache memory in a separate
  table.
- The SnapKV example driver and the FRAMES reconstruction tools are removed.
