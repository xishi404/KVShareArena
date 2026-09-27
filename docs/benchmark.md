# Benchmark settings

## Two kinds of change

**Context change (cross-context reuse).** Each source is cached separately and the caches are combined
in a new prompt, so a cached block is reused after different preceding text. Position alignment moves a
cache to its new positions without recomputing any token; it does not add the missing context.

**Checkpoint change (cross-checkpoint reuse).** A cache written by one version of an LLM is read by
another version with different weights. Matching tensor shapes and tokenizers do not make the cached
values interchangeable.

## Workloads and models

- **Retrieved Evidence** (main track): 1,000 Qasper, 150 MultiFieldQA-en, and 1,000 HotpotQA questions.
  Each source chunk is cached separately, and the caches are assembled for each question.
- **Agent Reports** (supplementary): specialist agents write reports without seeing the question, and the
  receiver answers from the cached reports. Its full-recomputation reference uses the same reports.

Five receiver models, each with its own floor and ceiling: Qwen3-4B, Qwen3-8B, Qwen3-14B, Qwen3-30B-A3B (mixture of
experts), and Llama-3.1-8B-Instruct. The cross-checkpoint tests use caches written by six other versions
of these models.

## Quality

Answers are scored with the official LongBench token-level F1.
PGR = (method - floor) / (ceiling - floor), where the floor answers without the documents and the
ceiling fully recomputes the same prompt. PGR can be negative or exceed 1.

## Costs

| Measurement | Definition |
| --- | --- |
| Compute saved | 1 - recomputed payload layer-tokens / dense payload layer-tokens |
| Memory saved | 1 - held KV bytes / dense bf16 KV bytes, measured on the actual tensors |
| Speed (TTFT saved) | 1 - time to first token / same-backend full-prefill time, with the caches available |

Building a cache is a separate one-time cost and is not folded into per-request numbers. A byte count is
not peak GPU memory, and timing comparisons require the same backend.

## Leaderboard score

Score = w x Quality + (1 - w) x Speed, with w = 0.5 by default and presets 0.7, 0.5, and 0.3. All
methods are ranked in one list. Quality is the mean PGR over the five models and three subsets, and
Speed is the share of time to first token saved; both are averaged over the same models and subsets,
each relative to the model's own full recomputation. Memory is compared in a separate table and is not scored.
The reference row, position alignment, is not scored.

## Comparisons

Paired bootstrap on question ids against position alignment: seed 20260730, 10,000 resamples, 95%
interval. An interval containing zero means that no difference was detected; it does not establish
equivalence.

## Scope of this package

The leaderboard shows the results reported in the paper. New results are added after maintainers
review a submission (see `CONTRIBUTING.md`). Method-specific code for the evaluated methods and their
per-question outputs are not included; the position-alignment example driver shows the method interface.
