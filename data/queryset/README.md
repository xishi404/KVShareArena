# Frozen evaluation inputs

| File | Contents |
| --- | --- |
| `qasper_n1000.jsonl.gz` | 1,000 Qasper questions (scientific-paper QA) |
| `multifieldqa_en_n150.jsonl.gz` | 150 MultiFieldQA-en questions (single-document QA) |
| `hotpotqa_n1000.jsonl.gz` | 1,000 HotpotQA questions (multi-hop QA) |
| `agent_reports/` | Frozen question-blind reports for the first 100 HotpotQA questions, with token ids and generation settings |
| `manifest.json` | Construction statistics of the three question sets |
| `sha256.json` | Checksums of the files in this directory (of the uncompressed content for `.gz` files) |

The three question sets are gzip-compressed because GitHub limits file size; the package reads them
directly.

The 2,150 questions are unique and were frozen before any method ran. Each record has `_id`, `context`,
`input`, `answers`, `n_tok_ctx`, `chunk_mode`, `n_chunks`, and `chunks`. The `chunks` are the blocks that
are cached separately; `context` is their concatenation. `n_tok_ctx` counts context plus question with the
Qwen3-8B tokenizer. An input cap of 29,000 tokens truncated no question. The first 100 questions of each
file are the earlier frozen sets of 100 questions.

## Construction

The three sets follow the LongBench v1 format and extend its Qasper and HotpotQA subsets with more
questions from the original datasets.

- **Qasper.** LongBench's 200 questions plus questions drawn with seed 42 from the official Qasper
  development and test splits (v0.3). They are rendered with LongBench's own procedure, which reproduces
  LongBench's Qasper samples exactly. The 1,000 questions cover 547 papers.
- **HotpotQA.** LongBench's 200 questions come first and unchanged. The other 800 come from the HotpotQA
  development split (distractor setting), drawn with seed 42 from the candidates whose supporting titles
  are in a fixed English Wikipedia dump (2022-03-01) and that fit an 18,000-token budget. As in LongBench,
  each passage is the full Wikipedia article of a supporting or distractor title.
- **MultiFieldQA-en.** All 150 LongBench questions.

Chunks follow natural passage boundaries where the source provides them and 512-token windows otherwise.
No question appears in the training data of the trained methods (the Block-Attention fine-tuning pool,
HotpotQA train, and MuSiQue train).

Agent report token ids are authoritative: do not re-tokenize report text when replaying decoded caches.
Reports are model outputs, not verified facts.

## Attribution and licenses

These files are subsets and derived inputs, not newly authored datasets. Selection, rendering, chunking,
and the generated reports are the modifications. Original content keeps its upstream terms; the
Apache-2.0 code license does not replace them.

- [LongBench v1](https://github.com/THUDM/LongBench) (Bai et al., ACL 2024): source format and the
  LongBench portion of each set. The repository is MIT-licensed (see `licenses/LongBench-MIT.txt`);
  underlying datasets keep their own terms.
- [Qasper](https://allenai.org/data/qasper) (Dasigi et al., NAACL 2021): CC BY 4.0. The underlying
  scientific papers keep their applicable terms.
- [HotpotQA](https://hotpotqa.github.io/) (Yang et al., EMNLP 2018): CC BY-SA 4.0. The HotpotQA question
  set, the agent reports derived from it, and the scoring example are distributed under the same terms.
- Wikipedia article text in the HotpotQA passages: CC BY-SA, as published in the 2022-03-01 dump.
- MultiFieldQA-en: the English single-document QA subset released with LongBench v1; see the LongBench
  release for source-document provenance and terms.

Please cite the upstream datasets when using these inputs.
