# KVShareArena

A benchmark and open evaluation framework for KV-cache reuse when the preceding text or the LLM that
wrote the cache changes.

**[Leaderboard](https://xishi404.github.io/KVShare-Arena/)** ·
**[Paper (arXiv:2609.10266)](https://arxiv.org/abs/2609.10266)** ·
[Benchmark settings](docs/benchmark.md) · [Question sets](data/queryset/README.md) ·
[Add a method](CONTRIBUTING.md)

Reusing KV caches saves prefill, but a cache built after different preceding text, or written by a
different version of the LLM, can lower answer quality. Repair and compression methods trade quality
against cost in different ways. KVShareArena compares them under the same conditions: fixed questions,
fixed models, one quality metric, and the same cost measurements for every method.

This repository contains the evaluation package, the question sets, reference scores for five receiver
models, an example generation driver for position alignment, and the leaderboard website. It does not
contain method-specific code for the evaluated methods or their per-question outputs; one scoring
example is included.

## At a glance

| | |
| --- | --- |
| Tracks (`--track`) | `re` Retrieved Evidence; `ar` Agent Reports (scoring only) |
| Subsets (`--subset`) | `qasper` (1,000 questions) · `multifieldqa_en` (150) · `hotpotqa` (1,000) |
| Example driver (`--method`) | `naive_pos` (position alignment) |
| Reference scores (`--model_slug`) | `qwen3-4b` · `qwen3-8b` · `qwen3-14b` · `qwen3-30b-a3b` · `llama-3.1-8b-instruct` |
| Quality | PGR = (method - floor) / (ceiling - floor), with the official LongBench token-level F1 |
| Costs | prefill computation, KV-cache memory, and time to first token |

## View the leaderboard

The leaderboard is online at <https://xishi404.github.io/KVShare-Arena/>. It ranks all methods in one
list by quality and speed, with an adjustable quality weight, compares KV-cache memory in a separate
table, and lists quality on each of the five models.

The same page runs offline from `leaderboard/`. If your browser blocks local scripts, run:

```bash
python3 -m http.server 8765 --bind 127.0.0.1 --directory leaderboard
```

Then open http://127.0.0.1:8765 and stop the server with Ctrl+C when finished.

## Check the data and score the example (CPU only)

Python 3.10 or newer is required. These commands need no installation, GPU, or network access:

```bash
python3 -m kvsharearena.cli data check --data_dir data/queryset
python3 -m kvsharearena.cli score examples/position_alignment_hotpotqa.json --track re --subset hotpotqa
python3 -m unittest discover -s tests -v
python3 tools/build_site.py --check
node leaderboard/test_score.cjs   # optional; needs Node.js
```

The scoring example covers 100 questions. It reports mean F1 0.2740 and PGR -0.1961 against the
packaged per-question references. Its paired difference from position alignment is zero, because the
packaged position-alignment reference for these questions comes from this run.

## Run the example method (GPU)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[runtime]'
kva methods
kva run --method naive_pos --track re --subset hotpotqa --model Qwen/Qwen3-8B \
  --data_dir data/queryset --out runs/naive_pos.json
kva validate runs/naive_pos.json --data_dir data/queryset
kva score runs/naive_pos.json --data_dir data/queryset --model_slug qwen3-8b
```

`kva run` uses every question of the subset unless `--n` is given. Generation needs a CUDA GPU,
model weights, and dependency downloads.

## From the paper's measurements to the package

| Measurement | Command | Where it appears |
| --- | --- | --- |
| Quality (F1, PGR) | `kva score <run.json> --model_slug <model>` | `f1_mean` and `pgr` in the printed report |
| Compute saved | `kva run ...` | per question `recomputed_layer_tokens` / `dense_payload_layer_tokens`; summary `recompute_fraction` |
| Memory saved | `kva run ...` | per question `kv_bytes`, compared with the dense bf16 cache |
| Speed (TTFT saved) | `kva run ...` | per question `ttft_ms`, compared with full recomputation on the same backend |
| Leaderboard score | `leaderboard/score.js` | w x quality + (1 - w) x speed |

## Submit a result

Implement the method interface, run all questions of a subset, and check the result locally with
`kva validate` and `kva score`. `kva submit` then prepares the result file and a method card and, with
the GitHub CLI signed in, opens a pull request to this repository. Maintainers re-score the result on
CPU and check the settings and documented costs before adding it to the leaderboard. See
[CONTRIBUTING.md](CONTRIBUTING.md).

## Contents

| Path | Contents |
| --- | --- |
| `kvsharearena/` | Method interface, harness, CPU scorer, and the position-alignment driver |
| `kvsharearena/assets/anchors/` | Reference scores for the five receiver models (see below) |
| `data/queryset/` | Retrieved Evidence question sets (1,000 Qasper, 150 MultiFieldQA-en, and 1,000 HotpotQA questions; gzip-compressed), checksums, construction statistics, and fixed Agent Reports for 100 HotpotQA questions |
| `leaderboard/` | Leaderboard website and its data |
| `examples/` | One scoring example with 100 measured outputs |
| `docs/` | Benchmark settings, release notes, and website deployment |
| `CONTRIBUTING.md` | How to add a method and submit a result |

### Reference scores

The files `kvsharearena/assets/anchors/anchors_<model>.json` cover Qwen3-4B, Qwen3-8B, Qwen3-14B,
Qwen3-30B-A3B, and Llama-3.1-8B-Instruct. For every Retrieved Evidence subset, each file gives the
full-set mean F1 of the no-document floor, the full-recomputation ceiling, and position alignment, so the
scorer can compute PGR for a run that covers the whole subset. For Qwen3-8B, per-question references are
also included for the first 100 questions of each subset and for the 100 Agent Reports questions; they
enable the paired comparison with position alignment.

## Citation

```bibtex
@article{shi2026kvsharearena,
  title   = {{KVShareArena}: {KV}-Cache Reuse Across Contexts and Model Checkpoints},
  author  = {Shi, Xi and Zheng, Mengxin and Lou, Qian},
  journal = {arXiv preprint arXiv:2609.10266},
  year    = {2026}
}
```

## License and attribution

Original code is Apache-2.0. Datasets and derived inputs keep their upstream licenses: Qasper is
CC BY 4.0, HotpotQA is CC BY-SA 4.0, Wikipedia text is CC BY-SA, and LongBench is MIT. See `NOTICE`,
`licenses/`, and `data/queryset/README.md`.
