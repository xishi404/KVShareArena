"""`kva run`: frozen question set x method interface -> kva.result.v1.

The receiver side (system prompt, LongBench format segments, chat template, greedy decoding,
max_new_tokens, and scoring) is identical for every method. A method decides only how payload
KV is built and repaired inside build_cache/answer. The harness does not hold the question
while build_cache runs, so encoding is question-blind by construction.
"""
import json
import os
import subprocess
import time

from . import __version__
from .contract import get_method
from .data import exam_scaffold, load_queryset
from .schema import build_result
from .scoring import METRICS


def _git_rev():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL,
                                       cwd=os.path.dirname(os.path.abspath(__file__))).decode().strip()
    except Exception:
        return None


def _versions():
    out = {"kvsharearena": __version__}
    for mod in ("torch", "transformers", "kvpress"):
        try:
            out[mod] = __import__(mod).__version__
        except AttributeError:                       # no __version__ attribute (e.g., kvpress): fall back to the distribution metadata
            try:
                from importlib.metadata import version
                out[mod] = version(mod)
            except Exception:
                pass
        except Exception:
            pass
    return out


def _gemm_libs():
    """GPU library paths mapped by the process (cuBLAS/cuBLASLt/cuDNN). A different cuBLASLt build can change a small fraction of decoded samples."""
    try:
        with open("/proc/self/maps") as f:
            return sorted({l.split()[-1] for l in f if "cublas" in l or "cudnn" in l})
    except Exception:
        return None


def default_method_card(M, backend):
    return {"name": M.name, "provenance": getattr(M, "provenance", "port"),
            "mechanism_class": getattr(M, "mechanism_class", 0),
            "backend": backend, "versions": _versions(),
            "training_data": getattr(M, "training_data", None),
            "cost_notes": getattr(M, "cost_notes", "recomputed/dense payload layer-tokens counted on tensors; "
                                                    "kv_bytes = held payload KV tensor bytes; ttft_ms host-side to first token")}


def _log_flush(msg):
    print(msg, flush=True)                       # flush so that per-question progress is visible when stdout is block-buffered


def run(method_name, model_id, track, subset, n=None, data_dir=None, out=None, method_cfg=None,
        prompt_key="P_c", log=_log_flush):
    if track != "re":
        raise NotImplementedError("`kva run` covers track 're' (Retrieved Evidence) only; "
                                  "Agent Reports results can be scored with `kva score`")
    from . import drivers  # noqa: F401  register the built-in drivers
    data, src = load_queryset(subset, data_dir, n=n)
    exam = exam_scaffold(subset, track, prompt_key)
    cfg = {"exam": exam, **(method_cfg or {})}
    M = get_method(method_name)()
    if track not in set(M.track):
        raise ValueError(f"method {method_name} declares tracks {sorted(M.track)}, not {track!r}")
    M.setup(model_id, cfg)
    backend = getattr(M, "backend", "hf")
    log(f"method={method_name} model={model_id} track={track} subset={subset} n={len(data)} "
        f"max_new={exam['max_new_tokens']} queryset={src['file']} sha256={src['sha256'][:12]}")
    versions, git_rev = _versions(), _git_rev()   # record versions before the loop so that a failure at the end cannot lose a finished run
    results = []
    t_all = time.time()
    partial = f"{out}.partial" if out else None
    for i, d in enumerate(data):
        q, golds, chunks = d["input"], d["answers"], d["chunks"]
        caches = [M.build_cache(ch) for ch in chunks]
        res = M.answer(q, caches, cfg)
        pred = res.text
        rec = {"_id": d.get("_id"), "golds": golds, "n_chunks": len(chunks), "pred": pred,
               **{m: fn(pred, golds) for m, fn in METRICS.items()},
               "think_leak": int("<think>" in pred),
               "recomputed_layer_tokens": int(res.recomputed_layer_tokens),
               "dense_payload_layer_tokens": int(res.dense_payload_layer_tokens),
               "kv_bytes": int(res.kv_bytes), "ttft_ms": res.ttft_ms, "aux": res.aux}
        results.append(rec)
        log(f"[{i+1}/{len(data)}] f1={rec['f1_raw']:.2f} ttft={res.ttft_ms if res.ttft_ms is None else round(res.ttft_ms)}ms")
        if partial and (i + 1) % 10 == 0:
            os.makedirs(os.path.dirname(os.path.abspath(partial)), exist_ok=True)
            with open(partial, "w") as f:
                json.dump({"schema": "kva.result.v1.partial", "n_done": i + 1, "results": results}, f,
                          ensure_ascii=False)
    M.teardown()
    n_ = len(results)
    summary = {"method": method_name, "track": track, "subset": subset, "model": model_id, "n": n_,
               "backend": backend, "versions": versions, "git_rev": git_rev, "gemm_libs": _gemm_libs(),
               "prompt_key": prompt_key, "max_new_tokens": exam["max_new_tokens"],
               "queryset": {"file": os.path.basename(src["file"]), "sha256": src["sha256"],
                            "manifest_checked": src["manifest_checked"]},
               "sec_total": round(time.time() - t_all, 1),
               **{m: sum(r[m] for r in results) / n_ for m in METRICS},
               "think_leak_rate": sum(r["think_leak"] for r in results) / n_,
               "recompute_fraction": (sum(r["recomputed_layer_tokens"] for r in results) /
                                      max(1, sum(r["dense_payload_layer_tokens"] for r in results)))}
    doc = build_result(summary, results, default_method_card(M, backend))
    if out:
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        with open(out, "w") as f:
            json.dump(doc, f, indent=2, ensure_ascii=False)
        log(f"wrote {out}")
    return doc
