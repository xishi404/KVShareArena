"""Frozen question sets, reference scores (anchors), and prompt scaffolds; `kva data pull/check`.

Large files may be stored gzip-compressed as <name>.gz (the public repository does this); they are read
directly, and checksums always refer to the uncompressed content.

Data directory: explicit --data_dir > environment variable KVA_DATA_DIR > ~/.cache/kvsharearena/data.
Anchors: explicit --anchors > <data_dir>/anchors/<file> > packaged kvsharearena/assets/anchors/<file>.
"""
import gzip
import hashlib
import json
import os
from importlib import resources

DEFAULT_PULL_DIR = os.path.expanduser("~/.cache/kvsharearena/data")
SUBSETS_RE = ("qasper", "multifieldqa_en", "hotpotqa")
# Frozen Retrieved Evidence question sets (file name and number of questions).
QUERYSET_FILES = {"qasper": "qasper_n1000.jsonl",
                  "multifieldqa_en": "multifieldqa_en_n150.jsonl",
                  "hotpotqa": "hotpotqa_n1000.jsonl"}
FROZEN_N = {"qasper": 1000, "multifieldqa_en": 150, "hotpotqa": 1000}
# Packaged anchor files: kvsharearena/assets/anchors/anchors_<slug>.json
ANCHOR_SLUGS = ("qwen3-4b", "qwen3-8b", "qwen3-14b", "qwen3-30b-a3b", "llama-3.1-8b-instruct")


def resolve_data_dir(explicit=None):
    for cand in (explicit, os.environ.get("KVA_DATA_DIR"), DEFAULT_PULL_DIR):
        if cand and os.path.isdir(cand):
            return cand
    raise FileNotFoundError("no question-set directory found; pass --data_dir or set KVA_DATA_DIR")


def _resolve(path):
    """Return path, or path + ".gz" when only the compressed copy exists."""
    if not os.path.exists(path) and os.path.exists(path + ".gz"):
        return path + ".gz"
    return path


def sha256_file(path):
    """SHA256 of the content; for <name>.gz, of the uncompressed content."""
    h = hashlib.sha256()
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def check_manifest(data_dir):
    """Check <data_dir>/sha256.json = {relative path: sha256}. Returns None when the file is absent."""
    mf = os.path.join(data_dir, "sha256.json")
    if not os.path.exists(mf):
        return None
    with open(mf, encoding="utf-8") as handle:
        expect = json.load(handle)
    bad = {}
    for rel, sha in expect.items():
        p = _resolve(os.path.join(data_dir, rel))
        got = sha256_file(p) if os.path.exists(p) else None
        if got != sha:
            bad[rel] = {"expected": sha, "got": got}
    return bad


def load_queryset(subset, data_dir=None, n=None, strict_manifest=True):
    """Load a frozen question set. n=None returns every question; n=k returns the first k."""
    if subset not in QUERYSET_FILES:
        raise ValueError(f"unknown subset {subset!r}; expected one of {sorted(QUERYSET_FILES)}")
    d = resolve_data_dir(data_dir)
    bad = check_manifest(d)
    if bad:
        raise RuntimeError(f"question-set checksum mismatch in {d}: {bad}")
    path = _resolve(os.path.join(d, QUERYSET_FILES[subset]))
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    return (rows if n is None else rows[:n]), {"data_dir": d, "file": path, "sha256": sha256_file(path),
                                               "manifest_checked": bad is not None}


def _asset(name):
    return resources.files("kvsharearena").joinpath("assets", name)


def load_prompts():
    return json.loads(_asset("prompts.json").read_text(encoding="utf-8"))


def load_longbench_config():
    return json.loads(_asset("longbench_config.json").read_text(encoding="utf-8"))


def exam_scaffold(subset, track="re", prompt_key="P_c"):
    """Prompt scaffold of the frozen question sets: receiver system prompt, the three LongBench format segments, and the decoding limit."""
    P = load_prompts()
    cfg = load_longbench_config()
    fmt = cfg["dataset2prompt"][subset]
    pre_ctx, rest = fmt.split("{context}", 1)
    mid_q, tail = rest.split("{input}", 1)
    return {"track": track, "subset": subset, "prompt_key": prompt_key,
            "system_prompt": P[prompt_key], "pre_ctx": pre_ctx, "mid_q": mid_q, "tail": tail,
            "max_new_tokens": int(cfg["dataset2maxlen"][subset])}


def load_anchors(model_slug="qwen3-8b", explicit=None, data_dir=None):
    fname = f"anchors_{model_slug}.json"
    cands = [explicit]
    for dd in (data_dir, os.environ.get("KVA_DATA_DIR"), DEFAULT_PULL_DIR):
        if dd:
            cands.append(os.path.join(dd, "anchors", fname))
    for c in cands:
        if c and os.path.exists(c):
            with open(c, encoding="utf-8") as handle:
                return json.load(handle), c
    a = _asset(os.path.join("anchors", fname))
    if a.is_file():
        return json.loads(a.read_text(encoding="utf-8")), str(a)
    raise FileNotFoundError(f"anchors file {fname} not found (looked at {[c for c in cands if c]} and package assets)")


def pull(repo_id, dest=DEFAULT_PULL_DIR, revision=None):
    from huggingface_hub import snapshot_download
    os.makedirs(dest, exist_ok=True)
    path = snapshot_download(repo_id=repo_id, repo_type="dataset", local_dir=dest, revision=revision)
    bad = check_manifest(path)
    return path, bad
