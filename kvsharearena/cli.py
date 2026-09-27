"""`kva` command line: run / score / validate / submit / data / methods."""
import argparse
import json
import os
import sys

# Pull requests with results go to the public leaderboard repository.
SUBMIT_REPO = os.environ.get("KVA_SUBMIT_REPO", "xishi404/KVShare-Arena")


def _cmd_run(a):
    from .harness import run
    cfg = json.loads(a.method_cfg) if a.method_cfg else None
    run(a.method, a.model, a.track, a.subset, n=a.n, data_dir=a.data_dir, out=a.out, method_cfg=cfg,
        prompt_key=a.prompt_key)


def _cmd_score(a):
    from .data import load_anchors
    from .schema import load
    from .scoring import score_doc
    doc = load(a.result)
    s = doc.get("summary", {})
    track, subset = a.track or s.get("track"), a.subset or s.get("subset")
    if not (track and subset):
        sys.exit("track/subset not in the result file's summary; pass --track/--subset")
    anchors, src = load_anchors(a.model_slug, a.anchors, a.data_dir)
    rep = score_doc(doc, anchors, track, subset, baseline=a.baseline, recompute=not a.trust_self_reported)
    rep["anchors_file"] = os.path.basename(src)
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(rep, f, ensure_ascii=False, indent=1)


def _frozen_ids(a, s):
    from .data import load_queryset
    if not s.get("subset") or a.no_queryset:
        return None
    try:
        rows, _ = load_queryset(s["subset"], a.data_dir)
        return [r["_id"] for r in rows]
    except (FileNotFoundError, ValueError) as e:
        print(f"[warn] question set not available for the _id check: {e}")
        return None


def _check(a):
    from .schema import load, validate
    doc = load(a.result)
    s = doc.get("summary", {})
    frozen = _frozen_ids(a, s)
    expect_n = None if (a.allow_partial or frozen is None) else len(frozen)
    probs = validate(doc, frozen_ids=frozen, expect_n=expect_n)
    return doc, s, probs


def _cmd_validate(a):
    _, s, probs = _check(a)
    if probs:
        print("INVALID:")
        for p in probs:
            print("  -", p)
        sys.exit(1)
    print(f"VALID {a.result} ({s.get('method')} @ {s.get('track')}/{s.get('subset')}, n={s.get('n')})")


def _cmd_submit(a):
    from .submit import submit
    _, s, probs = _check(a)
    if probs:
        print("INVALID: submission rejected; fix these problems first:")
        for p in probs:
            print("  -", p)
        sys.exit(1)
    print(f"VALID {a.result} ({s.get('method')} @ {s.get('track')}/{s.get('subset')}, n={s.get('n')})")
    submit(a.result, card_path=a.card, repo=a.repo, dry_run=a.dry_run,
           staging_dir=a.staging_dir, branch=a.branch)


def _cmd_data(a):
    from .data import check_manifest, pull, resolve_data_dir
    if a.data_cmd == "pull":
        path, bad = pull(a.repo, a.dest, a.revision)
        print(f"pulled to {path}; checksums: {'no sha256.json' if bad is None else ('OK' if not bad else bad)}")
    else:
        d = resolve_data_dir(a.data_dir)
        bad = check_manifest(d)
        print(f"data_dir={d}; checksums: {'no sha256.json' if bad is None else ('OK' if not bad else bad)}")
        if bad:
            sys.exit(1)


def _cmd_methods(a):
    from . import drivers  # noqa: F401
    from .contract import get_method, list_methods
    for m in list_methods():
        c = get_method(m)
        print(f"{m:16s} tracks={sorted(c.track)} class={c.mechanism_class} provenance={c.provenance}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="kva", description="KVShareArena harness and scorer")
    sp = ap.add_subparsers(dest="cmd", required=True)

    r = sp.add_parser("run", help="run a method on a frozen question set (needs a GPU)")
    r.add_argument("--method", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--track", default="re", choices=["re", "ar"])
    r.add_argument("--subset", required=True)
    r.add_argument("--n", type=int, default=None, help="first n questions only (default: all)")
    r.add_argument("--data_dir")
    r.add_argument("--out", required=True)
    r.add_argument("--method_cfg", help="JSON dict passed to the method's setup()")
    r.add_argument("--prompt_key", default="P_c")
    r.set_defaults(fn=_cmd_run)

    s = sp.add_parser("score", help="PGR and paired bootstrap against position alignment (CPU)")
    s.add_argument("result")
    s.add_argument("--anchors")
    s.add_argument("--data_dir")
    s.add_argument("--model_slug", default="qwen3-8b",
                   help="anchor file: qwen3-4b, qwen3-8b, qwen3-14b, qwen3-30b-a3b, or llama-3.1-8b-instruct")
    s.add_argument("--track")
    s.add_argument("--subset")
    s.add_argument("--baseline", default="naive_pos")
    s.add_argument("--trust_self_reported", action="store_true",
                   help="use stored f1_raw instead of recomputing from pred/golds")
    s.add_argument("--out")
    s.set_defaults(fn=_cmd_score)

    v = sp.add_parser("validate", help="schema, frozen ids, telemetry, and method card")
    v.add_argument("result")
    v.add_argument("--data_dir")
    v.add_argument("--allow_partial", action="store_true")
    v.add_argument("--no_queryset", action="store_true")
    v.set_defaults(fn=_cmd_validate)

    sb = sp.add_parser("submit", help="validate, then prepare a leaderboard submission")
    sb.add_argument("result")
    sb.add_argument("--card", help="method_card.md; without it, a minimal card is written from the result file")
    sb.add_argument("--repo", default=SUBMIT_REPO, help="leaderboard repository, e.g. owner/name")
    sb.add_argument("--branch", help="default submit/<method>-<YYYYMMDD>")
    sb.add_argument("--staging_dir", help="default ./.kva_submit/<branch>")
    sb.add_argument("--dry_run", "--dry-run", dest="dry_run", action="store_true",
                    help="prepare the files and print the manual steps without using git or gh")
    sb.add_argument("--data_dir")
    sb.add_argument("--allow_partial", action="store_true")
    sb.add_argument("--no_queryset", action="store_true")
    sb.set_defaults(fn=_cmd_submit)

    d = sp.add_parser("data", help="pull or check frozen question sets")
    dsp = d.add_subparsers(dest="data_cmd", required=True)
    dp = dsp.add_parser("pull")
    dp.add_argument("--repo", required=True, help="dataset repository id")
    dp.add_argument("--dest", default=None)
    dp.add_argument("--revision", default=None)
    dc = dsp.add_parser("check")
    dc.add_argument("--data_dir")
    d.set_defaults(fn=_cmd_data)

    m = sp.add_parser("methods", help="list registered methods")
    m.set_defaults(fn=_cmd_methods)

    a = ap.parse_args(argv)
    if a.cmd == "data" and a.data_cmd == "pull" and a.dest is None:
        from .data import DEFAULT_PULL_DIR
        a.dest = DEFAULT_PULL_DIR
    a.fn(a)


if __name__ == "__main__":
    main()
