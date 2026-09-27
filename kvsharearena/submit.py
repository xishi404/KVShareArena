"""`kva submit`: package a kva.result.v1 result file and a method card for leaderboard review.

Steps:
  1. Run `kva validate` locally (schema, frozen question IDs, telemetry fields, method card); reject on failure.
  2. Place the result JSON and method_card.md in a staging directory `submissions/<method>/`.
  3. With the `gh` CLI, a configured destination, and no --dry-run: fork -> new branch submit/<method>-<date>
     -> commit -> pull request.
  4. Otherwise: print the prepared file paths and the manual steps.

Scoring does not happen here: maintainers re-score submissions with this package on CPU.
"""
import datetime as _dt
import json
import os
import re
import shutil
import subprocess

PLACEHOLDER_REPO = "<owner>/<repo>"

# Pull request body template. A blank version with the same structure is used for manually opened
# pull requests; this is the version that kva submit fills in automatically.
PR_BODY = """\
## Submission: {display}

| field | value |
| --- | --- |
| method key | `{method}` |
| track / subset | {track} / {subset} |
| receiver model | {model} |
| backend | {backend} |
| implementation | {provenance} |
| samples | {n} |
| result file | `{result_rel}` |
| method card | `{card_rel}` |

### Self-reported cost axes

| axis | value |
| --- | --- |
| payload fraction recomputed at answer time | {share} |
| KV bytes per sample | {kv_bytes} |
| TTFT per sample | {ttft} |

Cost numbers are self-reported and are shown as such on the leaderboard; the scorer
recomputes quality (PGR and the paired interval) from the per-sample outputs in the
result file.

### Method card

{card_excerpt}

### Checklist

- [ ] fixed question set only, no sample selection after seeing results
- [ ] `build_cache` never saw the question
- [ ] `kva validate` passes locally
- [ ] method card states backend, versions, training data (if any), and how each cost number is measured

---

A maintainer re-scores the result file on CPU with `kva score` before review.

*Opened by `kva submit` (kvsharearena {version}).*
"""


def _slug(s):
    return re.sub(r"[^a-z0-9_.-]+", "-", str(s).lower()).strip("-") or "method"


def recompute_share(doc):
    """Per-question recomputed / dense_payload ratio; if the denominator is missing but the numerator is always 0, the ratio is still 0."""
    rows = doc.get("results") or []
    rec = [r.get("recomputed_layer_tokens") for r in rows]
    den = [r.get("dense_payload_layer_tokens") for r in rows]
    if not rows or any(v is None for v in rec):
        return None
    if sum(rec) == 0:
        return 0.0
    if any(v is None for v in den) or not sum(den):
        return None
    return sum(rec) / sum(den)


def _fmt_share(doc):
    s = recompute_share(doc)
    return "not reported" if s is None else f"{s * 100:.1f}% (self-reported)"


def _fmt_mean(doc, key, unit, scale=1.0):
    vals = [r.get(key) for r in doc.get("results") or []]
    vals = [v for v in vals if v is not None]
    if not vals:
        return "not reported"
    return f"{sum(vals) / len(vals) * scale:,.1f} {unit} (self-reported)"


def _card_excerpt(card_path, card_dict, limit=1800):
    if card_path and os.path.exists(card_path):
        txt = open(card_path, encoding="utf-8").read().strip()
        return txt[:limit] + ("\n\n*(truncated; see the file in this pull request)*" if len(txt) > limit else "")
    return "```json\n" + json.dumps(card_dict, ensure_ascii=False, indent=1) + "\n```"


def render_body(doc, result_rel, card_rel, card_path=None):
    from . import __version__ as _v
    s = doc.get("summary") or {}
    card = doc.get("method_card") or {}
    return PR_BODY.format(
        display=card.get("name") or s.get("method", "?"),
        method=s.get("method", "?"), track=s.get("track", "?"), subset=s.get("subset", "?"),
        model=s.get("model", "?"), backend=s.get("backend") or card.get("backend", "?"),
        provenance=card.get("provenance", "?"), n=s.get("n", "?"),
        result_rel=result_rel, card_rel=card_rel,
        share=_fmt_share(doc),
        kv_bytes=_fmt_mean(doc, "kv_bytes", "bytes"),
        ttft=_fmt_mean(doc, "ttft_ms", "ms"),
        card_excerpt=_card_excerpt(card_path, card), version=_v)


def stage(doc, result_path, card_path, staging_dir):
    """Lay out the submission as submissions/<method>/ and return (directory, relative result path, relative card path)."""
    method = _slug((doc.get("summary") or {}).get("method", "method"))
    s = doc.get("summary") or {}
    rel_dir = os.path.join("submissions", method)
    out_dir = os.path.join(staging_dir, rel_dir)
    os.makedirs(out_dir, exist_ok=True)
    result_rel = os.path.join(rel_dir, f"{method}_{_slug(s.get('track', 're'))}_{_slug(s.get('subset', 'x'))}.json")
    shutil.copyfile(result_path, os.path.join(staging_dir, result_rel))
    card_rel = os.path.join(rel_dir, "method_card.md")
    if card_path:
        shutil.copyfile(card_path, os.path.join(staging_dir, card_rel))
    else:  # without a .md card, write a minimal card from the machine-readable method_card in the result file
        card = doc.get("method_card") or {}
        lines = [f"# {card.get('name', method)}", ""]
        lines += [f"- **{k}**: {json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v}"
                  for k, v in card.items()]
        lines += ["", "*(generated by `kva submit` from the result file's method_card; "
                      "expand it before merging.)*", ""]
        open(os.path.join(staging_dir, card_rel), "w", encoding="utf-8").write("\n".join(lines))
    return out_dir, result_rel, card_rel


def have_gh():
    return shutil.which("gh") is not None


def _run(cmd, cwd=None, check=True):
    print("  $ " + " ".join(cmd))
    p = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True)
    if p.returncode and check:
        raise RuntimeError(f"command failed ({p.returncode}): {' '.join(cmd)}\n{p.stderr.strip()}")
    return p


def open_pr(repo, branch, staging_dir, result_rel, card_rel, title, body, work_dir):
    """fork -> clone -> new branch -> add files -> commit -> push -> pull request. Returns the pull request URL."""
    os.makedirs(work_dir, exist_ok=True)
    clone = os.path.join(work_dir, repo.split("/")[-1])
    if not os.path.isdir(clone):
        # if the fork already exists, gh clones the existing fork without an error
        _run(["gh", "repo", "fork", repo, "--clone"], cwd=work_dir)
    _run(["git", "checkout", "-B", branch], cwd=clone)
    for rel in (result_rel, card_rel):
        dst = os.path.join(clone, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(os.path.join(staging_dir, rel), dst)
    _run(["git", "add", result_rel, card_rel], cwd=clone)
    _run(["git", "commit", "-m", title], cwd=clone)
    _run(["git", "push", "-u", "origin", branch, "--force"], cwd=clone)
    body_file = os.path.join(work_dir, "pr_body.md")
    open(body_file, "w", encoding="utf-8").write(body)
    p = _run(["gh", "pr", "create", "--repo", repo, "--title", title, "--body-file", body_file], cwd=clone)
    return p.stdout.strip()


def manual_steps(repo, branch, staging_dir, result_rel, card_rel, body_file):
    return f"""\
No pull request was opened (reason above). The files are ready; submit them manually:

  Prepared files:
    {os.path.join(staging_dir, result_rel)}
    {os.path.join(staging_dir, card_rel)}
    {body_file}   (pull request body)

  1. Fork {repo} and clone your fork
  2. cd <your fork> && git checkout -b {branch}
  3. mkdir -p {os.path.dirname(result_rel)} && copy the two files above to the same relative paths
  4. git add {result_rel} {card_rel} && git commit -m "submission: {branch}"
  5. git push -u origin {branch}
  6. gh pr create --repo {repo} --title "<title>" --body-file {body_file}
     (or open the pull request on the web and paste pr_body.md as its body)
  7. Maintainers re-score the submission on CPU with this package.
"""


def submit(result_path, card_path=None, repo=PLACEHOLDER_REPO, dry_run=False,
           staging_dir=None, branch=None, date=None):
    from .schema import load
    doc = load(result_path)
    s = doc.get("summary") or {}
    method = _slug(s.get("method", "method"))
    date = date or _dt.date.today().isoformat().replace("-", "")
    branch = branch or f"submit/{method}-{date}"
    staging_dir = staging_dir or os.path.join(os.getcwd(), ".kva_submit", branch.replace("/", "_"))
    os.makedirs(staging_dir, exist_ok=True)

    out_dir, result_rel, card_rel = stage(doc, result_path, card_path, staging_dir)
    title = f"[submission] {(doc.get('method_card') or {}).get('name') or method} — {s.get('track')}/{s.get('subset')}"
    body = render_body(doc, result_rel, card_rel, card_path)
    body_file = os.path.join(staging_dir, "pr_body.md")
    open(body_file, "w", encoding="utf-8").write(body)

    print(f"staged -> {out_dir}")
    print(f"  {result_rel}\n  {card_rel}\n  {os.path.relpath(body_file, staging_dir)}")
    if dry_run or not have_gh() or repo == PLACEHOLDER_REPO:
        why = ("--dry-run" if dry_run else
               ("gh CLI not found" if not have_gh() else f"--repo not given (still {PLACEHOLDER_REPO})"))
        print(f"\n[no PR opened: {why}]")
        print(manual_steps(repo, branch, staging_dir, result_rel, card_rel, body_file))
        print("--- PR body ---")
        print(body)
        return {"staged": staging_dir, "branch": branch, "pr": None}
    url = open_pr(repo, branch, staging_dir, result_rel, card_rel, title, body,
                  os.path.join(staging_dir, "_work"))
    print(f"\nPR: {url}\nNext: maintainers re-score the submission on CPU with this package.")
    return {"staged": staging_dir, "branch": branch, "pr": url}
