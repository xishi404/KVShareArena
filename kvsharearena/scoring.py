"""CPU scorer: LongBench token-level F1, PGR, and paired bootstrap against position alignment.

- Token-level F1 follows the official LongBench qa_f1_score implementation.
- paired(): paired bootstrap with seed 20260730 and B=10000 resamples; boots[249] and boots[9749]
  give the 95% interval, an interval containing 0 means no detected difference, plus an exact
  two-sided sign test.
- PGR = (method - floor) / (ceiling - floor); anchors store the ceiling under the key "oracle".
  PGR is undefined when ceiling - floor <= 1e-3.
"""
import random
import re
import string
from collections import Counter
from math import comb

SEED, B = 20260730, 10000


# ---------- token-level metrics (official LongBench implementation) ----------
def normalize_answer(s):
    def rm_art(t):
        return re.sub(r"\b(a|an|the)\b", " ", t)

    def rm_punc(t):
        return "".join(c for c in t if c not in set(string.punctuation))

    return " ".join(rm_art(rm_punc(s.lower())).split())


def _f1(pred, gt):
    p, g = normalize_answer(pred).split(), normalize_answer(gt).split()
    ns = sum((Counter(p) & Counter(g)).values())
    if ns == 0:
        return 0.0
    prec, rec = ns / len(p), ns / len(g)
    return 2 * prec * rec / (prec + rec)


def qa_f1(pred, golds):
    return max((_f1(pred, g) for g in golds), default=0.0)


def first_line(s):
    t = s.strip().split("\n")[0].strip()
    return re.sub(r"^(the\s+)?(answer|final answer)\s*(is|:)\s*", "", t, flags=re.I).strip()


def qa_f1_first(pred, golds):
    return qa_f1(first_line(pred), golds)


def contains(pred, golds):
    np_ = normalize_answer(pred)
    return 1.0 if any(normalize_answer(g) and normalize_answer(g) in np_ for g in golds) else 0.0


METRICS = {"f1_raw": qa_f1, "f1_first": qa_f1_first, "contains": contains}


# ---------- PGR ----------
def pgr(method_mean, floor_mean, oracle_mean):
    return None if oracle_mean - floor_mean <= 1e-3 else round((method_mean - floor_mean) / (oracle_mean - floor_mean), 4)


def mean_of(fm):
    vs = [v for v in fm.values() if v is not None]
    if not vs:
        raise ValueError("empty score set")
    return sum(vs) / len(vs)


# ---------- paired bootstrap ----------
def paired(avm, bvm, label):
    ids_common = sorted(set(avm) & set(bvm))
    ids_common_scorable = [i for i in ids_common if avm[i] is not None and bvm[i] is not None]
    unmatched = (len(avm) - len(ids_common)) + (len(bvm) - len(ids_common))
    n_none = len(ids_common) - len(ids_common_scorable)
    diff = [avm[i] - bvm[i] for i in ids_common_scorable]
    n = len(diff)
    result = {"label": label, "n_a": len(avm), "n_b": len(bvm),
              "n_common_ids": len(ids_common), "n_unmatched_ids": unmatched,
              "n_common_but_unscorable": n_none, "n_paired_scored": n}
    if n == 0:
        result.update({"mean_diff": None, "ci95": None, "ci_contains_zero": None,
                       "sign_test_p": None, "pos/neg/tie": None,
                       "note": "no paired questions; statistics left empty"})
        return result
    mean = sum(diff) / n
    rng = random.Random(SEED)
    boots = sorted(sum(diff[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    lo, hi = boots[249], boots[9749]
    pos = sum(1 for x in diff if x > 1e-12)
    neg = sum(1 for x in diff if x < -1e-12)
    m = pos + neg
    sp = 1.0 if m == 0 else min(1.0, 2 * sum(comb(m, i) for i in range(min(pos, neg) + 1)) / 2 ** m)
    result.update({"mean_diff": round(mean, 4), "ci95": [round(lo, 4), round(hi, 4)],
                   "ci_contains_zero": lo <= 0 <= hi, "sign_test_p": round(sp, 4),
                   "pos/neg/tie": f"{pos}/{neg}/{n - pos - neg}"})
    if unmatched or n_none:
        result["note"] = (f"{unmatched} _id values appear on only one side and {n_none} shared _id values "
                          f"lack a score on at least one side; all are excluded from the paired difference")
    return result


# ---------- scoring one result file ----------
def item_scores(doc):
    """{_id: f1_raw} as stored in the file. Accepts kva.result.v1 and the older {summary, results} layout."""
    rows = doc["results"]
    out = {}
    for r in rows:
        if r["_id"] in out:
            raise ValueError(f"duplicate _id {r['_id']}")
        out[r["_id"]] = r.get("f1_raw")
    return out


def rescore_items(doc):
    """Recompute token-level F1 from pred and golds; the scorer does not trust self-reported F1."""
    out = {}
    for r in doc["results"]:
        out[r["_id"]] = qa_f1(r["pred"], r["golds"])
    return out


def score_doc(doc, anchors, track, subset, baseline="naive_pos", recompute=True):
    """Score one result file against the anchors of one receiver model.

    anchors["tracks"][track][subset] can hold per-question references
    ({"floor": {id: f1}, "oracle": {id: f1}, "naive_pos": {id: f1}}) and/or full-set means
    ({"n": N, "floor_mean": x, "oracle_mean": y, "naive_pos_mean": z}). Per-question references
    are used when they cover every scored question; they also enable the paired comparison with
    the baseline. Full-set means are used only when the result covers the whole frozen set.
    """
    anc = anchors["tracks"][track][subset]
    items = rescore_items(doc) if recompute else item_scores(doc)
    stored = item_scores(doc)
    drift = sum(1 for i in items if stored.get(i) is not None and abs(stored[i] - items[i]) > 1e-9)
    m = mean_of(items)
    out = {"track": track, "subset": subset, "n": len(items), "f1_mean": round(m, 4),
           "self_reported_f1_drift_items": drift}
    per_question = ("floor" in anc and "oracle" in anc
                    and set(items) <= set(anc["floor"]) and set(items) <= set(anc["oracle"]))
    if per_question:
        floor_m = mean_of({i: anc["floor"][i] for i in items})
        oracle_m = mean_of({i: anc["oracle"][i] for i in items})
        out.update({"floor_f1": round(floor_m, 4), "oracle_f1": round(oracle_m, 4),
                    "pgr": pgr(m, floor_m, oracle_m),
                    "pgr_basis": "per-question references on the same questions"})
        if baseline in anc and set(items) <= set(anc[baseline]):
            ref = {i: anc[baseline][i] for i in items}
            out[f"vs_{baseline}"] = paired(items, ref, f"{doc.get('summary', {}).get('method', '?')} vs {baseline} @{track}/{subset}")
            out[f"{baseline}_f1"] = round(mean_of(ref), 4)
            out[f"{baseline}_pgr"] = pgr(mean_of(ref), floor_m, oracle_m)
    elif "floor_mean" in anc and "oracle_mean" in anc and len(items) == anc.get("n"):
        floor_m, oracle_m = anc["floor_mean"], anc["oracle_mean"]
        out.update({"floor_f1": round(floor_m, 4), "oracle_f1": round(oracle_m, 4),
                    "pgr": pgr(m, floor_m, oracle_m),
                    "pgr_basis": "full-set means"})
        if f"{baseline}_mean" in anc:
            out[f"{baseline}_f1"] = round(anc[f"{baseline}_mean"], 4)
            out[f"{baseline}_pgr"] = pgr(anc[f"{baseline}_mean"], floor_m, oracle_m)
        out[f"vs_{baseline}"] = {"note": "paired comparison needs per-question references, "
                                         "which this package includes only for Qwen3-8B on the first 100 questions"}
    else:
        out.update({"pgr": None,
                    "pgr_basis": "unavailable: the result covers neither the questions with per-question "
                                 "references nor the whole frozen set"})
    return out
