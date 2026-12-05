#!/usr/bin/env python3
"""Why the blind regime is capped (poster figure 8): GO, the only thing a blind policy
sees of an unmeasured gene, says little about the effect the predictor needs.

  pairs   every pair of the K genes: GO Jaccard vs the cosine of their measured effects
          (the uncentred cosine of rows of Y, World.CC). Binned quantiles + Spearman.
  atlases for each saved 100-gene set on the development splits (4/104/204) of
          go_facility (static, GO only), ppo_blind (sees GO + effects measured so far)
          and ppo_peek (the same PPO, every candidate's effect visible): over the split's
          held-out report genes, the 10 neighbours GO-kNN takes from the set and
            go_sim  their kNN-weighted mean GO Jaccard to the held-out gene (visible blind)
            effect  their kNN-weighted mean effect cosine to it            (not visible)
          plus the run's held-out MRR from records.jsonl, to check that `effect` is the
          quantity the reward follows.

Light: one cached World per line and ~60 sets. Writes <art>/story/why_blind.json.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

import rl_acquire as RA  # noqa: E402

SPLITS = (4, 104, 204)
RUN_METHODS = ("ppo_blind", "ppo_peek")
EDGES = [0.0, 1e-9, 0.05, 0.1, 0.2, 0.3, 1.0 + 1e-9]          # first bin is Jaccard exactly 0
LABELS = ["0", "0–.05", ".05–.1", ".1–.2", ".2–.3", "≥.3"]


def log(*a):
    print("[why_blind]", *a, flush=True)


def spearman(a, b):
    ra = np.argsort(np.argsort(a, kind="stable"), kind="stable").astype(np.float64)
    rb = np.argsort(np.argsort(b, kind="stable"), kind="stable").astype(np.float64)
    # average ranks for ties (Jaccard has many exact ties, half the pairs are 0)
    for r, v in ((ra, a), (rb, b)):
        _, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)
        s = np.bincount(inv, weights=r)
        r[:] = (s / cnt)[inv]
    return float(np.corrcoef(ra, rb)[0, 1])


def pairs(W):
    iu = np.triu_indices(W.K, 1)
    J = W.JJ[iu].astype(np.float64)
    C = W.CC[iu].astype(np.float64)
    bins = []
    for lo, hi, lab in zip(EDGES[:-1], EDGES[1:], LABELS):
        m = (J >= lo) & (J < hi)
        q = np.percentile(C[m], [10, 25, 50, 75, 90]) if m.any() else [np.nan] * 5
        bins.append({"label": lab, "lo": lo, "hi": hi, "n": int(m.sum()), "share": float(m.mean()),
                     "q10": q[0], "q25": q[1], "median": q[2], "q75": q[3], "q90": q[4]})
    return {"n_pairs": int(J.size), "spearman": spearman(J, C), "bins": bins,
            "cos_all": dict(zip(("q25", "median", "q75"), np.percentile(C, [25, 50, 75]).tolist()))}


def atlas_stats(W, rep, chosen):
    c = np.asarray(chosen, np.int64)
    J = W.JJ[np.ix_(rep, c)]
    C = W.CC[np.ix_(rep, c)]
    kk = min(RA.KNN, c.size)
    top = np.argpartition(-J, kk - 1, axis=1)[:, :kk]           # the same picks as go_knn_predict
    j = np.take_along_axis(J, top, 1)
    cc = np.take_along_axis(C, top, 1)
    s = j.sum(1, keepdims=True)
    w = np.where(s > 0, j / np.maximum(s, 1e-12), 1.0 / kk)
    return float((w * j).sum(1).mean()), float((w * cc).sum(1).mean())


def load_jsonl(p):
    return [json.loads(x) for x in open(p) if x.strip()]


def run(ds, art, records):
    root = os.path.join(art, "rl_acquire")
    check = json.load(open(os.path.join(root, "cache_check.json")))
    W = RA.World(check["datasets"][ds]["path"])
    out = {"pairs": pairs(W), "runs": []}
    log(f"{ds}: K={W.K}, Spearman(GO Jaccard, effect cosine) = {out['pairs']['spearman']:.3f}")
    for split in SPLITS:
        rep = RA.split_of(W.K, split)["rep"]
        rec = {(r["method"], int(r["seed"] or 0)): float(r["mrr"]) for r in records
               if r["dataset"] == ds and int(r["split"]) == split}
        sets = [("go_facility", 0, r["chosen"])
                for r in load_jsonl(os.path.join(root, "baselines", f"{ds}__s{split}.jsonl"))
                if r.get("strategy") == "go_facility"]
        for m in RUN_METHODS:
            for p in sorted(glob.glob(os.path.join(root, "runs", f"{m}__{ds}__s{split}__seed*.json"))):
                if p.endswith(".error.json"):
                    continue
                sets += [(m, int(r["seed"] or 0), r["chosen"]) for r in json.load(open(p)) if r["method"] == m]
        for m in ("go_facility",) + RUN_METHODS:
            if not any(x[0] == m for x in sets):
                raise RuntimeError(f"{ds} s{split}: no saved set for {m}")
        for m, seed, ch in sets:
            g, e = atlas_stats(W, rep, ch)
            mrr = rec.get((m, seed))
            if mrr is None:
                raise RuntimeError(f"{ds} s{split}: {m} seed {seed} has no records.jsonl row")
            out["runs"].append({"split": split, "method": m, "seed": seed, "go_sim": g,
                                "effect": e, "mrr": mrr})
    for m in ("go_facility",) + RUN_METHODS:
        rr = [r for r in out["runs"] if r["method"] == m]
        log(f"  {m:12s} n={len(rr)}  go_sim {np.mean([r['go_sim'] for r in rr]):.3f}"
            f"  effect {np.mean([r['effect'] for r in rr]):.3f}  mrr {np.mean([r['mrr'] for r in rr]):.4f}")
    # does the reward follow `effect`? within split, across all sets (split means removed)
    R = out["runs"]
    dm = lambda k: np.array([r[k] - np.mean([x[k] for x in R if x["split"] == r["split"]]) for r in R])  # noqa: E731
    out["corr_within_split"] = {"effect_vs_mrr": float(np.corrcoef(dm("effect"), dm("mrr"))[0, 1]),
                                "go_sim_vs_mrr": float(np.corrcoef(dm("go_sim"), dm("mrr"))[0, 1])}
    log(f"  within-split r: effect~MRR {out['corr_within_split']['effect_vs_mrr']:+.2f}, "
        f"GO~MRR {out['corr_within_split']['go_sim_vs_mrr']:+.2f}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--art-dir", required=True)
    a = ap.parse_args()
    records = load_jsonl(os.path.join(a.art_dir, "rl_acquire", "records.jsonl"))
    res = {ds: run(ds, a.art_dir, records)
           for ds in ("replogle_k562_essential", "replogle_rpe1_essential")}
    od = os.path.join(a.art_dir, "story")
    os.makedirs(od, exist_ok=True)
    p = os.path.join(od, "why_blind.json")
    json.dump(res, open(p, "w"), indent=1)
    log("wrote", p)


if __name__ == "__main__":
    main()
