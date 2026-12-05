#!/usr/bin/env python3
"""Case study against STRONG baselines instead of random (poster figure 8).

story_cases.case_anatomy compares REINFORCE's atlas with a random atlas. Random is
the weakest reference there is, so this script repeats the comparison against the
atlases the competing methods actually chose on the same split (dev split 4):

  go_facility     the static, prior-only heuristic (one deterministic set)
  greedy_aux_all  greedy on the visible reward genes (3 seeds)
  sa              simulated annealing on the same reward and budget as RL (3 seeds)
  pg_tab          REINFORCE over sets (3 seeds)

For every held-out report gene it records the rank the reporter gives the gene under
each atlas (the per-gene view of the MRR in the tables), and for a few genes it stores
the kNN neighbourhood each atlas lends the predictor plus the predicted signature, so
the figure can be redrawn without recomputation.

Light: one cached World (Gram matrices over ~2k genes) and ~10 predictions. Reads the
rl_acquire cache, baselines and runs; writes artifacts/story/strong_<ds>.{json,npz}.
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
import rl_headroom as RH  # noqa: E402
from story_cases import RepScorer, load_jsonl, log  # noqa: E402

SPLIT = 4
N_CASES = 4
METHODS = {"go_facility": "baseline", "greedy_aux_all": "baseline", "sa": "run", "pg_tab": "run"}


def neighbourhood(W, g, chosen):
    c = np.asarray(chosen, np.int64)
    Jg = RH.jaccard(W.F[[g]], W.F[c])
    P = RH.go_knn_predict(Jg, W.Y[c], W.Y[c].mean(0))[0]
    kk = min(RA.KNN, c.size)
    top = np.argpartition(-Jg, kk - 1, axis=1)[0, :kk]
    jv = Jg[0, top]
    w = jv / jv.sum() if jv.sum() > 0 else np.full(kk, 1.0 / kk)
    o = np.argsort(-w, kind="stable")
    nb = c[top][o]
    return {"neighbours": [str(W.cands[x]) for x in nb], "jaccard": [float(x) for x in jv[o]],
            "weight": [float(x) for x in w[o]], "agree": [float(W.CC[g, x]) for x in nb],
            "pred_cos": float(RH.unit(P[None])[0] @ RH.unit(W.Y[[g]])[0])}, P


def run(ds, art):
    root = os.path.join(art, "rl_acquire")
    check = json.load(open(os.path.join(root, "cache_check.json")))
    W = RA.World(check["datasets"][ds]["path"])
    dep = RA.split_of(W.K, SPLIT)
    rep = dep["rep"]
    sc = RepScorer(W, rep)
    brows = load_jsonl(os.path.join(root, "baselines", f"{ds}__s{SPLIT}.jsonl"))
    runs = []
    for p in sorted(glob.glob(os.path.join(root, "runs", f"*__{ds}__s{SPLIT}__seed*.json"))):
        if not p.endswith(".error.json"):
            runs += json.load(open(p))
    sets, recorded, seeds = {}, {}, {}
    for m, kind in METHODS.items():
        rows = ([r for r in brows if r["strategy"] == m] if kind == "baseline"
                else [r for r in runs if r["method"] == m])
        rows = sorted(rows, key=lambda r: int(r.get("seed") or 0))
        if not rows:
            raise RuntimeError(f"{ds}: no saved sets for {m}")
        sets[m] = [list(map(int, r["chosen"])) for r in rows]
        seeds[m] = [r.get("seed") for r in rows]
    # random reference, random_dist's own stream (as story_cases.case_flow)
    srng = np.random.default_rng(9100)
    act = dep["act"]
    draws = [act[srng.choice(act.size, size=RA.B_DEPLOY, replace=False)] for _ in range(RA.N_RAND)]
    rand_mrr = np.array([sc.per_gene(ch)[1].mean() for ch in draws])
    ref = float(np.median(rand_mrr))
    ranks, mrr_here = {}, {}
    for m, ss in sets.items():
        R = np.stack([sc.per_gene(ch)[0] for ch in ss])
        RR = np.stack([sc.per_gene(ch)[1] for ch in ss])
        ranks[m] = R
        mrr_here[m] = [float(x) for x in RR.mean(1)]
    # reconcile with records.jsonl, where rl_report.py re-scored every saved set in this
    # same (cellflow) env: the run files' own rep_mrr came from the torch env, and kNN
    # tie-breaking differs across numpy versions. sa has no record on dev splits; it goes
    # through the same scorer that reproduces the others.
    recs = [r for r in load_jsonl(os.path.join(root, "records.jsonl"))
            if r["dataset"] == ds and int(r["split"]) == SPLIT]
    diffs = []
    for m in sets:
        rec = {int(r["seed"] or 0): float(r["mrr"]) for r in recs if r["method"] == m}
        recorded[m] = [rec.get(int(s) if s is not None else 0) for s in seeds[m]]
        diffs += [abs(a - b) for a, b in zip(mrr_here[m], recorded[m]) if b is not None]
        log(f"  {m}: here {[round(x, 4) for x in mrr_here[m]]} records {recorded[m]}")
    rec_ref = next(float(r["ref_med"]) for r in recs if r["method"] == "pg_tab")
    diffs.append(abs(ref - rec_ref))
    diff = max(diffs)
    log(f"{ds}: max |MRR here - records.jsonl| = {diff:.2e} over {len(diffs)} values")
    if diff > 1e-6:
        raise RuntimeError(f"{ds}: per-gene scorer does not reproduce records.jsonl ({diff:.2e})")
    med = {m: np.median(R, 0) for m, R in ranks.items()}
    # cases: REINFORCE puts the gene (about) first, the strongest competitor does not
    comp = np.minimum(med["sa"], med["greedy_aux_all"])
    gain = np.log2(np.minimum(comp, med["go_facility"]) / med["pg_tab"])
    elig = np.flatnonzero(med["pg_tab"] <= 1.5)
    order = elig[np.argsort(-gain[elig], kind="stable")][:N_CASES]
    cases, preds = [], {}
    for j in order:
        g = int(rep[j])
        atl = {}
        for m, ss in sets.items():
            k = int(np.argmin(np.abs(ranks[m][:, j] - med[m][j])))      # the median seed
            info, P = neighbourhood(W, g, ss[k])
            info.update({"seed_index": k, "rank": float(ranks[m][k, j])})
            atl[m] = info
            preds[f"pred_{W.cands[g]}_{m}"] = P.astype(np.float32)
        preds[f"truth_{W.cands[g]}"] = W.Y[g].astype(np.float32)
        cases.append({"gene": str(W.cands[g]), "rep_pos": int(j),
                      "median_rank": {m: float(med[m][j]) for m in sets}, "atlases": atl})
        log(f"  case {W.cands[g]}: " + ", ".join(f"{m} {med[m][j]:.1f}" for m in sets))
    summ = {"dataset": ds, "split": SPLIT, "n_report": int(rep.size), "random_median_mrr": ref,
            "mrr_records_jsonl": recorded, "mrr_here": mrr_here, "reconcile_max_abs_diff": diff,
            "median_rank_over_genes": {m: float(np.median(med[m])) for m in sets},
            "cases": cases}
    npz = {"rep": rep, "rep_genes": np.array([str(W.cands[x]) for x in rep])}
    for m, R in ranks.items():
        npz[f"rank_{m}"] = R.astype(np.float32)
    npz.update(preds)
    return summ, npz


# ===================================================================== peek, fresh splits
# The same per-gene view on the fresh split set B (splits 1804..3204), in the peek regime:
# the strongest classical optimiser (simulated annealing, best of its 3 schedules per split by
# seed-mean held-out MRR -- opt_report's sa_best_oracle rule, so the most generous choice) vs
# the zero-shot transfer policy (ppo_xl_full: trained on the other line, deployed unchanged).
PEEK_SPLITS = list(range(1804, 3205, 100))
PEEK_SA = ("sa", "sa_cold", "sa_hot")
PEEK_RL = "ppo_xl_full"
PEEK_SUMMARY = "summary_s1804-3204.json"


def run_peek(ds, art):
    root = os.path.join(art, "rl_acquire")
    check = json.load(open(os.path.join(root, "cache_check.json")))
    W = RA.World(check["datasets"][ds]["path"])
    recs = [r for r in json.load(open(os.path.join(root, "opt", PEEK_SUMMARY)))["records"]
            if r["dataset"] == ds]
    rec = {(r["method"], int(r["split"]), int(r["seed"])): float(r["mrr"]) for r in recs}
    rl_runs = []
    for p in sorted(glob.glob(os.path.join(root, "runs", f"{PEEK_RL}__{ds}__s1804__seed*.json"))):
        rl_runs += json.load(open(p))
    per, diffs = [], []
    for sp in PEEK_SPLITS:
        dep = RA.split_of(W.K, sp)
        rep = dep["rep"]
        sc = RepScorer(W, rep)
        # annealing: the schedule with the best seed-mean held-out MRR on this split
        best = max(PEEK_SA, key=lambda v: np.mean([rec[(v, sp, k)] for k in range(3)]))
        sets = {"sa": [], "rl": []}
        seeds = {"sa": [], "rl": []}
        for k in range(3):
            r = json.load(open(os.path.join(root, "runs", f"{best}__{ds}__s{sp}__seed{k}.json")))[0]
            sets["sa"].append(list(map(int, r["chosen"])))
            seeds["sa"].append((best, k))
        for r in sorted((r for r in rl_runs if int(r["split"]) == sp), key=lambda r: int(r["seed"])):
            sets["rl"].append(list(map(int, r["chosen"])))
            seeds["rl"].append((PEEK_RL, int(r["seed"])))
        if len(sets["rl"]) != 3:
            raise RuntimeError(f"{ds} s{sp}: {len(sets['rl'])} transfer runs, expected 3")
        ranks = {}
        for m, ss in sets.items():
            R, RR = zip(*(sc.per_gene(ch) for ch in ss))
            ranks[m] = np.stack(R)
            for (meth, k), rr in zip(seeds[m], RR):     # reconcile with the report's records
                diffs.append(abs(float(np.mean(rr)) - rec[(meth, sp, k)]))
        per.append({"split": sp, "rep": rep, "sa_schedule": best, "sets": sets, "ranks": ranks})
        log(f"  s{sp}: annealing = {best}; median rank over genes "
            f"sa {np.median(np.median(ranks['sa'], 0)):.1f}, rl {np.median(np.median(ranks['rl'], 0)):.1f}")
    diff = max(diffs)
    log(f"{ds}: max |MRR here - {PEEK_SUMMARY}| = {diff:.2e} over {len(diffs)} runs")
    if diff > 1e-6:
        raise RuntimeError(f"{ds}: per-gene scorer does not reproduce {PEEK_SUMMARY} ({diff:.2e})")
    # every (split, held-out gene): median rank over the 3 seeds under each method
    rows = [(i, j, float(np.median(P["ranks"]["sa"][:, j])), float(np.median(P["ranks"]["rl"][:, j])))
            for i, P in enumerate(per) for j in range(P["rep"].size)]
    med_sa = np.array([r[2] for r in rows])
    med_rl = np.array([r[3] for r in rows])
    gain = np.log2(med_sa / med_rl)
    elig = np.flatnonzero(med_rl <= 1.5)                 # the transfer policy puts it first
    order = elig[np.argsort(-gain[elig], kind="stable")][:N_CASES]
    cases, preds = [], {}
    for o in order:
        i, j = rows[o][0], rows[o][1]
        P = per[i]
        g = int(P["rep"][j])
        atl = {}
        for m in ("sa", "rl"):
            R = P["ranks"][m][:, j]
            k = int(np.argmin(np.abs(R - np.median(R))))          # the median seed
            info, pred = neighbourhood(W, g, P["sets"][m][k])
            info.update({"seed_index": k, "rank": float(R[k])})
            atl[m] = info
            preds[f"pred_{W.cands[g]}_{m}"] = pred.astype(np.float32)
        preds[f"truth_{W.cands[g]}"] = W.Y[g].astype(np.float32)
        cases.append({"gene": str(W.cands[g]), "split": P["split"], "rep_pos": int(j),
                      "sa_schedule": P["sa_schedule"],
                      "median_rank": {"sa": rows[o][2], "rl": rows[o][3]}, "atlases": atl})
        log(f"  case {W.cands[g]} (s{P['split']}): annealing {rows[o][2]:.1f}, transfer RL {rows[o][3]:.1f}")
    summ = {"dataset": ds, "regime": "peek", "splits": PEEK_SPLITS, "summary": PEEK_SUMMARY,
            "methods": {"sa": "simulated annealing, best of 3 schedules per split (sa_best_oracle rule)",
                        "rl": f"{PEEK_RL}, zero-shot transfer policy"},
            "reconcile_max_abs_diff": diff, "n_runs_reconciled": len(diffs),
            "n_split_genes": len(rows),
            "frac_genes_rl_better": float(np.mean(med_rl < med_sa)),
            "frac_genes_sa_better": float(np.mean(med_sa < med_rl)),
            "median_rank_over_genes": {"sa": float(np.median(med_sa)), "rl": float(np.median(med_rl))},
            "cases": cases}
    npz = {"med_sa": med_sa.astype(np.float32), "med_rl": med_rl.astype(np.float32)}
    npz.update(preds)
    return summ, npz


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--art-dir", required=True)
    ap.add_argument("--datasets", nargs="+", default=["replogle_k562_essential"])
    ap.add_argument("--mode", choices=("dev", "peek"), default="dev",
                    help="dev: split 4 vs facility/greedy/SA/REINFORCE (strong_<ds>); "
                         "peek: fresh set B, annealing vs the transfer policy (peekcase_<ds>)")
    a = ap.parse_args()
    od = os.path.join(a.art_dir, "story")
    os.makedirs(od, exist_ok=True)
    stem = "strong" if a.mode == "dev" else "peekcase"
    for ds in a.datasets:
        summ, npz = (run if a.mode == "dev" else run_peek)(ds, a.art_dir)
        np.savez_compressed(os.path.join(od, f"{stem}_{ds}.npz"), **npz)
        with open(os.path.join(od, f"{stem}_{ds}.json"), "w") as f:
            json.dump(summ, f, indent=1)
        log(f"{ds}: wrote {stem}_{ds}.json/.npz")
    return 0


if __name__ == "__main__":
    sys.exit(main())
