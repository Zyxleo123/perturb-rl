#!/usr/bin/env python
"""Does a per-gene policy transfer? (GAPS.md, pre-registration of 2026-12-03.)

REINFORCE (`rl_acquire.train_pg_tab`) learns one Plackett-Luce score per candidate gene.
It is keyed by gene, so it CAN be deployed wherever those genes are candidates again: on
another split of the same line, or, by gene name, on the other line (K562 and RPE1 share
848 genes). This script measures how well that works, so "a per-gene policy does not
transfer" is a measurement and not an argument.

  train   one array task per (line, source split): pg_tab, seed 0, exactly as the original
          run, with its learned scores saved to <art>/rl_acquire/tabxfer/. It must choose
          the same set as the existing runs/pg_tab__<ds>__s<sp>__seed0.json (logged; the
          deploy step reports the count).
  deploy  for each target split, a policy made of saved scores, matched by gene name,
          no training on the target. A gene the table never scored gets 0, the policy's
          starting value. The top 100 are taken, ties broken at random (seeds 0-2):
            tab_xs_one   same line, the i-th source split for the i-th target split
            tab_xs_pool  same line, scores averaged over every source split
            tab_xl_one   other line, the i-th source split
            tab_xl_pool  other line, averaged over every source split
          Records go to <art>/rl_acquire/runs/ in the run format, so opt_report.py
          re-scores them beside every other method on the target splits.

Usage:
  python -I table_transfer.py train  --art-dir D --task-index I
  python -I table_transfer.py deploy --art-dir D
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # our own scripts/ only
import numpy as np  # noqa: E402

import rl_acquire as RA  # noqa: E402

SRC = [int(x) for x in os.environ.get("PJ_TX_SRC_SPLITS", " ".join(str(s) for s in range(1804, 3205, 100))).split()]
TGT = [int(x) for x in os.environ.get("PJ_TX_TGT_SPLITS", " ".join(str(s) for s in range(3304, 4705, 100))).split()]
SEEDS = [int(x) for x in os.environ.get("PJ_TX_SEEDS", "0 1 2").split()]
FORCE = bool(os.environ.get("PJ_TX_FORCE"))
METHODS = ("tab_xs_one", "tab_xs_pool", "tab_xl_one", "tab_xl_pool")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def theta_path(od, ds, sp):
    return os.path.join(od, f"theta__{ds}__s{sp}.npz")


def worlds(root):
    check = json.load(open(os.path.join(root, "cache_check.json")))
    out = {}
    for ds in RA.DATASETS:
        info = check["datasets"].get(ds)
        if not info or not info.get("ok"):
            return None, f"cache for {ds} missing or did not reproduce GAPS's random median"
        out[ds] = info["path"]
    return out, None


def train(a, root, od):
    grid = [(ds, sp) for ds in RA.DATASETS for sp in SRC]
    ds, sp = grid[a.task_index]
    out = theta_path(od, ds, sp)
    if os.path.exists(out) and not FORCE:
        log(f"already done, skipping (PJ_TX_FORCE=1 to redo): {out}")
        return 0
    paths, why = worlds(root)
    if paths is None:
        print(f"GATE NOT MET: {why}")
        return 0
    W = RA.World(paths[ds])
    dep = RA.split_of(W.K, sp)
    log(f"train pg_tab seed 0: {ds} split {sp} act={dep['act'].size} aux={dep['aux'].size} "
        f"rep={dep['rep'].size} cfg={RA.CFG}")
    t0 = time.time()
    curve = os.path.join(od, f"curve__{ds}__s{sp}.jsonl")
    r = RA.train_pg_tab(W, dep, 0, False, curve, return_theta=True)
    secs = time.time() - t0
    # reconciliation at a known point: the unchanged run must choose the original run's set
    op = os.path.join(root, "runs", f"pg_tab__{ds}__s{sp}__seed0.json")
    orig = json.load(open(op))[0] if os.path.exists(op) else None
    repro = None if orig is None else sorted(orig["chosen"]) == sorted(r["chosen"])
    log(f"done in {secs:.0f}s: rep mrr {r['rep']['mrr']:.4f} (original "
        f"{orig['rep_mrr'] if orig else float('nan'):.4f}); reproduces original set: {repro}")
    theta = np.asarray(r["theta"], np.float64)
    log(f"theta: mean {theta.mean():+.4f} sd {theta.std():.4f} min {theta.min():+.3f} max {theta.max():+.3f}")
    tmp = out + ".tmp.npz"
    np.savez(tmp, genes=W.cands[dep["act"]], theta=theta, chosen=np.asarray(r["chosen"], np.int64),
             rep_mrr=r["rep"]["mrr"], orig_rep_mrr=float(orig["rep_mrr"]) if orig else np.nan,
             repro=np.int8(-1 if repro is None else int(repro)), secs=secs)
    os.replace(tmp, out)
    log(f"wrote {out}")
    return 0


def deploy(a, root, od):
    missing = [theta_path(od, ds, sp) for ds in RA.DATASETS for sp in SRC
               if not os.path.exists(theta_path(od, ds, sp))]
    if missing:
        # fail on missing artifacts, never fall back (scratch NFS can hide fresh files ~10 min)
        print(f"GATE NOT MET: {len(missing)} source tables missing, e.g. {missing[:3]}")
        return 0
    if len(SRC) != len(TGT):
        print(f"GATE NOT MET: {len(SRC)} source splits vs {len(TGT)} target splits; *_one pairs them by position")
        return 0
    paths, why = worlds(root)
    if paths is None:
        print(f"GATE NOT MET: {why}")
        return 0
    tab = {}
    rep_ok, rep_n = 0, 0
    for ds in RA.DATASETS:
        for sp in SRC:
            z = np.load(theta_path(od, ds, sp), allow_pickle=False)
            tab[(ds, sp)] = dict(zip([str(g) for g in z["genes"]], z["theta"].astype(float)))
            if int(z["repro"]) >= 0:
                rep_n += 1
                rep_ok += int(z["repro"])
            else:
                log(f"  no original run to reconcile {ds} split {sp}")
    log(f"RECONCILIATION: {rep_ok}/{rep_n} retrained source runs chose exactly the original pg_tab set")

    def table(ds, sps):
        acc = {}
        for sp in sps:
            for g, v in tab[(ds, sp)].items():
                acc.setdefault(g, []).append(v)
        return {g: float(np.mean(v)) for g, v in acc.items()}

    runs = os.path.join(root, "runs")
    n = 0
    for ds in RA.DATASETS:
        W = RA.World(paths[ds])
        other = RA.OTHER[ds]
        for i, sp in enumerate(TGT):
            act = RA.split_of(W.K, sp)["act"]
            names = [str(g) for g in W.cands[act]]
            src = {"tab_xs_one": (ds, [SRC[i]]), "tab_xs_pool": (ds, SRC),
                   "tab_xl_one": (other, [SRC[i]]), "tab_xl_pool": (other, SRC)}
            for m in METHODS:
                sds, sps = src[m]
                T = table(sds, sps)
                s = np.array([T.get(g, 0.0) for g in names])
                cov = np.array([g in T for g in names])
                for seed in SEEDS:
                    out = os.path.join(runs, f"{m}__{ds}__s{sp}__seed{seed}.json")
                    if os.path.exists(out) and not FORCE:
                        continue
                    rng = np.random.default_rng(70_000 + 1000 * seed + sp)
                    perm = rng.permutation(act.size)
                    order = perm[np.argsort(-s[perm], kind="stable")][:RA.B_DEPLOY]
                    rec = {"method": m, "dataset": ds, "split": sp, "seed": seed, "regime": "peek",
                           "chosen": [int(x) for x in act[order]], "own_reward": None,
                           "source_dataset": sds, "source_splits": sps,
                           "coverage_candidates": float(cov.mean()),
                           "coverage_chosen": float(cov[order].mean()),
                           "reconciled_sources": f"{rep_ok}/{rep_n}"}
                    with open(out + ".tmp", "w") as f:
                        json.dump([rec], f)
                    os.replace(out + ".tmp", out)
                    n += 1
                log(f"{ds} split {sp} {m:12s} from {sds.split('_')[1]} x{len(sps):2d}: "
                    f"scored {cov.mean():.0%} of candidates, {cov[order].mean():.0%} of the chosen 100")
    log(f"wrote {n} run records to {runs}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "deploy"])
    ap.add_argument("--art-dir", required=True)
    ap.add_argument("--task-index", type=int, default=0)
    a = ap.parse_args()
    root = os.path.join(a.art_dir, "rl_acquire")
    od = os.path.join(root, "tabxfer")
    os.makedirs(od, exist_ok=True)
    return train(a, root, od) if a.mode == "train" else deploy(a, root, od)


if __name__ == "__main__":
    sys.exit(main())
