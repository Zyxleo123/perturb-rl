#!/usr/bin/env python
"""Optimise the centred objective, score on the centred metric (GAPS.md pre-registration
2026-12-07, "train on centred-cosine MRR").

The sets in rl_acquire_ccos/runs were chosen with every reward ranking by the CENTRED cosine
cos(q - mu, p - mu) (rl_acquire.py, PJ_RLA_CCOS=1; mu = mean signature of the split's
non-held-out genes, the same mu as heldout_error's ccos). This script scores them, and the
raw-objective sets of the same methods on the same splits, with heldout_error's own Scorer,
so every metric is the measurement of the 2026-12-03 result. Added metric:
  cmrr  held-out MRR ranked by centred cosine (the new objective, on held-out genes)
Method names: c_<method> = chosen under the centred objective; <method> = raw objective.

  score   rows to <art>/rl_acquire/heldout_error/rows_ccosobj_<set>.jsonl (resumable). GATES, exit 1
          on any failure (a bug, not a result):
            (G1 is its own mode, `g1`, run in the training python -- see g1())
            G2  each raw-objective set's raw MRR equals opt/summary_s*.json (as heldout_error)
            G3  every ccos also in rows2_<set>.jsonl (raw sets, the 100 random sets) is equal
  report  paired split-level tests -> report_ccosobj_<set>.md, summary_ccosobj_<set>.json

  g1      G1: each c_* set's centred MRR, recomputed from the raw cache by an independent path,
          equals the run's recorded report MRR (|d| <= 1e-9). Run with PJ_PY_TORCH.

Usage: python -I ccos_objective.py {g1,score,report} --art-dir D [--sets "B C"]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # our own scripts/ only
import numpy as np  # noqa: E402

import heldout_error as HE  # noqa: E402
import rl_acquire as RA  # noqa: E402
import rl_headroom as RH  # noqa: E402

METHODS = ("pg_tab", "sa", "sa_cold", "sa_hot", "greedy_swap", "greedy_from_swap")
METRICS = ("cmrr", "ccos", "mrr", "qcos", "cos", "mse")
HE.HIGHER["cmrr"] = True
ORACLES = {"sa_best_oracle": ("sa", "sa_cold", "sa_hot"), "c_sa_best_oracle": ("c_sa", "c_sa_cold", "c_sa_hot")}
# (reference, compared against, metric) -> claim label. E1c/E2c are pre-registered; the rest reported.
CLAIMS = {("c_pg_tab", "c_sa_best_oracle", "ccos"): "E1c", ("c_pg_tab", "c_greedy_from_swap", "ccos"): "E2c"}
COMPARE = [("c_pg_tab", "c_sa_best_oracle"), ("c_pg_tab", "c_greedy_from_swap"),
           ("c_pg_tab", "pg_tab"), ("c_greedy_from_swap", "greedy_from_swap"),
           ("c_sa_best_oracle", "sa_best_oracle"), ("c_pg_tab", "greedy_from_swap"), ("c_pg_tab", "sa_best_oracle")]
TOL = 1e-9
log = HE.log


class CentredMRR:
    """Held-out MRR ranked by cos(q - mu, p - mu), from the RAW cache: the prediction is built on
    signatures centred here (float64 subtract, float32 store, as World.centred does), then scored
    by rl_headroom.score. Shares no code with World.centred or RewardSet."""

    def __init__(self, W, dep, mu):
        rep, act = dep["rep"], dep["act"]
        m = np.isin(W.owner, rep)
        remap = {int(o): i for i, o in enumerate(rep)}
        self.o = np.array([remap[int(x)] for x in W.owner[m]])
        self.Qc = (W.Q[m].astype(np.float64) - mu).astype(np.float32)
        self.pos = {int(g): i for i, g in enumerate(act)}
        self.Yc = (W.Y[act].astype(np.float64) - mu).astype(np.float32)
        self.J = RH.jaccard(W.F[rep], W.F[act])

    def __call__(self, chosen):
        c = np.array([self.pos[int(g)] for g in chosen])
        Yc = self.Yc[c]
        P = RH.go_knn_predict(self.J[:, c], Yc, Yc.mean(0))
        return float(RH.score(P, self.Qc, self.o)["mrr"])


def load_ccos_runs(root, splits):
    out = []
    for p in sorted(glob.glob(os.path.join(root, "runs", "*.json"))):
        if p.endswith(".error.json"):
            continue
        for r in json.load(open(p)):
            if r.get("smoke") or int(r["split"]) not in splits or r.get("objective") != "centred_mrr":
                continue
            base = {"dataset": r["dataset"], "split": int(r["split"]), "seed": str(r["seed"])}
            out.append(dict(base, method="c_" + r["method"], chosen=[int(g) for g in r["chosen"]],
                            rec=float(r["rep_mrr"])))
            if r.get("greedy_chosen"):
                out.append(dict(base, method="c_greedy_from_swap", chosen=[int(g) for g in r["greedy_chosen"]],
                                rec=float(r["greedy_rep"]["mrr"])))
    return out


def score(a):
    root = os.path.join(a.art_dir, "rl_acquire")
    croot = os.path.join(a.art_dir, "rl_acquire_ccos")
    od = os.path.join(root, "heldout_error")
    os.makedirs(od, exist_ok=True)
    check = json.load(open(os.path.join(root, "cache_check.json")))
    worlds = {}
    for tag in a.sets.split():
        splits = HE.SETS[tag][: a.n_splits or None]
        out = os.path.join(od, f"rows_ccosobj_{tag}.jsonl")
        key = lambda r: (r["method"], r["dataset"], r["split"], r["seed"])  # noqa: E731
        done = {key(r) for r in map(json.loads, open(out))} if os.path.exists(out) else set()
        csets = load_ccos_runs(croot, splits)
        rsets = [dict(r, rec=None) for r in HE.load_sets(root, splits) if r["method"] in METHODS]
        todo = [r for r in csets + rsets if key(r) not in done]
        log(f"[{tag}] {len(csets)} centred-objective sets, {len(rsets)} raw-objective sets, "
            f"{len(done)} rows on disk, {len(todo)} to score")
        fast_gap = []
        with open(out, "a") as f:
            for ds in RA.DATASETS:
                if ds not in worlds:
                    worlds[ds] = RA.World(check["datasets"][ds]["path"])
                W = worlds[ds]
                for sp in splits:
                    mine = [r for r in todo if r["dataset"] == ds and r["split"] == sp]
                    rkeys = [("random", ds, sp, str(i)) for i in range(HE.N_RAND)]
                    if not mine and all(k in done for k in rkeys):
                        continue
                    dep = RA.split_of(W.K, sp)
                    S = HE.Scorer(W, dep)
                    mu = S.mu
                    cm = CentredMRR(W, dep, mu)
                    rs_c = None
                    for r in mine:
                        m = S(r["chosen"])
                        m["cmrr"] = cm(r["chosen"])
                        if r["method"] == "c_pg_tab":   # training-reward path on the centred world, diagnostic
                            if rs_c is None:
                                rs_c = RA.RewardSet(W.centred(mu), dep["rep"])
                            fast_gap.append(abs(rs_c.mrr(np.array(r["chosen"])) - m["cmrr"]))
                        f.write(json.dumps({"set": tag, **{k: r[k] for k in ("method", "dataset", "split", "seed")},
                                            "objective": "centred_mrr" if r["method"].startswith("c_") else "mrr",
                                            "mrr_on_record": r["rec"], **m}) + "\n")
                    rng = np.random.default_rng(HE.RAND_SEED + sp)      # heldout_error's own random draws
                    for i in range(HE.N_RAND):
                        ch = [int(g) for g in rng.choice(dep["act"], RA.B_DEPLOY, replace=False)]
                        if ("random", ds, sp, str(i)) in done:
                            continue
                        m = S(ch)
                        m.pop("per_gene_ccos"), m.pop("per_gene_rr")
                        m["cmrr"] = cm(ch)
                        f.write(json.dumps({"set": tag, "method": "random", "dataset": ds, "split": sp,
                                            "seed": str(i), **m}) + "\n")
                    f.flush()
                    log(f"  {HE.SHORT[ds]} s{sp}: {len(mine)} sets scored")
        rows = list(map(json.loads, open(out)))
        if fast_gap:
            log(f"[{tag}] diagnostic: training reward (RewardSet, centred world) vs cmrr on c_pg_tab sets: "
                f"max |diff| {max(fast_gap):.2e} over {len(fast_gap)}")
        # G2
        n2, mx2, bad2 = HE.reconcile(root, tag, HE.SETS[tag], [r for r in rows if r.get("objective") == "mrr"])
        log(f"[{tag}] G2 raw MRR vs opt summary: {n2} sets, max |diff| {mx2:.2e}")
        # G3
        p2 = os.path.join(od, f"rows{HE.VER}_{tag}.jsonl")
        old = {key(r): r["ccos"] for r in map(json.loads, open(p2))} if os.path.exists(p2) else {}
        g3 = [(key(r), old[key(r)], r["ccos"]) for r in rows if key(r) in old]
        bad3 = [x for x in g3 if abs(x[1] - x[2]) > TOL]
        log(f"[{tag}] G3 ccos vs rows{HE.VER}_{tag}: {len(g3)} sets, max |diff| "
            f"{max([abs(x[1] - x[2]) for x in g3], default=float('nan')):.2e}")
        fail = False
        for name, bad, n in (("G2", bad2, n2), ("G3", bad3, len(g3))):
            if n == 0:
                log(f"[{tag}] {name} FAILED: nothing to check")
                fail = True
            for k, x, y in bad[:20]:
                log(f"  {name} MISMATCH {k}: {x!r} vs {y!r}")
            if bad:
                log(f"[{tag}] {name} FAILED: {len(bad)} of {n} differ by more than {TOL}")
                fail = True
        if fast_gap and max(fast_gap) > 1e-3:
            log(f"[{tag}] FAILED: the training reward does not compute centred MRR")
            fail = True
        if fail:
            return 1
    log("=== score done ===")
    return 0


def g1(a):
    """G1, run in the TRAINING python (PJ_PY_TORCH): kNN tie-breaking in argpartition differs across
    numpy versions, so a record is reproducible only in the env that wrote it. Every reported metric
    is computed by `score` in the analysis python instead, as for all raw-objective sets."""
    root = os.path.join(a.art_dir, "rl_acquire")
    croot = os.path.join(a.art_dir, "rl_acquire_ccos")
    check = json.load(open(os.path.join(root, "cache_check.json")))
    log(f"G1 in numpy {np.__version__}")
    for tag in a.sets.split():
        splits = HE.SETS[tag][: a.n_splits or None]
        runs = load_ccos_runs(croot, splits)
        diffs, bad = [], []
        for ds in RA.DATASETS:
            W = RA.World(check["datasets"][ds]["path"])
            for sp in splits:
                mine = [r for r in runs if r["dataset"] == ds and r["split"] == sp]
                if not mine:
                    continue
                dep = RA.split_of(W.K, sp)
                mu = W.Y[np.concatenate([dep["act"], dep["aux"]])].astype(np.float64).mean(0)
                cm = CentredMRR(W, dep, mu)
                for r in mine:
                    d = abs(cm(r["chosen"]) - r["rec"])
                    diffs.append(d)
                    if d > TOL:
                        bad.append((r["method"], ds, sp, r["seed"], d))
        log(f"[{tag}] G1 centred MRR recomputed from the raw cache vs each run's record: {len(diffs)} sets, "
            f"max |diff| {max(diffs, default=float('nan')):.2e}")
        for b_ in bad[:20]:
            log(f"  G1 MISMATCH {b_}")
        if not diffs or bad:
            log(f"[{tag}] G1 FAILED ({len(bad)} mismatches of {len(diffs)})")
            return 1
    return 0


def report(a):
    od = os.path.join(a.art_dir, "rl_acquire", "heldout_error")
    for tag in a.sets.split():
        p = os.path.join(od, f"rows_ccosobj_{tag}.jsonl")
        if not os.path.exists(p):
            log(f"[{tag}] no rows at {p}: score mode never ran for this set; skipping")
            continue
        splits = HE.SETS[tag]
        recs = list(map(json.loads, open(p)))
        n_c = {ds: len({(r["split"], r["seed"]) for r in recs if r["dataset"] == ds and r["method"] == "c_pg_tab"})
               for ds in RA.DATASETS}
        for om, members in ORACLES.items():      # best member per split ON THE METRIC SHOWN
            for ds in RA.DATASETS:
                for sp in splits:
                    for metric in METRICS:
                        best = None
                        for m in members:
                            xs = [x for x in recs if x["dataset"] == ds and x["split"] == sp and x["method"] == m]
                            if xs:
                                v = np.mean([x[metric] for x in xs]) * (1 if HE.HIGHER[metric] else -1)
                                if best is None or v > best[0]:
                                    best = (v, xs)
                        if best:
                            recs += [{"method": om + "@" + metric, **{k: x[k] for k in ("dataset", "split", "seed")},
                                      metric: x[metric]} for x in best[1]]

        def pick(m, metric):
            return m + "@" + metric if m in ORACLES else m

        order = ["random", "greedy_from_swap", "c_greedy_from_swap", "greedy_swap", "c_greedy_swap",
                 "sa_best_oracle", "c_sa_best_oracle", "pg_tab", "c_pg_tab"]
        table = []
        for ds in RA.DATASETS:
            for m in order:
                row = {"dataset": ds, "method": m, "n": 0}
                for metric in METRICS:
                    xs = [x[metric] for x in recs if x["dataset"] == ds and x["method"] == pick(m, metric)
                          and x.get(metric) is not None]
                    row[metric] = float(np.median(xs) if m == "random" else np.mean(xs)) if xs else None
                    row["n"] = max(row["n"], len(xs))
                if row["n"]:
                    table.append(row)
        tests = []
        for ds in RA.DATASETS:
            for ref, o in COMPARE:
                for metric in METRICS:
                    sub = [dict(x, method=x["method"].split("@")[0]) for x in recs
                           if x["method"] in (pick(ref, metric), pick(o, metric)) and x.get(metric) is not None]
                    t = HE.paired(sub, ds, ref, o, metric, splits)
                    if t:
                        tests.append({"dataset": ds, "ref": ref, "vs": o, "metric": metric,
                                      "claim": CLAIMS.get((ref, o, metric)), **t})
        L = [f"# Centred-cosine objective, set {tag} (splits {splits[0]}..{splits[-1]})", "",
             "c_<method>: chosen with the reward ranking by centred cosine cos(q - mu, p - mu). "
             "<method>: the raw-objective sets already on disk. cmrr = held-out MRR ranked by centred cosine; "
             "ccos = centred cosine to each held-out gene's effect (the 2026-12-03 primary metric). "
             "Oracles pick the best annealing schedule per split on the metric shown. random = median of 100. "
             f"c_pg_tab runs: K562 {n_c[RA.DATASETS[0]]}, RPE1 {n_c[RA.DATASETS[1]]} (15 splits x 3 seeds = 45 expected).", "",
             "| method | " + " | ".join(f"{l_} {k}" for l_ in ("K562", "RPE1") for k in METRICS) + " |",
             "|---|" + "---:|" * (2 * len(METRICS))]
        for m in order:
            cells = []
            for ds in RA.DATASETS:
                t = next((t for t in table if t["dataset"] == ds and t["method"] == m), None)
                cells += [("—" if not t or t[k] is None else f"{t[k]:.4f}" if k != "mse" else f"{t[k]:.5f}")
                          for k in METRICS]
            if any(c != "—" for c in cells):
                L.append(f"| {m} | " + " | ".join(cells) + " |")
        L += ["", "Paired by split (seeds averaged first), > 0 means the reference is better. "
              "Bar: two-sided p < 0.05 and >= 80% of splits won (12/15).", "",
              "| claim | reference | vs | metric | K562 | RPE1 |", "|---|---|---|---|---|---|"]
        for ref, o in COMPARE:
            for metric in METRICS:
                cells, claim = [], ""
                for ds in RA.DATASETS:
                    t = next((t for t in tests if t["dataset"] == ds and t["ref"] == ref and t["vs"] == o
                              and t["metric"] == metric), None)
                    if t and t["claim"]:
                        claim = t["claim"]
                    cells.append(f"{t['mean_diff']:+.4f} ({t['wins']}/{t['n_splits']}, p {t['p']:.2g})"
                                 + (" ✓" if t["passes_bar"] else " ✗") if t else "—")
                if any(c != "—" for c in cells):
                    L.append(f"| {claim} | {ref} | {o} | {metric} | " + " | ".join(cells) + " |")
        # per-split values for the figure job: seed mean per (line, method, metric); random = median of
        # the 100 draws; oracles on the metric they were picked on
        per_split = {}
        for ds in RA.DATASETS:
            for m in order:
                for metric in METRICS:
                    for sp in splits:
                        xs = [x[metric] for x in recs if x["dataset"] == ds and x["split"] == sp
                              and x["method"] == pick(m, metric) and x.get(metric) is not None]
                        if xs:
                            per_split.setdefault(HE.SHORT[ds], {}).setdefault(m, {}).setdefault(metric, {})[str(sp)] = \
                                float(np.median(xs) if m == "random" else np.mean(xs))
        with open(os.path.join(od, f"summary_ccosobj_{tag}.json"), "w") as f:
            json.dump({"set": tag, "splits": splits, "table": table, "tests": tests, "n_c_pg_tab": n_c,
                       "per_split": per_split}, f, indent=1)
        with open(os.path.join(od, f"report_ccosobj_{tag}.md"), "w") as f:
            f.write("\n".join(L) + "\n")
        log("\n".join(L) + "\n")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("g1", "score", "report"))
    ap.add_argument("--art-dir", required=True)
    ap.add_argument("--sets", default="B C")
    ap.add_argument("--n-splits", type=int, default=0, help="first n splits of each set only (code-path test)")
    a = ap.parse_args()
    bad = [s for s in a.sets.split() if s not in ("B", "C")]
    if bad:
        log(f"unknown split set(s) {bad}; this experiment runs on B and C only")
        return 2
    return {"g1": g1, "score": score, "report": report}[a.mode](a)


if __name__ == "__main__":
    sys.exit(main())
