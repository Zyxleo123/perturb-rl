#!/usr/bin/env python
"""Are the chosen sets better atlases, or only better at retrieval? (GAPS.md pre-registration,
2026-12-03, "are the sets better atlases, or only better at retrieval?")

Every acquisition result so far scores a chosen set by held-out retrieval MRR. This script
re-scores every chosen set already on disk by how well its GO-kNN predictor PREDICTS each
held-out gene's effect. No training; only saved sets are read.

  ccos  centred cosine cos(p_g - mu, y_g - mu), mu = mean effect of the split's
        non-held-out genes (candidates + aux), one vector per split   [primary]
  cos   raw cosine cos(p_g, y_g)
  mse   mean squared error over measured genes
  qcos  raw cosine to g's held-out-cell QUERIES, averaged over them: exactly the similarity
        MRR ranks by (rl_headroom.score's diagonal), so qcos vs mrr isolates absolute vs ranked
        (follow-up pre-registration D1, 2026-12-03)
Each row also keeps per-gene reciprocal ranks and centred cosines for the per-gene
diagnostic D2 (where does a method's MRR gain sit?).
p_g is built exactly as rl_acquire.Reporter builds it (GO-kNN, k = 10, chosen genes only),
y_g is the cached signature Y. Each is averaged over the split's held-out (report) genes.

Two modes:
  score   re-score every saved set of the requested split sets; append rows to
          <art>/rl_acquire/heldout_error/rows2_<set>.jsonl (resumable: done keys are
          skipped). GATE: each set's recomputed held-out MRR must equal the number on
          record (opt/summary_s*.json per run for sets B/C; rl_acquire/summary.json
          per-method means for dev) to 1e-9, else exit 1.
  report  paired split-level tests from the rows only -> report2_<set>.md, summary2_<set>.json

Usage: python -I heldout_error.py {score,report} --art-dir D [--sets "B C dev"]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # our own scripts/ only
import numpy as np  # noqa: E402

import rl_acquire as RA  # noqa: E402
import rl_headroom as RH  # noqa: E402

SETS = {"B": list(range(1804, 3205, 100)), "C": list(range(3304, 4705, 100)), "dev": [4, 104, 204]}
SHORT = {"replogle_k562_essential": "K562", "replogle_rpe1_essential": "RPE1"}
METRICS = ("mrr", "qcos", "ccos", "cos", "mse")
HIGHER = {"mrr": True, "qcos": True, "ccos": True, "cos": True, "mse": False}
VER = "2"   # rows2_/report2_/summary2_: the D1/D2 re-run; version-1 files are the first result
ORACLES = {"sa_best_oracle": ("sa", "sa_cold", "sa_hot"), "cem_best_oracle": ("cem", "cem_slow", "cem_fast"),
           "dv_best_oracle": ("dv_shapley", "dv_banzhaf", "dv_datamodels")}
# (reference, compared against). E1/E2 are the pre-registered claims; the rest are reported.
CLAIMS = {("pg_tab", "sa_best_oracle", "ccos"): "E1", ("pg_tab", "greedy_from_swap", "ccos"): "E2",
          ("pg_tab", "sa_best_oracle", "qcos"): "E1q", ("pg_tab", "greedy_from_swap", "qcos"): "E2q"}
DIAG = [("pg_tab", "greedy_from_swap"), ("ppo_xl_full", "greedy_from_swap")]   # D2 pairs
COMPARE = [("pg_tab", ["sa_best_oracle", "greedy_from_swap", "dv_best_oracle", "cem_best_oracle"]),
           ("ppo_xl_full", ["greedy_from_swap", "sa_best_oracle", "dv_best_oracle", "cem_best_oracle"]),
           ("ppo_blind", ["go_facility", "iterpert", "al_coreset", "al_bald", "al_badge"])]
N_RAND, RAND_SEED = 100, 9100
SKIP = {"scorer_check", "random", "done", "facility_path_check"}


def log(*a):
    print(*a, flush=True)


def load_sets(root, splits):
    """Every saved chosen set on these splits, from the same three places opt_report reads."""
    raw = []
    for ds in RA.DATASETS:
        for sp in splits:
            p = os.path.join(root, "baselines", f"{ds}__s{sp}.jsonl")
            if os.path.exists(p):
                for x in open(p):
                    if x.strip():
                        r = json.loads(x)
                        raw.append(dict(r, method=r["strategy"]))
    for p in sorted(glob.glob(os.path.join(root, "runs", "*.json"))):
        if not p.endswith(".error.json"):
            x = json.load(open(p))
            raw += x if isinstance(x, list) else [x]
    for p in sorted(glob.glob(os.path.join(root, "related", "runs", "*.json"))):
        x = json.load(open(p))
        raw += x if isinstance(x, list) else [x]
    raw += [dict(r, method="greedy_from_swap", chosen=r["greedy_chosen"]) for r in raw
            if r.get("method") == "greedy_swap" and r.get("greedy_chosen")]
    out = []
    for r in raw:
        if (r.get("method") in SKIP or not r.get("chosen") or r.get("smoke")
                or int(r.get("split", -1)) not in splits or r.get("dataset") not in RA.DATASETS):
            continue
        out.append({"method": r["method"], "dataset": r["dataset"], "split": int(r["split"]),
                    "seed": str(r.get("seed", 0)), "chosen": [int(g) for g in r["chosen"]]})
    return out


class Scorer:
    """Reporter's predictor plus prediction-error metrics on one split's held-out genes."""

    def __init__(self, W, dep):
        self.rep = RA.Reporter(W, dep["rep"], dep["act"])
        self.Yrep = W.Y[dep["rep"]].astype(np.float64)
        self.mu = W.Y[np.concatenate([dep["act"], dep["aux"]])].astype(np.float64).mean(0)
        self.Yc = RH.unit((self.Yrep - self.mu).astype(np.float32)).astype(np.float64)
        self.Yu = RH.unit(self.Yrep.astype(np.float32)).astype(np.float64)

    def predict(self, chosen):
        R = self.rep
        c = np.array([R.pos[g] for g in chosen])
        return RH.go_knn_predict(R.J[:, c], R.Yact[c], R.Yact[c].mean(0)).astype(np.float64)

    def errors(self, P):
        Pc = RH.unit((P - self.mu).astype(np.float32)).astype(np.float64)
        ccos = (Pc * self.Yc).sum(1)                     # 0 where p_g == mu (zero vector)
        cos = (RH.unit(P.astype(np.float32)).astype(np.float64) * self.Yu).sum(1)
        mse = ((P - self.Yrep) ** 2).mean(1)
        return ccos, cos, mse

    def per_gene_rank(self, P):
        """rl_headroom.score's tie-aware reciprocal rank and its diagonal similarity, per held-out
        gene (queries averaged within a gene), so their mean reproduces score()'s mrr exactly."""
        R = self.rep
        K = P.shape[0]
        raw = RH.unit(R.Q) @ RH.unit(P.astype(np.float32)).T
        S = np.round(raw, 6)
        t = S[np.arange(S.shape[0]), R.o]
        g = (S > t[:, None]).sum(1)
        e = (S == t[:, None]).sum(1) - 1
        H = RH.harmonic(K)
        rr_q = (H[g + e + 1] - H[g]) / (e + 1)
        cnt = np.bincount(R.o, minlength=K)
        rr = np.bincount(R.o, weights=rr_q, minlength=K) / np.maximum(cnt, 1)
        qc = np.bincount(R.o, weights=raw[np.arange(raw.shape[0]), R.o].astype(np.float64), minlength=K) / np.maximum(cnt, 1)
        return rr, qc, cnt > 0

    def __call__(self, chosen):
        P = self.predict(chosen)
        ccos, cos, mse = self.errors(P)
        rr, qc, m = self.per_gene_rank(P)
        return {"mrr": float(self.rep(chosen)["mrr"]), "mrr_pergene": float(rr[m].mean()),
                "qcos": float(qc[m].mean()), "ccos": float(ccos.mean()), "cos": float(cos.mean()),
                "mse": float(mse.mean()), "per_gene_ccos": [round(float(v), 5) for v in ccos],
                "per_gene_rr": [round(float(v), 6) for v in rr]}


def reconcile(root, tag, splits, rows):
    """Recomputed held-out MRR must equal the number on record. Returns (n_checked, max |diff|, bad)."""
    if tag in ("B", "C"):
        p = os.path.join(root, "opt", f"summary_s{splits[0]}-{splits[-1]}.json")
        rec = {(r["method"], r["dataset"], int(r["split"]), str(r["seed"])): float(r["mrr"])
               for r in json.load(open(p))["records"] if not r["method"].endswith("_oracle")}
        pairs = [(k, rec[k], r["mrr"]) for r in rows
                 for k in [(r["method"], r["dataset"], r["split"], r["seed"])] if k in rec]
    else:
        tab = json.load(open(os.path.join(root, "summary.json")))["table"]
        pairs = []
        for t in tab:
            xs = [r["mrr"] for r in rows if r["dataset"] == t["dataset"] and r["method"] == t["method"]]
            if xs and len(xs) == t["n"]:
                pairs.append(((t["method"], t["dataset"], "mean", ""), float(t["mrr_mean"]), float(np.mean(xs))))
    diffs = [abs(a - b) for _, a, b in pairs]
    bad = [(k, a, b) for k, a, b in pairs if abs(a - b) > 1e-9]
    return len(pairs), (max(diffs) if diffs else float("nan")), bad


def score(a):
    root = os.path.join(a.art_dir, "rl_acquire")
    od = os.path.join(root, "heldout_error")
    os.makedirs(od, exist_ok=True)
    check = json.load(open(os.path.join(root, "cache_check.json")))
    worlds = {}
    for tag in a.sets.split():
        splits = SETS[tag]
        out = os.path.join(od, f"rows{VER}_{tag}.jsonl")
        done = set()
        if os.path.exists(out):
            done = {(r["method"], r["dataset"], r["split"], r["seed"]) for r in map(json.loads, open(out))}
        sets = load_sets(root, splits)
        todo = [r for r in sets if (r["method"], r["dataset"], r["split"], r["seed"]) not in done]
        log(f"[{tag}] splits {splits[0]}..{splits[-1]}: {len(sets)} saved sets, {len(done)} rows on disk, "
            f"{len(todo)} to score")
        with open(out, "a") as f:
            for ds in RA.DATASETS:
                if ds not in worlds:
                    worlds[ds] = RA.World(check["datasets"][ds]["path"])
                W = worlds[ds]
                for sp in splits:
                    mine = [r for r in todo if r["dataset"] == ds and r["split"] == sp]
                    ref_keys = [("mean_predictor", ds, sp, "0")] + [("random", ds, sp, str(i)) for i in range(N_RAND)]
                    if not mine and all(k in done for k in ref_keys):
                        continue
                    dep = RA.split_of(W.K, sp)
                    S = Scorer(W, dep)
                    act = set(int(g) for g in dep["act"])
                    for r in mine:
                        if not set(r["chosen"]) <= act:
                            log(f"  skip {r['method']} {ds} s{sp} seed{r['seed']}: chosen genes outside the candidates")
                            continue
                        m = S(r["chosen"])
                        f.write(json.dumps({"set": tag, **{k: r[k] for k in ("method", "dataset", "split", "seed")},
                                            "n_chosen": len(r["chosen"]), **m}) + "\n")
                    # references: the mean predictor (p_g = mu) and the random x100 sets
                    if ("mean_predictor", ds, sp, "0") not in done:
                        ccos, cos, mse = S.errors(np.repeat(S.mu[None], S.Yrep.shape[0], 0))
                        f.write(json.dumps({"set": tag, "method": "mean_predictor", "dataset": ds, "split": sp,
                                            "seed": "0", "mrr": None, "ccos": float(ccos.mean()),
                                            "cos": float(cos.mean()), "mse": float(mse.mean())}) + "\n")
                    rng = np.random.default_rng(RAND_SEED + sp)
                    for i in range(N_RAND):
                        ch = [int(g) for g in rng.choice(dep["act"], RA.B_DEPLOY, replace=False)]
                        if ("random", ds, sp, str(i)) in done:
                            continue
                        m = S(ch)
                        m.pop("per_gene_ccos"), m.pop("per_gene_rr")
                        f.write(json.dumps({"set": tag, "method": "random", "dataset": ds, "split": sp,
                                            "seed": str(i), **m}) + "\n")
                    f.flush()
                    log(f"  {SHORT[ds]} s{sp}: {len(mine)} sets scored")
        rows = [r for r in map(json.loads, open(out)) if r["method"] not in ("random", "mean_predictor")]
        pg = [abs(r["mrr_pergene"] - r["mrr"]) for r in rows if r.get("mrr_pergene") is not None]
        log(f"[{tag}] per-gene reciprocal ranks vs score()'s mrr: max |diff| {max(pg):.2e} over {len(pg)} sets")
        if max(pg) > 1e-9:
            log(f"[{tag}] PER-GENE GATE FAILED: per-gene ranks do not average to the recorded MRR")
            return 1
        n, mx, bad = reconcile(root, tag, splits, rows)
        log(f"[{tag}] reconciliation: {n} held-out MRRs checked against the record, max |diff| {mx:.2e}")
        if n == 0:
            log(f"[{tag}] RECONCILIATION FAILED: nothing on record to check against")
            return 1
        if bad:
            for k, rec_v, new_v in bad[:20]:
                log(f"  MISMATCH {k}: on record {rec_v!r}, recomputed {new_v!r}")
            log(f"[{tag}] RECONCILIATION FAILED: {len(bad)} of {n} differ by more than 1e-9")
            return 1
    log("=== score done ===")
    return 0


def paired(recs, ds, ref, other, metric, splits):
    """Split-level paired difference, seeds averaged first; sign so that > 0 means ref is better."""
    from scipy import stats
    sgn = 1.0 if HIGHER[metric] else -1.0
    d = []
    for sp in splits:
        a_ = [x[metric] for x in recs if x["dataset"] == ds and x["method"] == ref and x["split"] == sp]
        b_ = [x[metric] for x in recs if x["dataset"] == ds and x["method"] == other and x["split"] == sp]
        if a_ and b_:
            d.append(sgn * (np.mean(a_) - np.mean(b_)))
    if len(d) < 2:
        return None
    d = np.asarray(d)
    p = float(stats.ttest_1samp(d, 0.0).pvalue) if d.std(ddof=1) > 0 else float("nan")
    wins = int((d > 0).sum())
    return {"n_splits": len(d), "mean_diff": float(d.mean()), "wins": wins, "p": p,
            "passes_bar": bool(p < 0.05 and d.mean() > 0 and wins >= int(np.ceil(0.8 * len(d)))),
            "split_diffs": [float(v) for v in d]}


def d2(recs, splits):
    """Where does the reference's MRR gain sit? Per held-out gene, reference minus greedy."""
    from scipy import stats
    out = []
    for ref, other in DIAG:
        for ds in RA.DATASETS:
            drr, dcc = [], []
            for sp in splits:
                arr = {}
                for m in (ref, other):
                    xs = [x for x in recs if x["dataset"] == ds and x["split"] == sp and x["method"] == m
                          and x.get("per_gene_rr")]
                    if xs:
                        arr[m] = (np.mean([x["per_gene_rr"] for x in xs], 0), np.mean([x["per_gene_ccos"] for x in xs], 0))
                if len(arr) == 2:
                    drr.append(arr[ref][0] - arr[other][0])
                    dcc.append(arr[ref][1] - arr[other][1])
            if not drr:
                continue
            drr, dcc = np.concatenate(drr), np.concatenate(dcc)
            k = max(1, int(round(0.1 * drr.size)))
            top = np.sort(drr)[::-1][:k].sum()
            share = float(top / drr.sum()) if drr.sum() > 0 else float("nan")
            neg = float((dcc < 0).mean())
            out.append({"ref": ref, "vs": other, "line": SHORT[ds], "n_genes": int(drr.size),
                        "sum_drr": float(drr.sum()), "top10_share": share, "frac_ccos_neg": neg,
                        "spearman": float(stats.spearmanr(drr, dcc)[0]),
                        "trade": bool(share >= 0.5 and neg > 0.5)})
    return out


def report(a):
    from scipy import stats
    od = os.path.join(a.art_dir, "rl_acquire", "heldout_error")
    for tag in a.sets.split():
        p = os.path.join(od, f"rows{VER}_{tag}.jsonl")
        if not os.path.exists(p):
            log(f"[{tag}] no rows at {p}: score mode never ran for this set; skipping")
            continue
        splits = SETS[tag]
        recs = list(map(json.loads, open(p)))
        # oracles: per (dataset, split, metric) the member with the best seed-mean ON THAT METRIC
        for om, members in ORACLES.items():
            for ds in RA.DATASETS:
                for sp in splits:
                    for metric in METRICS:
                        best = None
                        for m in members:
                            xs = [x for x in recs if x["dataset"] == ds and x["split"] == sp and x["method"] == m]
                            if not xs:
                                continue
                            v = np.mean([x[metric] for x in xs]) * (1 if HIGHER[metric] else -1)
                            if best is None or v > best[0]:
                                best = (v, xs)
                        if best:
                            recs += [{"method": om + "@" + metric, **{k: x[k] for k in ("dataset", "split", "seed")},
                                      metric: x[metric]} for x in best[1]]

        def pick(method, metric):    # an oracle row exists only for the metric it was chosen on
            return method + "@" + metric if method in ORACLES else method

        methods = sorted({x["method"] for x in recs if "@" not in x["method"]})
        table = []
        for ds in RA.DATASETS:
            for m in methods + list(ORACLES):
                row = {"dataset": ds, "method": m}
                for metric in METRICS:
                    xs = [x[metric] for x in recs if x["dataset"] == ds and x["method"] == pick(m, metric)
                          and x.get(metric) is not None]
                    row[metric] = float(np.median(xs) if m == "random" else np.mean(xs)) if xs else None
                    row["n"] = max(row.get("n", 0), len(xs))
                if row["n"]:
                    table.append(row)
        tests = []
        for ds in RA.DATASETS:
            for ref, others in COMPARE:
                for o in others:
                    for metric in METRICS:
                        sub = [dict(x, method=x["method"].split("@")[0]) for x in recs
                               if x["method"] in (ref, pick(o, metric)) and x.get(metric) is not None]
                        t = paired(sub, ds, ref, o, metric, splits)
                        if t:
                            tests.append({"dataset": ds, "ref": ref, "vs": o, "metric": metric,
                                          "claim": CLAIMS.get((ref, o, metric)) if tag in ("B", "C") else None, **t})
        # does held-out MRR rank runs the same way as centred cosine? (chosen sets only)
        rho = {}
        for ds in RA.DATASETS:
            xs = [x for x in recs if x["dataset"] == ds and x["method"] not in ("random", "mean_predictor")
                  and "@" not in x["method"] and x.get("mrr") is not None]
            if len(xs) > 2:
                rho[SHORT[ds]] = {"spearman": float(stats.spearmanr([x["mrr"] for x in xs], [x["ccos"] for x in xs])[0]),
                                  "n_runs": len(xs)}

        L = [f"# Held-out prediction error of the chosen sets, set {tag} (splits {splits[0]}..{splits[-1]})", "",
             "Every chosen set on disk, re-scored by how well its GO-kNN predictor predicts each held-out gene's "
             "effect. ccos = centred cosine (primary), cos = raw cosine, mse = mean squared error (lower is better). "
             "Oracles pick the best setting per split on the metric shown. random = median of 100 random sets.", "",
             "| method | " + " | ".join(f"{l_} {k}" for l_ in ("K562", "RPE1") for k in METRICS) + " |",
             "|---|" + "---:|" * (2 * len(METRICS))]
        for m in methods + list(ORACLES):
            cells = []
            for ds in RA.DATASETS:
                t = next((t for t in table if t["dataset"] == ds and t["method"] == m), None)
                cells += [("—" if not t or t[k] is None else f"{t[k]:.4f}" if k != "mse" else f"{t[k]:.5f}")
                          for k in METRICS]
            if any(c != "—" for c in cells):
                L.append(f"| {m} | " + " | ".join(cells) + " |")
        L += ["", "Paired by split (seeds averaged first), > 0 means the reference is better. "
              "Bar: two-sided p < 0.05 and >= 80% of splits won.", "",
              "| claim | reference | vs | metric | K562 | RPE1 |", "|---|---|---|---|---|---|"]
        for ref, others in COMPARE:
            for o in others:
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
        L += ["", "Rank correlation, held-out MRR vs centred cosine, across chosen sets: "
              + ", ".join(f"{k} rho {v['spearman']:+.2f} (n {v['n_runs']})" for k, v in rho.items())]
        diag = d2(recs, splits)
        L += ["", "D2: per held-out gene, reference minus greedy (seeds averaged, genes pooled over splits). "
              "Trade hypothesis: top-10% share of summed dRR >= 0.5 AND > half the genes lose centred cosine.", "",
              "| reference | line | genes | summed dRR | top-10% share | genes losing ccos | Spearman(dRR, dccos) | trade? |",
              "|---|---|---:|---:|---:|---:|---:|---|"]
        for d in diag:
            L.append(f"| {d['ref']} | {d['line']} | {d['n_genes']} | {d['sum_drr']:+.2f} | {d['top10_share']:.2f} | "
                     f"{d['frac_ccos_neg']:.2f} | {d['spearman']:+.2f} | {'yes' if d['trade'] else 'no'} |")
        # per-split, seed-averaged values per (line, method, metric) for the figure job
        per_split = {}
        for x in recs:
            if x["method"] in ("random", "mean_predictor"):
                continue
            for metric in METRICS:
                if x.get(metric) is None:
                    continue
                m = x["method"].split("@")[0] if x["method"].endswith("@" + metric) else x["method"]
                if "@" in m:
                    continue
                per_split.setdefault(SHORT[x["dataset"]], {}).setdefault(m, {}).setdefault(metric, {}) \
                    .setdefault(str(x["split"]), []).append(x[metric])
        per_split = {l_: {m: {k: {sp: float(np.mean(v)) for sp, v in by.items()} for k, by in mm.items()}
                          for m, mm in d_.items()} for l_, d_ in per_split.items()}
        with open(os.path.join(od, f"summary{VER}_{tag}.json"), "w") as f:
            json.dump({"set": tag, "splits": splits, "table": table, "tests": tests, "spearman": rho,
                       "d2": diag, "per_split": per_split}, f, indent=1)
        with open(os.path.join(od, f"report{VER}_{tag}.md"), "w") as f:
            f.write("\n".join(L) + "\n")
        log("\n".join(L) + "\n")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("score", "report"))
    ap.add_argument("--art-dir", required=True)
    ap.add_argument("--sets", default="B C dev")
    a = ap.parse_args()
    bad = [s for s in a.sets.split() if s not in SETS]
    if bad:
        log(f"unknown split set(s) {bad}; known: {sorted(SETS)}")
        return 2
    return score(a) if a.mode == "score" else report(a)


if __name__ == "__main__":
    sys.exit(main())
