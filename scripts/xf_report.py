#!/usr/bin/env python
"""Tables for rl_xfeat.py from saved artifacts only (probe rows + run files).

Statistics are per SPLIT (seeds averaged first), paired against a reference on the same
split: mean difference, splits won, two-sided p of a split-level paired t. The bar for
"beats" is fixed in GAPS.md before the held-out set runs: p < 0.05 AND >= 3/4 of splits.

References (all from the probe file of the same split):
  best_floor   the strongest of the three static GO facility views ON THE REPORT GENES
               (the optimistic floor every blind method in GAPS.md had to clear)
  go_facility  plain GO Jaccard facility location
and the no-S ablation run with identical code (xf_ppo_noS).

Usage: python xf_report.py --art DIR [--splits "4 104 204"] [--tag dev]
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
from collections import defaultdict

import numpy as np


def tdist_p(t, df):
    """Two-sided p of Student's t, via the regularised incomplete beta (no scipy needed)."""
    x = df / (df + t * t)
    return float(betainc(df / 2.0, 0.5, x))


def betainc(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(math.log(x) * a + math.log(1 - x) * b + lbeta)
    if x < (a + 1) / (a + b + 2):
        return front * _cf(a, b, x) / a
    return 1 - math.exp(math.log(1 - x) * b + math.log(x) * a + lbeta) * _cf(b, a, 1 - x) / b


def _cf(a, b, x, it=300, eps=1e-14):
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, it):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d
        d = 1 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1 + aa / c if abs(1 + aa / c) > 1e-300 else 1e-300
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d
        d = 1 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1 + aa / c if abs(1 + aa / c) > 1e-300 else 1e-300
        de = d * c
        h *= de
        if abs(de - 1) < eps:
            break
    return h


def paired(a, b):
    d = np.asarray(a) - np.asarray(b)
    n = d.size
    if n < 2:
        return {"mean": float(d.mean()) if n else None, "wins": int((d > 0).sum()), "n": n, "p": None}
    sd = d.std(ddof=1)
    t = d.mean() / (sd / math.sqrt(n)) if sd > 0 else float("inf") * np.sign(d.mean())
    p = tdist_p(t, n - 1) if np.isfinite(t) else 0.0
    return {"mean": float(d.mean()), "wins": int((d > 0).sum()), "n": n, "t": float(t), "p": p}


def cell(r):
    if r["mean"] is None:
        return "-"
    p = "-" if r["p"] is None else f"{r['p']:.2g}"
    return f"{r['mean']:+.4f} ({r['wins']}/{r['n']}, p {p})"


def verdict(r):
    if r["p"] is None:
        return "n/a"
    return "BEATS" if (r["p"] < 0.05 and r["mean"] > 0 and r["wins"] >= 0.75 * r["n"]) else "no"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--art", required=True)
    ap.add_argument("--splits", default="")
    ap.add_argument("--tag", default="all")
    a = ap.parse_args()
    want = set(int(s) for s in a.splits.split()) if a.splits.strip() else None
    probe = {}
    for f in glob.glob(os.path.join(a.art, "probe", "*.jsonl")):
        rows = [json.loads(x) for x in open(f) if x.strip()]
        if not rows or rows[-1]["strategy"] != "done":
            continue
        ds, sp = rows[0]["dataset"], rows[0]["split"]
        if want and sp not in want:
            continue
        probe[(ds, sp)] = {r["strategy"]: r for r in rows if r["strategy"] not in ("zeroshot_peek_T", "zeroshot_peek_S")}
        probe[(ds, sp)]["_zs"] = [r for r in rows if r["strategy"].startswith("zeroshot_peek")]
    runs = defaultdict(lambda: defaultdict(list))      # (ds, method) -> split -> [values]
    lastit = defaultdict(lambda: defaultdict(list))
    for f in glob.glob(os.path.join(a.art, "runs", "*.json")):
        for r in json.load(open(f)):
            if "error" in r or r.get("smoke"):
                continue
            if want and r["split"] not in want:
                continue
            runs[(r["dataset"], r["method"])][r["split"]].append(r["rep_mrr"])
            lastit[(r["dataset"], r["method"])][r["split"]].append(r["last_rep_mrr"])
    out = {"tag": a.tag, "datasets": {}}
    lines = [f"# rl_xfeat report ({a.tag})", ""]
    for ds in sorted({k[0] for k in probe}):
        sps = sorted(sp for (d, sp) in probe if d == ds)
        P = {sp: probe[(ds, sp)] for sp in sps}
        rnd = {sp: P[sp]["random"]["rep_mrr"] for sp in sps}
        fac = {sp: P[sp]["go_facility"]["rep_mrr"] for sp in sps}
        best = {sp: max(P[sp][k]["rep_mrr"] for k in ("go_facility", "go_facility_idf", "go_facility_emb")) for sp in sps}
        D = {"splits": sps, "random": rnd, "go_facility": fac, "best_floor": best, "methods": {}}
        ft = [P[sp]["feature_transfer"] for sp in sps]
        D["feature_transfer"] = {k: float(np.mean([f[k] for f in ft])) for k in ft[0] if k.startswith("spearman")}
        lines += [f"## {ds}", "", f"splits {sps}; source {P[sps[0]]['ctx']['source']}, "
                  f"candidates covered {np.mean([P[sp]['ctx']['act_covered'] for sp in sps]):.0f} of 437", "",
                  "per-gene transfer of peek features, Spearman T vs S (mean over splits): " +
                  ", ".join(f"{k[9:]} {v:+.2f}" for k, v in D["feature_transfer"].items()), "",
                  f"x random: GO facility {np.mean([fac[s] / rnd[s] for s in sps]):.3f}, "
                  f"best floor {np.mean([best[s] / rnd[s] for s in sps]):.3f}", ""]
        # zero-shot rows
        zs = defaultdict(lambda: defaultdict(list))
        for sp in sps:
            for r in P[sp]["_zs"]:
                zs[r["strategy"]][sp].append(r["rep_mrr"])
        meth = {}
        for k, v in zs.items():
            meth[k] = v
        for (d, m), v in runs.items():
            if d == ds:
                meth[m] = v
                meth[m + " [last iterate]"] = lastit[(d, m)]
        lines += ["| method | x random | n runs | vs best floor | vs GO facility | vs xf_ppo_noS | verdict vs best floor |",
                  "|---|---:|---:|---|---|---|---|"]
        for m in sorted(meth):
            v = meth[m]
            sp_ok = [s for s in sps if v.get(s)]
            if not sp_ok:
                continue
            mv = [float(np.mean(v[s])) for s in sp_ok]
            r_b = paired(mv, [best[s] for s in sp_ok])
            r_f = paired(mv, [fac[s] for s in sp_ok])
            noS = runs.get((ds, "xf_ppo_noS"), {})
            sp_n = [s for s in sp_ok if noS.get(s)]
            r_n = paired([float(np.mean(v[s])) for s in sp_n], [float(np.mean(noS[s])) for s in sp_n]) \
                if m.startswith("xf_ppo") and not m.startswith("xf_ppo_noS") and sp_n else {"mean": None}
            ratio = float(np.mean([np.mean(v[s]) / rnd[s] for s in sp_ok]))
            D["methods"][m] = {"x_random": ratio, "n_runs": int(sum(len(v[s]) for s in sp_ok)),
                               "vs_best_floor": r_b, "vs_go_facility": r_f, "vs_noS": r_n,
                               "per_split": {str(s): float(np.mean(v[s])) for s in sp_ok}}
            lines.append(f"| {m} | {ratio:.3f} | {D['methods'][m]['n_runs']} | {cell(r_b)} | {cell(r_f)} | "
                         f"{cell(r_n)} | {verdict(r_b)} |")
        lines.append("")
        out["datasets"][ds] = D
    sfx = "" if a.tag == "all" else f"_{a.tag}"
    with open(os.path.join(a.art, f"report{sfx}.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(a.art, f"summary{sfx}.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
