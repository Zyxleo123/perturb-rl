#!/usr/bin/env python
"""Tables for closed-loop blind phenotype search (rl_search.py probe + rl_search_train.py runs).

Reads saved artifacts only. For each visibility setting (probe/, probe_v<N>/ with runs/,
runs_v<N>/) and dataset:
  1. the probe: every non-RL row's recall@30 and closure, mean over splits, and how much
     feedback is worth (best adaptive row minus best static row);
  2. each RL method against three references, split-level paired (seeds averaged first):
       oracle_same   the best non-RL row of THAT split at the RL run's number of rounds,
                     picked on the reported metric itself (optimistic for the baseline)
       oracle_any    the same at ANY number of rounds (up to fully sequential, R=30)
       knn_same      adaptive GO-kNN at the same rounds (the project's own predictor)
     bar for "beats": p < 0.05 AND >= 3/4 of splits (fixed in GAPS.md before held-out runs).

Usage: python search_report.py --art DIR [--splits "4 104 204"] [--metric recall30]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xf_report import paired, cell, verdict  # noqa: E402


def cfg_name(r):
    if r["method"] == "knn":
        return f"knn R{r['rounds']}"
    if r["method"] == "gp_ucb":
        return f"gp eta{r['eta']} b{r['beta']} R{r['rounds']}"
    if r["method"] in ("gp_ei", "gp_pi", "gp_ts"):
        return f"{r['method']} eta{r['eta']} R{r['rounds']}"
    if r["method"] == "hybrid":
        return f"hybrid lam{r['lam']} b{r['beta']} R{r['rounds']}"
    return r["method"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--art", required=True)
    ap.add_argument("--splits", default="")
    ap.add_argument("--metric", default="recall30")
    a = ap.parse_args()
    want = set(int(s) for s in a.splits.split()) if a.splits.strip() else None
    M = a.metric
    out = [f"# closed-loop blind phenotype search ({M})\n"]
    summary = {}
    for pdir in sorted(glob.glob(os.path.join(a.art, "probe*"))):
        tag = os.path.basename(pdir)
        if tag in ("probe_cos", "probe_raw"):
            continue
        mv = re.match(r"probe(?:_v(\d+))?$", tag)
        if not mv:
            continue
        nvis = mv.group(1)
        rdir = os.path.join(a.art, "runs" + (f"_v{nvis}" if nvis else ""))
        probes = defaultdict(dict)
        for f in glob.glob(os.path.join(pdir, "*.json")):
            d = json.load(open(f))
            if want and d["split"] not in want:
                continue
            probes[d["dataset"]][d["split"]] = d
        runs = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        for f in glob.glob(os.path.join(rdir, "*.json")):
            d = json.load(open(f))
            if d.get("smoke") or (want and d["split"] not in want):
                continue
            runs[d["dataset"]][(d["method"], d["rounds"])][d["split"]].append(d)
        out.append(f"\n## visible atlas: {'all aux' if nvis is None else f'pilot of {nvis} genes'}\n")
        for ds in sorted(probes):
            P = probes[ds]
            splits = sorted(P)
            ex = P[splits[0]]
            out.append(f"\n### {ds}  (splits {splits}; {ex['n_targets']} targets, {ex['n_cand']} candidates, "
                       f"{ex['n_visible']} visible, budget {ex['budget']}, hits = top {ex['k_hit']})\n")
            # probe table: mean over splits per config
            cfgs = defaultdict(list)
            for s in splits:
                for r in P[s]["rows"]:
                    cfgs[cfg_name(r)].append(r[M])
            rnd = np.mean(cfgs.pop("random"))
            ranked = sorted(cfgs.items(), key=lambda kv: -np.mean(kv[1]))
            static = max(np.mean(v) for k, v in cfgs.items() if k.endswith(" R1"))
            adapt = max(np.mean(v) for k, v in cfgs.items() if not k.endswith(" R1"))
            out.append(f"random {rnd:.4f}; best static {static:.4f}; best adaptive {adapt:.4f} "
                       f"(feedback worth {adapt - static:+.4f}); top 5 configs (mean over splits):\n")
            for k, v in ranked[:5]:
                out.append(f"- {k}: {np.mean(v):.4f}")
            knn = {k: np.mean(v) for k, v in cfgs.items() if k.startswith("knn")}
            out.append("- knn by rounds: " + ", ".join(f"{k.split()[1]} {v:.4f}" for k, v in sorted(knn.items(), key=lambda kv: int(kv[0].split('R')[1]))))
            out.append("")
            summary.setdefault(tag, {})[ds] = {"random": rnd, "best_static": static, "best_adaptive": adapt,
                                               "ranked": [(k, float(np.mean(v))) for k, v in ranked[:10]]}
            if not runs.get(ds):
                out.append("(no RL runs yet)\n")
                continue
            out.append("| method | rounds | n splits x seeds | mean | vs oracle same R | vs oracle any R | vs knn same R | vs source-tuned hand rule | verdict vs oracle same R |")
            out.append("|---|---:|---:|---:|---|---|---|---|---|")
            for (meth, R), bysplit in sorted(runs[ds].items()):
                ss = [s for s in splits if s in bysplit]
                for which in ("best", "last"):
                    rl, o_same, o_any, k_same, n = [], [], [], [], 0
                    for s in ss:
                        vals = [x[M] if which == "best" else x["last"][M] for x in bysplit[s]]
                        n += len(vals)
                        rl.append(np.mean(vals))
                        rows = [r for r in P[s]["rows"] if r["method"] != "random"]
                        o_same.append(max(r[M] for r in rows if r["rounds"] == R))
                        o_any.append(max(r[M] for r in rows))
                        k_same.append([r[M] for r in rows if r["method"] == "knn" and r["rounds"] == R][0])
                    src = [np.mean([x["src_tuned"][M] for x in bysplit[s]]) for s in ss]
                    c4 = paired(rl, src)
                    c1, c2, c3 = paired(rl, o_same), paired(rl, o_any), paired(rl, k_same)
                    nm = meth + (" [last iterate]" if which == "last" else "")
                    out.append(f"| {nm} | {R} | {len(ss)}x{n // max(len(ss), 1)} | {np.mean(rl):.4f} | {cell(c1)} | "
                               f"{cell(c2)} | {cell(c3)} | {cell(c4)} | {verdict(c1)} |")
                    summary[tag][ds].setdefault("rl", {})[nm] = {"rounds": R, "mean": float(np.mean(rl)),
                                                                "vs_oracle_same": c1, "vs_oracle_any": c2,
                                                                "vs_knn_same": c3, "vs_src_tuned": c4}
            out.append("")
    txt = "\n".join(out)
    print(txt)
    with open(os.path.join(a.art, f"report_{M}.md"), "w") as f:
        f.write(txt + "\n")
    with open(os.path.join(a.art, f"summary_{M}.json"), "w") as f:
        json.dump(summary, f, indent=1, default=float)


if __name__ == "__main__":
    main()
