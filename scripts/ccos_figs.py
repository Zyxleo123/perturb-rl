#!/usr/bin/env python
"""Slide/poster panel for the centred-objective experiment (GAPS.md pre-registration 2026-12-07),
from ccos_objective.py's summary_ccosobj_<set>.json only (no recomputation).

  ccos_obj_<metric>_<set>  per-split values; rows = RL / annealing oracle / greedy, each with the
                           centred reward and with the raw reward; dashed line = random sets
                           (median of 100 per split, averaged over splits); right columns = splits
                           (of 15) the centred-reward RL wins, bold red when it passes the bar
                           (p < .05 and >= 12/15).
for metric in ccos (centred cosine to each held-out effect) and cmrr (held-out MRR ranked by it).
Usage: python -I ccos_figs.py --art-dir D --fig-dir D [--sets "B C"]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # our own scripts/ only
import numpy as np  # noqa: E402

import poster_figs as PF  # noqa: E402

LINES = ("K562", "RPE1")
FULL = {"K562": "replogle_k562_essential", "RPE1": "replogle_rpe1_essential"}
ROWS = [("c_pg_tab", "RL, centred reward", "rl"),
        ("c_sa_best_oracle", "annealing, centred", "base"),
        ("c_greedy_from_swap", "greedy, centred", "base"),
        ("pg_tab", "RL, raw reward", "ref"),
        ("sa_best_oracle", "annealing, raw", "base"),
        ("greedy_from_swap", "greedy, raw", "base")]
LABEL = {"ccos": "centred cosine", "cmrr": "centred MRR"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--art-dir", required=True)
    ap.add_argument("--fig-dir", required=True)
    ap.add_argument("--sets", default="B C")
    a = ap.parse_args()
    PF._poster_style()
    od = os.path.join(a.art_dir, "rl_acquire", "heldout_error")
    for tag in a.sets.split():
        p = os.path.join(od, f"summary_ccosobj_{tag}.json")
        if not os.path.exists(p):
            raise SystemExit(f"[ccosfigs] missing {p} -- refusing to draw a partial figure")
        S = json.load(open(p))
        for metric in ("ccos", "cmrr"):
            rows = []
            for m, lab, kind in ROWS:
                v = {}
                for line in LINES:
                    by = S["per_split"].get(line, {}).get(m, {}).get(metric)
                    if not by:
                        raise SystemExit(f"[ccosfigs] no {metric} for {m} on {line} (set {tag})")
                    v[line] = np.array([by[str(sp)] for sp in S["splits"] if str(sp) in by])
                win = None
                if m != "c_pg_tab":
                    win = {}
                    for line in LINES:
                        t = next((t for t in S["tests"] if t["dataset"] == FULL[line] and t["ref"] == "c_pg_tab"
                                  and t["vs"] == m and t["metric"] == metric), None)
                        win[line] = (f"{t['wins']}", t["passes_bar"]) if t else ("—", False)
                rows.append({"label": lab, "kind": kind, "vals": v, "win": win})
            floor = {}
            for line in LINES:
                by = S["per_split"][line]["random"][metric]
                floor[line] = float(np.mean(list(by.values())))
            PF._leaderboard(rows, a.fig_dir, f"ccos_obj_{metric}_{tag}", 7.8,
                            "RL (centred)\nwins / 15 splits", "", floor=floor, xlabel=LABEL[metric])
    return 0


if __name__ == "__main__":
    sys.exit(main())
