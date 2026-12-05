#!/usr/bin/env python
"""Poster panels 4 and 6 redrawn on held-out cosine instead of held-out MRR, from
heldout_error.py's summary2_<set>.json only (GAPS.md follow-up pre-registration D1, 2026-12-03).

  poster_fig2_<metric>  per-split values on set B, same rows and layout as poster_fig2_heldout;
                        win columns = splits (of 15) the per-split policy wins, red when the
                        comparison passes the bar (p < .05 and >= 12/15)
  poster_fig5_<metric>  blind methods on the dev splits, same rows and layout as poster_fig5_blind;
                        win columns = splits (of 3) blind PPO wins, red when all 3
for metric in qcos (cosine to the held-out-cell queries, MRR's own similarity) and cos (cosine to
the effect over all cells). Oracles were chosen per split on the metric drawn.
  poster_fig_supp_strip  poster panel 5a's held-out gene (story/peekcase_<ds>: the gene where the
                        transfer policy gains most over annealing, so a selected case): its measured
                        effect and both atlases' GO-kNN predictions on the 30 genes it changes most,
                        each row scaled to its own largest |value|.
Usage: python -I heldout_figs.py --art-dir D --fig-dir D
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # our own scripts/ only
import numpy as np  # noqa: E402

import poster_figs as PF  # noqa: E402

LABEL = {"qcos": "held-out cosine", "cos": "held-out cosine"}
TRUTH = {"qcos": "to held-out cells", "cos": "to effect over all cells"}
LINES = ("K562", "RPE1")
FULL = {"K562": "replogle_k562_essential", "RPE1": "replogle_rpe1_essential"}
BLIND = [("ppo_peek", "RL, peek (ref.)", "ref"), ("ppo_blind", "RL, blind", "rl"),
         ("go_facility", "facility location", "base"), ("iterpert", "IterPert", "base"),
         ("al_coreset", "Core-Set", "base"), ("al_bald", "BALD", "base"), ("al_badge", "BADGE", "base")]


def load(od, tag):
    p = os.path.join(od, f"summary2_{tag}.json")
    if not os.path.exists(p):
        raise SystemExit(f"[hefigs] missing {p} -- refusing to draw a partial figure")
    return json.load(open(p))


def vals(S, line, m, metric):
    by = S["per_split"].get(line, {}).get(m, {}).get(metric)
    if not by:
        raise SystemExit(f"[hefigs] no {metric} values for {m} on {line} (set {S['set']})")
    return np.array([by[str(sp)] for sp in S["splits"] if str(sp) in by])


def test(S, line, ref, vs, metric):
    t = next((t for t in S["tests"] if t["dataset"] == FULL[line] and t["ref"] == ref
              and t["vs"] == vs and t["metric"] == metric), None)
    if t is None:
        raise SystemExit(f"[hefigs] no test {ref} vs {vs} on {metric}, {line} (set {S['set']})")
    return t


def fig_strip(art, fig_dir):
    import matplotlib.pyplot as plt
    from story_draw import _save, MID
    ds = "replogle_k562_essential"
    pj = os.path.join(art, "story", f"peekcase_{ds}.json")
    pz = os.path.join(art, "story", f"peekcase_{ds}.npz")
    for p in (pj, pz):
        if not os.path.exists(p):
            raise SystemExit(f"[hefigs] missing {p} -- run story_strong.py --mode peek first")
    case = json.load(open(pj))["cases"][0]
    z = np.load(pz, allow_pickle=False)
    g = case["gene"]
    truth, rl, sa = z[f"truth_{g}"], z[f"pred_{g}_rl"], z[f"pred_{g}_sa"]
    top = np.argsort(-np.abs(truth), kind="stable")[:30]
    top = top[np.argsort(truth[top], kind="stable")]           # blue (down) left, red (up) right
    rows = [("measured", truth), ("RL, transfer", rl), ("annealing", sa)]
    M = np.stack([v[top] / (np.abs(v[top]).max() + 1e-12) for _, v in rows])
    cos = {"RL, transfer": case["atlases"]["rl"]["pred_cos"], "annealing": case["atlases"]["sa"]["pred_cos"]}
    fig = plt.figure(figsize=(PF.COLW, 2.5))
    ax = fig.add_axes([0.0, 0.18, 0.80, 0.78])
    im = ax.imshow(M, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
    ax.set_yticks(range(3))
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xticks([])
    ax.tick_params(length=0, pad=6)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    for yb in (0.5, 1.5):
        ax.axhline(yb, color="white", lw=3)
    for i, (lab, _) in enumerate(rows):
        if lab in cos:
            ax.text(1.01, i, f"cos {cos[lab]:.2f}", transform=ax.get_yaxis_transform(),
                    va="center", ha="left", fontsize=21, color=MID)
    ax.set_xlabel(f"30 genes $\\it{{{g}}}$ knockdown changes most", labelpad=8)
    cax = fig.add_axes([0.93, 0.18, 0.018, 0.78])
    cb = fig.colorbar(im, cax=cax, ticks=[-1, 0, 1])
    cb.set_label("change", fontsize=21, labelpad=2)
    cb.ax.tick_params(labelsize=19)
    cb.outline.set_linewidth(0.6)
    _save(fig, fig_dir, "poster_fig_supp_strip")
    print(f"[hefigs] strip: {g}, split {case['split']}; cosine to measured effect, all genes: "
          f"RL transfer {cos['RL, transfer']:.3f}, annealing {cos['annealing']:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--art-dir", required=True)
    ap.add_argument("--fig-dir", required=True)
    a = ap.parse_args()
    PF._poster_style()
    od = os.path.join(a.art_dir, "rl_acquire", "heldout_error")
    B, D = load(od, "B"), load(od, "dev")
    for metric in ("qcos", "cos"):
        rows = []
        for m, lab, kind in PF.ROWS:
            win = None
            if kind == "base":
                win = {}
                for line in LINES:
                    t = test(B, line, "pg_tab", m, metric)
                    win[line] = (f"{t['wins']}", t["passes_bar"])
            rows.append({"label": lab, "kind": kind, "vals": {l_: vals(B, l_, m, metric) for l_ in LINES}, "win": win})
        # no footnote: the supplement sheet's bullets say what red and the metric are
        PF._leaderboard(rows, a.fig_dir, f"poster_fig2_{metric}", 7.8, "per-split RL\nwins / 15 splits",
                        "", xlabel=LABEL[metric])
        rows = []
        for m, lab, kind in BLIND:
            win = None
            if kind == "base":
                win = {}
                for line in LINES:
                    t = test(D, line, "ppo_blind", m, metric)
                    win[line] = (f"{t['wins']}", t["wins"] == t["n_splits"])
            rows.append({"label": lab, "kind": kind, "vals": {l_: vals(D, l_, m, metric) for l_ in LINES}, "win": win})
        floor = {l_: float(vals(D, l_, "go_facility", metric).mean()) for l_ in LINES}
        PF._leaderboard(rows, a.fig_dir, f"poster_fig5_{metric}", 5.6, "blind RL wins\n/ 3 dev. splits",
                        "", floor=floor, ci=False, xlabel=LABEL[metric])
    fig_strip(a.art_dir, a.fig_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
