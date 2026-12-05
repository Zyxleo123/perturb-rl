"""Poster section 5 figure (peek): a case study next to the own-reward comparison.

  a  one held-out gene's 10 GO-kNN neighbours in two atlases, stacked: the best annealing
     schedule on that split (top) and the zero-shot transfer policy (bottom). Radius = GO
     overlap (closer = more shared GO terms), size = kNN weight, colour = how similar the
     neighbour's measured effect is to the gene's own.
  b  every optimiser of REINFORCE's own reward, as a % of REINFORCE's value of it, per split
     (poster_figs.myopic_panel, numbers from poster_figs.myopic_numbers).

Reads <art>/story/peekcase_<ds>.{json,npz} (story_strong.py --mode peek: fresh split set B,
every run's MRR reconciled to the opt summary) and the two fresh-split opt summaries. The case
is the first in peekcase_<ds>.json: the held-out gene the transfer policy ranks first with
the largest log-ratio over annealing's rank. Writes poster_fig7_case.{pdf,png}.

Kept apart from poster_figs.py so the two can be edited independently; shares its style.
Usage: python -I poster_case.py --art-dir D --fig-dir D
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # our own scripts/ only
from poster_figs import (COLW, _panel, _poster_style, load, myopic_numbers,  # noqa: E402
                         myopic_panel, numbers)
from story_draw import INK, MID, RED, _save  # noqa: E402

DS = "replogle_k562_essential"
LAB = {"sa": "annealing", "rl": "RL, transfer"}
SLOTS = [8, 6, 1, 4, 9, 3, 0, 5, 2, 7]   # angle slot (of 10, clockwise from the top) by weight rank:
                                         # the 2 heaviest on the left, where their names go


def _gi(g):
    return f"$\\it{{{g}}}$"


def _rad(jac):
    """GO Jaccard 0.5 or more -> near the centre, 0 -> the rim."""
    return 1.0 - 0.8 * np.clip(np.asarray(jac) / 0.5, 0, 1)


def _hood(ax, A, gene, norm, cmap):
    """One atlas's 10 GO-kNN neighbours of `gene`, the 2 heaviest named outside the ring."""
    import matplotlib.pyplot as plt
    w = np.asarray(A["weight"])
    r = _rad(A["jaccard"])
    slot = np.empty(w.size, int)
    slot[np.argsort(-w, kind="stable")] = SLOTS[:w.size]
    th = np.pi / 2 - 2 * np.pi * slot / w.size
    x, y = r * np.cos(th), r * np.sin(th)
    for rr in (0.5, 1.0):
        ax.add_patch(plt.Circle((0, 0), rr, fill=False, ls=(0, (3, 3)), lw=0.9, color=MID, alpha=0.6))
    for xi, yi, wi in zip(x, y, w):
        ax.plot([0, xi], [0, yi], color=MID, lw=1.0 + 10 * wi, zorder=1, solid_capstyle="butt")
    size = 120 + 2000 * w
    ax.scatter(x, y, s=size, c=cmap(norm(A["agree"])), edgecolors=INK, linewidths=0.9, zorder=3)
    ax.scatter([0], [0], marker="s", s=150, color=RED, zorder=4)
    for i in np.argsort(-w, kind="stable")[:2]:
        c_, s_ = np.cos(th[i]), np.sin(th[i])
        ax.annotate(_gi(A["neighbours"][i]), (x[i], y[i]), xytext=(1.12 * c_, 1.12 * s_),
                    textcoords="data", fontsize=19, zorder=5,
                    ha=("left" if c_ > 0.3 else "right" if c_ < -0.3 else "center"),
                    va=("bottom" if s_ > 0.3 else "top" if s_ < -0.3 else "center"),
                    arrowprops=dict(arrowstyle="-", color=INK, lw=0.8,
                                    shrinkA=2, shrinkB=np.sqrt(size[i] / np.pi)))
    ax.set_xlim(-2.45, 1.15)
    ax.set_ylim(-1.2, 1.2)
    ax.set_aspect("equal")
    ax.axis("off")


def draw(art, fig_dir):
    import matplotlib.pyplot as plt
    from matplotlib import cm, colors
    pj = os.path.join(art, "story", f"peekcase_{DS}.json")
    if not os.path.exists(pj):
        raise SystemExit(f"[case] missing {pj} -- run story_strong.py --mode peek first")
    J = json.load(open(pj))
    case = J["cases"][0]
    gene = case["gene"]
    nums, ps_all = numbers(load(art))
    own = myopic_numbers(ps_all, nums)
    norm = colors.Normalize(-0.2, 0.8)
    cmap = plt.get_cmap("viridis")

    fig = plt.figure(figsize=(COLW, 7.4))
    # a: two neighbourhoods stacked, colour bar beside; b: the own-reward panel
    for k, (m, y0) in enumerate((("sa", 0.53), ("rl", 0.06))):
        ax = fig.add_axes([0.0, y0, 0.36, 0.38])
        _hood(ax, case["atlases"][m], gene, norm, cmap)
        ax.text(0.68, 1.0, f"{LAB[m]}: rank {case['atlases'][m]['rank']:g}", transform=ax.transAxes,
                fontsize=21, ha="center", va="bottom")
        if k == 0:
            _panel(ax, "a", x=-0.02, y=1.08)
    cax = fig.add_axes([0.37, 0.14, 0.016, 0.66])
    cb = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, ticks=[-0.2, 0.3, 0.8])
    cb.set_label(f"effect similarity to {_gi(gene)}", fontsize=19, labelpad=2)
    cb.ax.tick_params(labelsize=18)
    cb.outline.set_linewidth(0.6)
    fig.text(0.02, 0.03, f"red square = held-out {_gi(gene)}\ncloser = more shared GO terms\n"
             "bigger = more kNN weight", ha="left", va="top", fontsize=17, color=MID, linespacing=1.15)
    b = fig.add_axes([0.70, 0.12, 0.30, 0.82])
    myopic_panel(b, own, foot_y=-0.17)
    _panel(b, "b", x=-0.95, y=1.0)
    _save(fig, fig_dir, "poster_fig7_case")
    print(f"[case] {gene} (split {case['split']}): annealing rank {case['atlases']['sa']['rank']:g}, "
          f"transfer RL rank {case['atlases']['rl']['rank']:g}; over all {J['n_split_genes']} "
          f"(split, gene) pairs the transfer policy ranks better on {J['frac_genes_rl_better']:.0%}, "
          f"annealing on {J['frac_genes_sa_better']:.0%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--art-dir", required=True)
    ap.add_argument("--fig-dir", required=True)
    a = ap.parse_args()
    _poster_style()
    os.makedirs(a.fig_dir, exist_ok=True)
    draw(a.art_dir, a.fig_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
