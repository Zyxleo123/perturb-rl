"""Poster figures + the numbers the poster quotes, from saved artifacts only.

Drawn at their printed size for a 48 x 36 in landscape poster with three ~14.5 in
columns, so the type is poster-sized (20-24 pt) instead of a 7-inch journal figure
scaled up. Same look as fig18-fig21 (STIX serif, bold panel letters, no on-figure
titles, greyscale + RdBu accent): the style helpers come from story_draw.

  poster_fig1_motivation  <art>/inverse_gap.json, <art>/generalization/summary.json
      a  Norman: ceiling vs GEARS-as-reward top-1, by cells pooled into the target
      b  where the headroom is: unseen gene / pair / context, chance - cheap - ceiling
  poster_fig2_heldout     <art>/rl_acquire/opt/summary_s1804-3204.json, _s3304-4704.json
      report MRR / random median, per split (seeds averaged), both fresh split sets
  poster_numbers.json     every split-level paired comparison the poster cites,
                          recomputed from the per-run records and reconciled against the
                          report's own `tests` block where it has the same comparison

Usage: python -I poster_figs.py --art-dir D --fig-dir D
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # our own scripts/ only
from story_draw import _style, _save, RED, BLUE, INK, DARK, MID, LIGHT  # noqa: E402

LINES = {"replogle_k562_essential": "K562", "replogle_rpe1_essential": "RPE1"}
SETS = {"B": "summary_s1804-3204.json", "C": "summary_s3304-4704.json"}
COLW = 14.1            # one poster column, inches

# leaderboard rows, bottom to top in the plot (top of list = top of plot)
ROWS = [("pg_tab", "REINFORCE (ours)", "rl"),
        ("ppo_xl_full", "PPO, zero-shot (ours)", "rl"),
        ("cem_best_oracle", "CEM$^{\\dagger}$", "base"),
        ("sa_best_oracle", "annealing$^{\\dagger}$", "base"),
        ("dv_best_oracle", "data valuation$^{\\dagger}$", "base"),
        ("greedy_swap", "greedy + swap", "base"),
        ("greedy_from_swap", "greedy", "base"),
        ("iterpert", "IterPert (blind)", "pub")]

# (reference, [compared against]) -- split-level paired, seeds averaged first
COMPARE = [("pg_tab", ["greedy_from_swap", "greedy_swap", "sa_best_oracle", "dv_best_oracle",
                       "cem_best_oracle", "iterpert", "pg_tab_nobase"]),
           ("ppo_xl_full", ["greedy_from_swap", "greedy_swap", "sa_best_oracle", "dv_best_oracle",
                            "pg_tab", "ppo_xl_linear", "ppo_xl_nopeek", "ppo_xl_reinforce",
                            "ppo_xl_simple"]),
           ("pg_tab_nobase", ["greedy_from_swap"])]


def _poster_style():
    import matplotlib as mpl
    _style()
    mpl.rcParams.update({"font.size": 26, "axes.labelsize": 26, "xtick.labelsize": 23,
                         "ytick.labelsize": 25, "legend.fontsize": 23,
                         "axes.linewidth": 1.4, "xtick.major.width": 1.4, "ytick.major.width": 1.4,
                         "xtick.major.size": 6, "ytick.major.size": 6, "lines.linewidth": 2.2,
                         "axes.labelpad": 6})


def _panel(ax, letter, x, y=1.02):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=32, fontweight="bold",
            ha="left", va="bottom")


# ------------------------------------------------------------------ data
def _per_split(records):
    """{(line, method): {split: ratio/mrr/own averaged over seeds}}"""
    acc = {}
    for r in records:
        k = (LINES[r["dataset"]], r["method"])
        acc.setdefault(k, {}).setdefault(r["split"], []).append(r)
    out = {}
    for k, by in acc.items():
        out[k] = {s: {m: float(np.mean([x[m] for x in rs])) for m in ("ratio", "mrr", "own")}
                  | {"n_seeds": len(rs)} for s, rs in by.items()}
    return out


def _paired(ps, line, ref, vs, metric="mrr"):
    from scipy import stats
    a, b = ps.get((line, ref)), ps.get((line, vs))
    if not a or not b:
        return None
    sp = sorted(set(a) & set(b))
    d = np.array([a[s][metric] - b[s][metric] for s in sp])
    t, p = stats.ttest_1samp(d, 0.0)
    return {"n_splits": len(sp), "mean_diff": float(d.mean()), "wins": int((d > 0).sum()),
            "t": float(t), "p": float(p),
            "passes_bar": bool(p < 0.05 and d.mean() > 0 and (d > 0).sum() >= 0.8 * len(sp))}


def load(art):
    sets = {}
    for tag, fn in SETS.items():
        p = os.path.join(art, "rl_acquire", "opt", fn)
        if not os.path.exists(p):
            raise SystemExit(f"[poster] missing {p} -- refusing to draw a partial figure")
        sets[tag] = json.load(open(p))
    return sets


def numbers(sets):
    out = {"bar": "two-sided p < 0.05 and >= 12 of 15 splits won (>= 80%), per line",
           "sets": {"B": "splits 1804-3204", "C": "splits 3304-4704"}, "ratio": {}, "paired": {},
           "reconciled": 0}
    ps_all = {}
    for tag, d in sets.items():
        ps = _per_split(d["records"])
        for (line, m), by in ps.items():
            ps_all.setdefault((line, m), {}).update({(tag, s): v for s, v in by.items()})
            out["ratio"].setdefault(tag, {}).setdefault(line, {})[m] = \
                float(np.mean([v["ratio"] for v in by.values()]))
        for ref, vss in COMPARE:
            for vs in vss:
                for line in ("K562", "RPE1"):
                    for metric in ("mrr", "own"):
                        r = _paired(ps, line, ref, vs, metric)
                        if r is None:
                            continue
                        out["paired"].setdefault(tag, {}).setdefault(f"{ref} - {vs}", {})\
                            .setdefault(line, {})[metric] = r
        # reconcile with the report's own split-level tests (written by opt_report.py)
        for t in d.get("tests", []):
            key = f"{t['ref']} - {t['vs']}"
            line = LINES[t["dataset"]]
            mine = out["paired"].get(tag, {}).get(key, {}).get(line, {}).get(t["metric"])
            if mine is None:
                continue
            want = float(np.mean(t["split_diffs"]))
            assert abs(mine["mean_diff"] - want) < 1e-9, (tag, key, line, mine["mean_diff"], want)
            assert mine["wins"] == t["split_wins"], (tag, key, line, mine["wins"], t["split_wins"])
            out["reconciled"] += 1
    # pooled over both fresh sets (30 splits) where a method ran on both
    for ref, vss in COMPARE:
        for vs in vss:
            for line in ("K562", "RPE1"):
                r = _paired(ps_all, line, ref, vs, "mrr")
                if r is not None and r["n_splits"] > 15:
                    out["paired"].setdefault("B+C", {}).setdefault(f"{ref} - {vs}", {})\
                        .setdefault(line, {})["mrr"] = r
    return out, ps_all


# ------------------------------------------------------------------ fig 1
def fig_motivation(art, fig_dir):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    ig = json.load(open(os.path.join(art, "inverse_gap.json")))
    gen = json.load(open(os.path.join(art, "generalization", "summary.json")))
    fig, (a, b) = plt.subplots(1, 2, figsize=(COLW, 6.2),
                               gridspec_kw={"width_ratios": [0.72, 1.55], "wspace": 0.72})
    # a: ceiling vs GEARS, by pool size
    L = ig["ladder"]
    n = [r["n_cells_pooled"] for r in L["ceiling"]]
    ce = [100 * r["top1_acc"] for r in L["ceiling"]]
    og = [100 * r["top1_acc"] for r in L["oracle"]]
    ch = 100 * L["ceiling"][0]["chance_top1"]
    a.plot(n, ce, "-o", color=INK, ms=9, label="measured signatures")
    a.plot(n, og, "-o", color=RED, ms=9, label="GEARS predictions")
    a.axhline(ch, color=MID, ls=":", lw=1.6)
    a.set_xscale("log", base=2)
    a.set_xticks(n)
    a.set_xticklabels([str(x) for x in n])
    a.set_ylim(0, 100)
    a.set_xlabel("cells in the target")
    a.set_ylabel("top-1 identification (%)")
    a.annotate(f"{ce[-1]:.1f}%", (n[-1], ce[-1]), xytext=(-14, 4), textcoords="offset points",
               ha="right", va="bottom", fontsize=24)
    a.annotate(f"{og[-1]:.1f}%", (n[-1], og[-1]), xytext=(0, 12), textcoords="offset points",
               ha="center", fontsize=24, color=RED)
    a.legend(loc="center right", bbox_to_anchor=(1.08, 0.36), handlelength=1.0,
             labels=["measured", "GEARS"], handletextpad=0.4)
    _panel(a, "a", x=-0.42, y=1.1)
    # b: headroom by axis (masked space)
    H = gen["headroom"]

    def pick(axis, setting):
        return next(h for h in H if h["axis"] == axis and h["setting"] == setting and h["space"] == "masked")
    rows = [("pair $\\cdot$ Norman", pick("combo", "norman (GEARS gene space)")),
            ("cell line $\\cdot$ K562$\\to$RPE1", pick("context", "replogle_k562_essential -> replogle_rpe1_essential")),
            ("cell line $\\cdot$ RPE1$\\to$K562", pick("context", "replogle_rpe1_essential -> replogle_k562_essential")),
            ("gene $\\cdot$ K562", pick("gene", "replogle_k562_essential")),
            ("gene $\\cdot$ RPE1", pick("gene", "replogle_rpe1_essential"))]
    for i, (lab, h) in enumerate(rows):
        y = len(rows) - 1 - i
        c, k, e = (100 * h[x] for x in ("chance_top1", "best_cheap_top1", "ceiling_top1"))
        combo = h["axis"] == "combo"
        gene = h["axis"] == "gene"
        b.plot([c, e], [y, y], color=LIGHT, lw=9, solid_capstyle="round", zorder=1)
        b.scatter([e], [y], s=170, color=INK, zorder=3)
        b.scatter([k], [y], s=190, color=(RED if gene else BLUE), marker=("D" if combo else "o"), zorder=4)
        b.annotate(f"{k:.1f}%" if gene else f"{k:.0f}%", (k, y),
                   xytext=((16, 0) if gene else (0, 14)), textcoords="offset points",
                   ha=("left" if gene else "center"), va=("center" if gene else "bottom"), fontsize=23,
                   color=(RED if gene else BLUE))
    b.set_yticks(range(len(rows)))
    b.set_yticklabels([r[0] for r in rows][::-1])
    b.tick_params(axis="y", length=0)
    b.set_ylim(-0.6, len(rows) - 0.3)
    b.set_xlim(-2, 80)
    b.set_xlabel("top-1 identification (%)")
    b.add_patch(plt.Rectangle((-2, -0.5), 82, 2.0, color=RED, alpha=0.07, lw=0, zorder=0))
    h = [Line2D([], [], marker="o", ls="", color=INK, ms=11, label="measured (ceiling)"),
         Line2D([], [], marker="o", ls="", color=BLUE, ms=11, label="best cheap predictor")]
    b.legend(handles=h, loc="lower center", bbox_to_anchor=(0.42, 0.99), ncol=2, handletextpad=0.1,
             columnspacing=0.8)
    _panel(b, "b", x=-0.55, y=1.1)
    _save(fig, fig_dir, "poster_fig1_motivation")


# ------------------------------------------------------------------ fig 2
def fig_heldout(ps_all, fig_dir, tag="B"):
    """Every row on the same splits: set B is the one set on which every method ran
    (CEM and IterPert were not re-run on set C); set C is in the poster's table."""
    import matplotlib.pyplot as plt
    from scipy import stats
    fig, axes = plt.subplots(1, 2, figsize=(COLW, 7.5), sharey=True,
                             gridspec_kw={"wspace": 0.08})
    rng = np.random.default_rng(0)
    for j, (ax, line) in enumerate(zip(axes, ("K562", "RPE1"))):
        nrow = len(ROWS)
        for i, (m, lab, kind) in enumerate(ROWS):
            y = nrow - 1 - i
            by = {k: v for k, v in ps_all.get((line, m), {}).items() if k[0] == tag}
            if not by:
                continue
            v = np.array([x["ratio"] for x in by.values()])
            col = RED if kind == "rl" else (MID if kind == "pub" else DARK)
            if kind == "rl":
                ax.axhspan(y - 0.45, y + 0.45, color=RED, alpha=0.07, lw=0, zorder=0)
            ax.scatter(v, y + rng.uniform(-0.22, 0.22, len(v)), s=26, color=col, alpha=0.45,
                       lw=0, zorder=2)
            mu = v.mean()
            hw = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
            ax.errorbar(mu, y, xerr=hw, fmt="o", ms=13, color=col, mec="white", mew=1.5,
                        elinewidth=3, capsize=0, zorder=4)
            ax.annotate(f"{mu:.2f}$\\times$", (max(v.max(), mu + hw), y), xytext=(10, 0),
                        textcoords="offset points", va="center", fontsize=23, color=col)
        ax.axvline(1.0, color=MID, ls=":", lw=1.6, zorder=1)
        ax.set_xlim(0.9, 1.95 if line == "RPE1" else 1.72)
        ax.set_ylim(-0.6, nrow - 0.4)
        ax.set_xlabel("report MRR / random median")
        ax.text(0.5, 1.005, line, transform=ax.transAxes, fontsize=28, fontweight="bold",
                ha="center", va="bottom")
        ax.tick_params(axis="y", length=0)
        if j:
            ax.spines["left"].set_visible(False)
    axes[0].set_yticks(range(len(ROWS)))
    axes[0].set_yticklabels([r[1] for r in ROWS][::-1])
    _save(fig, fig_dir, "poster_fig2_heldout")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--art-dir", required=True)
    ap.add_argument("--fig-dir", required=True)
    a = ap.parse_args()
    _poster_style()
    os.makedirs(a.fig_dir, exist_ok=True)
    sets = load(a.art_dir)
    nums, ps_all = numbers(sets)
    print(f"[poster] reconciled {nums['reconciled']} comparisons against the reports' own tests")
    if nums["reconciled"] == 0:
        raise SystemExit("[poster] nothing reconciled -- the records and the tests disagree in shape")
    p = os.path.join(a.fig_dir, "poster_numbers.json")
    json.dump(nums, open(p, "w"), indent=1)
    print(f"[poster] wrote {p}")
    fig_motivation(a.art_dir, a.fig_dir)
    fig_heldout(ps_all, a.fig_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
