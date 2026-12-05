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
  poster_fig3_wins        poster_numbers.json's paired tests: splits won by REINFORCE and by
                          zero-shot PPO against each baseline, per (line, split set); pass = bar
  poster_fig4_ablations   set-B per-split ratios: REINFORCE / PPO and their ablations
  poster_fig5_blind       <art>/rl_acquire/records.jsonl (development splits 4/104/204, 3 seeds):
                          peek RL vs every blind method, ours and published, vs the static floor
  poster_fig7_myopic      a  <art>/story/story_replogle_k562_essential.npz: fig21 a at poster size
                          b  both fresh summaries: every optimiser of REINFORCE's own reward, as a
                             % of REINFORCE's value of it, per split (poster_numbers.json)
  poster_fig6_why_blind   a  <art>/rl_acquire/summary.json + records.jsonl: blind PPO / facility
                             location, in training (own validation problems) vs deployed
                          b  records.jsonl: k-centre vs facility location under GO / IterPert priors
  poster_fig8_capped      <art>/story/why_blind.json (why_blind.py): why blind is capped --
                          a  GO Jaccard vs effect cosine over every gene pair
                          b  each dev-split set's GO-kNN neighbours vs facility location's:
                             GO overlap (visible blind) and effect similarity (not visible)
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

PINK = "#D98C95"      # peek reference rows in the blind figure
LINES = {"replogle_k562_essential": "K562", "replogle_rpe1_essential": "RPE1"}
SETS = {"B": "summary_s1804-3204.json", "C": "summary_s3304-4704.json"}
COLW = 10.2            # drawn at ~72% of one 14.1 in poster column, then scaled up to fit it:
                       # every label prints ~1.4x its nominal size, matching the poster text

# leaderboard rows, bottom to top in the plot (top of list = top of plot)
ROWS = [("pg_tab", "RL, per-split", "rl"),
        ("ppo_xl_full", "RL, transfer", "rl"),
        ("cem_best_oracle", "CEM", "base"),
        ("sa_best_oracle", "annealing", "base"),
        ("dv_best_oracle", "data valuation", "base"),
        ("greedy_from_swap", "greedy", "base")]

# (reference, [compared against]) -- split-level paired, seeds averaged first
COMPARE = [("pg_tab", ["greedy_from_swap", "greedy_swap", "sa_best_oracle", "dv_best_oracle",
                       "cem_best_oracle", "rep_facility_sig", "iterpert", "pg_tab_nobase"]),
           ("ppo_xl_full", ["greedy_from_swap", "greedy_swap", "sa_best_oracle", "dv_best_oracle",
                            "cem_best_oracle", "rep_facility_sig", "iterpert",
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
                  | {"n_seeds": len(rs),
                     "seeds": {x["seed"]: {m: x[m] for m in ("ratio", "mrr", "own")} for x in rs}}
                  for s, rs in by.items()}
    return out


def _split_diff(ra, rb, metric):
    """Split-level difference as opt_report computes it: pair runs by seed, then average.
    A single-seed (deterministic) baseline is therefore compared to the reference's same seed."""
    sh = sorted(set(ra["seeds"]) & set(rb["seeds"]))
    if not sh:
        return ra[metric] - rb[metric]
    return float(np.mean([ra["seeds"][x][metric] - rb["seeds"][x][metric] for x in sh]))


def _paired(ps, line, ref, vs, metric="mrr"):
    from scipy import stats
    a, b = ps.get((line, ref)), ps.get((line, vs))
    if not a or not b:
        return None
    sp = sorted(set(a) & set(b))
    d = np.array([_split_diff(a[s], b[s], metric) for s in sp])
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
    fig, (a, b) = plt.subplots(1, 2, figsize=(COLW, 4.5),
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


# ------------------------------------------------------------------ fig 2 / fig 5 layout
def _leaderboard(rows, fig_dir, stem, height, win_title, footnote, floor=None, ci=True,
                 xlabel="held-out MRR"):
    """The layout fig 2 and fig 5 share: one row per method; per line, one dot per split, the
    mean (with a 95% t-interval when `ci`) and its value; RL rows red on a band, a reference row
    pink; two narrow columns at the right with the RL policy's split wins over each baseline.
    rows: dicts with label, kind ('rl' | 'ref' | 'base'), vals {line: per-split array},
    win {line: (text, red)} or None. floor: {line: x} drawn as a dashed line."""
    import matplotlib.pyplot as plt
    from scipy import stats
    lines = ("K562", "RPE1")
    fig, ax4 = plt.subplots(1, 4, figsize=(COLW, height), sharey=True,
                            gridspec_kw={"wspace": 0.06, "width_ratios": [1, 1, 0.27, 0.27]})
    axes, wins = ax4[:2], ax4[2:]
    rng = np.random.default_rng(0)
    nrow = len(rows)
    for j, (ax, line) in enumerate(zip(axes, lines)):
        allv = np.concatenate([r["vals"][line] for r in rows])
        lo, hi = float(allv.min()), float(allv.max())
        span = hi - lo
        if floor:
            ax.axvline(floor[line], color=INK, ls="--", lw=1.6, zorder=1)
        for i, r in enumerate(rows):
            y = nrow - 1 - i
            v = np.asarray(r["vals"][line], float)
            col = {"rl": RED, "ref": PINK, "base": DARK}[r["kind"]]
            if r["kind"] == "rl":
                ax.axhspan(y - 0.45, y + 0.45, color=RED, alpha=0.07, lw=0, zorder=0)
            ax.scatter(v, y + rng.uniform(-0.22, 0.22, len(v)), s=26, color=col, alpha=0.45, lw=0, zorder=2)
            mu = v.mean()
            hw = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)) if ci else 0.0
            ax.errorbar(mu, y, xerr=(hw if ci else None), fmt="o", ms=13, color=col, mec="white",
                        mew=1.5, elinewidth=3, capsize=0, zorder=4)
            x0 = max(v.max(), mu + hw, floor[line] if floor else -np.inf)
            ax.annotate(f"{mu:.3f}", (x0, y), xytext=(8, 0), textcoords="offset points",
                        va="center", fontsize=21, color=col)
            if r.get("win"):
                txt, red = r["win"][line]
                wins[j].text(0.5, y, txt, ha="center", va="center", fontsize=25,
                             fontweight=("bold" if red else "normal"), color=(RED if red else DARK))
        x_lo, x_hi = lo - 0.05 * span, hi + 0.42 * span        # room for the mean's label
        ax.set_xlim(x_lo, x_hi)
        tk = plt.MaxNLocator(3).tick_values(x_lo, x_hi)        # no tick at a panel edge, where
        pad = 0.08 * (x_hi - x_lo)                             # the two panels' labels would touch
        ax.set_xticks([t for t in tk if x_lo + pad <= t <= x_hi - pad])
        ax.set_ylim(-0.6, nrow - 0.4)
        ax.set_xlabel(xlabel)
        ax.text(0.5, 1.005, line, transform=ax.transAxes, fontsize=28, fontweight="bold",
                ha="center", va="bottom")
        ax.tick_params(axis="y", length=0)
        if j:
            ax.spines["left"].set_visible(False)
    for wa, line in zip(wins, lines):
        wa.set_xlim(0, 1)
        wa.axis("off")
        wa.text(0.5, 1.005, line, transform=wa.transAxes, fontsize=21, ha="center", va="bottom")
    wins[0].text(1.03, 1.075, win_title, transform=wins[0].transAxes,
                 fontsize=21, fontweight="bold", ha="center", va="bottom", linespacing=1.0)
    axes[0].set_yticks(range(nrow))
    axes[0].set_yticklabels([r["label"] for r in rows][::-1])
    fig.text(0.0, -0.035 * 9.6 / height, footnote, fontsize=21, color=DARK, ha="left", va="top")
    _save(fig, fig_dir, stem)


def fig_heldout(ps_all, nums, fig_dir, tag="B"):
    """Held-out MRR per split (seeds averaged), set B: the one set on which every method
    ran (CEM was not re-run on set C). Win columns: the splits (of 15) on which REINFORCE
    beats each baseline on held-out MRR (poster_numbers.json's paired test), in red when that
    comparison passes the pre-registered bar (p < 0.05 and >= 12/15)."""
    rows = []
    for m, lab, kind in ROWS:
        vals = {}
        for line in ("K562", "RPE1"):
            by = {k: v for k, v in ps_all.get((line, m), {}).items() if k[0] == tag}
            if not by:
                raise SystemExit(f"[poster] no set-{tag} records for {m} on {line}")
            vals[line] = np.array([x["mrr"] for x in by.values()])
        win = None
        if kind == "base":
            win = {}
            for line in ("K562", "RPE1"):
                t = nums["paired"][tag][f"pg_tab - {m}"][line]["mrr"]
                win[line] = (f"{t['wins']}", t["passes_bar"])
        rows.append({"label": lab, "kind": kind, "vals": vals, "win": win})
    _leaderboard(rows, fig_dir, "poster_fig2_heldout", 7.8, "RL* wins / 15\ngene splits",
                 "*per-split policy.  Red: $p$ < .05 and $\\geq$12/15.")


# ------------------------------------------------------------------ fig 3
WIN_ROWS = [("greedy_from_swap", "greedy"), ("greedy_swap", "greedy + swap"),
            ("sa_best_oracle", "annealing$^{\\dagger}$"), ("cem_best_oracle", "CEM$^{\\dagger}$"),
            ("dv_best_oracle", "data valuation$^{\\dagger}$"),
            ("rep_facility_sig", "exemplar facility loc."), ("iterpert", "IterPert (blind)")]
N_OPT = 4   # rows above this index are optimisers on the same reward; below, published methods


def fig_wins(nums, fig_dir):
    """Splits won (of 15) on the report genes, colour = margin, bold box = passes the bar."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("rdbu", [BLUE, "white", RED])
    cols = [("K562", "B"), ("K562", "C"), ("RPE1", "B"), ("RPE1", "C")]
    fig, axes = plt.subplots(1, 2, figsize=(COLW, 3.9), gridspec_kw={"wspace": 0.10})
    nrow = len(WIN_ROWS)
    for ax, (ref, title) in zip(axes, (("pg_tab", "REINFORCE vs."), ("ppo_xl_full", "PPO, zero-shot vs."))):
        for i, (vs, _) in enumerate(WIN_ROWS):
            y = nrow - 1 - i
            for j, (line, tag) in enumerate(cols):
                x = j + (0.25 if j >= 2 else 0)      # gap between the two lines
                r = nums["paired"].get(tag, {}).get(f"{ref} - {vs}", {}).get(line, {}).get("mrr")
                if r is None:
                    ax.add_patch(plt.Rectangle((x - 0.46, y - 0.44), 0.92, 0.88, color="0.94", lw=0))
                    ax.text(x, y, "\u2013", ha="center", va="center", fontsize=22, color=MID)
                    continue
                w, n = r["wins"], r["n_splits"]
                c = cmap(0.5 + 0.5 * (w - n / 2) / (n / 2))
                ax.add_patch(plt.Rectangle((x - 0.46, y - 0.44), 0.92, 0.88, facecolor=c,
                                           edgecolor=(INK if r["passes_bar"] else "none"),
                                           lw=(3.2 if r["passes_bar"] else 0)))
                dark = abs(w - n / 2) > 0.62 * n / 2
                ax.text(x, y, str(w), ha="center", va="center", fontsize=24,
                        fontweight=("bold" if r["passes_bar"] else "normal"),
                        color=("white" if dark else INK))
        ax.axhline(nrow - N_OPT - 0.5, color=DARK, lw=1.6, xmin=0.02, xmax=0.98)
        ax.set_xlim(-0.55, 3.8)
        ax.set_ylim(-0.55, nrow + 1.75)
        ax.set_xticks([])
        ax.tick_params(axis="both", length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        for x, sub in zip([0, 1, 2.25, 3.25], "BCBC"):
            ax.text(x, nrow - 0.38, sub, ha="center", va="bottom", fontsize=21, color=DARK)
        for x0, line in ((0.5, "K562"), (2.75, "RPE1")):
            ax.text(x0, nrow + 0.22, line, ha="center", va="bottom", fontsize=23, fontweight="bold")
        ax.text(1.62, nrow + 1.0, title, ha="center", va="bottom", fontsize=25, fontweight="bold",
                color=RED)
    axes[0].set_yticks(range(nrow))
    axes[0].set_yticklabels([r[1] for r in WIN_ROWS][::-1])
    axes[1].set_yticks([])
    fig.subplots_adjust(left=0.27, right=0.99, top=0.99, bottom=0.01)
    _save(fig, fig_dir, "poster_fig3_wins")


# ------------------------------------------------------------------ fig 4
ABL_ROWS = [("pg_tab", "REINFORCE", True), ("pg_tab_nobase", "no leave-one-out baseline", False),
            ("ppo_xl_full", "PPO, other line", True), ("ppo_xl_linear", "linear scorer, not MLP", False),
            ("ppo_xl_nopeek", "no own-signature features", False),
            ("ppo_xl_reinforce", "1 step per batch (vanilla PG)", False)]


def fig_ablations(ps_all, fig_dir, tag="B"):
    import matplotlib.pyplot as plt
    from scipy import stats
    fig, axes = plt.subplots(1, 2, figsize=(COLW, 3.6), sharey=True, gridspec_kw={"wspace": 0.08})
    nrow = len(ABL_ROWS)
    for j, (ax, line) in enumerate(zip(axes, ("K562", "RPE1"))):
        full = None
        for i, (m, lab, is_full) in enumerate(ABL_ROWS):
            y = nrow - 1 - i
            by = [v["ratio"] for k, v in ps_all.get((line, m), {}).items() if k[0] == tag]
            if not by:
                raise SystemExit(f"[poster] no set-{tag} records for {m} on {line}")
            v = np.array(by)
            mu = v.mean()
            hw = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
            col = RED if is_full else DARK
            if is_full:
                full = (mu, y)
                ax.axhspan(y - 0.45, y + 0.45, color=RED, alpha=0.07, lw=0, zorder=0)
            else:
                ax.plot([full[0], full[0]], [full[1] - 0.45, y - 0.45], color=RED, ls="--", lw=1.4,
                        zorder=1)
                ax.annotate("", xy=(mu, y), xytext=(full[0], y),
                            arrowprops=dict(arrowstyle="-", color=LIGHT, lw=6), zorder=1)
            ax.errorbar(mu, y, xerr=hw, fmt="o", ms=13, color=col, mec="white", mew=1.5,
                        elinewidth=3, capsize=0, zorder=4)
            ax.annotate(f"{mu:.2f}$\\times$", (mu + hw, y), xytext=(10, 0), textcoords="offset points",
                        va="center", fontsize=22, color=col)
        ax.axvline(1.0, color=MID, ls=":", lw=1.6, zorder=1)
        ax.set_xlim(0.98, 1.72 if line == "RPE1" else 1.5)
        ax.set_ylim(-0.6, nrow - 0.4)
        ax.set_xlabel("MRR ($\\times$ random)")
        ax.text(0.5, 1.005, line, transform=ax.transAxes, fontsize=26, fontweight="bold",
                ha="center", va="bottom")
        ax.tick_params(axis="y", length=0)
        if j:
            ax.spines["left"].set_visible(False)
    axes[0].set_yticks(range(nrow))
    axes[0].set_yticklabels([r[1] for r in ABL_ROWS][::-1])
    for t, (_, _, is_full) in zip(axes[0].get_yticklabels(), ABL_ROWS[::-1]):
        if is_full:
            t.set_fontweight("bold")
    _save(fig, fig_dir, "poster_fig4_ablations")


# ------------------------------------------------------------------ fig 5
BLIND_RL = ["ppo_blind", "ppo_blind_match", "ppo_blind_rich", "ppo_blind_xline", "ppo_blind_xline_rich"]
AL = ["al_coreset", "al_bald", "al_batchbald", "al_badge", "al_lcmd", "al_acsfw", "al_kmeans", "al_typiclust"]
DEV_LINES = {"replogle_k562_essential": "K562", "replogle_rpe1_essential": "RPE1"}


def load_dev(art):
    p = os.path.join(art, "rl_acquire", "records.jsonl")
    if not os.path.exists(p):
        raise SystemExit(f"[poster] missing {p}")
    by = {}
    for ln in open(p):
        r = json.loads(ln)
        k = (DEV_LINES[r["dataset"]], r["method"])
        by.setdefault(k, {}).setdefault(r["split"], []).append(r["mrr"])
        if r["method"] == "pg_tab":                    # each split's median of 100 random atlases
            by.setdefault((k[0], "random"), {}).setdefault(r["split"], []).append(r["ref_med"])
    # one value per split, seeds averaged (as fig 2 does), so a dot is a split and the n/3 win
    # counts read against the dots. Every split carries the same number of seeds, so the
    # mean over splits equals the old mean over runs.
    out = {}
    for k, sp in by.items():
        assert len({len(v) for v in sp.values()}) == 1, (k, {s_: len(v) for s_, v in sp.items()})
        out[k] = np.array([np.mean(sp[s_]) for s_ in sorted(sp)])
    return out


def _dev(dev, line, m):
    v = dev.get((line, m))
    if v is None or not len(v):
        raise SystemExit(f"[poster] no development records for {m} on {line}")
    return v


def load_dev_splits(art):
    """{(line, method): {split: seed-averaged mrr}} from records.jsonl (development splits)."""
    acc = {}
    for ln in open(os.path.join(art, "rl_acquire", "records.jsonl")):
        r = json.loads(ln)
        acc.setdefault((DEV_LINES[r["dataset"]], r["method"]), {}).setdefault(int(r["split"]), []).append(r["mrr"])
    return {k: {sp: float(np.mean(v)) for sp, v in by.items()} for k, by in acc.items()}


def _dev_wins(devs, line, ref, others):
    """Split-level wins of `ref` over each of `others` (seeds averaged first), summed."""
    a = devs.get((line, ref))
    w = n = 0
    for m in others:
        b = devs.get((line, m))
        if not a or not b:
            raise SystemExit(f"[poster] no development records for {ref} / {m} on {line}")
        for sp in sorted(set(a) & set(b)):
            w += a[sp] > b[sp]
            n += 1
    return w, n


def fig_blind(dev, devs, fig_dir):
    """Blind methods on the development splits (4/104/204; seeds averaged per split), with
    peek PPO above them for reference, in fig 2's layout. Blind PPO is the original,
    pre-specified variant (ppo_blind); the four later variants tie it and are not shown.
    Win columns: the splits (of 3) on which blind PPO beats each baseline, red when all 3.
    Dashed line: GO facility location, the static floor."""
    # peek reference: the same PPO with every effect visible, so the gap is the information alone.
    # Active learning: one method per family (diversity, uncertainty, hybrid), from IterPert's benchmark.
    spec = [("ppo_peek", "RL, peek (ref.)", "ref"), ("ppo_blind", "RL, blind", "rl"),
            ("go_facility", "facility location", "base"), ("iterpert", "IterPert", "base"),
            ("al_coreset", "Core-Set", "base"), ("al_bald", "BALD", "base"), ("al_badge", "BADGE", "base")]
    rows = []
    for m, lab, kind in spec:
        vals = {line: _dev(dev, line, m) for line in ("K562", "RPE1")}
        win = None
        if kind == "base":
            win = {}
            for line in ("K562", "RPE1"):
                w, k = _dev_wins(devs, line, "ppo_blind", [m])
                win[line] = (f"{w}", w == k)
        rows.append({"label": lab, "kind": kind, "vals": vals, "win": win})
    floor = {line: _dev(dev, line, "go_facility").mean() for line in ("K562", "RPE1")}
    _leaderboard(rows, fig_dir, "poster_fig5_blind", 5.6, "blind RL wins\n/ 3 dev. splits",
                 "Dashed: facility location.  Red: all 3.", floor=floor, ci=False)


# ------------------------------------------------------------------ fig 6
BLIND_LAB = {"ppo_blind": "original", "ppo_blind_match": "deployment-size training",
             "ppo_blind_rich": "richer priors", "ppo_blind_xline": "trained on other line",
             "ppo_blind_xline_rich": "other line + priors"}


def fig_why_blind(art, dev, fig_dir):
    """a  blind PPO / GO facility location, on its own validation sub-problems (training scale,
          from summary.json's val_over_facility) and at deployment (per-run MRR / the same split's
          facility-location MRR, records.jsonl): there is little edge even where it trained.
       b  static selection: k-centre vs facility location, under GO and under IterPert's priors."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    summ = json.load(open(os.path.join(art, "rl_acquire", "summary.json")))
    vof = {(DEV_LINES[t["dataset"]], t["method"]): t["val_over_facility"] for t in summ["table"]
           if t["method"] in BLIND_LAB}
    dep = {}
    for ln in open(os.path.join(art, "rl_acquire", "records.jsonl")):
        r = json.loads(ln)
        if r["method"] in BLIND_LAB:
            dep.setdefault((DEV_LINES[r["dataset"]], r["method"]), []).append(r["mrr"] / r["ref_facility"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(COLW, 5.4), gridspec_kw={"wspace": 0.7})
    for line, col in (("K562", DARK), ("RPE1", RED)):
        for m in BLIND_LAB:
            if vof.get((line, m)) is None or (line, m) not in dep:
                raise SystemExit(f"[poster] missing blind diagnostic for {m} on {line}")
            a.plot([0, 1], [vof[(line, m)], float(np.mean(dep[(line, m)]))], color=col, lw=2.2,
                   marker="o", ms=10, mec="white", mew=1.2, alpha=0.85)
    a.axhline(1.0, color=INK, ls="--", lw=1.6)
    a.set_xticks([0, 1])
    a.set_xticklabels(["in training", "deployed"])
    a.set_xlim(-0.3, 1.3)
    a.set_ylim(0.9, 1.2)
    a.set_ylabel("blind PPO $\\div$ heuristic")
    a.legend(handles=[Line2D([], [], color=DARK, lw=3, label="K562"),
                      Line2D([], [], color=RED, lw=3, label="RPE1"),
                      Line2D([], [], color=INK, lw=1.6, ls="--", label="heuristic")],
             loc="upper right", fontsize=19, frameon=False, borderaxespad=0.0)
    _panel(a, "a", x=-0.42, y=1.02)
    for line, col in (("K562", DARK), ("RPE1", RED)):
        for prior, kc, fl in (("GO", "kc_go", "go_facility"),
                              ("IterPert's 8", "kc_iterpert_priors", "fl_iterpert_priors")):
            y0, y1 = _dev(dev, line, kc).mean(), _dev(dev, line, fl).mean()
            b.plot([0, 1], [y0, y1], ls=("-" if prior == "GO" else "--"), color=col, lw=2.6,
                   marker="o", ms=11, mec="white", mew=1.2)
    b.set_xticks([0, 1])
    b.set_xticklabels(["k-centre", "facility\nlocation"])
    b.set_xlim(-0.3, 1.3)
    b.set_ylabel("held-out MRR")
    b.legend(handles=[Line2D([], [], color=MID, lw=2.6, ls="-", label="GO prior"),
                      Line2D([], [], color=MID, lw=2.6, ls="--", label="8 multimodal priors")],
             loc="upper left", fontsize=19, handlelength=1.5, frameon=False, borderaxespad=0.0)
    _panel(b, "b", x=-0.42, y=1.02)
    _save(fig, fig_dir, "poster_fig6_why_blind")


# ------------------------------------------------------------------ fig 8: why blind is capped
CAP_METH = (("ppo_peek", "RL, peek", PINK), ("ppo_blind", "RL, blind", RED))


def fig_capped(art, fig_dir):
    """Why blind is capped, from <art>/story/why_blind.json (why_blind.py).
       a  every gene pair: effect cosine vs GO Jaccard, median and IQR per Jaccard bin
       b  each saved set on the dev splits, relative to the same split's facility-location set:
          the 10 neighbours GO-kNN takes for each held-out gene, their GO Jaccard (x, what a
          blind policy can see) and their effect cosine (y, what the reward follows)."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    p = os.path.join(art, "story", "why_blind.json")
    if not os.path.exists(p):
        raise SystemExit(f"[poster] missing {p} (run why_blind.py)")
    J = json.load(open(p))
    from matplotlib.ticker import FuncFormatter
    _sgn = FuncFormatter(lambda v, _p: "0" if abs(v) < 1e-12 else f"{v:+.2f}".replace("0.", "."))
    fig, (a, b) = plt.subplots(1, 2, figsize=(COLW, 4.6), gridspec_kw={"wspace": 0.55,
                                                                        "width_ratios": [1.0, 1.0]})
    sty = {"K562": dict(mfc=INK, ls="-", dx=-0.1), "RPE1": dict(mfc="white", ls="--", dx=0.1)}
    for ds, d in J.items():
        line = LINES[ds]
        bins = d["pairs"]["bins"]
        x = np.arange(len(bins)) + sty[line]["dx"]
        med = [q["median"] for q in bins]
        a.vlines(x, [q["q25"] for q in bins], [q["q75"] for q in bins], color=MID, lw=2.4, zorder=2)
        a.plot(x, med, color=INK, ls=sty[line]["ls"], lw=2.0, marker="o", ms=11, mfc=sty[line]["mfc"],
               mec=INK, mew=1.8, zorder=3, label=f"{line}  ($\\rho$ = {d['pairs']['spearman']:.2f})")
    a.set_xticks(range(len(bins)))
    a.set_xticklabels([q["label"] for q in bins], rotation=40, ha="right", rotation_mode="anchor")
    a.set_xlim(-0.5, len(bins) - 0.5)
    a.set_ylim(-0.05, 1.0)
    a.set_xlabel("GO overlap of a gene pair")
    a.set_ylabel("effect similarity (cosine)")
    # how many pairs GO separates at all: the two bins where the median moves
    lo = [sum(q["share"] for q in d["pairs"]["bins"][:4]) for d in J.values()]
    hi = [sum(q["share"] for q in d["pairs"]["bins"][4:]) for d in J.values()]
    a.axvspan(3.5, len(bins) - 0.5, color=BLUE, alpha=0.07, lw=0, zorder=0)
    a.text(1.5, 0.93, f"{100 * min(lo):.0f}–{100 * max(lo):.0f}% of pairs", ha="center", va="top",
           fontsize=20, color=DARK)
    a.text(4.5, 0.93, f"{100 * min(hi):.0f}–{100 * max(hi):.0f}%", ha="center", va="top",
           fontsize=20, color=DARK)
    a.legend(loc="center left", bbox_to_anchor=(0.0, 0.74), fontsize=19, frameon=False,
             handlelength=1.6, borderaxespad=0.1)
    _panel(a, "a", x=-0.36, y=1.02)

    b.axhline(0, color=LIGHT, lw=1.2, zorder=0)
    b.axvline(0, color=LIGHT, lw=1.2, zorder=0)
    for ds, d in J.items():
        line = LINES[ds]
        R = d["runs"]
        fac = {r["split"]: r for r in R if r["method"] == "go_facility"}
        for m, _lab, col in CAP_METH:
            sp = sorted({r["split"] for r in R if r["method"] == m})       # seeds averaged per split
            dx = [np.mean([r["go_sim"] for r in R if r["method"] == m and r["split"] == s])
                  - fac[s]["go_sim"] for s in sp]
            dy = [np.mean([r["effect"] for r in R if r["method"] == m and r["split"] == s])
                  - fac[s]["effect"] for s in sp]
            b.plot(dx, dy, "o", ls="none", ms=15, mfc=(col if line == "K562" else "white"), mec=col,
                   mew=2.6, zorder=4)
    b.plot([0], [0], "D", ms=15, color=INK, mec="white", mew=1.5, zorder=5)
    b.annotate("facility location", (0, 0), xytext=(6, -16), textcoords="offset points",
               ha="right", va="top", fontsize=20)
    b.set_ylim(-0.034, 0.092)
    b.xaxis.set_major_formatter(_sgn)
    b.yaxis.set_major_formatter(_sgn)
    b.set_xticks([-0.06, -0.03, 0.0])
    b.set_yticks([0.0, 0.04, 0.08])
    b.set_xlabel("$\\Delta$ GO overlap of neighbours")
    b.set_ylabel("$\\Delta$ their effect similarity")
    b.legend(handles=[Line2D([], [], ls="none", marker="o", ms=13, color=col, label=lab)
                      for _m, lab, col in CAP_METH]
             + [Line2D([], [], ls="none", marker="o", ms=13, mfc=INK, mec=INK, label="K562"),
                Line2D([], [], ls="none", marker="o", ms=13, mfc="white", mec=INK, mew=2, label="RPE1")],
             loc="upper right", fontsize=19, frameon=False, handletextpad=0.1, borderaxespad=0.1)
    _panel(b, "b", x=-0.36, y=1.02)
    _save(fig, fig_dir, "poster_fig8_capped")


# ------------------------------------------------------------------ fig 7: myopic optimisers
# Optimisers of the exact reward REINFORCE gets (MRR on the visible aux genes, peek), from the
# most myopic down: one gene added, one gene swapped, one gene swapped at random (annealing),
# each gene valued on its own (data valuation), then whole sets from per-gene inclusion
# probabilities (CEM). Families with settings: the best setting per split, picked on this same
# reward -- the most generous choice for the baseline on this metric.
MYOPIC_ROWS = [("greedy", ("greedy_from_swap",)),
               ("greedy + swap", ("greedy_swap",)),
               ("annealing$^{*}$", ("sa", "sa_cold", "sa_hot")),
               ("data valuation$^{*}$", ("dv_shapley", "dv_banzhaf", "dv_datamodels")),
               ("CEM$^{*}$", ("cem", "cem_slow", "cem_fast"))]


def myopic_numbers(ps_all, nums):
    """Per split (seeds averaged, both fresh sets): each optimiser's own-reward value as a % of
    REINFORCE's on the same split. Win counts are reconciled, for the single-setting rows,
    against poster_numbers.json's paired own-reward tests (themselves reconciled to the reports)."""
    out = {}
    for line in ("K562", "RPE1"):
        ref = ps_all[(line, "pg_tab")]
        for lab, ms in MYOPIC_ROWS:
            have = [m for m in ms if (line, m) in ps_all]
            if len(have) != len(ms):
                raise SystemExit(f"[poster] {line}: missing {sorted(set(ms) - set(have))} for {lab}")
            keys = sorted(set(ref).intersection(*[set(ps_all[(line, m)]) for m in ms]))
            pct = [100.0 * max(ps_all[(line, m)][k]["own"] for m in ms) / ref[k]["own"] for k in keys]
            best = [max(ms, key=lambda m: ps_all[(line, m)][k]["own"]) for k in keys]
            row = {"methods": list(ms), "n_splits": len(keys), "wins": int(sum(v < 100 for v in pct)),
                   "mean_pct": float(np.mean(pct)), "max_pct": float(np.max(pct)),
                   "splits": [f"{t}:{s}" for t, s in keys], "pct": pct, "best_setting": best}
            if len(ms) == 1:                      # reconcile against the paired own-reward tests
                for tag in sorted({t for t, _ in keys}):
                    want = nums["paired"][tag][f"pg_tab - {ms[0]}"][line]["own"]["wins"]
                    mine = sum(v < 100 for (t, _), v in zip(keys, pct) if t == tag)
                    assert mine == want, (line, ms[0], tag, mine, want)
                    nums["reconciled"] += 1
            out.setdefault(line, {})[lab] = row
            print(f"[poster] own reward vs REINFORCE, {line:4s} {lab:24s} {row['mean_pct']:5.1f}% "
                  f"(max {row['max_pct']:5.1f}%), REINFORCE higher on {row['wins']}/{row['n_splits']}")
    return out


def myopic_panel(b, own, foot_y=-0.155):
    """Every optimiser of REINFORCE's own reward, as a % of REINFORCE's value of it, per split
    (fig 7 b; also drawn by poster_case.py)."""
    rng = np.random.default_rng(0)
    n = len(MYOPIC_ROWS)
    sty = {"K562": dict(dy=0.17, mfc=INK, mec=INK), "RPE1": dict(dy=-0.17, mfc="white", mec=INK)}
    for i, (lab, _) in enumerate(MYOPIC_ROWS):
        yy = n - 1 - i
        for line, k in sty.items():
            row = own[line][lab]
            v = np.asarray(row["pct"])
            b.scatter(v, yy + k["dy"] + rng.uniform(-0.07, 0.07, v.size), s=14, color=MID, alpha=0.5,
                      lw=0, zorder=2)
            b.plot([v.mean()], [yy + k["dy"]], "o", ms=12, mfc=k["mfc"], mec=k["mec"], mew=1.8, zorder=4,
                   label=line if i == 0 else None)
    b.axvline(100, color=RED, lw=2.4, zorder=3)
    b.text(99.0, n - 0.45, "REINFORCE", color=RED, ha="right", va="bottom", fontsize=20)
    b.set_xlim(50, 103)
    b.set_xticks([60, 70, 80, 90, 100])
    b.set_ylim(-0.6, n - 0.1)
    b.set_yticks(range(n))
    b.set_yticklabels([lab for lab, _ in MYOPIC_ROWS][::-1], fontsize=22)
    b.tick_params(axis="y", length=0)
    b.spines["left"].set_visible(False)
    b.set_xlabel("% of REINFORCE's reward")
    b.legend(loc="lower left", fontsize=20, frameon=False, borderaxespad=0.1, handletextpad=0.1,
             ncol=1)
    b.text(1.0, foot_y, "*best of 3 settings per split", transform=b.transAxes, fontsize=21,
           color=DARK, ha="right", va="top")


def fig_myopic(art, own, fig_dir):
    """a  one greedy decision (K562, artifacts/story/story_<K562>.npz, fig21 a): every
          candidate's gain on the reward genes vs on held-out genes, at greedy's median-r step.
       b  every optimiser of that same reward, as a % of REINFORCE's value of it, per split."""
    import matplotlib.pyplot as plt
    p = os.path.join(art, "story", "story_replogle_k562_essential.npz")
    if not os.path.exists(p):
        raise SystemExit(f"[poster] missing {p}")
    S = dict(np.load(p, allow_pickle=False))
    st, cand, dv, dh, r = S["noise_step"], S["noise_cand"], S["noise_dvis"], S["noise_dhid"], S["noise_r"]
    picked = S["noise_picked"]
    steps = np.arange(1, r.size + 1)
    med = float(np.nanmedian(r))
    t = int(steps[np.nanargmin(np.abs(r - med))])
    m = st == t
    x, y, c = dv[m] * 1e3, dh[m] * 1e3, cand[m]
    gp = int(np.flatnonzero(c == picked[t - 1])[0])
    bh = int(np.argmax(y))
    rank_h = int((y > y[gp]).sum()) + 1
    fig, (a, b) = plt.subplots(1, 2, figsize=(COLW, 6.8),
                               gridspec_kw={"wspace": 0.95, "width_ratios": [1.0, 1.0]})
    a.axhline(0, color=MID, lw=1.0, ls=":")
    a.axvline(0, color=MID, lw=1.0, ls=":")
    a.scatter(x, y, s=22, color=LIGHT, edgecolors=MID, linewidths=0.4, zorder=2, rasterized=True)
    a.scatter([x[gp]], [y[gp]], s=150, color=RED, edgecolors=INK, linewidths=1.2, zorder=4,
              label=f"greedy's pick\n(rank {rank_h}/{x.size})")
    a.scatter([x[bh]], [y[bh]], s=160, marker="^", color=INK, zorder=4, label="best on held-out")
    span = y.max() - y.min()
    a.set_ylim(y.min() - 0.05 * span, y.max() + 0.8 * span)
    a.set_xlabel("gain, training genes")
    a.set_ylabel("gain, held-out genes")
    a.plot([], [], " ", label=f"median $r$ = {med:.2f}")       # over greedy's 99 decisions
    a.legend(loc="upper left", fontsize=20, handletextpad=0.2, borderaxespad=0.1, frameon=False)
    _panel(a, "a", x=-0.3, y=1.02)

    myopic_panel(b, own)
    _panel(b, "b", x=-0.75, y=1.02)
    _save(fig, fig_dir, "poster_fig7_myopic")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--art-dir", required=True)
    ap.add_argument("--fig-dir", required=True)
    a = ap.parse_args()
    _poster_style()
    os.makedirs(a.fig_dir, exist_ok=True)
    sets = load(a.art_dir)
    nums, ps_all = numbers(sets)
    nums["own_vs_reinforce"] = myopic_numbers(ps_all, nums)
    print(f"[poster] reconciled {nums['reconciled']} comparisons against the reports' own tests")
    if nums["reconciled"] == 0:
        raise SystemExit("[poster] nothing reconciled -- the records and the tests disagree in shape")
    p = os.path.join(a.fig_dir, "poster_numbers.json")
    json.dump(nums, open(p, "w"), indent=1)
    print(f"[poster] wrote {p}")
    fig_motivation(a.art_dir, a.fig_dir)
    fig_heldout(ps_all, nums, a.fig_dir)
    fig_wins(nums, a.fig_dir)
    fig_ablations(ps_all, a.fig_dir)
    dev = load_dev(a.art_dir)
    fig_blind(dev, load_dev_splits(a.art_dir), a.fig_dir)
    fig_why_blind(a.art_dir, dev, a.fig_dir)
    fig_myopic(a.art_dir, nums["own_vs_reinforce"], a.fig_dir)
    fig_capped(a.art_dir, a.fig_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
