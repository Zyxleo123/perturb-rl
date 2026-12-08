"""Figures for the 3-minute video, beyond the poster's and the supplement's.

One message per figure, for slides that carry one (at most two) figures each: no titles, no
panel letters, no explanatory text on the figure (the slide text says it). Poster look: STIX
serif, greyscale + the RdBu red/blue accent. Diagrams are TikZ in video/diagram_*.tex.

  compute   <art>/video/random_sets.json: held-out MRR of 1,000 uniformly random 100-gene sets
            per fresh split (sets B and C, both lines), all scored by rl_acquire's exact Reporter.
            Draws come from rl_acquire.random_dist's own generator (seed 9100), so the median of
            the first 100 must equal the opt summary's `random` entry (to 1e-5: float32 BLAS
            threading can flip a tied rank), else exit 1.
  draw      plot_data_matrix               real K562 GO annotations and knockdown effects
            plot_random_sets               random sets vs. the selected sets, per split
            plot_training_curves           training reward vs. evaluations, every optimiser
            plot_heldout_during_training   held-out MRR along REINFORCE training
            plot_per_split_gain            per-split paired gain of RL over each baseline
            plot_transfer_vs_per_split     zero-shot transfer vs. per-split policy, per split
            plot_information_ladder        development splits: what each level of information buys
            video_numbers.json             every number behind them

Usage: python -I video_figs.py compute --art-dir D [--procs N]
       python -I video_figs.py draw --art-dir D --fig-dir D
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # our own scripts/ only
from story_draw import _style, RED, BLUE, INK, DARK, MID, LIGHT  # noqa: E402

LINES = {"replogle_k562_essential": "K562", "replogle_rpe1_essential": "RPE1"}
SETS = {"B": ("summary_s1804-3204.json", range(1804, 3205, 100)),
        "C": ("summary_s3304-4704.json", range(3304, 4705, 100))}
N_DRAWS = 1000


def _slide_style():
    import matplotlib as mpl
    _style()
    mpl.rcParams.update({"font.size": 15, "axes.labelsize": 15, "xtick.labelsize": 13,
                         "ytick.labelsize": 13, "legend.fontsize": 13,
                         "axes.linewidth": 0.9, "xtick.major.width": 0.9, "ytick.major.width": 0.9,
                         "xtick.major.size": 4, "ytick.major.size": 4, "lines.linewidth": 1.8,
                         "axes.labelpad": 4, "savefig.dpi": 200})


def _save(fig, fig_dir, stem):
    import matplotlib.pyplot as plt
    for ext in ("pdf", "png"):
        p = os.path.join(fig_dir, f"{stem}.{ext}")
        fig.savefig(p, bbox_inches="tight", pad_inches=0.06)
        print(f"[video] wrote {p}")
    plt.close(fig)


def _summaries(art):
    out = {}
    for tag, (fn, _) in SETS.items():
        p = os.path.join(art, "rl_acquire", "opt", fn)
        if not os.path.exists(p):
            raise SystemExit(f"[video] missing {p}")
        out[tag] = json.load(open(p))
    return out


def _per_split(summ, metric="mrr"):
    """{(line, method): {split: value averaged over seeds}} over both fresh sets."""
    acc = {}
    for d in summ.values():
        for r in d["records"]:
            acc.setdefault((LINES[r["dataset"]], r["method"]), {}).setdefault(r["split"], []).append(r[metric])
    return {k: {s: float(np.mean(v)) for s, v in by.items()} for k, by in acc.items()}


def _random_med(summ):
    """{(line, split): median held-out MRR of rl_acquire's 100 random sets}"""
    out = {}
    for d in summ.values():
        for k, v in d["random"].items():
            ds, s = k.split("__s")
            out[(LINES[ds], int(s))] = float(v)
    return out


# ================================================================== compute
_WORLDS = {}


def _draw_split(task):
    """1,000 random sets on one (dataset, split), every one through the exact Reporter the opt
    summaries used (the fast RewardSet rounds cosines to 1e-6; its extra ties move single draws by
    up to ~7e-4, so it is not used here)."""
    import rl_acquire as RA
    art, ds, s, ref = task
    if ds not in _WORLDS:
        _WORLDS[ds] = RA.World(os.path.join(art, "rl_acquire", f"cache_{ds}.npz"))
    W = _WORLDS[ds]
    dep = RA.split_of(W.K, s)
    act = dep["act"]
    rep_fn = RA.Reporter(W, dep["rep"], act)
    g = np.random.default_rng(9100)          # random_dist's generator, draw for draw
    m = np.array([rep_fn(act[g.choice(act.size, size=RA.B_DEPLOY, replace=False)])["mrr"]
                  for _ in range(N_DRAWS)])
    return ds, s, m, float(np.median(m[:100])), ref


def compute(art, n_proc):
    from multiprocessing import get_context
    import rl_acquire as RA
    summ = _summaries(art)
    med = _random_med(summ)
    tasks = [(art, ds, s, med[(line, s)]) for ds, line in LINES.items()
             for _, splits in SETS.values() for s in splits]
    out = {"n_draws": N_DRAWS, "seed": 9100, "budget": RA.B_DEPLOY, "scorer": "rl_acquire.Reporter",
           "draws": {}}
    gaps = []
    with get_context("fork").Pool(n_proc) as pool:
        for ds, s, m, m100, ref in pool.imap_unordered(_draw_split, tasks):
            line = LINES[ds]
            # the first 100 are random_dist's own draws: must reproduce the summary's median. Not
            # bit-exact: BLAS threading moves float32 sums at ~1e-7, enough to flip a tied rank
            # (measured: 9e-7 on RPE1 s2204 with one thread per worker, job 145794)
            gaps.append(abs(m100 - ref))
            if abs(m100 - ref) > 1e-5:
                raise SystemExit(f"[video] {line} s{s}: median of first 100 draws {m100:.8f} != opt "
                                 f"summary random {ref:.8f}; refusing to write")
            out["draws"][f"{line}__s{s}"] = [float(x) for x in m]
            print(f"[video] {line} s{s}: median100={m100:.8f} (summary {ref:.8f}) "
                  f"max{N_DRAWS}={m.max():.4f}", flush=True)
    out["max_gap_to_summary_median"] = float(max(gaps))
    print(f"[video] largest |median of first 100 - summary random| over {len(gaps)} splits: {max(gaps):.2e}")
    os.makedirs(os.path.join(art, "video"), exist_ok=True)
    p = os.path.join(art, "video", "random_sets.json")
    json.dump(out, open(p, "w"))
    print(f"[video] wrote {p}")


# ================================================================== plots: one message each
def _all_splits():
    return [s for _, sp in SETS.values() for s in sp]


def fig_data(art, fig_dir):
    """Real K562 data: GO annotations (features) beside knockdown effects (labels)."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    z = np.load(os.path.join(art, "rl_acquire", "cache_replogle_k562_essential.npz"), allow_pickle=False)
    Y, F = z["Y"].astype(np.float64), z["F"].astype(np.float64)
    rng = np.random.default_rng(0)
    R = rng.choice(Y.shape[0], size=60, replace=False)        # 60 knockdowns, uniformly drawn
    cols = np.argsort(-Y.var(0))[:150]                         # 150 most variable readout genes
    Ys = Y[:, cols] - Y[:, cols].mean(0)
    vt = np.linalg.svd(Ys, full_matrices=False)[2]
    o = np.argsort(vt[0])
    cols, load = cols[o], vt[0][o]
    R = R[np.argsort(Ys[R][:, o] @ load)]                      # rows and columns by PC1
    M = Y[np.ix_(R, cols)]
    lim = float(np.percentile(np.abs(M), 98))
    terms = np.argsort(-F[R].sum(0))[:30]
    G = F[np.ix_(R, terms)]
    _slide_style()
    fig = plt.figure(figsize=(8.0, 5.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[0.22, 1.0], wspace=0.05)
    a_go, a_y = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    a_go.imshow(G, aspect="auto", cmap=ListedColormap(["white", "0.3"]), interpolation="nearest")
    im = a_y.imshow(M, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
    for ax in (a_go, a_y):
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(0.6)
    a_go.set_ylabel("knocked-down genes")
    a_go.set_xlabel("GO terms")
    a_y.set_xlabel("readout genes")
    cb = fig.colorbar(im, ax=a_y, fraction=0.035, pad=0.02, aspect=25)
    cb.set_label(r"$\Delta$ expression vs. control")
    cb.outline.set_linewidth(0.5)
    _save(fig, fig_dir, "plot_data_matrix")


def fig_random_sets(art, fig_dir, summ):
    """Held-out MRR of 1,000 random 100-gene sets per split vs. the selected sets."""
    import matplotlib.pyplot as plt
    J = json.load(open(os.path.join(art, "video", "random_sets.json")))
    med, ps = _random_med(summ), _per_split(summ)
    meths = [("pg_tab", "RL, per-split", RED, "o", True),
             ("ppo_xl_full", "RL, transfer", RED, "o", False),
             ("sa_best_oracle", "annealing", DARK, "s", True),
             ("greedy_from_swap", "greedy", DARK, "D", False)]
    rng = np.random.default_rng(2)
    _slide_style()
    fig, axes = plt.subplots(2, 1, figsize=(8.0, 5.6), sharex=True, gridspec_kw={"hspace": 0.25})
    bins = np.linspace(0.6, 1.9, 105)
    out = {}
    for ax, line in zip(axes, ("K562", "RPE1")):
        sp = _all_splits()
        r = np.concatenate([np.array(J["draws"][f"{line}__s{s}"]) / med[(line, s)] for s in sp])
        ax.hist(r, bins=bins, color=LIGHT, edgecolor="white", linewidth=0.3, density=True,
                label=f"random sets" if line == "K562" else None)
        top = ax.get_ylim()[1]
        for i, (m, lab, c, mk, filled) in enumerate(meths):
            v = np.array([ps[(line, m)][s] / med[(line, s)] for s in sp])
            y = top * (1.2 + 0.22 * i) + rng.uniform(-0.05, 0.05, v.size) * top
            ax.scatter(v, y, s=22, marker=mk, facecolor=c if filled else "white", edgecolor=c, lw=1.0,
                       zorder=3, clip_on=False, label=lab if line == "K562" else None)
        ax.axvline(1.0, color=INK, lw=0.7, ls=(0, (3, 2)))
        ax.set_ylim(0, top * 2.05)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xlim(0.6, 1.9)
        ax.text(0.0, 0.98, line, transform=ax.transAxes, ha="left", va="top")
        mx = {s: max(J["draws"][f"{line}__s{s}"]) for s in sp}
        out[line] = {"n_splits": len(sp), "n_random_per_split": N_DRAWS,
                     "random_ratio_p05": float(np.percentile(r, 5)),
                     "random_ratio_p95": float(np.percentile(r, 95)),
                     **{f"{m}_mean_ratio": float(np.mean([ps[(line, m)][s] / med[(line, s)] for s in sp]))
                        for m, *_ in meths},
                     **{f"{m}_splits_above_best_random": int(sum(ps[(line, m)][s] > mx[s] for s in sp))
                        for m, *_ in meths}}
    axes[1].set_xlabel("held-out MRR / median random set")
    axes[0].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), handletextpad=0.2, borderaxespad=0.0)
    _save(fig, fig_dir, "plot_random_sets")
    return out


def _curves(art, method, ds, splits):
    out = {}
    for s in splits:
        for f in sorted(glob.glob(os.path.join(art, "rl_acquire", "runs", f"{method}__{ds}__s{s}__seed*.curve.jsonl"))):
            seed = int(f.split("__seed")[1].split(".")[0])
            out[(s, seed)] = [json.loads(x) for x in open(f)]
    return out


def _run(art, method, ds, s, seed):
    p = os.path.join(art, "rl_acquire", "runs", f"{method}__{ds}__s{s}__seed{seed}.json")
    if not os.path.exists(p):
        return None
    r = json.load(open(p))
    return r[0] if isinstance(r, list) else r


def _xticks(ax, right=20):
    ax.set_xlim(0, right)
    ax.set_xticks([0, 5, 10, 15, 19.2])
    ax.set_xticklabels(["0", "5", "10", "15", "19.2"])
    ax.set_xlabel("reward evaluations (thousands)")


def _curve_runs(art, ds, splits):
    """Learning curves with their own run records, all as logged in the training env.

    The opt summaries re-score every chosen set in the analysis env, whose kNN tie-breaking
    differs (own-reward drift ~1e-3), so the curve figures never mix in summary values: every
    number comes from the run's own .json / .curve.jsonl, and each curve's last point must
    equal its run's logged result."""
    pg, sa, ce = (_curves(art, m, ds, splits) for m in ("pg_tab", "sa", "cem"))
    out = {}
    for k in sorted(pg):
        if k not in sa or k not in ce:
            continue
        run = {m: _run(art, m, ds, *k) for m in ("pg_tab", "sa", "cem", "greedy_swap")}
        if any(v is None for v in run.values()):
            continue
        assert pg[k][-1]["mode_own_reward"] == run["pg_tab"]["own_reward"], (ds, k)
        assert pg[k][-1]["rep_mrr"] == run["pg_tab"]["rep_mrr"], (ds, k)
        assert sa[k][-1]["best_own_reward"] == run["sa"]["own_reward"], (ds, k)
        assert ce[k][-1]["mode_own_reward"] == run["cem"]["mode_own_reward"], (ds, k)
        out[k] = {"pg": pg[k], "sa": sa[k], "cem": ce[k], "run": run}
    return out


def fig_train_curves(art, fig_dir, summ):
    """Training reward vs. reward evaluations: REINFORCE vs. annealing and CEM on the same reward."""
    import matplotlib.pyplot as plt
    splits = _all_splits()
    _slide_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3), sharey=True, gridspec_kw={"wspace": 0.08})
    nums = {}
    for ax, (ds, line) in zip(axes, LINES.items()):
        C = _curve_runs(art, ds, splits)
        keys = sorted(C)
        ref = {k: C[k]["run"]["pg_tab"]["own_reward"] for k in keys}
        nums[line] = {"runs": len(keys)}
        for name, xk, yk, xs, lab, c in (("cem", "iter", "mode_own_reward", 32, "CEM", MID),
                                         ("sa", "evals", "best_own_reward", 1, "annealing", DARK),
                                         ("pg", "iter", "mode_own_reward", 32, "REINFORCE", RED)):
            x = np.array([r[xk] for r in C[keys[0]][name]], float) * xs / 1000
            Yc = np.array([[r[yk] / ref[k] * 100 for r in C[k][name]] for k in keys])
            ax.fill_between(x, np.percentile(Yc, 10, 0), np.percentile(Yc, 90, 0), color=c, alpha=0.15, lw=0)
            ax.plot(x, Yc.mean(0), color=c, label=lab, marker="o", ms=3.5)
            nums[line][f"{lab}_final_pct_of_reinforce"] = float(Yc.mean(0)[-1])
        gr = np.mean([C[k]["run"]["greedy_swap"]["greedy_own_reward"] / ref[k] * 100 for k in keys])
        gw = np.mean([C[k]["run"]["greedy_swap"]["own_reward"] / ref[k] * 100 for k in keys])
        ax.axhline(gr, color=INK, lw=1.0, ls=(0, (1, 1.5)), label="greedy")
        ax.axhline(gw, color=INK, lw=1.0, ls=(0, (4, 2)), label="greedy + swap")
        _xticks(ax)
        ax.text(0.97, 0.04, line, transform=ax.transAxes, ha="right", va="bottom")
        nums[line].update({"greedy_pct_of_reinforce": float(gr), "greedy_swap_pct_of_reinforce": float(gw),
                           "note": "training-env logged values; greedy + swap also spent ~100 x 437 "
                                   "greedy evaluations before its 19,200 swap evaluations"})
    axes[0].set_ylabel("training reward\n(% of REINFORCE final)")
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), handlelength=1.8, borderaxespad=0.0)
    _save(fig, fig_dir, "plot_training_curves")
    return nums


def fig_heldout_curve(art, fig_dir, summ):
    """Held-out MRR of REINFORCE's current set along training; the same runs' final annealing and
    greedy sets as levels. One panel per line."""
    import matplotlib.pyplot as plt
    splits, med = _all_splits(), _random_med(summ)
    _slide_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3), gridspec_kw={"wspace": 0.22})
    nums = {}
    for ax, (ds, line) in zip(axes, LINES.items()):
        C = _curve_runs(art, ds, splits)
        keys = sorted(C)
        x = np.array([r["iter"] for r in C[keys[0]]["pg"]]) * 32 / 1000
        H = np.array([[r["rep_mrr"] / med[(line, k[0])] for r in C[k]["pg"]] for k in keys])
        sa = np.mean([C[k]["run"]["sa"]["rep_mrr"] / med[(line, k[0])] for k in keys])
        gr = np.mean([C[k]["run"]["greedy_swap"]["greedy_rep"]["mrr"] / med[(line, k[0])] for k in keys])
        ax.fill_between(x, np.percentile(H, 25, 0), np.percentile(H, 75, 0), color=RED, alpha=0.12, lw=0)
        ax.plot(x, H.mean(0), color=RED, marker="o", ms=3.5, label="REINFORCE")
        ax.axhline(sa, color=DARK, lw=1.2, ls=(0, (4, 2)), label="annealing, final")
        ax.axhline(gr, color=INK, lw=1.0, ls=(0, (1, 1.5)), label="greedy, final")
        _xticks(ax)
        ax.text(0.03, 0.97, line, transform=ax.transAxes, ha="left", va="top")
        nums[line] = {"runs": len(keys), "start_ratio": float(H.mean(0)[0]), "end_ratio": float(H.mean(0)[-1]),
                      "annealing_ratio": float(sa), "greedy_ratio": float(gr),
                      "note": "training-env logged MRR / analysis-env random median of the split; "
                              "annealing = default schedule (sa), as in plot_training_curves"}
    axes[0].set_ylabel("held-out MRR / random")
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), handlelength=1.8, borderaxespad=0.0)
    _save(fig, fig_dir, "plot_heldout_during_training")
    return nums


def _seed_paired(summ, line, ref, vs):
    """split -> seed-paired mean difference in held-out MRR (as opt_report / poster_figs)."""
    by = {}
    for d in summ.values():
        for r in d["records"]:
            if LINES[r["dataset"]] == line and r["method"] in (ref, vs):
                by.setdefault(r["split"], {}).setdefault(r["method"], {})[r["seed"]] = r["mrr"]
    out = {}
    for s, m in by.items():
        if ref in m and vs in m:
            sh = sorted(set(m[ref]) & set(m[vs]))
            out[s] = float(np.mean([m[ref][x] - m[vs][x] for x in sh])) if sh else \
                float(np.mean(list(m[ref].values())) - np.mean(list(m[vs].values())))
    return out


def fig_paired(art, fig_dir, summ):
    """Per-split held-out gain of the per-split RL policy over each baseline, 30 fresh splits."""
    import matplotlib.pyplot as plt
    from scipy import stats
    med = _random_med(summ)
    base = [("greedy_from_swap", "greedy"), ("cem_best_oracle", "CEM"),
            ("dv_best_oracle", "data valuation"), ("sa_best_oracle", "annealing")]
    rng = np.random.default_rng(1)
    _slide_style()
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    nums = {}
    for i, (m, lab) in enumerate(base):
        for j, line in enumerate(("K562", "RPE1")):
            d = _seed_paired(summ, line, "pg_tab", m)
            sp = sorted(d)
            v = np.array([d[s] / med[(line, s)] for s in sp]) * 100
            y = i + (0.17 if j == 0 else -0.17) + rng.uniform(-0.07, 0.07, v.size)
            col = np.where(v > 0, RED, BLUE)
            ax.scatter(v, y, s=24, facecolor=col if j == 0 else "white", edgecolor=col, lw=1.0, zorder=3)
            nums[f"{line}: per-split RL - {lab}"] = {
                "splits_won": int((v > 0).sum()), "n_splits": len(sp),
                "p_two_sided": float(stats.ttest_1samp([d[s] for s in sp], 0.0).pvalue),
                "mean_gain_pct_of_random": float(v.mean())}
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(range(len(base)))
    ax.set_yticklabels([lab for _, lab in base])
    ax.set_ylim(-0.6, len(base) - 0.4)
    ax.set_xlabel("RL $-$ baseline, held-out MRR (% of random)")
    ax.scatter([], [], s=24, facecolor=INK, edgecolor=INK, label="K562")
    ax.scatter([], [], s=24, facecolor="white", edgecolor=INK, label="RPE1")
    ax.legend(loc="upper right", handletextpad=0.1)
    _save(fig, fig_dir, "plot_per_split_gain")
    return nums


def fig_transfer(art, fig_dir, summ):
    """Per split: the zero-shot transfer policy vs. the per-split policy, held-out MRR / random."""
    import matplotlib.pyplot as plt
    med, ps = _random_med(summ), _per_split(summ)
    _slide_style()
    fig, ax = plt.subplots(figsize=(5.2, 5.0))
    lo, hi, nums = 1.0, 1.0, {}
    for line, filled in (("K562", True), ("RPE1", False)):
        sp = sorted(set(ps[(line, "pg_tab")]) & set(ps[(line, "ppo_xl_full")]))
        x = np.array([ps[(line, "pg_tab")][s] / med[(line, s)] for s in sp])
        y = np.array([ps[(line, "ppo_xl_full")][s] / med[(line, s)] for s in sp])
        ax.scatter(x, y, s=30, facecolor=RED if filled else "white", edgecolor=RED, lw=1.0, label=line, zorder=3)
        lo, hi = min(lo, x.min(), y.min()), max(hi, x.max(), y.max())
        nums[line] = {"n_splits": len(sp), "transfer_higher": int((y > x).sum()),
                      "mean_per_split": float(x.mean()), "mean_transfer": float(y.mean()),
                      "r": float(np.corrcoef(x, y)[0, 1])}
    pad = 0.04
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=MID, lw=0.8, ls=(0, (3, 2)))
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_aspect("equal")
    ax.set_xlabel("per-split policy")
    ax.set_ylabel("transfer policy (zero-shot)")
    ax.legend(loc="upper left", handletextpad=0.1)
    _save(fig, fig_dir, "plot_transfer_vs_per_split")
    return nums


# Published blind selectors (IterPert and the active-learning methods of its benchmark), drawn as
# one band from the lowest to the highest method mean, each method's mean a tick inside it.
PUBLISHED = ["iterpert", "al_coreset", "al_bald", "al_batchbald", "al_badge", "al_lcmd", "al_acsfw",
             "al_kmeans", "al_typiclust"]
LADDER = [("GO only", [("published", "published methods", LIGHT), ("go_facility", "facility location", DARK),
                       ("ppo_blind", "RL, blind", RED)]),
          ("peek", [("greedy_aux_all", "greedy", DARK), ("pg_tab", "RL, peek", RED)]),
          ("oracle", [("cheat_rep_all", "greedy on held-out", INK)])]


def fig_ladder(art, fig_dir):
    """Development splits: held-out MRR / random at each level of information."""
    import matplotlib.pyplot as plt
    acc = {}
    for ln in open(os.path.join(art, "rl_acquire", "records.jsonl")):
        r = json.loads(ln)
        acc.setdefault((LINES[r["dataset"]], r["method"]), {}).setdefault(r["split"], []).append(
            r["mrr"] / r["ref_med"])
    rows = [(g, m, lab, c) for g, ms in LADDER for (m, lab, c) in ms]
    ys, y, prev = [], 0.0, None
    for g, *_ in rows:
        if prev is not None and g != prev:
            y += 0.7
        ys.append(y)
        prev = g
        y += 1
    _slide_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharey=True, gridspec_kw={"wspace": 0.06})
    nums = {}
    for ax, line in zip(axes, ("K562", "RPE1")):
        xmax = 1.0
        for (g, m, lab, c), yy in zip(rows, ys):
            if m == "published":
                means = []
                for pm in PUBLISHED:
                    sp = acc.get((line, pm))
                    if not sp:
                        raise SystemExit(f"[video] no development records for {pm} on {line}")
                    means.append(np.mean([np.mean(x) for x in sp.values()]))
                means = np.array(means)
                ax.barh(yy, means.max() - means.min(), left=means.min(), height=0.62, color=c, lw=0)
                ax.vlines(means, yy - 0.31, yy + 0.31, color=MID, lw=1.0)
                xmax = max(xmax, means.max())
                nums[f"{line}: {lab}"] = {"min_mean_ratio": float(means.min()),
                                          "max_mean_ratio": float(means.max()),
                                          "per_method": dict(zip(PUBLISHED, map(float, means)))}
                continue
            sp = acc.get((line, m))
            if not sp:
                raise SystemExit(f"[video] no development records for {m} on {line}")
            v = np.array([np.mean(x) for x in sp.values()])
            ax.barh(yy, v.mean() - 1.0, left=1.0, height=0.62, color=c, lw=0)
            ax.scatter(v, np.full(v.size, yy), s=16, color="white", edgecolor=INK, lw=0.7, zorder=3)
            xmax = max(xmax, v.max())
            nums[f"{line}: {lab}"] = {"mean_ratio": float(v.mean()), "n_splits": len(v), "method": m}
        ax.axvline(1.0, color=INK, lw=0.8)
        ax.set_xlim(0.9, xmax + 0.1)
        ax.set_xlabel("held-out MRR / random")
        ax.text(0.97, 0.98, line, transform=ax.transAxes, ha="right", va="top")
    axes[1].tick_params(left=False)
    axes[1].spines["left"].set_visible(False)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([lab for *_, lab, _ in rows])
    axes[0].invert_yaxis()
    groups = {}
    for (g, *_), yy in zip(rows, ys):
        groups.setdefault(g, []).append(yy)
    tr = axes[0].get_yaxis_transform()
    for g, yy in groups.items():
        axes[0].plot([-0.47, -0.47], [min(yy) - 0.32, max(yy) + 0.32], color=INK, lw=1.0, transform=tr, clip_on=False)
        axes[0].text(-0.50, np.mean(yy), g, transform=tr, ha="right", va="center")
    _save(fig, fig_dir, "plot_information_ladder")
    return nums


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("compute", "draw"))
    p.add_argument("--art-dir", required=True)
    p.add_argument("--fig-dir")
    p.add_argument("--procs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "2")))
    a = p.parse_args()
    if a.stage == "compute":
        compute(a.art_dir, a.procs)
        return
    os.makedirs(a.fig_dir, exist_ok=True)
    summ = _summaries(a.art_dir)
    nums = {}
    fig_data(a.art_dir, a.fig_dir)
    if os.path.exists(os.path.join(a.art_dir, "video", "random_sets.json")):
        nums["random_sets"] = fig_random_sets(a.art_dir, a.fig_dir, summ)
    else:
        print("[video] random_sets.json missing: plot_random_sets skipped (run the compute stage)")
    nums["training_curves"] = fig_train_curves(a.art_dir, a.fig_dir, summ)
    nums["heldout_during_training"] = fig_heldout_curve(a.art_dir, a.fig_dir, summ)
    nums["per_split_gain"] = fig_paired(a.art_dir, a.fig_dir, summ)
    nums["transfer_vs_per_split"] = fig_transfer(a.art_dir, a.fig_dir, summ)
    nums["information_ladder"] = fig_ladder(a.art_dir, a.fig_dir)
    p = os.path.join(a.fig_dir, "video_numbers.json")
    json.dump(nums, open(p, "w"), indent=1)
    print(f"[video] wrote {p}")


if __name__ == "__main__":
    main()
