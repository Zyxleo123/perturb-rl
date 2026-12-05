#!/usr/bin/env python
"""PPO-trained acquisition (adapted MetaBO) for closed-loop blind phenotype search (task and
baselines: rl_search.py).

A learned acquisition function in the MetaBO sense (Volpp et al., ICLR 2020): a
permutation-equivariant MLP scores every unmeasured candidate from features that summarise
the state of the search -- the GP posterior (Tanimoto/GO kernel) mean and sd, the project's
GO-kNN prediction (static and re-fit on what has been measured), how close the candidate
is in GO to measured genes that turned out good, and the budget spent -- and the next
round's batch is sampled Plackett-Luce from those scores (Gumbel top-b). Trained with PPO
on per-pick hit rewards, group-relative advantages over G rollouts of the same target
(return-to-go from each pick), clipped ratio.

Where it is trained (method suffix):
  _xl     the OTHER cell line's whole atlas, at deployment scale: each training universe
          re-splits it into 437 candidates / targets (1/6 of genes) / visible rest (a pilot of
          PJ_SR_NVIS of it in cold start). Genes that are report genes of the deployment split
          are dropped from the source entirely (as in rl_sim.py). Checkpoint chosen on fixed
          validation universes of the same source line. Nothing of the target line is touched.
  _self   the deployment line's VISIBLE atlas (aux) only, re-split the same way at the scale
          it allows -- candidate signatures never enter training. Full visibility only.
Every run also tunes the hand rules (GP-UCB beta; kNN/GP-UCB hybrid) on the same source
validation universes and deploys the winner: the transfer counterpart of the policy.
Deployed greedily (top-b of the scores) on the real split, scored by rl_search.Search.score:
the identical measurement as every probe row.

Usage:
  python -I rl_search_train.py train --cache-dir D --out-dir D --task-index I [--threads n]
  python -I rl_search_train.py grid
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # our own scripts/ only
import numpy as np  # noqa: E402

import rl_acquire as RA  # noqa: E402
import rl_search as SR  # noqa: E402

RH = RA.RH
SMOKE = os.environ.get("PJ_RLA_SMOKE", "") not in ("", "0")
FEATS = ["mu_z", "sd_z", "mu_rank", "knn_z", "knn0_z", "knn_rank", "hit_nb", "hit_wmean",
         "max_j_meas", "deg_z", "spent", "best_z", "mean_z"]
# The policy is MetaBO's neural acquisition function (Volpp et al., ICLR 2020), adapted:
#   metabo       MetaBO's own inputs -- GP posterior mean, sd, and budget used (t/T). MetaBO
#                also feeds the input location x; genes have no coordinates, so it is dropped.
#   metabo_both  + the project's GO-kNN predictor (adaptive and static score, its rank): the
#                policy sees BOTH surrogate models, whose strengths the probe shows differ
#                (kNN is the better static ranker, the GP uses feedback far better).
#   metabo_full  + GO proximity to measured hits, GO degree and search-state summaries.
# Suffix _xl = trained on the other cell line (MetaBO's transfer setting: source tasks ->
# target task); _self = the deployment line's own aux atlas (full visibility only).
INPUTS = {
    "metabo": ["mu_z", "sd_z", "spent"],
    "metabo_both": ["mu_z", "sd_z", "spent", "mu_rank", "knn_z", "knn0_z", "knn_rank"],
    "metabo_full": FEATS,
}
METHODS = ("metabo_xl", "metabo_both_xl", "metabo_full_xl", "metabo_full_self")


def method_parts(method):
    """-> (feature columns, where trained, residual?). A `_res` method (added 2026-12-02 after
    the first dev reading) is RESIDUAL policy learning (Silver et al. 2018; Johannink et al.
    ICRA 2019): logit = a * (hand rule tuned on the source line) + MLP(features), MLP output
    initialised ~0 and a learnable (init RES_A), so training starts AT the best hand rule and
    PPO learns corrections to it. The first reading had the plain policy only re-learning that
    rule: on its own source validation it sat -0.003..+0.015 from it after 120 iterations."""
    base, where = method.rsplit("_", 1)
    res = base.endswith("_res")
    if res:
        base = base[:-4]
    if base not in INPUTS or where not in ("xl", "self"):
        raise ValueError(method)
    return [FEATS.index(f) for f in INPUTS[base]], where, res


RES_A = 3.0
CFG = {"iters": 300, "n_targets": 32, "group": 8, "epochs": 4, "n_mb": 4, "lr": 1e-3,
       "clip": 0.2, "ent": 0.003, "hidden": 32, "n_pool": 16, "n_val": 3, "val_every": 10,
       "eta": 1.0, "self_act": 200}
if SMOKE:
    CFG.update(iters=3, n_pool=2, n_val=1, val_every=1, n_targets=4, group=2)


def env_num(name, default, typ=float):
    v = os.environ.get(name, "")
    return typ(v) if v else default


ROUNDS = env_num("PJ_SR_ROUNDS", 6, int)
CFG["iters"] = env_num("PJ_SR_ITERS", CFG["iters"], int) if not SMOKE else CFG["iters"]
CFG["eta"] = env_num("PJ_SR_ETA", CFG["eta"], float)


def log(*a):
    RH.log(*a)


def grid():
    ds = SR.env_list("PJ_RLA_DATASETS", RA.DATASETS)
    sp = SR.env_list("PJ_SR_SPLITS", [4, 104, 204], int)
    me = SR.env_list("PJ_SR_METHODS", METHODS)
    se = SR.env_list("PJ_RLA_SEEDS", [0, 1, 2], int)
    return [(d, s, m, z) for d in ds for s in sp for m in me for z in se]


# ================================================================= features
def zrow(x):
    return (x - x.mean(1, keepdims=True)) / np.maximum(x.std(1, keepdims=True), 1e-9)


def rankpct(x):
    return np.argsort(np.argsort(x, axis=1), axis=1) / max(x.shape[1] - 1, 1)


class Env:
    """A Search view (rows = episodes) with its kNN predictor and GP."""

    def __init__(self, S, kp, gp):
        self.S, self.kp, self.gp = S, kp, gp
        self.c0 = kp.cos(None)
        self.degz = (S.deg - S.deg.mean()) / max(S.deg.std(), 1e-9)

    @staticmethod
    def build(S, eta):
        return Env(S, SR.KnnPred(S), SR.GP(S, eta))

    def take(self, rows):
        S2 = self.S.take(rows)
        e = object.__new__(Env)
        e.S, e.kp, e.gp = S2, self.kp.take(S2), self.gp.take(S2, rows)
        e.c0, e.degz = self.c0[rows], self.degz
        return e

    def feats(self, picks):
        S, gp = self.S, self.gp
        nE, N = S.nT, S.N
        s = picks.shape[1]
        p = picks if s else None
        c = self.kp.cos(p) if s else self.c0
        mu, sd = gp.post(p)
        sa = np.sqrt(np.maximum(gp.a, 1e-12))[:, None]
        mz, sz = (mu - gp.m[:, None]) / sa, sd / sa
        if s:
            zf = (np.take_along_axis(S.fa, picks, 1) - gp.m[:, None]) / sa
            Jp = self.kp.Jact[:, picks].transpose(1, 0, 2)          # nE x N x s
            hz = Jp * zf[:, None, :]
            hit_nb, wmean, maxj = hz.max(2), hz.sum(2) / (Jp.sum(2) + 0.1), Jp.max(2)
            best, meanz = np.repeat(zf.max(1, keepdims=True), N, 1), np.repeat(zf.mean(1, keepdims=True), N, 1)
        else:
            hit_nb = wmean = maxj = best = meanz = np.zeros((nE, N))
        X = np.stack([mz, sz, rankpct(mz), zrow(c), zrow(self.c0), rankpct(c), hit_nb, wmean, maxj,
                      np.broadcast_to(self.degz, (nE, N)), np.full((nE, N), s / SR.B_SEARCH),
                      best, meanz], 2)
        return np.clip(X, -8, 8).astype(np.float32)


def rollout(env, fn, rng, mode, R=ROUNDS, record=False):
    S = env.S
    """fn: X (nE x N x d_full) -> nE x N scores (see net_fn for a policy network)."""
    picks = np.zeros((S.nT, 0), np.int64)
    recs = []
    for b in RA.round_sizes(SR.B_SEARCH, R):
        X = env.feats(picks)
        z = np.asarray(fn(X), np.float64)
        mask = np.zeros((S.nT, S.N), bool)
        if picks.shape[1]:
            np.put_along_axis(mask, picks, True, 1)
        zz = np.where(mask, -np.inf, z)
        if mode == "sample":
            zz = zz - np.log(-np.log(rng.random(zz.shape)))
        sel = np.argsort(-zz, axis=1, kind="stable")[:, :b]
        if record:
            bs = fn.base(X).astype(np.float32) if getattr(fn, "base", None) is not None else None
            recs.append((X[:, :, fn.keep] if hasattr(fn, "keep") else X, mask, sel, bs))
        picks = np.concatenate([picks, sel], 1)
    return picks, recs


def net_fn(net, keep, base=None, a=0.0):
    f = RA.export_np(net)

    def g(X):
        Xk = X[:, :, keep]
        z = f(Xk.reshape(-1, Xk.shape[2])).reshape(X.shape[0], X.shape[1])
        return z + a * base(X) if base is not None else z
    g.keep, g.base = keep, base
    return g


def hand_rules():
    """Hand-designed acquisition rules in the policy's own feature space, for tuning on the
    SOURCE line -- the fair counterpart of the policy, which also learns only there."""
    i_mu, i_sd, i_k = FEATS.index("mu_z"), FEATS.index("sd_z"), FEATS.index("knn_z")
    rules = {}
    for beta in (0.0, 0.5, 1.0, 2.0):
        rules[f"ucb b{beta}"] = (lambda X, beta=beta: X[:, :, i_mu] + beta * X[:, :, i_sd])
    for lam in (0.25, 0.5, 0.75):
        for beta in (0.0, 1.0, 2.0):
            rules[f"hybrid lam{lam} b{beta}"] = (
                lambda X, lam=lam, beta=beta: lam * X[:, :, i_k] + (1 - lam) * SR.zrow(X[:, :, i_mu] + beta * X[:, :, i_sd]))
    rules["knn"] = lambda X: X[:, :, i_k]
    return rules


# ================================================================== universes
def source_world(name, cache_dir):
    return RA.World(os.path.join(cache_dir, f"cache_{name}.npz"))


def make_universes(WC, usable, n_act, n, seed0, eta):
    """n universes re-splitting `usable` genes of the centred world WC."""
    out = []
    for i in range(n):
        perm = np.random.default_rng(seed0 + i).permutation(usable)
        n_rep = max(30, usable.size // 6)
        sets = {"rep": np.sort(perm[:n_rep]), "act": np.sort(perm[n_rep:n_rep + n_act]),
                "aux": np.sort(perm[n_rep + n_act:])}
        nv = getattr(SR, "NVIS", None)
        if nv is not None and nv < sets["aux"].size:   # cold start: the same pilot size as deployed
            sets["vis"] = np.sort(sets["aux"][:nv])      # aux is a random slice of perm already
        S = SR.Search(WC, sets=sets)
        out.append(Env.build(S, eta))
    return out


def centred_on(W, genes):
    return SR.CentredWorld(W, genes) if SR.CENTRE else W


# ======================================================================= PPO
def train(args):
    ds, split, method, seed = grid()[args.task_index]
    nv = getattr(SR, "NVIS", None)
    out_dir = os.path.join(args.out_dir, "rl_search", "runs" + ("" if nv is None else f"_v{nv}")
                           + ("_smoke" if SMOKE else ""))
    os.makedirs(out_dir, exist_ok=True)
    tag = f"{method}__{ds}__s{split}__seed{seed}"
    path = os.path.join(out_dir, tag + ".json")
    if os.path.exists(path) and not os.environ.get("PJ_SR_FORCE"):
        log(f"skip {tag}: exists")
        return
    t_start = time.time()
    import torch
    torch.set_num_threads(args.threads)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    keep, where, residual = method_parts(method)
    WT = source_world(ds, args.cache_dir)
    D = SR.Search(WT, split)                     # deployment: the probe's exact task
    dep = Env.build(D, CFG["eta"])
    if where == "xl":
        WS = source_world(RA.OTHER[ds], args.cache_dir)
        rep_names = set(WT.cands[D.rep].tolist())
        usable = np.array([i for i, g in enumerate(WS.cands) if g not in rep_names])
        WC = centred_on(WS, usable)
        n_act = D.N
        src = {"source": WS.name, "n_usable": int(usable.size), "dropped_rep": int(WS.K - usable.size)}
    elif where == "self":
        if getattr(SR, "NVIS", None) is not None:
            raise ValueError("_self methods train on the deployment line's aux atlas, which a "
                             "cold-start agent does not see; use an _xl method")
        usable = D.aux
        WC = centred_on(WT, usable)
        n_act = min(CFG["self_act"], usable.size // 2)
        src = {"source": WT.name + " (aux only)", "n_usable": int(usable.size)}
    else:
        raise ValueError(method)
    log(f"train {tag}: {src}, rounds {ROUNDS}, budget {SR.B_SEARCH}, n_act {n_act}, cfg {CFG}")
    pool = make_universes(WC, usable, n_act, CFG["n_pool"], 50_000 + 1000 * seed, CFG["eta"])
    val = make_universes(WC, usable, n_act, CFG["n_val"], 990_000, CFG["eta"])
    log(f"  universes built: {len(pool)} train, {len(val)} val; targets/universe ~{pool[0].S.nT}")

    d = len(keep)
    net = RA.make_mlp(torch, d, CFG["hidden"])
    a_par = torch.nn.Parameter(torch.tensor(RES_A if residual else 0.0))
    opt = torch.optim.Adam(list(net.parameters()) + ([a_par] if residual else []), lr=CFG["lr"])

    def mean_recall(envs, fn):
        return float(np.mean([e.S.score(rollout(e, fn, None, "greedy")[0])["recall30"].mean() for e in envs]))

    # hand rules tuned on the SOURCE validation universes, then deployed on the target: the
    # transfer counterpart of the policy (oracle-tuned rules on the target are in the probe)
    rules = hand_rules()
    val_ref = {k: mean_recall(val, f) for k, f in rules.items()}
    best_rule = max(val_ref, key=val_ref.get)
    base_fn = rules[best_rule] if residual else None

    def policy():
        return net_fn(net, keep, base_fn, float(a_par.detach()))
    om = D.score(rollout(dep, rules[best_rule], None, "greedy")[0])
    src_tuned = {"rule": best_rule, "val": val_ref[best_rule], **{k: float(v.mean()) for k, v in om.items()},
                 "per_target": {k: [round(float(x), 4) for x in om[k]] for k in ("recall30", "closure")}}
    dep_ref = {"src_tuned": src_tuned["recall30"]}
    log(f"  source-tuned hand rule: {best_rule} (val {val_ref[best_rule]:.4f}) -> deploy recall30 "
        f"{src_tuned['recall30']:.4f}; val refs {({k: round(v, 4) for k, v in val_ref.items()})}")

    curve_path = os.path.join(out_dir, tag + ".curve.jsonl")
    curve, best = [], {"val": -1.0}

    def checkpoint(it):
        fn = policy()
        v = mean_recall(val, fn)
        dm = D.score(rollout(dep, fn, None, "greedy")[0])
        row = {"iter": it, "val_recall30": v, "dep_recall30": float(dm["recall30"].mean()),
               "dep_closure": float(dm["closure"].mean())}
        curve.append(row)
        with open(curve_path, "w") as f:
            for x in curve:
                f.write(json.dumps(x) + "\n")
        if v > best["val"]:
            best.update(val=v, iter=it, a=float(a_par.detach()),
                        state={k: t.detach().clone() for k, t in net.state_dict().items()})
        log(f"  it={it:4d} val recall30={v:.4f} (best hand rule {val_ref[best_rule]:.4f}) deploy={row['dep_recall30']:.4f}")

    checkpoint(0)
    G, nt = CFG["group"], CFG["n_targets"]
    for it in range(1, CFG["iters"] + 1):
        t0 = time.time()
        u = pool[rng.integers(len(pool))]
        tg = rng.choice(u.S.nT, min(nt, u.S.nT), replace=False)
        rows = np.repeat(tg, G)
        env = u.take(rows)
        fn = policy()
        picks, recs = rollout(env, fn, rng, "sample", record=True)
        hits = np.take_along_axis(env.S.is_hit, picks, 1).astype(np.float64)   # nE x B
        rtg = np.cumsum(hits[:, ::-1], 1)[:, ::-1]
        r3 = rtg.reshape(tg.size, G, -1)
        A = ((r3 - r3.mean(1, keepdims=True)) / np.maximum(r3.std(1, keepdims=True), 0.25)).reshape(rows.size, -1)
        A = torch.from_numpy(A.astype(np.float32))
        Xs = [torch.from_numpy(r[0]) for r in recs]
        Ms = [torch.from_numpy(r[1]) for r in recs]
        Ss = [torch.from_numpy(r[2]) for r in recs]
        Bs = [torch.from_numpy(r[3]) if r[3] is not None else None for r in recs]

        def logp(idx):
            lps, ents = [], []
            for X, M, Sl, Bb in zip(Xs, Ms, Ss, Bs):
                z = net(X[idx]).squeeze(-1)
                if Bb is not None:
                    z = z + a_par * Bb[idx]
                z = z.masked_fill(M[idx], float("-inf"))
                sl = Sl[idx]
                for j in range(sl.shape[1]):
                    lse = torch.logsumexp(z, 1)
                    lps.append(z.gather(1, sl[:, j:j + 1])[:, 0] - lse)
                    if j == 0:
                        # masked candidates have z = -inf: log_softmax is -inf there, and
                        # masked_fill (not torch.where on log(p)) keeps their gradient finite
                        ls = torch.log_softmax(z, 1)
                        ents.append(-(ls.exp() * ls.masked_fill(torch.isinf(z), 0.0)).sum(1))
                    z = z.scatter(1, sl[:, j:j + 1], float("-inf"))
            return torch.stack(lps, 1), torch.stack(ents, 1).mean(1)

        allidx = torch.arange(rows.size)
        with torch.no_grad():
            old, _ = logp(allidx)
        for _e in range(CFG["epochs"]):
            for mb in np.array_split(rng.permutation(tg.size), CFG["n_mb"]):
                idx = torch.from_numpy(np.concatenate([np.arange(g * G, (g + 1) * G) for g in mb]))
                lp, ent = logp(idx)
                ratio = torch.exp(lp - old[idx])
                a = A[idx]
                pg = -torch.min(ratio * a, torch.clamp(ratio, 1 - CFG["clip"], 1 + CFG["clip"]) * a).mean()
                loss = pg - CFG["ent"] * ent.mean()
                opt.zero_grad()
                loss.backward()
                if not all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None):
                    raise FloatingPointError(f"non-finite gradient at iteration {it}")
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
        if it % 5 == 0 or SMOKE:
            log(f"  it={it:4d} train recall30={hits.sum(1).mean() / SR.K_HIT:.4f} ent={ent.mean().item():.3f} "
                f"({time.time() - t0:.1f}s)")
        if it % CFG["val_every"] == 0 or it == CFG["iters"]:
            checkpoint(it)

    fn_last = policy()
    net.load_state_dict(best["state"])
    with torch.no_grad():
        a_par.fill_(best["a"])
    fn = policy()
    order = rollout(dep, fn, None, "greedy")[0]
    m = D.score(order)
    ml = D.score(rollout(dep, fn_last, None, "greedy")[0])
    res = {"dataset": ds, "split": split, "seed": seed, "method": method, "cfg": CFG, "rounds": ROUNDS,
           "budget": SR.B_SEARCH, "k_hit": SR.K_HIT, "hit": SR.HIT, "centred": SR.CENTRE, "smoke": SMOKE,
           "nvis": getattr(SR, "NVIS", None),
           "src": src, "features": [FEATS[i] for i in keep], "residual": residual,
           "residual_rule": best_rule if residual else None, "residual_a": best["a"] if residual else None, "src_tuned": src_tuned, "best_iter": best["iter"], "best_val": best["val"],
           "val_ref": val_ref, "dep_ref": dep_ref,
           **{k: float(v.mean()) for k, v in m.items()},
           "last": {k: float(v.mean()) for k, v in ml.items()},
           "per_target": {k: [round(float(x), 4) for x in m[k]] for k in ("recall30", "closure")},
           "per_target_last": {k: [round(float(x), 4) for x in ml[k]] for k in ("recall30", "closure")},
           "order": order.tolist(), "secs": time.time() - t_start}
    np.savez(path.replace(".json", ".policy.npz"), **{k: v.numpy() for k, v in best["state"].items()},
             features=np.array([FEATS[i] for i in keep]))
    with open(path + ".tmp", "w") as f:
        json.dump(res, f)
    os.replace(path + ".tmp", path)
    log(f"RESULT {tag}: recall30 {res['recall30']:.4f} closure {res['closure']:.4f} "
        f"(last iterate {res['last']['recall30']:.4f}; best iter {best['iter']}; deploy ucb refs {dep_ref})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("train", "grid"))
    ap.add_argument("--cache-dir")
    ap.add_argument("--out-dir")
    ap.add_argument("--task-index", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    if args.mode == "grid":
        for i, g in enumerate(grid()):
            print(i, *g)
        return
    try:
        train(args)
    except Exception:
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
