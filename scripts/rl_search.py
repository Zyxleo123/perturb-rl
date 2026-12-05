#!/usr/bin/env python
"""Closed-loop phenotype search in the blind regime.

Why (GAPS.md "The blind regime", 2026-12-02). Five blind levers -- training scale, richer
priors, the other line's atlas, the other line as a simulator, the other line's per-gene
features -- all tie static GO facility location on the acquisition task. That task scores
a SET once at the end with a predictor that reads only GO, so the information a blind
policy has is a static prior and facility location already spends it well; feedback during
the episode cannot change what is worth measuring. This file bends the task to one where
it can: the experimental loop the project's inverse-design question actually implies.

Task. A target transcriptional state t is given (the held-out-cell pseudobulk of a REPORT
gene: a phenotype nobody in the atlas produced). Measure candidates from the 437 act genes,
blind, in rounds; after a round the measured genes' signatures are revealed. Goal: find
knockdowns that reproduce t. Hits of a target = its K_HIT act genes with the highest
cos(t, Y_g). Metrics per episode, budget B:
  recall@n   fraction of the hits among the first n measurements (n = 10, 20, B)
  closure    (best cos found - mean act cos) / (best act cos - mean act cos)
The visible atlas (aux) and GO for every gene are known from the start, as in every blind
table; report genes are never measured, and a target's own gene is a report gene.

Motivation. This is closed-loop perturbation-screen design (GeneDisco, Mehrjou et al. ICLR
2022; DiscoBAX, Lyle et al. ICML 2023; BioDiscoveryAgent, Roohani et al. 2024) with the
inverse-design goal of PDGrapher (Gonzalez et al. 2024): find the perturbations that move
cells to a target state, here by measuring rather than predicting. Its realistic form is a
cold start (PJ_SR_NVIS): a new cell line with only a small pilot screen, where a predictor
alone is weak and what the loop measures has to carry the search -- and where another line's
complete screen can teach how to search. That is MetaBO's transfer setting (Volpp et al.,
ICLR 2020), whose PPO-trained acquisition function rl_search_train.py adapts.

Modes
  probe   per (dataset, split), the non-RL field, each static (R=1) and at 3/6/30 rounds:
            random (100 draws)
            GO-kNN    the project's predictor, re-fit on pilot + measured genes each round
            GP-UCB    Tanimoto (GO Jaccard) kernel GP -- the standard kernel for binary
                      fingerprints in BO (e.g. GAUCHE, Griffiths et al. NeurIPS 2023) -- over
                      a noise x beta grid
            GP-EI, GP-PI, batch Thompson sampling   (MetaBO's standard baselines)
            hybrid    lam * z(GO-kNN) + (1 - lam) * z(GP-UCB): both models, hand-combined
          Every config is reported, so the reference an RL policy must beat is the best of
          ~140 configurations picked on the reported metric of that split (optimistic).
          Reconciliation point: the Gram-trick kNN cosine must equal
          rl_headroom.go_knn_predict + an explicit cosine (the run fails otherwise).

Usage:
  python -I rl_search.py probe --cache-dir D --out-dir D --task-index I
  python -I rl_search.py grid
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

RH = RA.RH
K_HIT = 10
B_SEARCH = 30
ROUNDS = (1, 3, 6, 30)
ETAS = (0.3, 1.0, 3.0)
BETAS = (0.0, 0.5, 1.0, 2.0, 4.0)
HYB_LAMS = (0.25, 0.5, 0.75)
HYB_BETAS = (0.0, 1.0, 2.0)
N_RAND = 100
KNN = RA.KNN


def env_list(name, default, typ=str):
    return RA.env_list(name, default, typ)


def log(*a):
    RH.log(*a)


def probe_grid():
    ds = env_list("PJ_RLA_DATASETS", RA.DATASETS)
    sp = env_list("PJ_SR_SPLITS", [4, 104, 204], int)
    return [(d, s) for d in ds for s in sp]


# ======================================================================= task
CENTRE = os.environ.get("PJ_SR_CENTRE", "1") not in ("", "0")
# Hit score. "cos": cos(t, Y_g). "csls" (default): cos(t, Y_g) - r_g / 2, r_g = mean of g's 10
# highest cosines with the held-out-cell queries of VISIBLE genes (own queries excluded):
# the hubness correction of Conneau et al. (ICLR 2018). Centred cosine alone still lets a few
# strong responders be top-10 for most targets (K562 s4: static GO-kNN recall@30 54%, and
# feedback adds 1-3 points), so the task measured hubness, not phenotype matching.
HIT = os.environ.get("PJ_SR_HIT", "csls")
# Cold start (added 2026-12-02 after the full-visibility probe): the agent sees only a PILOT of
# NVIS randomly chosen aux genes (plus what it measures), as in a new cell line with a small
# pilot screen. Hit scores are unchanged -- r_g in the CSLS score is an evaluation quantity
# from the full aux set -- so only what the AGENT knows shrinks. Unset = the whole aux atlas.
NVIS = int(os.environ["PJ_SR_NVIS"]) if os.environ.get("PJ_SR_NVIS", "") else None


class CentredWorld:
    """W with every signature and target re-centred on the mean VISIBLE (aux) signature.

    Raw cosines are dominated by the response every essential-gene knockdown shares: on
    K562 split 4 the 10th-best candidate for a typical target sits at raw cos 0.40, and a
    static GO-kNN ranking already finds 56% of the hits (closure 0.96) -- it finds strong
    generic responders, not the phenotype. Centring on a mean built from aux only (visible
    in the blind regime) makes a hit a SPECIFIC match. The kNN prediction re-centres
    exactly (its weights sum to 1), so every Gram-trick identity still holds."""

    def __init__(self, W, aux):
        self.name, self.owner, self.F, self.K, self.JJ, self.q_of = W.name, W.owner, W.F, W.K, W.JJ, W.q_of
        mu = W.Y[aux].astype(np.float64).mean(0)
        self.mu = mu
        Yd = W.Y.astype(np.float64) - mu
        self.Y = Yd.astype(np.float32)
        self.Q = (W.Q.astype(np.float64) - mu).astype(np.float32)
        self.YY = Yd @ Yd.T
        self.ynorm = np.sqrt(np.maximum(np.diag(self.YY), 1e-24))
        self.QY = (RH.unit(self.Q).astype(np.float64) @ Yd.T).astype(np.float32)


class Search:
    """One (dataset, split): every report-gene query is a target. With `sets` given, a
    training universe instead (act/aux/rep of an already-centred world)."""

    def __init__(self, W, split_seed=None, sets=None):
        sp = RA.split_of(W.K, split_seed) if sets is None else sets
        if CENTRE and sets is None:
            W = CentredWorld(W, sp["aux"])
        self.W, self.split = W, split_seed
        self.act, self.aux, self.rep = sp["act"], sp["aux"], sp["rep"]
        self.N = self.act.size
        # what the agent sees: the whole aux atlas, or a pilot of NVIS of it (fixed per split)
        if sets is not None and "vis" in sets:
            self.vis = sets["vis"]
        elif NVIS is None or NVIS >= self.aux.size:
            self.vis = self.aux
        else:
            pil = np.random.default_rng(77_000 + int(split_seed)).permutation(self.aux.size)
            self.vis = np.sort(self.aux[pil[:NVIS]])
        self.vq = np.flatnonzero(np.isin(W.owner, self.vis))           # pilot queries
        self.tq = np.flatnonzero(np.isin(W.owner, self.rep))          # target query rows
        self.nT = self.tq.size
        self.Fc = (W.QY[self.tq].astype(np.float64) / W.ynorm[None, :])  # nT x K, cos(t, Y_g)
        self.aq = np.flatnonzero(np.isin(W.owner, self.aux))           # reference queries
        if HIT == "csls":
            C = W.QY[self.aq].astype(np.float64) / W.ynorm[None, :]      # naq x K
            C[np.arange(self.aq.size), W.owner[self.aq]] = -np.inf     # never a gene's own cells
            self.r = np.sort(np.partition(C, C.shape[0] - 10, axis=0)[-10:], axis=0).mean(0)
            self.Fc = self.Fc - 0.5 * self.r[None, :]
        else:
            self.r = np.zeros(W.K)
        fa = self.Fc[:, self.act]
        self.fa = fa
        self.hits = np.argsort(-fa, axis=1, kind="stable")[:, :K_HIT]  # positions in act
        self.is_hit = np.zeros_like(fa, bool)
        np.put_along_axis(self.is_hit, self.hits, True, 1)
        self.fmean = fa.mean(1)
        self.fbest = fa.max(1)
        self.kth = np.take_along_axis(fa, self.hits[:, -1:], 1)[:, 0]
        # Tanimoto kernel; a gene with no GO term gets an independent unit component
        J = W.JJ.astype(np.float64).copy()
        np.fill_diagonal(J, 1.0)
        self.J = J
        self.deg = np.log1p(W.F[self.act].sum(1)).astype(np.float64)

    def take(self, rows):
        """A view on target rows `rows` (repeats allowed: G rollouts of one target)."""
        o = object.__new__(Search)
        o.__dict__.update(self.__dict__)
        o.tq = self.tq[rows]
        o.nT = o.tq.size
        for k in ("Fc", "fa", "hits", "is_hit", "fmean", "fbest", "kth"):
            setattr(o, k, getattr(self, k)[rows])
        return o

    def score(self, order):
        """order: nT x B positions in act, in measurement order -> per-target metrics."""
        h = np.take_along_axis(self.is_hit, order, 1)
        out = {f"recall{n}": h[:, :n].sum(1) / K_HIT for n in (10, 20, B_SEARCH)}
        best = np.take_along_axis(self.fa, order, 1).max(1)
        out["closure"] = (best - self.fmean) / np.maximum(self.fbest - self.fmean, 1e-12)
        return out


# ================================================================ GO-kNN predictor
class KnnPred:
    """cos(t, GO-kNN prediction of each candidate) from visible genes V = aux + picks,
    via Gram matrices: the prediction is sum_k w_k Y_{v_k}, so its cosine with t needs only
    QY and YY. Identical neighbours/weights to rl_headroom.go_knn_predict."""

    def __init__(self, S):
        self.S = S
        W = S.W
        self.Ja = W.JJ[np.ix_(S.act, S.vis)].astype(np.float64)
        kk = min(KNN, S.vis.size)
        self.top = np.argpartition(-self.Ja, kk - 1, axis=1)[:, :kk]     # N x kk (aux pos)
        self.topw = np.take_along_axis(self.Ja, self.top, 1)
        self.Jact = W.JJ[np.ix_(S.act, S.act)].astype(np.float64)
        self.QYt = W.QY[S.tq].astype(np.float64)                         # nT x K
        self.YY = W.YY
        self.rhat = np.zeros(S.N)
        if HIT == "csls":   # r of each candidate's aux-only prediction (fixed over the episode)
            gi = S.vis[self.top]
            wn = self.topw / np.maximum(self.topw.sum(1, keepdims=True), 1e-12)
            n2 = np.einsum("nk,nkl,nl->n", wn, self.YY[gi[:, :, None], gi[:, None, :]], wn)
            QA = W.QY[S.vq].astype(np.float64)
            C = np.einsum("nk,ank->an", wn, QA[:, gi]) / np.sqrt(np.maximum(n2, 1e-24))[None, :]
            self.rhat = np.sort(np.partition(C, C.shape[0] - 10, axis=0)[-10:], axis=0).mean(0)

    def cos(self, picks=None):
        """picks: None or nT x s positions in act -> nT x N cosines."""
        S = self.S
        nT, N = S.nT, S.N
        gi_aux = S.vis[self.top]                                       # N x kk genes
        if picks is None or picks.shape[1] == 0:
            gi = np.broadcast_to(gi_aux, (nT,) + gi_aux.shape)
            w = np.broadcast_to(self.topw, (nT,) + self.topw.shape)
        else:
            s = picks.shape[1]
            wp = self.Jact[:, picks].transpose(1, 0, 2)                 # nT x N x s
            gp = np.broadcast_to(S.act[picks][:, None, :], (nT, N, s))
            wall = np.concatenate([np.broadcast_to(self.topw, (nT,) + self.topw.shape), wp], 2)
            gall = np.concatenate([np.broadcast_to(gi_aux, (nT,) + gi_aux.shape), gp], 2)
            kk = min(KNN, wall.shape[2])
            sel = np.argpartition(-wall, kk - 1, axis=2)[:, :, :kk]
            w = np.take_along_axis(wall, sel, 2)
            gi = np.take_along_axis(gall, sel, 2)
        ws = w.sum(2, keepdims=True)
        ok = ws[..., 0] > 0
        wn = w / np.where(ws > 0, ws, 1.0)
        rows = np.arange(nT)[:, None, None]
        num = (wn * self.QYt[rows, gi]).sum(2)
        n2 = np.einsum("tnk,tnkl,tnl->tn", wn, self.YY[gi[..., :, None], gi[..., None, :]], wn)
        c = num / np.sqrt(np.maximum(n2, 1e-24))
        if (~ok).any():   # go_knn_predict's base: the mean visible signature
            if picks is None or picks.shape[1] == 0:
                V = np.broadcast_to(S.vis, (nT, S.vis.size))
            else:
                V = np.concatenate([np.broadcast_to(S.vis, (nT, S.vis.size)), S.act[picks]], 1)
            bnum = self.QYt[np.arange(nT)[:, None], V].mean(1)
            bn2 = np.array([self.YY[np.ix_(v, v)].mean() for v in V])
            base = np.where(bn2 > 1e-10, bnum / np.sqrt(np.maximum(bn2, 1e-24)), 0.0)  # unit(0) = 0
            c = np.where(ok, c, base[:, None])
        return c - 0.5 * self.rhat[None, :]

    def take(self, S2):
        o = object.__new__(KnnPred)
        o.__dict__.update(self.__dict__)
        o.S = S2
        o.QYt = S2.W.QY[S2.tq].astype(np.float64)
        return o

    def check(self, n=5):
        """Reconciliation: Gram-trick cosine == go_knn_predict + explicit cosine."""
        S, W = self.S, self.S.W
        P = RH.go_knn_predict(self.Ja.astype(np.float32), W.Y[S.vis], W.Y[S.vis].mean(0))
        ref = RH.unit(W.Q[S.tq[:n]]) @ RH.unit(P).T
        got = self.cos()[:n] + 0.5 * self.rhat[None, :]
        # Rows with no GO overlap fall back to the mean visible signature. Centred, that
        # mean is a float32 rounding residue (~1e-8) which unit() inflates to a random
        # direction, so the reference's cosine there is noise; ours is the exact limit 0.
        # Compare only rows where the predictor actually uses neighbours, and count the rest.
        nb = self.topw.sum(1) > 0
        err = float(np.abs(ref - got)[:, nb].max())
        if not err < 1e-4:
            raise RuntimeError(f"KnnPred reconciliation failed: max |delta| = {err:.3g}")
        log(f"  reconciliation over {int(nb.sum())} of {nb.size} candidates "
            f"({int((~nb).sum())} with no GO overlap use the fallback)")
        return err


# ======================================================================= GP
class GP:
    """GP regression of f_t(g) = cos(t, Y_g) on the Tanimoto kernel, noise ratio eta.
    Conditioning on aux is target-independent apart from y, so it is solved once; the
    acquired genes are then conditioned on in the (act x act) posterior covariance."""

    def __init__(self, S, eta):
        J, act, aux = S.J, S.act, S.vis
        Kaa = J[np.ix_(aux, aux)] + eta * np.eye(aux.size)
        Kca = J[np.ix_(act, aux)]
        self.P = np.linalg.solve(Kaa, Kca.T).T                    # N x A
        self.Sc = J[np.ix_(act, act)] - self.P @ Kca.T             # N x N
        self.eta = eta
        fa_aux = S.Fc[:, aux]
        self.m = fa_aux.mean(1)
        self.a = fa_aux.var(1)
        self.mu0 = self.m[:, None] + (fa_aux - self.m[:, None]) @ self.P.T
        self.v0 = np.clip(np.diag(self.Sc), 0, None)
        self.S = S

    def take(self, S2, rows):
        o = object.__new__(GP)
        o.__dict__.update(self.__dict__)
        o.S, o.m, o.a, o.mu0 = S2, self.m[rows], self.a[rows], self.mu0[rows]
        return o

    def post(self, picks=None):
        if picks is None or picks.shape[1] == 0:
            return self.mu0, np.sqrt(self.a[:, None] * self.v0[None, :])
        S = self.S
        s = picks.shape[1]
        Kss = self.Sc[picks[:, :, None], picks[:, None, :]] + self.eta * np.eye(s)[None]
        Kcs = self.Sc[:, picks].transpose(1, 0, 2)                  # nT x N x s
        r = np.take_along_axis(S.fa, picks, 1) - np.take_along_axis(self.mu0, picks, 1)
        alpha = np.linalg.solve(Kss, r[..., None])[..., 0]          # nT x s
        mu = self.mu0 + np.einsum("tns,ts->tn", Kcs, alpha)
        Z = np.linalg.solve(Kss, Kcs.transpose(0, 2, 1))            # nT x s x N
        v = self.v0[None, :] - np.einsum("tns,tsn->tn", Kcs, Z)
        return mu, np.sqrt(self.a[:, None] * np.clip(v, 0, None))


    def sample(self, picks, rng, n):
        """n joint posterior draws per target -> nT x n x N (batch Thompson sampling)."""
        S = self.S
        mu, _ = self.post(picks)
        out = np.empty((S.nT, n, S.N))
        for t in range(S.nT):
            if picks is None or picks.shape[1] == 0:
                C = self.Sc
            else:
                p = picks[t]
                Kss = self.Sc[np.ix_(p, p)] + self.eta * np.eye(p.size)
                Kcs = self.Sc[:, p]
                C = self.Sc - Kcs @ np.linalg.solve(Kss, Kcs.T)
            L = np.linalg.cholesky(0.5 * (C + C.T) + 1e-6 * np.eye(S.N))
            out[t] = mu[t][None, :] + np.sqrt(max(self.a[t], 1e-12)) * (rng.standard_normal((n, S.N)) @ L.T)
        return out

    def incumbent(self, picks):
        """best observed score so far: the visible pilot plus what has been measured"""
        S = self.S
        f = S.Fc[:, S.vis].max(1)
        if picks is not None and picks.shape[1]:
            f = np.maximum(f, np.take_along_axis(S.fa, picks, 1).max(1))
        return f


def ei_pi(gp, picks, kind):
    from scipy.special import ndtr
    mu, sd = gp.post(picks)
    sd = np.maximum(sd, 1e-12)
    z = (mu - gp.incumbent(picks)[:, None]) / sd
    if kind == "pi":
        return ndtr(z)
    return (mu - gp.incumbent(picks)[:, None]) * ndtr(z) + sd * np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi)


def zrow(x):
    return (x - x.mean(1, keepdims=True)) / np.maximum(x.std(1, keepdims=True), 1e-12)


# ======================================================================= runs
def run_ts(S, gp, R, rng):
    """Batch Thompson sampling: one joint posterior draw per batch slot, its argmax taken."""
    picks = np.zeros((S.nT, 0), np.int64)
    for b in RA.round_sizes(B_SEARCH, R):
        F = gp.sample(picks if picks.shape[1] else None, rng, b)
        taken = np.zeros((S.nT, S.N), bool)
        if picks.shape[1]:
            np.put_along_axis(taken, picks, True, 1)
        new = np.empty((S.nT, b), np.int64)
        for j in range(b):
            sc = np.where(taken, -np.inf, F[:, j])
            new[:, j] = sc.argmax(1)
            taken[np.arange(S.nT), new[:, j]] = True
        picks = np.concatenate([picks, new], 1)
    return picks


def run_policy(S, score_fn, R):
    """score_fn(picks or None) -> nT x N scores; measure B_SEARCH genes in R rounds."""
    sizes = RA.round_sizes(B_SEARCH, R)
    picks = np.zeros((S.nT, 0), np.int64)
    for b in sizes:
        sc = score_fn(picks if picks.shape[1] else None).copy()
        if picks.shape[1]:
            np.put_along_axis(sc, picks, -np.inf, 1)
        new = np.argsort(-sc, axis=1, kind="stable")[:, :b]
        picks = np.concatenate([picks, new], 1)
    return picks


def summarise(S, name, order, extra=None):
    m = S.score(order)
    row = {"method": name, **(extra or {})}
    for k, v in m.items():
        row[k] = float(v.mean())
    row["per_target"] = {k: [round(float(x), 4) for x in m[k]] for k in ("recall30", "closure")}
    return row


def probe(args):
    ds, split = probe_grid()[args.task_index]
    out_dir = os.path.join(args.out_dir, "rl_search", ("probe" if CENTRE else "probe_raw") + ("" if HIT == "csls" else "_" + HIT)
                           + ("" if NVIS is None else f"_v{NVIS}"))
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{ds}__s{split}.json")
    W = RA.World(os.path.join(args.cache_dir, f"cache_{ds}.npz"))
    S = Search(W, split)
    log(f"probe {ds} split {split}: {S.nT} targets, {S.N} candidates, {S.vis.size} visible; "
        f"hit cos median {np.median(S.kth):.3f} (10th), best {np.median(S.fbest):.3f}")
    rows = []
    # random: 100 draws
    rng = np.random.default_rng(9100 + split)
    acc = None
    for _ in range(N_RAND):
        order = np.argsort(rng.random((S.nT, S.N)), axis=1)[:, :B_SEARCH]
        m = S.score(order)
        acc = m if acc is None else {k: acc[k] + m[k] for k in m}
    m = {k: v / N_RAND for k, v in acc.items()}
    rows.append({"method": "random", **{k: float(v.mean()) for k, v in m.items()},
                 "per_target": {k: [round(float(x), 4) for x in m[k]] for k in ("recall30", "closure")}})
    # GO-kNN predictor, static and adaptive
    kp = KnnPred(S)
    err = kp.check()
    log(f"  reconciliation: Gram-trick kNN cosine vs go_knn_predict max |delta| = {err:.2e}")
    c0 = kp.cos()
    pred_rho = float(np.mean([_spearman(c0[i], S.fa[i]) for i in range(S.nT)]))
    for R in ROUNDS:
        t0 = time.time()
        order = run_policy(S, lambda p: kp.cos(p) if p is not None else c0, R)
        rows.append(summarise(S, "knn", order, {"rounds": R}))
        log(f"  knn R={R:2d}: recall30 {rows[-1]['recall30']:.4f} closure {rows[-1]['closure']:.4f} ({time.time()-t0:.0f}s)")
    # GP-UCB
    for eta in ETAS:
        gp = GP(S, eta)
        mu0, _ = gp.post()
        rho = float(np.mean([_spearman(mu0[i], S.fa[i]) for i in range(S.nT)]))
        for beta in BETAS:
            for R in ROUNDS:
                def fn(p, gp=gp, beta=beta):
                    mu, sd = gp.post(p)
                    return mu + beta * sd
                order = run_policy(S, fn, R)
                rows.append(summarise(S, "gp_ucb", order, {"rounds": R, "eta": eta, "beta": beta,
                                                           "mu0_spearman": rho}))
            log(f"  gp eta={eta} beta={beta}: recall30 by R " +
                " ".join(f"{r['recall30']:.4f}" for r in rows[-len(ROUNDS):]))
        # the other standard acquisition functions (MetaBO's baselines: EI, PI; and batch TS)
        for kind in ("ei", "pi"):
            for R in ROUNDS:
                order = run_policy(S, lambda p, gp=gp, kind=kind: ei_pi(gp, p, kind), R)
                rows.append(summarise(S, f"gp_{kind}", order, {"rounds": R, "eta": eta}))
        for R in ROUNDS:
            order = run_ts(S, gp, R, np.random.default_rng(4242 + split))
            rows.append(summarise(S, "gp_ts", order, {"rounds": R, "eta": eta}))
        log(f"  gp eta={eta} ei/pi/ts recall30 at R=6: " + " ".join(
            f"{r['method']} {r['recall30']:.4f}" for r in rows if r.get("eta") == eta and r["rounds"] == 6
            and r["method"] in ("gp_ei", "gp_pi", "gp_ts")))
    # hand-designed hybrid of BOTH models: lam * z(adaptive GO-kNN) + (1 - lam) * z(GP-UCB)
    gp = GP(S, 1.0)
    for lam in HYB_LAMS:
        for beta in HYB_BETAS:
            for R in ROUNDS:
                def fn(p, lam=lam, beta=beta):
                    mu, sd = gp.post(p)
                    c = kp.cos(p) if p is not None else c0
                    return lam * zrow(c) + (1 - lam) * zrow(mu + beta * sd)
                order = run_policy(S, fn, R)
                rows.append(summarise(S, "hybrid", order, {"rounds": R, "eta": 1.0, "beta": beta, "lam": lam}))
            log(f"  hybrid lam={lam} beta={beta}: recall30 by R " +
                " ".join(f"{r['recall30']:.4f}" for r in rows[-len(ROUNDS):]))
    res = {"dataset": ds, "split": split, "centred": CENTRE, "hit": HIT, "nvis": NVIS, "n_targets": int(S.nT), "n_cand": int(S.N),
           "n_visible": int(S.vis.size), "k_hit": K_HIT, "budget": B_SEARCH,
           "hit_cos_10th_median": float(np.median(S.kth)), "best_cos_median": float(np.median(S.fbest)),
           "knn_pred_spearman": pred_rho, "recon_err": err, "rows": rows}
    with open(path + ".tmp", "w") as f:
        json.dump(res, f)
    os.replace(path + ".tmp", path)
    best = max((r for r in rows if r["method"] != "random"), key=lambda r: r["recall30"])
    log(f"wrote {path}; best non-RL {best['method']} {({k: best.get(k) for k in ('rounds', 'eta', 'beta')})} "
        f"recall30 {best['recall30']:.4f} vs random {rows[0]['recall30']:.4f}")


def _spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("probe", "grid"))
    ap.add_argument("--cache-dir")
    ap.add_argument("--out-dir")
    ap.add_argument("--task-index", type=int, default=0)
    args = ap.parse_args()
    if args.mode == "grid":
        for i, g in enumerate(probe_grid()):
            print(i, *g)
        return
    try:
        probe(args)
    except Exception:
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
