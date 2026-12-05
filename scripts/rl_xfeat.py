#!/usr/bin/env python
"""Blind acquisition with the other cell line's screen as FEATURES, learned on the target.

Why (GAPS.md "The blind regime" and "Sim-to-real"). Every blind method ties the static
GO facility floor. The sim-to-real work used the other line S as a SIMULATOR: it trusted
S's set-level reward wholesale (or mixed with GO facility at a weight fixed in advance),
and S ranks gene sets only weakly the way the target T does (Spearman ~0.2). Meanwhile
the peek regime's PPO, whose rule is legible, leans on PER-GENE properties of a
candidate's own signature -- `coherence` (do its GO neighbours share its signature?) is
its largest weight -- and removing those own-signature features was the largest single
loss in the 2026-11-28 ablations. A per-gene property may transfer across lines better
than a whole set's score does, and T's own measured atlas (aux, visible in the blind
regime) says how far to trust it: those genes have BOTH lines' measurements.

So the policy here is the blind-regime PPO of rl_acquire.py (trained on T sub-problems
drawn from T's measured atlas, rewarded on T signatures of hidden atlas genes, never
reading a candidate's T signature), with five more features per candidate computed in
S, natively in S's own expression space:
  s_lognorm     norm of the candidate's S signature
  s_coherence   GO-weighted mean S-cosine with its 10 nearest (T GO Jaccard) neighbours
                among the covered genes of T's candidates + atlas
  s_typicality  S-cosine with the mean S signature of those genes
  s_sig_redund  max S-cosine with an already-chosen gene
  s_cov         S measured this gene at all (uncovered genes get the slate median)
The policy LEARNS how much each is worth from real T outcomes, where the simulator
methods had to assume it. Nothing about T's report genes is read anywhere: their S rows
are excluded from every S quantity, exactly as in rl_sim.py.

Modes
  probe   per (target, split): the floors (random-x100 median, GO facility under the
          three views), the per-gene transfer of peek features (Spearman of T's
          feature against S's, on genes both measured) and a ZERO-SHOT test that
          needs no training: the saved ppo_peek policies (trained on T in peek) are
          deployed with their own-signature columns replaced by the S versions. The
          same policies with T's real features must reproduce their stored sets
          exactly (reconciliation point; the run fails otherwise).
  train   PPO, methods:
            xf_ppo       blind features + S features
            xf_ppo_noS   identical code, S columns dropped (the ablation: is it S?)
  grid    print the grids

Usage:
  python -I rl_xfeat.py {probe,train,grid} --cache-dir D --out-dir D --task-index I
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
S_FEATS = ["s_lognorm", "s_coherence", "s_typicality", "s_sig_redund", "s_cov"]
METHODS = ("xf_ppo", "xf_ppo_noS", "xf_ppo_xl", "xf_ppo_xl_noS")
# _xl (added 2026-12-02, after the first dev runs were launched): trained ONLY in the other
# line's screen with the roles swapped -- the source acts as a training target, its
# features read from the real target's MEASURED ATLAS only -- at deployment scale (437
# candidates, budget 100), then deployed on the target zero-shot. The S rows of the
# target's report genes are excluded from training entirely, as in rl_sim.py.
_BaseFS = RA.FeatureState
_base_feature_names = RA.feature_names


def feature_names(regime, rich=False):
    if regime == "xfeat":
        return RA.GO_FEATS + RA.NB_FEATS + RA.BLIND_FEATS + S_FEATS + RA.CTX_FEATS
    return _base_feature_names(regime, rich)


class XCtx:
    """S-side per-gene quantities for one deployment split of T, indexed by T gene."""

    def __init__(self, WT, WS, dep=None, pool=None, src_ok=None):
        """Features of WT's genes read from WS. Default (dep given): the deployment
        context -- WT's candidates + atlas, every WS row of them; WT's report genes are
        never in the pool, so their WS rows are never read. For cross-line TRAINING the
        roles swap (WT = the source line acting as a training target): `pool` lists the
        WT genes allowed at all and `src_ok` masks the WS rows that may be read (the real
        target's measured atlas only -- never its candidates or report genes)."""
        spos = {str(g): i for i, g in enumerate(WS.cands)}
        self.t2s = np.array([spos.get(str(g), -1) for g in WT.cands], np.int64)
        self.WS = WS
        if dep is not None:
            rep = set(int(x) for x in dep["rep"])
            pool = np.concatenate([dep["act"], dep["aux"]])            # never a report gene
            assert not (set(pool.tolist()) & rep)
        pool = np.asarray(pool, np.int64)
        ok = self.t2s[pool] >= 0
        if src_ok is not None:
            ok &= np.where(ok, src_ok[np.maximum(self.t2s[pool], 0)], False)
        P = np.sort(pool[ok])
        self.P = P
        n = WT.K
        self.lognorm = np.full(n, np.nan, np.float32)
        self.coh = np.full(n, np.nan, np.float32)
        self.typ = np.full(n, np.nan, np.float32)
        sP = self.t2s[P]
        self.lognorm[P] = WS.lognorm[sP]
        J = WT.JJ[np.ix_(P, P)].copy()
        np.fill_diagonal(J, 0.0)
        kk = min(RA.KNN, P.size - 1)
        top = np.argpartition(-J, kk - 1, axis=1)[:, :kk]
        w = np.take_along_axis(J, top, 1)
        cs = WS.CC[sP[:, None], sP[top]]
        self.coh[P] = ((w * cs).sum(1) / np.maximum(w.sum(1), 1e-9)).astype(np.float32)
        mu = RH.unit(WS.Y[sP].mean(0, keepdims=True))[0]
        self.typ[P] = (RH.unit(WS.Y[sP]) @ mu).astype(np.float32)
        self.info = {"target": WT.name, "source": WS.name, "n_pool_covered": int(P.size), "n_pool": int(pool.size)}
        if dep is not None:
            self.info.update(act_covered=int(np.isin(dep["act"], P).sum()), act=int(dep["act"].size))


CTX = {"x": None}     # the XCtx of the split being deployed; CTX[world name] overrides it per world


class XFS(_BaseFS):
    """The blind FeatureState plus S-side features of each candidate."""

    def __init__(self, W, act, vis, regime, B, rng=None, t_max=None, rich=False, layout="xfeat"):
        super().__init__(W, act, vis, "blind", B, rng, t_max, rich)
        x = CTX.get(W.name, CTX["x"])
        self.x, self.layout = x, layout
        A = self.A
        s = x.t2s[A]
        cov = (s >= 0) & np.isin(A, x.P)
        self.scov = cov.astype(np.float32)

        def fill(v):
            v = v[A].astype(np.float32).copy()
            v[~cov] = np.nanmedian(v[cov]) if cov.any() else 0.0
            return v
        self.s_static = {"s_lognorm": fill(x.lognorm), "s_coherence": fill(x.coh), "s_typicality": fill(x.typ)}
        self.s_red = np.zeros(A.size, np.float32)
        self.sA = np.where(cov, s, -1)

    def features(self):
        X, av = super().features()
        cols = [self.s_static["s_lognorm"][av], self.s_static["s_coherence"][av],
                self.s_static["s_typicality"][av], self.s_red[av]]
        if self.layout == "xfeat":
            cols.append(self.scov[av])
        Sc = np.stack(cols, 1).astype(np.float32)
        Sc = (Sc - Sc.mean(0)) / (Sc.std(0) + 1e-6)
        nc = len(RA.CTX_FEATS)
        body, ctx = X[:, :-nc], X[:, -nc:]
        if self.layout == "xfeat":           # GO6 NB3 pred_redund S5 CTX4
            return np.concatenate([body, Sc, ctx], 1), av
        # "zpeek": the peek policy's own layout, GO6 [lognorm coherence typicality sig_redund] NB3 CTX4,
        # with the own-signature columns taken from S and pred_redund dropped
        ng = len(RA.GO_FEATS)
        return np.concatenate([body[:, :ng], Sc, body[:, ng:ng + len(RA.NB_FEATS)], ctx], 1), av

    def add(self, a):
        super().add(a)
        sg = self.sA[a]
        if sg >= 0:
            ok = self.sA >= 0
            v = np.zeros(self.A.size, np.float32)
            v[ok] = self.x.WS.CC[self.sA[ok], sg]
            self.s_red = np.maximum(self.s_red, v)


def fs_factory(W, act, vis, regime, B, rng=None, t_max=None, rich=False):
    if regime == "xfeat":
        return XFS(W, act, vis, regime, B, rng, t_max, rich, "xfeat")
    if regime == "zpeek":
        return XFS(W, act, vis, regime, B, rng, t_max, rich, "zpeek")
    return _BaseFS(W, act, vis, regime, B, rng, t_max, rich)


RA.FeatureState = fs_factory
RA.feature_names = feature_names


def log(*a):
    RA.log(*a)


def load_policy(path):
    z = np.load(path)
    P = [z[k] for k in ("0.weight", "0.bias", "2.weight", "2.bias", "4.weight", "4.bias")]
    W1, b1, W2, b2, W3, b3 = [p.astype(np.float32) for p in P]

    def f(X):
        h = np.tanh(X @ W1.T + b1)
        h = np.tanh(h @ W2.T + b2)
        return (h @ W3.T + b3)[:, 0]
    return f, [str(x) for x in z["features"]]


def spear(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def peek_T_features(WT, dep):
    """T's own peek per-gene features of every covered pool gene, computed exactly as
    FeatureState does for candidates (neighbours among act + aux): DIAGNOSTIC ONLY."""
    fs = _BaseFS(WT, np.concatenate([dep["act"], dep["aux"]]), np.zeros(0, np.int64), "peek", 1)
    return fs.A, fs.static["lognorm"], fs.static["coherence"], fs.static["typicality"]


def run_probe(WT, WS, sp, out, runs_dir):
    dep = RA.split_of(WT.K, sp)
    rep = RA.Reporter(WT, dep["rep"], dep["act"])
    x = XCtx(WT, WS, dep)
    CTX["x"] = x
    rows = []
    base = {"dataset": WT.name, "source": WS.name, "split": sp}

    def put(strategy, chosen=None, extra=None):
        r = dict(base, strategy=strategy)
        if chosen is not None:
            r.update({f"rep_{k}": v for k, v in rep(chosen).items()})
            r["chosen"] = [int(c) for c in chosen]
        r.update(extra or {})
        rows.append(r)
        with open(out + ".tmp", "w") as f:
            for z in rows:
                f.write(json.dumps(z) + "\n")
        os.replace(out + ".tmp", out)
        log(f"  [{WT.name} s{sp}] {strategy:28s} rep mrr={r.get('rep_mrr', float('nan')):.4f}")

    put("ctx", extra=x.info)
    put("random", extra=RA.random_dist(rep, dep["act"], RA.B_DEPLOY))
    put("go_facility", RA.go_facility(WT, dep, RA.B_DEPLOY))
    for v in ("idf", "emb"):
        put(f"go_facility_{v}", RA.facility(WT, dep, RA.B_DEPLOY, v))
    # per-gene transfer: T's peek features vs S's, over genes both measured
    A, ln, co, ty = peek_T_features(WT, dep)
    m = np.isin(A, x.P)
    put("feature_transfer", extra={
        "n": int(m.sum()),
        "spearman_lognorm": spear(ln[m], x.lognorm[A[m]]),
        "spearman_coherence": spear(co[m], x.coh[A[m]]),
        "spearman_typicality": spear(ty[m], x.typ[A[m]])})
    # zero-shot: the saved peek policies with S's own-signature columns
    for seed in (0, 1, 2):
        pp = os.path.join(runs_dir, f"ppo_peek__{WT.name}__s{sp}__seed{seed}.policy.npz")
        rp = os.path.join(runs_dir, f"ppo_peek__{WT.name}__s{sp}__seed{seed}.json")
        if not (os.path.exists(pp) and os.path.exists(rp)):
            put("zeroshot_missing", extra={"seed": seed, "path": pp})
            continue
        fn, names = load_policy(pp)
        stored = json.load(open(rp))[0]["chosen"]
        ch_t = RA.rollout(WT, RA.deploy_episode(dep), "peek", fn, np.random.default_rng(0), "greedy")[0]
        same = [int(c) for c in ch_t] == [int(c) for c in stored]
        put("zeroshot_peek_T", ch_t, extra={"seed": seed, "reproduces_stored": bool(same),
                                             "stored_rep_mrr": json.load(open(rp))[0]["rep_mrr"]})
        ch_s = RA.rollout(WT, RA.deploy_episode(dep), "zpeek", fn, np.random.default_rng(0), "greedy")[0]
        put("zeroshot_peek_S", ch_s, extra={"seed": seed})
        if not same:
            raise RuntimeError(f"stored ppo_peek set not reproduced: {pp}")
    put("done")


def grid():
    ds = RA.env_list("PJ_RLA_DATASETS", RA.DATASETS)
    sp = RA.env_list("PJ_RLA_SPLITS", (4, 104, 204), int)
    me = RA.env_list("PJ_XF_METHODS", METHODS)
    se = RA.env_list("PJ_RLA_SEEDS", (0, 1, 2), int)
    return [(d, s, m, z) for d in ds for s in sp for m in me for z in se], [(d, s) for d in ds for s in sp]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("probe", "train", "grid"))
    ap.add_argument("--cache-dir", default="")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--task-index", type=int, default=0)
    ap.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    a = ap.parse_args()
    tg, pg = grid()
    if a.mode == "grid":
        print(json.dumps({"n_train": len(tg), "n_probe": len(pg), "train": tg, "probe": pg}))
        return 0
    SRC = os.environ.get("PJ_XF_SOURCE", "").strip()
    od = os.path.join(a.out_dir, "rl_acquire", ("xfeat_smoke" if RA.SMOKE else "xfeat") + (f"__{SRC}" if SRC else ""))
    for s in ("probe", "runs"):
        os.makedirs(os.path.join(od, s), exist_ok=True)
    check = json.load(open(os.path.join(a.cache_dir, "cache_check.json")))

    def world(name):
        if SRC and name == SRC:
            sc = json.load(open(os.path.join(a.cache_dir, "src", "src_check.json")))["sources"]
            return RA.World(sc[name]["path"])
        info = check["datasets"].get(name)
        if not info or not info.get("ok"):
            print(f"GATE NOT MET: cache for {name} not ok: {info}")
            return None
        return RA.World(info["path"])

    def pair(ds):
        src = SRC or RA.OTHER[ds]
        if src == ds or (SRC == "k562gw" and ds != "replogle_rpe1_essential"):
            print(f"GATE NOT MET: source {src} does not serve target {ds}")
            return None, None
        return world(ds), world(src)

    force = bool(os.environ.get("PJ_XF_FORCE"))
    if a.mode == "probe":
        ds, sp = pg[a.task_index]
        out = os.path.join(od, "probe", f"{ds}__s{sp}.jsonl")
        if os.path.exists(out) and not force and any(json.loads(z)["strategy"] == "done" for z in open(out)):
            log(f"probe already complete: {out}")
            return 0
        WT, WS = pair(ds)
        if WT is None or WS is None:
            return 0
        run_probe(WT, WS, sp, out, os.path.join(a.cache_dir, "runs"))
        return 0

    ds, sp, me, seed = tg[a.task_index]
    tag = f"{me}__{ds}__s{sp}__seed{seed}"
    out = os.path.join(od, "runs", tag + ".json")
    curve = os.path.join(od, "runs", tag + ".curve.jsonl")
    if os.path.exists(out) and not force:
        log(f"already done, skipping: {out}")
        return 0
    WT, WS = pair(ds)
    if WT is None or WS is None:
        return 0
    dep = RA.split_of(WT.K, sp)
    CTX["x"] = XCtx(WT, WS, dep)
    names = feature_names("xfeat")
    keep = None if me in ("xf_ppo", "xf_ppo_xl") else [i for i, n in enumerate(names) if n not in S_FEATS]
    kw = {}
    if me.startswith("xf_ppo_xl"):
        if WS.name == WT.name:
            raise ValueError("cross-line training needs a different source line")
        CTX["x"] = None
        CTX[WT.name] = XCtx(WT, WS, dep)
        t_aux = np.zeros(WT.K, bool)
        t_aux[dep["aux"]] = True
        tpos = {str(g): i for i, g in enumerate(WT.cands)}
        s2t = np.array([tpos.get(str(g), -1) for g in WS.cands], np.int64)   # WS gene -> WT gene
        forbid = np.isin(s2t, dep["rep"]) & (s2t >= 0)       # S rows of T's report genes: excluded
        pool_s = np.flatnonzero(~forbid)
        CTX[WS.name] = XCtx(WS, WT, pool=pool_s, src_ok=t_aux)
        kw = {"train_world": WS, "pool": pool_s, "na_target": int(dep["act"].size)}
        log(f"  cross-line training ctx: {CTX[WS.name].info}; S pool {pool_s.size} of {WS.K}")
    base = {"dataset": ds, "source": WS.name, "split": sp, "seed": seed, "method": me, "cfg": RA.CFG,
            "smoke": RA.SMOKE, "regime": "blind+xfeat", "ctx": (CTX["x"] or CTX[WT.name]).info}
    log(f"train {tag}: {base['ctx']}")
    t0 = time.time()
    try:
        r = RA.train_ppo(WT, dep, "xfeat", seed, a.threads, curve, keep=keep, **kw)
        rep = r.pop("rep")
        row = dict(base, **{f"rep_{k}": v for k, v in rep.items()}, **r)
    except Exception as e:
        traceback.print_exc()
        row = dict(base, error=f"{type(e).__name__}: {e}")
    row["secs"] = round(time.time() - t0, 1)
    if "error" in row:
        json.dump([row], open(os.path.join(od, "runs", tag + ".error.json"), "w"))
        return 1
    log(f"RESULT {me} {ds} s{sp} seed{seed}: rep mrr={row['rep_mrr']:.4f}")
    with open(out + ".tmp", "w") as f:
        json.dump([row], f)
    os.replace(out + ".tmp", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
