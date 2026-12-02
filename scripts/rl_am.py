"""Attention Model (Kool, van Hoof & Welling, ICLR 2019) on the peek acquisition task.

The published RL method for combinatorial optimisation, as a baseline for our policy search
(added 2026-12-02). What is Kool's and what is adapted, so the comparison can be judged:

  Kool's   transformer encoder (3 layers, 8 heads, d 128, feed-forward 512) over the instance's
           nodes; a decoder that, at each step, builds a context query, takes one multi-head
           "glimpse" over the selectable nodes, and scores them with single-head compatibility
           clipped by C * tanh (C = 10), masking nodes already chosen; REINFORCE with the
           GREEDY-ROLLOUT baseline (a frozen copy of the policy decoded greedily, replaced only
           when a paired one-sided t-test on held evaluation instances says the current policy
           is better, p < 0.05), an exponential baseline during the first epoch; Adam 1e-4;
           the final model, no checkpoint selection; greedy decoding and best-of-1,280 sampling
           at test time.
  adapted  NODES are genes. A candidate's input is its signature (PCA to 64 dims, fit on the
           split's visible signatures: candidates + aux, the genes greedy may read; never a report
           gene) and its GO embedding (top-32 SVD of the IDF-weighted annotation matrix,
           World.rich's view), plus a flag. The visible atlas genes are encoded too, as
           non-selectable tokens, so attention can see what a candidate would cover.
           CONTEXT is [mean of all node embeddings, mean of the chosen genes' embeddings]
           (TSP's first/last node has no meaning for a set). LayerNorm instead of BatchNorm
           (instances differ in size). INSTANCES are rl_acquire's peek sub-problems of the
           deployment split (make_sampler: act + aux shuffled into candidates / visible /
           hidden reward genes at deployment proportions), so the model trains at near
           deployment scale and is deployed on the split itself.
  budget   AM_EPOCHS x AM_ITERS x AM_BATCH training episodes (each with a greedy baseline
           rollout), on the CPU like every other method here.
"""
from __future__ import annotations

import json
import math
import time

import numpy as np

import rl_acquire as RA

AM = {"d": 128, "layers": 3, "heads": 8, "ff": 512, "clip": 10.0, "lr": 1e-4,
      "epochs": RA.env_num("PJ_AM_EPOCHS", 2 if RA.SMOKE else 20),
      "iters": RA.env_num("PJ_AM_ITERS", 2 if RA.SMOKE else 50),
      "batch": RA.env_num("PJ_AM_BATCH", 2 if RA.SMOKE else 16),
      "n_eval": RA.env_num("PJ_AM_NEVAL", 4 if RA.SMOKE else 32),
      "n_sample": RA.env_num("PJ_AM_NSAMPLE", 8 if RA.SMOKE else 1280),
      "sig_dim": 64, "go_dim": 32}


def node_inputs(W, visible):
    """Per-gene input vectors for every gene of W: [signature PCA, GO embedding]. The PCA
    is fit on `visible` signatures only (candidates + aux of the split)."""
    Y = W.Y.astype(np.float64)
    mu = Y[visible].mean(0)
    _, sv, Vt = np.linalg.svd(Y[visible] - mu, full_matrices=False)
    r = min(AM["sig_dim"], Vt.shape[0])
    S = (Y - mu) @ Vt[:r].T / sv[0] * math.sqrt(len(visible))       # O(1) scale
    S = np.pad(S, ((0, 0), (0, AM["sig_dim"] - r)))
    F = W.F
    idf = np.log(W.K / np.maximum(F.sum(0), 1.0))
    Fc = F * idf
    Fc = Fc - Fc.mean(0)
    U, gv, _ = np.linalg.svd(Fc, full_matrices=False)
    g = min(AM["go_dim"], U.shape[1])
    G = U[:, :g] * gv[:g]
    G = G / np.maximum(np.linalg.norm(G, axis=1, keepdims=True), 1e-9)
    G = np.pad(G, ((0, 0), (0, AM["go_dim"] - g)))
    return np.concatenate([S, G], 1).astype(np.float32)


def build(torch):
    nn = torch.nn

    class Model(nn.Module):
        def __init__(s, d_in):
            super().__init__()
            d = AM["d"]
            s.inp = nn.Linear(d_in + 1, d)
            layer = nn.TransformerEncoderLayer(d, AM["heads"], AM["ff"], dropout=0.0, batch_first=True)
            s.enc = nn.TransformerEncoder(layer, AM["layers"])
            s.ctx = nn.Linear(2 * d, d, bias=False)
            s.glimpse = nn.MultiheadAttention(d, AM["heads"], batch_first=True)
            s.Wk = nn.Linear(d, d, bias=False)

        def encode(s, X, n_cand):
            flag = torch.zeros(X.shape[0], 1)
            flag[:n_cand] = 1.0
            return s.enc(s.inp(torch.cat([X, flag], 1))[None])[0]          # (N, d)

        def decode(s, h, n_cand, B, M, mode, gen=None):
            """M rollouts on one encoded instance. Returns chosen (M, B) and sum log pi (M,)."""
            d = h.shape[1]
            hc = h[:n_cand]
            K = s.Wk(hc)                                                   # (nA, d)
            gmean = h.mean(0)
            mask = torch.zeros(M, n_cand, dtype=torch.bool)
            csum = torch.zeros(M, d)
            chosen, lp = [], torch.zeros(M)
            hcM = hc[None].expand(M, -1, -1)
            for t in range(B):
                cm = csum / max(t, 1)
                q = s.ctx(torch.cat([gmean[None].expand(M, -1), cm], 1))[:, None]   # (M,1,d)
                gl, _ = s.glimpse(q, hcM, hcM, key_padding_mask=mask, need_weights=False)
                u = AM["clip"] * torch.tanh((gl[:, 0] @ K.T) / math.sqrt(d))        # (M, nA)
                u = u.masked_fill(mask, -1e9)
                logp = torch.log_softmax(u, 1)
                if mode == "greedy":
                    a = logp.argmax(1)
                else:
                    a = torch.multinomial(logp.exp(), 1, generator=gen)[:, 0]
                lp = lp + logp.gather(1, a[:, None])[:, 0]
                mask = mask.clone()
                mask[torch.arange(M), a] = True
                csum = csum + hc[a]
                chosen.append(a)
            return torch.stack(chosen, 1), lp

    return Model


def _t_one_sided(d):
    """p-value of mean(d) > 0 under a t-test (normal approximation for the tail is too loose at
    n 32, so integrate the t density)."""
    d = np.asarray(d, float)
    n = d.size
    if n < 2 or d.std(ddof=1) == 0:
        return 1.0 if d.mean() <= 0 else 0.0
    t = d.mean() / (d.std(ddof=1) / math.sqrt(n))
    df = n - 1
    xs = np.linspace(t, t + 60, 20001)
    dens = (math.gamma((df + 1) / 2) / (math.sqrt(df * math.pi) * math.gamma(df / 2))
            * (1 + xs ** 2 / df) ** (-(df + 1) / 2))
    return float(((dens[1:] + dens[:-1]) / 2 * np.diff(xs)).sum())


def train_am(W, dep, seed, n_threads, curve_path, rep_fn=None):
    torch = RA._torch(n_threads)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    gen = torch.Generator().manual_seed(seed)
    visible = np.concatenate([dep["act"], dep["aux"]])
    Xall = torch.from_numpy(node_inputs(W, visible))
    Model = build(torch)
    net = Model(Xall.shape[1])
    base = Model(Xall.shape[1])
    base.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=AM["lr"])
    sampler = RA.make_sampler(dep, "peek")
    rep_fn = rep_fn or RA.Reporter(W, dep["rep"], dep["act"])

    def inst(ep):
        nodes = np.concatenate([ep["act"], ep["vis"]])
        return Xall[torch.from_numpy(nodes)], ep["act"].size

    evals = [sampler(np.random.default_rng(880_000 + i)) for i in range(AM["n_eval"])]
    eval_rs = [RA.RewardSet(W, ep["rew"]) for ep in evals]

    def greedy_rewards(model):
        out = []
        with torch.no_grad():
            for ep, rs in zip(evals, eval_rs):
                X, nA = inst(ep)
                ch, _ = model.decode(model.encode(X, nA), nA, ep["B"], 1, "greedy")
                out.append(rs.mrr(ep["act"][ch[0].numpy()]))
        return np.array(out)

    dep_ep = RA.deploy_episode(dep)
    aux_rs = RA.RewardSet(W, dep["aux"])
    curve, ema, base_eval = [], None, None
    t0 = time.time()
    for epoch in range(AM["epochs"]):
        for it in range(AM["iters"]):
            loss, Rs = 0.0, []
            for _ in range(AM["batch"]):
                ep = sampler(rng)
                rs = RA.RewardSet(W, ep["rew"])
                X, nA = inst(ep)
                ch, lp = net.decode(net.encode(X, nA), nA, ep["B"], 1, "sample", gen)
                R = rs.mrr(ep["act"][ch[0].numpy()])
                if epoch == 0:                    # Kool: exponential baseline while warming up
                    b = R if ema is None else ema
                    ema = R if ema is None else 0.8 * ema + 0.2 * R
                else:
                    with torch.no_grad():
                        cb, _ = base.decode(base.encode(X, nA), nA, ep["B"], 1, "greedy")
                    b = rs.mrr(ep["act"][cb[0].numpy()])
                loss = loss - (R - b) * lp[0]
                Rs.append(R)
            opt.zero_grad()
            (loss / AM["batch"]).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        # Kool's baseline update: replace the frozen baseline only on a significant improvement
        cur = greedy_rewards(net)
        if base_eval is None:
            base_eval = greedy_rewards(base)
        p = _t_one_sided(cur - base_eval)
        updated = epoch == 0 or (cur.mean() > base_eval.mean() and p < 0.05)
        if updated:
            base.load_state_dict(net.state_dict())
            base_eval = cur
        with torch.no_grad():
            X, nA = inst(dep_ep)
            ch, _ = net.decode(net.encode(X, nA), nA, RA.B_DEPLOY, 1, "greedy")
        g = dep["act"][ch[0].numpy()]
        r = rep_fn(g)
        row = {"epoch": epoch + 1, "train_R": float(np.mean(Rs)), "eval_greedy": float(cur.mean()),
               "baseline_eval": float(base_eval.mean()), "p_update": p, "baseline_updated": bool(updated),
               "deploy_greedy_own": aux_rs.mrr(g), "deploy_greedy_rep_mrr": r["mrr"],
               "secs": round(time.time() - t0, 1)}
        curve.append(row)
        with open(curve_path, "w") as f:
            for x in curve:
                f.write(json.dumps(x) + "\n")
        RA.log(f"  epoch {epoch + 1}: train R={row['train_R']:.4f} eval={cur.mean():.4f} "
               f"(baseline {base_eval.mean():.4f}, p {p:.3f}, updated {updated}) deploy rep={r['mrr']:.4f}")

    # deployment: Kool's two decoders on the split itself
    net.eval()
    with torch.no_grad():
        X, nA = inst(dep_ep)
        h = net.encode(X, nA)
        cg, _ = net.decode(h, nA, RA.B_DEPLOY, 1, "greedy")
        greedy_set = dep["act"][cg[0].numpy()]
        best, best_own, n_done = None, -1.0, 0
        while n_done < AM["n_sample"]:
            m = min(128, AM["n_sample"] - n_done)
            cs, _ = net.decode(h, nA, RA.B_DEPLOY, m, "sample", gen)
            for row_ in cs.numpy():
                s_ = dep["act"][row_]
                o = aux_rs.mrr(s_)
                if o > best_own:
                    best, best_own = s_, o
            n_done += m
    info = {"am": {k: v for k, v in AM.items()}, "curve_last": curve[-1],
            "n_baseline_updates": int(sum(c["baseline_updated"] for c in curve))}
    return [{"method": "am_greedy", "chosen": [int(x) for x in greedy_set], "rep": rep_fn(greedy_set),
             "own_reward": aux_rs.mrr(greedy_set), **info},
            {"method": "am_sample", "chosen": [int(x) for x in best], "rep": rep_fn(best),
             "own_reward": float(best_own), "n_aux_evals": AM["n_sample"], **info}]
