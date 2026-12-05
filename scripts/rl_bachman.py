"""Bachman, Sordoni & Trischler (ICML 2017), "Learning Algorithms for Active Learning", on the
peek acquisition task. A published RL acquisition method (added 2026-12-02): it learns, by
policy gradient over many episodes, a rule for which item to query next given what has been
queried so far -- the class our own policies belong to. What is theirs and what is adapted,
so the comparison can be judged:

  theirs   CONTEXT-SENSITIVE ENCODER: a forward LSTM over the context-free item embeddings x'
           in a random order, a backward LSTM over [x', h_fwd] in reverse, x'' = x' + W_e
           [h_fwd; h_bwd]; the controller starts from the backward LSTM's final state.
           SELECTION MODULE (their Sec. 3.2.4), exactly: controller-item features
           b_i = x''_i (.) W_b h; six item-item features, [max, mean, min] cosine similarity of
           x''_i to the labelled items and to the other unlabelled items; d_i = [b_i, those 6];
           gate g = sigmoid(W_g h); logit p_i = (g (.) d_i)^T w_p; softmax over the items not
           yet chosen. The item is chosen with the controller state from BEFORE its label is
           read (their Algorithm 1).
           CONTROLLER: an LSTM with layer norm reading r = Linear([x''_i, y_i]) after each pick.
           REWARD (their Eq. 3): a dense reward, prediction quality on the support items still
           unlabelled, plus a terminal reward, prediction quality on the held-out set.
           RL: actor-critic with Generalized Advantage Estimation, Adam.
  adapted  ITEMS are genes; x' is an MLP (leaky ReLU, their encoder nonlinearity) of the same
           per-gene inputs the Attention Model gets (rl_am.node_inputs: signature PCA fit on the
           split's visible genes, GO embedding) plus a candidate flag. The LABEL y_i that the
           controller reads is the gene's signature (its PCA part): what a measurement reveals.
           The visible atlas genes are fed through the context encoder as flagged,
           non-selectable tokens (as in rl_am), so h_0 and x'' can see what a candidate covers;
           only candidates enter the selection module and its item-item features.
           PREDICTOR: GO-kNN, FIXED. Their predictors (attention "fast prediction", a Matching
           Network "slow prediction") are learned jointly through the reward; ours is the
           project's predictor and is not learned, so Eq. 5's dR/dtheta term is zero and only
           the selection policy (with its encoders) is trained.
           DENSE REWARD = GO-kNN retrieval MRR on the unchosen candidates (rl_acquire.WideReward
           with no aux: a chosen gene is dropped as query and as target -- their "remaining
           unlabelled support items"); TERMINAL = MRR on the sub-problem's hidden reward genes
           (their held-out set E). The dense reward is paid at the R_ROUNDS round boundaries,
           not after every one of the ~100 picks (100 MRR evaluations per episode would cost
           more than the rest of training).
           EPISODES are rl_acquire's peek sub-problems of the deployment split (make_sampler:
           act + aux re-split into candidates / visible / hidden reward genes), as for rl_am; the
           trained model is deployed on the split itself.
  unstated The paper gives no learning rate, batch size, episode count, GAE gamma/lambda,
           entropy bonus, critic design, sizes, or test-time decoding. Chosen here, before any
           run: d 128, Adam 1e-4 (rl_am's), 16 episodes per update x 1,000 updates = 16,000
           episodes (rl_am's count), gamma 1 (the objective is an undiscounted sum), lambda 0.95,
           no entropy bonus, a 2-layer critic on [h, t/B], advantages normalised per update,
           gradient norm clipped at 1. Test time: greedy decoding and best-of-1,280 samples on
           the aux reward, exactly rl_am's two decoders. The final model, no checkpoint
           selection. Their oracle-imitation speed-up is named but never specified, so it is
           not used; nor are weight-norm gains (layer norm on the controller only).
"""
from __future__ import annotations

import json
import time

import numpy as np

import rl_acquire as RA
from rl_am import AM, node_inputs

BM = {"d": 128, "lr": 1e-4, "gamma": 1.0, "lam": 0.95, "vf_coef": 0.5,
      "updates": RA.env_num("PJ_BM_UPDATES", 2 if RA.SMOKE else 1000),
      "batch": RA.env_num("PJ_BM_BATCH", 2 if RA.SMOKE else 16),
      "n_sample": RA.env_num("PJ_BM_NSAMPLE", 8 if RA.SMOKE else 1280),
      "log_every": RA.env_num("PJ_BM_LOG_EVERY", 1 if RA.SMOKE else 50),
      "sample_chunk": 64}


def build(torch):
    nn = torch.nn

    class LNLSTMCell(nn.Module):
        """LSTM cell with layer norm on the gate pre-activations and the cell (their controller)."""

        def __init__(s, din, d):
            super().__init__()
            s.Wx, s.Wh = nn.Linear(din, 4 * d), nn.Linear(d, 4 * d, bias=False)
            s.lx, s.lh, s.lc = nn.LayerNorm(4 * d), nn.LayerNorm(4 * d), nn.LayerNorm(d)

        def forward(s, x, h, c):
            i, f, o, u = (s.lx(s.Wx(x)) + s.lh(s.Wh(h))).chunk(4, -1)
            c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(u)
            return torch.sigmoid(o) * torch.tanh(s.lc(c)), c

    class Model(nn.Module):
        def __init__(s, d_in, d_y):
            super().__init__()
            d = BM["d"]
            s.enc = nn.Sequential(nn.Linear(d_in + 1, d), nn.LeakyReLU(), nn.Linear(d, d))
            s.fwd = nn.LSTM(d, d, batch_first=True)
            s.bwd = nn.LSTM(2 * d, d, batch_first=True)
            s.We = nn.Linear(2 * d, d, bias=False)
            s.read = nn.Linear(d + d_y, d)
            s.ctrl = LNLSTMCell(d, d)
            s.Wb = nn.Linear(d, d, bias=False)
            s.Wg = nn.Linear(d, d + 6)
            s.wp = nn.Linear(d + 6, 1, bias=False)
            s.critic = nn.Sequential(nn.Linear(d + 1, d), nn.Tanh(), nn.Linear(d, 1))

        def encode(s, X, n_cand, perm):
            """x'' for the candidates (rows 0..n_cand-1 of X) and the controller's h_0, c_0."""
            flag = torch.zeros(X.shape[0], 1)
            flag[:n_cand] = 1.0
            xp = s.enc(torch.cat([X, flag], 1))                          # (N, d) context-free
            xs = xp[perm][None]
            hf, _ = s.fwd(xs)
            hb_rev, (hn, cn) = s.bwd(torch.flip(torch.cat([xs, hf], 2), [1]))
            hb = torch.flip(hb_rev, [1])
            xpp = xp + s.We(torch.cat([hf, hb], 2))[0][torch.argsort(perm)]   # back to X's order
            return xpp[:n_cand], hn[0, 0], cn[0, 0]

        def decode(s, xc, Yc, h0, c0, B, M, mode, gen=None):
            """M rollouts. Returns chosen (M, B), log pi (M, B), V (M, B), entropy (M, B)."""
            nA, d = xc.shape
            xn = xc / xc.norm(dim=1, keepdim=True).clamp_min(1e-9)
            C = xn @ xn.T                                                   # (nA, nA) cosines
            noself = ~torch.eye(nA, dtype=torch.bool)
            h, c = h0[None].expand(M, d), c0[None].expand(M, d)
            lab = torch.zeros(M, nA, dtype=torch.bool)
            ar = torch.arange(M)
            chosen, lps, vs, ents = [], [], [], []
            inf = torch.tensor(float("inf"))
            for t in range(B):
                C3 = C[None].expand(M, nA, nA)
                if t == 0:
                    flab = torch.zeros(M, nA, 3)
                else:
                    lm = lab[:, None, :]
                    flab = torch.stack([torch.where(lm, C3, -inf).amax(-1),
                                        (C3 * lm).sum(-1) / t,
                                        torch.where(lm, C3, inf).amin(-1)], -1)
                um = (~lab)[:, None, :] & noself[None]
                nu = um.sum(-1)
                ok = (nu > 0)[..., None]
                fun = torch.stack([torch.where(um, C3, -inf).amax(-1),
                                   (C3 * um).sum(-1) / nu.clamp_min(1),
                                   torch.where(um, C3, inf).amin(-1)], -1)
                fun = torch.where(ok, fun, torch.zeros_like(fun))
                b = xc[None] * s.Wb(h)[:, None, :]                          # (M, nA, d)
                dvec = torch.cat([b, flab, fun], -1)
                g = torch.sigmoid(s.Wg(h))[:, None, :]
                z = s.wp(g * dvec)[..., 0].masked_fill(lab, -1e9)
                logp = torch.log_softmax(z, 1)
                vs.append(s.critic(torch.cat([h, torch.full((M, 1), t / B)], 1))[:, 0])
                a = (logp.argmax(1) if mode == "greedy"
                     else torch.multinomial(logp.exp(), 1, generator=gen)[:, 0])
                lps.append(logp[ar, a])
                ents.append(-(logp.exp() * logp.masked_fill(lab, 0.0)).sum(1))
                lab = lab.clone()
                lab[ar, a] = True
                h, c = s.ctrl(s.read(torch.cat([xc[a], Yc[a]], 1)), h, c)
                chosen.append(a)
            return (torch.stack(chosen, 1), torch.stack(lps, 1), torch.stack(vs, 1),
                    torch.stack(ents, 1))

    return Model


def step_rewards(W, ep, chosen_genes):
    """Their Eq. 3 on our predictor: dense MRR on the still-unchosen candidates at each round
    boundary, plus terminal MRR on the hidden reward genes at the last step."""
    B = len(chosen_genes)
    r = np.zeros(B)
    dense = RA.WideReward(W, ep["act"], np.array([], np.int64))
    ends = np.cumsum(RA.round_sizes(B))
    dvals = [dense.mrr(chosen_genes[:e]) for e in ends]
    for e, v in zip(ends, dvals):
        r[e - 1] += v
    term = RA.RewardSet(W, ep["rew"]).mrr(chosen_genes)
    r[-1] += term
    return r, float(term), float(np.mean(dvals))


def gae(r, v, gamma, lam):
    adv = np.zeros_like(r)
    last = 0.0
    for t in range(len(r) - 1, -1, -1):
        nxt = v[t + 1] if t + 1 < len(r) else 0.0
        delta = r[t] + gamma * nxt - v[t]
        last = delta + gamma * lam * last
        adv[t] = last
    return adv, adv + v


def train_bachman(W, dep, seed, n_threads, curve_path, rep_fn=None):
    torch = RA._torch(n_threads)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    gen = torch.Generator().manual_seed(seed)
    visible = np.concatenate([dep["act"], dep["aux"]])
    Xall = torch.from_numpy(node_inputs(W, visible))
    Ysig = Xall[:, :AM["sig_dim"]]                    # the "label": the measured signature
    net = build(torch)(Xall.shape[1], Ysig.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=BM["lr"])
    sampler = RA.make_sampler(dep, "peek")
    rep_fn = rep_fn or RA.Reporter(W, dep["rep"], dep["act"])
    dep_ep = RA.deploy_episode(dep)
    aux_rs = RA.RewardSet(W, dep["aux"])

    def run(ep, M, mode, perm_rng):
        nodes = np.concatenate([ep["act"], ep["vis"]])
        X = Xall[torch.from_numpy(nodes)]
        nA = ep["act"].size
        perm = torch.from_numpy(perm_rng.permutation(nodes.size))
        xc, h0, c0 = net.encode(X, nA, perm)
        return net.decode(xc, Ysig[torch.from_numpy(ep["act"])], h0, c0, ep["B"], M, mode, gen)

    def deploy_greedy():
        net.eval()
        with torch.no_grad():
            ch, *_ = run(dep_ep, 1, "greedy", np.random.default_rng(seed + 77))
        net.train()
        return dep["act"][ch[0].numpy()]

    curve, t0 = [], time.time()
    acc = {"term": [], "dense": [], "ent": [], "vloss": []}
    for u in range(BM["updates"]):
        lps, vs, advs, rets = [], [], [], []
        for _ in range(BM["batch"]):
            ep = sampler(rng)
            ch, lp, v, ent = run(ep, 1, "sample", rng)
            g = ep["act"][ch[0].numpy()]
            r, term, dmean = step_rewards(W, ep, g)
            a_, ret = gae(r, v[0].detach().numpy().astype(np.float64), BM["gamma"], BM["lam"])
            lps.append(lp[0]), vs.append(v[0])
            advs.append(torch.from_numpy(a_.astype(np.float32)))
            rets.append(torch.from_numpy(ret.astype(np.float32)))
            acc["term"].append(term), acc["dense"].append(dmean), acc["ent"].append(float(ent.mean()))
        A = torch.cat(advs)
        A = (A - A.mean()) / (A.std() + 1e-8)
        vloss = ((torch.cat(vs) - torch.cat(rets)) ** 2).mean()
        loss = -(A * torch.cat(lps)).mean() + BM["vf_coef"] * vloss
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        acc["vloss"].append(float(vloss))
        if (u + 1) % BM["log_every"] == 0 or u + 1 == BM["updates"]:
            gs = deploy_greedy()
            rr = rep_fn(gs)
            row = {"update": u + 1, "episodes": (u + 1) * BM["batch"],
                   "train_terminal": float(np.mean(acc["term"])), "train_dense": float(np.mean(acc["dense"])),
                   "entropy": float(np.mean(acc["ent"])), "value_loss": float(np.mean(acc["vloss"])),
                   "deploy_greedy_own": aux_rs.mrr(gs), "deploy_greedy_rep_mrr": rr["mrr"],
                   "secs": round(time.time() - t0, 1)}
            acc = {k: [] for k in acc}
            curve.append(row)
            with open(curve_path, "w") as f:
                for x in curve:
                    f.write(json.dumps(x) + "\n")
            RA.log(f"  update {u + 1}: terminal R={row['train_terminal']:.4f} dense={row['train_dense']:.4f} "
                   f"H={row['entropy']:.3f} vloss={row['value_loss']:.4f} deploy own={row['deploy_greedy_own']:.4f} "
                   f"rep={rr['mrr']:.4f} ({row['secs']}s)")

    # deployment: greedy decoding, and best-of-n_sample on the aux reward (rl_am's two decoders)
    greedy_set = deploy_greedy()
    net.eval()
    prng = np.random.default_rng(seed + 77)
    best, best_own, n_done = None, -1.0, 0
    with torch.no_grad():
        nodes = np.concatenate([dep_ep["act"], dep_ep["vis"]])
        xc, h0, c0 = net.encode(Xall[torch.from_numpy(nodes)], dep["act"].size,
                                torch.from_numpy(prng.permutation(nodes.size)))
        Yc = Ysig[torch.from_numpy(dep["act"])]
        while n_done < BM["n_sample"]:
            m = min(BM["sample_chunk"], BM["n_sample"] - n_done)
            cs, *_ = net.decode(xc, Yc, h0, c0, RA.B_DEPLOY, m, "sample", gen)
            for row_ in cs.numpy():
                s_ = dep["act"][row_]
                o = aux_rs.mrr(s_)
                if o > best_own:
                    best, best_own = s_, o
            n_done += m
    info = {"bm": dict(BM), "curve_last": curve[-1]}
    return [{"method": "bachman_greedy", "chosen": [int(x) for x in greedy_set], "rep": rep_fn(greedy_set),
             "own_reward": aux_rs.mrr(greedy_set), **info},
            {"method": "bachman_sample", "chosen": [int(x) for x in best], "rep": rep_fn(best),
             "own_reward": float(best_own), "n_aux_evals": BM["n_sample"], **info}]
