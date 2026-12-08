# Performance gaps in genetic inverse design

**2026-11-13.** Findings from downloading the baselines and profiling the data. Ordered by
how much performance is on the table, largest first.

Our numbers come from `/zfsauton/scratch/yixiz/10703_pj/artifacts/` and redraw with
`./submit.sh figures`. Published numbers are sourced in place. Figures referenced here
are in [figures/](figures/) and also on scratch.

---

## Summary

**Read gap 0 first — it is the one that says where to aim.** Of the three ways a candidate
perturbation can be absent from the atlas, only one is a real gap: an **unseen gene**.
Unseen *pairs* are closed completely by adding two single-gene signatures (71.6% vs a 71.1%
ceiling), and unseen *contexts* are half irreducible — the same gene genuinely acts
differently in another cell line. On the unseen-gene axis every cheap predictor, the
published linear baseline included, sits at **0.8–1.9% top-1 against a 32.5–88.9%
ceiling**. The gaps below are all measured on perturbations the atlas has already seen,
where the task is a lookup; gap 0 is the one with somewhere to go.

**RL closes part of the acquisition gap inside gap 0 (added 2026-11-16).** Choosing which
100 of 437 genes to measure is a budgeted decision problem, and greedy on a noisy reward
captures ~1.24× random. With the same information, REINFORCE, a critic-shrunk greedy and a
PPO feature policy reach **1.35–1.38× on K562 and 1.54–1.59× on RPE1**, beating greedy in
85 of 90 paired runs and roughly doubling the share of the cheating bound's margin
captured (22–23% → 34–48%). When a candidate's signature is hidden until it is measured,
which is genuine experimental design, the RL policy only matches a static GO
facility-location heuristic. See "RL on the acquisition gap" below.

**That blind regime is now closed as a negative, and the negative is the sharper result
(added 2026-11-17).** The three levers named for it — deployment-scale training
sub-problems, richer gene priors than GO Jaccard, and training on another cell line's whole
atlas — were all run, 72 runs, and **all four variants are statistically indistinguishable
from the static heuristic** (|t| ≤ 1.4 paired, win rates 3/9–6/9). The scale hypothesis is
refuted rather than merely unconfirmed: matching the scale *lowered* the policy's advantage
on its own validation problems (1.085× → 1.028×), so that advantage was never there to be
lost in transfer. The usable statement is a separation — *seeing candidate signatures is
worth 1.35–1.59×; prior knowledge alone is worth 1.23–1.30×, and a classical
facility-location heuristic already extracts all of it.* See "The blind regime" below.

**Published methods, re-run on the identical task, leave both conclusions standing (added
2026-11-18).** IterPert (RECOMB 2024: sequential design of Perturb-seq screens, evaluated
on this same K562 screen) and the eight active-learning methods it was benchmarked
against, run through IterPert's own code, all land significantly **below** the static GO
facility floor: 0.99–1.18× random against 1.23–1.30×, with IterPert itself at 1.02× / 1.09×.
A clean 2×2 shows why. IterPert's selection rule (k-centre) costs 0.09–0.28× against
facility location. Its eight multimodal priors (protein language model, text, network,
imaging screens, the other line's Perturb-seq) are worth nothing over GO Jaccard under
either rule. In the peek regime, data valuation (Data Shapley, Banzhaf, datamodels) with
REINFORCE's budget of reward evaluations reaches 1.22–1.31× / 1.43–1.51×. That beats
greedy, but trails the RL methods' 1.35–1.38× / 1.54–1.59×. See "Related work on the same
task" below.

**The unseen-gene gap is a combiner problem, not a knowledge problem (added 2026-11-22).**
Gap 0's shortfall is not a limit of the predictor *class*. Holding the task, the predictor
and the metric fixed and changing only which ten atlas genes get averaged, top-1 goes from
GO-kNN's **2.9% / 1.5%** to **38.9% / 41.4%** — against **36.0% / 44.0%** for genes whose
signature has actually been measured. Being unseen costs almost nothing in principle. GO
Jaccard correlates **0.12 / 0.08** with true signature similarity and recovers **14% / 10%**
of a gene's true top-10 neighbours, and none of IterPert's eight published multimodal
priors beats it in the predictor — a learned non-negative combination gives GO Jaccard all
of the weight and the other nine views exactly zero. CSLS, the standard hubness correction,
does not help either, and hubness is *lower* in the predicted space than the measured one.
This extends the blind-regime negative from the policy to the predictor and sharpens the
project's separation: *prior knowledge is worth ~1.2–1.3× in acquisition and essentially
nothing in prediction; what carries value is measurement.*

Two further results. Solving for the combination weights instead of averaging the ten
neighbours — a closed-form ridge against the atlas Gram, which is measured, so neighbour
redundancy is known without knowing the answer — is worth **3.4–3.6×** given a good
similarity (12.5% → 44.4%, 14.1% → 48.3%). On any real representation it only *trades*:
top-1 rises 1.1–2.1× on all six real rows, but median rank gets worse on five of them,
so it is not a free improvement at today's representations. That shortfall sits in
estimating inner products, not in choosing neighbours: handed the true inner products,
GO's own 100-gene neighbourhood reaches **38.2% / 41.1%** — 86% / 85% of the oracle.
Learning them from pair features reaches 6.5% on K562 (2.2× GO-kNN, paired p = 4e-19)
but does not replicate on RPE1, where it is worse than GO-kNN on rank. And a gene
unseen in *this* cell line but measured in another is identifiable **1.7–2.9× better than GO
manages**, paired within the genes the other line actually covers (top-1 2.1% → 6.1% on
RPE1, 2.4% → 4.0% on K562). That is gap 0's unseen-*context* axis doing the work, which
is the same conclusion again: measurement has value, annotation does not. See "The
unseen-gene gap is a combiner problem" below and fig22.

<!-- sim-summary: begin -->
**RL trained inside another cell line's screen beats prior knowledge on the genes that screen covers, but not overall (added 2026-11-23).** When one line is already screened, its measurements can
serve as a simulator for choosing the next line's 100 genes, with no target-line signature
read. Read only on held-out splits that chose nothing (15 splits), REINFORCE on the simulator beats greedy on the identical reward for K562 (+0.0210 (15/15, p 5.1e-06)), is ahead of, without clearing the bar against, greedy on the identical reward for RPE1 (+0.0055 (11/15, p 0.0062)).
Combining the simulator with the target's GO facility objective in one reward (weight fixed
in advance), REINFORCE ties the best prior floor over all candidates for K562 (+0.0002 (9/15, p 0.98)) and beats GO facility over the candidates the other line measured (+0.0145 (13/15, p 0.0049)); ties the best prior floor over all candidates for RPE1 (+0.0027 (9/15, p 0.36)) and beats GO facility over the candidates the other line measured (+0.0070 (12/15, p 0.01)).
The difference between the two columns is the candidates the source line never screened, which
no simulator can offer: restricting GO facility itself to the covered ones costs K562 -0.0144 against RL's +0.0145 within them; RPE1 -0.0042 against RL's +0.0070 within them.
A hybrid that offers every candidate, pre-registered and run on a fresh set, does not clear it on either line.
So the result refines the separation rather than overturning it: *another line's measurement
lets RL out-choose prior knowledge among the genes it measured, but over all candidates the net
is not distinguishable from the prior floor.* As an optimiser, RL is ahead of greedy on the
identical reward at p < 0.05 in 3 of 4 (line, reward) pairs. See "Sim-to-real" below.
<!-- sim-summary: end -->

The reward oracle, not the generator, is what limits this project. On Norman, a
parameter-free nearest-centroid match recovers the correct perturbation **86.6%** of the
time from a 128-cell target, while ranking the same 230 candidates by GEARS-predicted
signatures recovers **8.3%** — a **78-point gap**, measured with the official checkpoint
on data it was trained on.

GEARS also fails to beat a predictor that ignores which perturbation was applied: median
cosine to the measured effect is **0.691** for GEARS against **0.696** for the average
effect, and GEARS wins on **44.8%** of conditions. RL post-training improves the
generator; it cannot recover headroom the reward signal cannot see.

Two further findings change how results should be framed. High retrieval accuracy on
perturb-seq is largely *barcode-reading* — CRISPRi lowers the target's own transcript and
CRISPRa raises it, so the answer is stamped into the readout — and that will not transfer
to designing for a phenotype. And across five Perturb-seq datasets, **every published
deep-learning method sits at or below chance** on this task, while a Wilcoxon rank-sum
test reaches 0.79–0.89.

---

## Gap 0 — Only one of the three ways to be "unseen" is actually a gap

**Added 2026-11-13, after the gaps below.** Everything below measures the task on
perturbations that have *already been measured*. For those, inverse design is a lookup:
the nearest measured centroid names the perturbation and nothing needs to be learned.
Headroom can only exist where the atlas has **no entry** for a candidate, and there are
exactly three ways that happens. They turn out to be worth entirely different amounts.

![Headroom by axis](figures/fig13_headroom_by_axis.png)

One task, held fixed across all three: a target state (pseudo-bulk of ≤32 **held-out**
cells, against an independent half of the controls) is matched against **all K**
candidates. Every learned predictor is out-of-fold over 5 folds of candidates, so no
candidate is ever scored by a model fitted on it. All numbers below are in the **masked**
gene space — every gene that is any candidate's target removed — because a design target
is a phenotype and carries no knocked-down-gene fingerprint (gap 2). `summary.json` also
carries the unmasked numbers.

| Axis | Setting | K | Ceiling | Best cheap predictor | Recovered |
|---|---|---:|---:|---|---:|
| **unseen gene** | **Norman** | **105** | **88.9%** | co-response kNN **1.9%** | **1%** |
| **unseen gene** | **Adamson** | **86** | **72.5%** | GO kNN **1.2%** | **9%** |
| **unseen gene** | **Replogle RPE1** | **1,543** | **37.7%** | GO kNN **0.8%** | **11%** |
| **unseen gene** | **Replogle K562** | **1,092** | **32.5%** | GO kNN **0.8%** | **14%** |
| unseen pair | Norman combos | 128 | 71.1% | additive, fitted **71.6%** | **100%** |
| unseen context | Adamson → K562 | 41 | 49.6% | re-centred **41.5%** | 90% |
| unseen context | K562 → Adamson | 41 | 87.0% | re-centred **50.4%** | 64% |
| unseen context | RPE1 → K562 | 848 | 36.2% | other line as-is **16.7%** | 54% |
| unseen context | K562 → RPE1 | 848 | 36.3% | re-centred **11.6%** | 39% |
| unseen context | Adamson → RPE1 | 45 | 64.4% | re-centred **20.7%** | 36% |

"Recovered" is the fraction of (ceiling − chance) the cheap predictor closes, by mean
reciprocal rank. Scoring is tie-aware — a predictor that gives several candidates the same
score gets the expected rank under random tie-breaking — so a constant predictor scores
exactly chance rather than being flattered by argmax order.

**Unseen pair is not a gap. Adding two single-gene signatures *is* the answer.** A
two-parameter fit on the training combos reaches **71.6%** against a **71.1%** ceiling —
it recovers 100% of the headroom, and 77% of combos sit within 0.9 of the noise ceiling of
pure additivity. The official GEARS checkpoint, which was **trained on these very
combinations**, gets **16.1%**: four times worse than arithmetic on data it has seen.
Norman's combinations are the headline dataset for this whole literature, and the
non-additive residual there is too small to build a method on.

**Unseen context is a weak gap, and partly not learnable.**

![Context transfer](figures/fig14_context_transfer.png)

Between the two large Replogle lines, re-centring the other line's signature recovers 39%
of the headroom with **ten** paired measurements, and the curve is flat from there to 678
— more paired data does not help. A learned ridge map from one line to the other is
*worse* than that re-centring at every training size. The reason is in the right panel: the
cross-context cosine for one perturbation, divided by the value two noisy measurements of
an *identical* effect would reach (Spearman-Brown corrected split-half reliability), has
median **0.42** between K562 and RPE1 and **0.17** between Adamson and RPE1. Only 1% of
shared perturbations reach 0.8. The same gene genuinely does something different in
another cell line, so a large part of this gap is not a modelling failure and cannot be
closed by any method. Note also the ceiling is itself low here (36%) — K562 and RPE1
signatures are intrinsically harder to tell apart than Norman's.

**Unseen gene is the gap.** It is the only axis where the ceiling is high, the cheap
predictors are at the floor, and the shortfall is not explained by noise. GO-similarity
kNN, co-response kNN, the published linear baseline and the mean effect all sit at
**0.8–1.9% top-1 against a 32.5–88.9% ceiling**, recovering **1–14%**. On Norman the
ceiling is 88.9% and everything cheap gets 1.9%. The predictors are not failing at
fidelity — GO kNN reaches 0.46 cosine to the held-out effect against a 0.67 noise ceiling
on K562, i.e. ~70% of what is achievable — they are failing at *discrimination*: they
predict roughly the right general direction for every gene and cannot say which gene.

This also explains the Nature Methods result the field keeps rediscovering. The linear
baseline of [Ahlmann-Eltze, Huber & Anders (2025)](https://doi.org/10.1038/s41592-025-02772-6)
is in the table above, out-of-fold: **0.3–1.0% top-1**. Its paper's finding that deep
models fail to beat it is usually read as "the deep models are no good". The sharper
statement is that **both sit near the floor of a task whose ceiling is 30–90 points
higher**, and that this is the one place in the problem where that is true.

> **Why the ceiling is a fair ceiling.** It is computed from a *disjoint half* of each
> condition's cells against an *independent half* of the controls, so it is not fitting the
> query. The cheap predictors, by construction, never see the held-out gene at all — that
> is the point. The gap is between "this gene has been measured here" and "it has not".

**What this means for the project.** Pick the unseen-gene axis, on one of the two Replogle
datasets (K=1,092/1,543 is a real action space; Norman's 105 is not). Drop the combination
story — it is arithmetic — and treat cross-cell-line transfer as a measurement problem, not
a method one. The open question on this axis is sharp and unclaimed: *given a gene never
perturbed in this context, predict its effect specifically enough to tell it from 1,000
other genes.* Prior knowledge about the gene (GO, pathways, sequence, its own co-response
profile) is the only available input, and the measured value of all of it so far is ~1%.

Reproduce with `./submit.sh gen` (CPU, ~5 min) →
`artifacts/generalization/{results.jsonl,summary.json}`; redraw with `./submit.sh genfigs`.

---

## Is the unseen-gene gap RL-shaped?

**Added 2026-11-16.** Gap 0 says where the headroom is. This asks whether any of it is a
*decision* problem, since this is an RL project. Two candidate framings, both measured by
`jobs/26_rl_headroom.sbatch` (CPU, artifacts in `artifacts/rl_headroom/`).

### Framing A — a ranking objective. Dead.

The diagnosis in gap 0 was that predictors have fidelity (~70% of the noise ceiling in
cosine) but no discrimination. One explanation is that the gene-specific signal is present
and simply not scored, because squared error spends capacity on the component every
perturbation shares. If so, a ranking reward — non-differentiable, hence RL — would recover
it. We test the cheapest version: take the *same* predictions and only change the scoring
geometry. Centre them, then whiten in a subspace fitted on training genes. No information
enters.

| top-1 (masked) | ceiling | raw | centred | best whitened |
|---|---:|---:|---:|---:|
| Replogle K562 | 33.7% | 0.32% | 0.69% | 0.37% |
| Replogle RPE1 | 37.4% | 0.42% | 0.71% | 1.43% |

Whitening makes MRR *worse* everywhere (K562 0.066 → 0.011). RPE1's 1.43% looks like a 3×
gain until its MRR drops 0.053 → 0.040: it sharpens a few cases and scrambles the rest.

**The discrimination is not in the prediction waiting to be scored differently.** That kills
the rank-reward framing — and kills contrastive learning for the same reason, which is the
more useful half of the result, since contrastive is what a reviewer would demand instead
of RL. The limit is the input representation (GO terms), not the loss.

### Framing B — which genes to measure. Alive, and the shape of it is the interesting part.

The atlas is a choice. Someone picked the 1,092 genes in the K562 screen. So: state = genes
measured so far, action = which gene to measure next, transition = reveal its **real**
signature, reward = retrieval MRR on held-out genes, horizon = a budget. Discrete actions,
non-differentiable reward, and it simulates offline against real measurements — episodes are
matrix operations, no oracle model in the loop.

Budget spent in 4 rounds, reported on held-out genes the strategy never sees. `adapt_greedy`
picks greedily on its own legitimate reward (a disjoint *selection* gene set);
`oracle_greedy` runs the same greedy directly on the report set and **cheats**, bounding
what any adaptive policy could reach.

| Replogle K562, rep MRR | B=25 | B=50 | B=100 | B=200 |
|---|---:|---:|---:|---:|
| random | 0.091 | 0.111 | 0.163 | 0.225 |
| GO coverage (static) | 0.115 | 0.136 | 0.191 | 0.222 |
| adapt_greedy (honest) | 0.111 | 0.151 | 0.188 | 0.250 |
| **oracle_greedy (cheats)** | **0.174** | **0.227** | **0.307** | **0.405** |
| oracle / random | 1.91× | 2.05× | 1.88× | 1.80× |
| adapt_greedy / random | 1.22× | 1.36× | 1.15× | 1.11× |

RPE1 is harder: `adapt_greedy` reaches only 0.98–1.18× random and **loses to static GO
coverage at three of four budgets**, while `oracle_greedy` still reaches 2.0–2.7×.

Three facts, and the third is the project:

1. **The prize is real and large.** At K562 B=200, `oracle_greedy` reaches **top-1 0.327**
   against the **0.337** ceiling — choosing 200 of 656 genes well predicts the other genes
   almost as well as having measured them. The atlas is massively redundant.
2. **Cheap static heuristics get a little of it.** Greedy GO-term set-cover is ~1.2–1.3×
   random and beats *searching 200 random subsets*, so it is the baseline to beat, not
   random.
3. **Greedy on the true reward captures only ~1.2× of a ~2× prize, because the reward does
   not generalise across gene sets.** `adapt_greedy` optimises hard on 218–308 selection
   genes and most of its advantage evaporates on a disjoint 218–308. Part 2 shows the same
   thing non-adaptively: best-of-200 random subsets lands *below* the random median on two
   of five RPE1 budgets.

**That third fact is the RL problem.** It is not "apply RL to biology" — it is a
high-variance, overfitting-prone reward in a combinatorial acquisition MDP, which is what
variance reduction, learned baselines and policy generalisation exist for. The gap between
1.2× (greedy on a noisy reward) and ~2× (what exists) is the quantity a method would move,
with static GO coverage as the honest floor.

### Is the prize unfindable, or hidden behind a noisy reward?

That is the question that decides the project, and the two readings differ testably. If the
cheat's margin is pure overfitting, nothing a policy does will reach it. If instead the
reward is unbiased but **high-variance**, then growing the gene set the reward is computed
on must raise performance on a *fixed, disjoint* report set. Three-way disjoint splits:
`act` (437 genes a policy may measure), `rew` (the reward's genes, subsampled), `rep` (the
report set, which only the cheating bound ever sees). Budget 100, four rounds.

| Replogle K562 | own reward | **rep MRR** | vs random median |
|---|---:|---:|---:|
| random × 100 (median) | — | 0.178 | — |
| greedy, 25 reward genes | 0.721 | 0.168 | **−6%** |
| greedy, 50 | 0.512 | 0.171 | −4% |
| greedy, 100 | 0.409 | 0.168 | −6% |
| greedy, 200 | 0.310 | 0.214 | +20% (> p95) |
| greedy, 400 | 0.224 | **0.221** | **+24% (> p95, > max)** |
| cheat (selects on rep) | 0.293 | 0.293 | +65% |

RPE1 behaves the same way: −6% to −16% below the random median up to 200 reward genes, then
**+23%** at 400, clearing p95; the cheat sits at 2.13×.

Read the `own reward` column next to it. At 25 reward genes greedy drives its own objective
to **0.721** and delivers **0.168** held out — it is not underfitting, it is fitting noise,
and the result is **worse than choosing genes at random**. Optimising a high-variance reward
is actively harmful here; the harm disappears monotonically as the estimate improves.

**This is reading (b), and it is the project.** Three things follow:

1. **Reward quality, not search quality, is the binding constraint.** The same greedy search
   goes from −6% to +24% purely by estimating its reward better.
2. **The curve has not plateaued at 400 reward genes**, and greedy there captures only
   **37%** (K562) and **20%** (RPE1) of the cheat's demonstrated margin. Most of the prize
   is still unclaimed, and the lever is variance in the reward.
3. That is exactly what **learned baselines, reward averaging and policy generalisation**
   are for — core RL machinery, aimed at a failure mode measured here rather than assumed.

> **A methodological correction worth keeping.** Parts 3 and 4 originally compared against a
> *single* random draw. Part 2 had already shown random spans ±15% around its median, and
> the single draw used in part 4 (0.218) turned out to sit near the **maximum** of 100 draws
> (max 0.221, median 0.178) — so greedy looked flat when it was in fact beating p95. Any
> claim here is now against the median of 100 draws, with p95 and max reported. A single
> random baseline cannot measure an effect the same size as its own spread.

Reproduce with `./submit.sh rl` (`PJ_RL_PARTS="1 2"` selects parts; `PJ_RL_RANDOM_ONLY=1`
re-measures only the random distribution).

> **Two of the numbers above are single draws (corrected 2026-11-16, next section).** The
> "+24%, > p95, > max" for greedy at 400 reward genes and the cheat's 0.293 are each one
> run, and greedy's path depends on arbitrary tie-breaking in the kNN. Over 3 splits × 8
> seeds, part 4's exact protocol averages **1.18× random on K562 and 1.24× on RPE1**. The
> qualitative reading (the reward is noisy; greedy captures a minority of the prize)
> survives. The specific margins do not.

---

## RL on the acquisition gap

**Added 2026-11-16.** Framing B ended on a claim to test: greedy acquisition chases its
reward's noise and captures ~1.2× random of a ~2× prize, which is the failure that learned
baselines, variance reduction and policy generalisation exist for. Three RL approaches,
each testing a different explanation of why greedy falls short, on exactly part 4's task:
choose 100 of 437 genes, build the GO-kNN predictor from the chosen genes, and score
retrieval MRR on report genes no method sees. The run uses part 4's split (seed 4
reproduces its random median to 1e-6) plus two more splits, with 3 seeds per method.

| method | what is learned | explanation it tests |
|---|---|---|
| REINFORCE, per-gene logits | one Plackett–Luce logit per candidate, leave-one-out baseline; the `resampled` variant draws half the reward genes anew each episode | **search**: same information and objective as greedy, only the optimiser changes |
| learned critic | fitted one-step value (γ = 0) of a gene's *held-out* gain, from features; used greedily, and as a control variate that shrinks greedy's empirical gain toward it | **reward estimate** |
| PPO feature policy | 2×32 MLP scoring each candidate from 13 (peek) or 10 (blind) features plus 4 context, group-relative (GRPO-style) advantages, trained on thousands of re-split sub-problems, checkpoint chosen on validation sub-problems | **generalisation**: a rule cannot memorise one reward set |

Two information regimes. **Peek**: every non-report signature is visible, including a
candidate's before it is chosen. Part 4's greedy used exactly this (it scores a candidate
by inserting its real signature), so peek is the fair comparison for greedy. **Blind**: a
signature is revealed only once measured, in 4 batched rounds, and the policy is trained
only on the already-measured atlas. This is genuine sequential experimental design. Every
learned method trains on sub-problems re-split three ways (candidates / visible / hidden
reward), so it is always rewarded on genes its features could not see.

![RL acquisition](figures/fig15_rl_acquisition.png)

| report MRR ÷ random-×100 median | K562 | share of cheat margin | RPE1 | share | beats greedy, paired |
|---|---:|---:|---:|---:|---|
| GO facility location (static, no signatures) | 1.23× | 23% | 1.30× | 25% | — |
| greedy, part 4's protocol (24 runs) | 1.18× | 17% | 1.24× | 20% | — |
| greedy, every aux gene, every candidate | 1.24× | 23% | 1.26× | 22% | — |
| **REINFORCE, per-gene logits** | **1.35×** | **34%** | **1.59×** | **48%** | 9/9 · 9/9 |
| REINFORCE, resampled reward | 1.38× | 37% | 1.58× | 48% | 8/9 · 9/9 |
| learned critic, used greedily | 1.32× | 32% | 1.41× | 34% | 6/9 · 9/9 |
| **critic-shrunk greedy** | **1.38×** | **37%** | **1.56×** | **46%** | 9/9 · 9/9 |
| PPO feature policy, peek | 1.35× | 34% | 1.54× | 44% | 8/9 · 9/9 |
| PPO feature policy, blind | 1.23× | 22% | 1.33× | 27% | ties facility, 5/9 · 5/9 |
| best cheating run (selects on the report genes) | 2.02× | 100% | 2.21× | 100% | |

Means over 3 splits × 3 seeds, each run divided by its own split's random median. Every
peek RL run clears its split's random p95. In absolute terms, K562 goes from 0.217 (greedy,
all aux genes) to **0.237–0.242**, and RPE1 from 0.129 to **0.157–0.162** (+25%). "Share of
cheat margin" is (run − random median) / (best cheat − random median) on the same split.
Every chosen set is re-scored by `rl_headroom`'s own functions in the analysis env
(below).

**1. With greedy's own information, every RL approach beats greedy, and the share of the
prize captured roughly doubles.** The peek methods win 85 of 90 paired comparisons with
greedy on the same split, and all 45 on RPE1. The cheap baselines cluster tightly at
1.18–1.30×. The RL methods sit at 1.32–1.59×.

**2. All three explanations hold, to different degrees.**

- **Search.** REINFORCE gets the exact reward greedy maximises, and reaches a *higher value
  of that same reward*: aux MRR 0.233 against greedy's 0.193 on K562, and 0.135 against
  0.100 on RPE1. Its report MRR is higher as well. With 470–850 reward genes greedy is not
  mainly overfitting. It is a poor optimiser of a set objective that is not submodular
  (adding a gene can push a better neighbour out of a target's top 10). Policy gradient on
  E<sub>S~π</sub>[R(S)] optimises the set jointly. Resampling the reward genes leaves the
  mean unchanged. It halves the within-split seed spread on RPE1 (sd 0.0040 vs 0.0085) but
  widens it on K562 (0.0122 vs 0.0079), so it is not a reliable variance reducer here.
- **Reward estimate.** Greedy's one-step gain, measured on the visible genes, correlates
  only **r = 0.17** (0.14–0.23) with the same gene's gain on held-out genes. A critic that
  never sees those genes, predicting from features alone, reaches **0.26**, and the two
  combined reach 0.28. This is the reward noise of Framing B, now as a number: a gene's
  value is predicted better from what kind of gene it is than by measuring it on a few
  hundred visible genes. Shrinking greedy's gain toward the critic beats greedy in 18 of 18
  paired runs.
- **Generalisation.** PPO never optimises the deployment reward at all, yet it lands
  within noise of REINFORCE (1.35× / 1.54×). Its own-reward is low (aux MRR 0.156 vs 0.233),
  so it got there by learning a rule rather than fitting the reward set. The rule is
  legible. On gradient attribution, all 18 peek policies agree: prefer genes whose GO
  neighbours share their signature (`coherence`, +2.7); avoid genes whose signature or GO
  profile duplicates one already chosen (−1.5, −1.0). REINFORCE's logits belong to the
  specific candidates it optimised. PPO's rule applies to genes it never saw.

**3. The blind regime is not closed.** When a candidate's signature stays hidden until it
is measured, PPO matches GO facility location (1.23× vs 1.23×; 1.33× vs 1.30×; 5/9 wins
each) and does no better. The policy did learn something: at its selected checkpoint it
beats facility location by 5–13% on validation sub-problems drawn like its training ones
(fig16, top). That gain does
not survive the move from training sub-problems (190–340 candidates, budget 43–78, drawn
from the measured atlas alone) to deployment (437 candidates, budget 100). What it learned
is facility location plus "prefer genes whose measured GO neighbours agree" and "avoid
genes whose predicted signature duplicates a measured one".

![PPO learning curves](figures/fig16_rl_curves.png)

**4. The cheat is a looser bound than it looked.** The cheating subsets reach 2.02× and
2.21× on the genes they were fitted to, and the *lowest* aux MRR of any strategy (0.12 on
K562, below GO coverage at 0.13 and facility location at 0.15). A subset chosen on 182
report genes is mostly fitted to those genes. So "share of cheat margin" understates how
much of the *transferable* prize the RL methods reach, and the real ceiling for a policy
that cannot see the report genes is somewhere below 2×.

### Two corrections found while building the baselines

**A single greedy run is itself one draw.** GO-kNN picks its 10 neighbours with
`argpartition`, and GO-Jaccard ties are everywhere. numpy 2.x (the analysis env, where
GAPS ran) breaks those ties differently from numpy 1.26 (the torch env). The RNG streams
are identical and the fast scorer agrees with `rl_headroom` to 1e-5, yet part 4's exact
greedy protocol (400 reward genes, 120 sampled candidates, the same seed) gives **0.221**
in one env and **0.190** in the other. That is the difference between "+24%, clears p95"
and "+7%, does not". Over 8 seeds on that split the protocol spans 0.187–0.239, so part
4's 0.221 was one reasonable draw from a wide distribution. A random subset's score moves by only ~0.0003, but greedy's path
diverges. The correction already made for random draws applies to greedy too, so greedy
and the cheat now run over 8 seeds (3 for the all-candidate variant) and are read as
distributions. On RPE1 split 204 the same protocol spans 0.096–0.147 across seeds, from
below the random median (0.100) to above the random max (0.133). Every number in this section is
re-scored in the analysis env; re-scoring moves a chosen set's MRR by 0.003 on average
(max 0.012).

**The honest floor is GO facility location, not GO coverage.** Choose genes so that every
gene has a close GO neighbour among them: greedy facility location on GO Jaccard. It uses
no signature at all, so it is legal in the blind regime. It reaches 1.23× on K562 and
1.30× on RPE1, level with greedy on every aux gene (1.24×, 1.26×), which reads 470–850
real signatures to do the same. Static GO coverage, the floor Framing B used, is 1.11× and
1.25×. An acquisition method has to beat facility location, not random.

### What this means for the project

- **On the peek task, RL is a real, measured improvement.** It is atlas compression: which
  of the measured genes best predict the rest. The cleanest RL story is the learned critic
  used as a control variate for a noisy reward. It has a diagnostic (r 0.17 → 0.26) that
  explains *why* it works, and it beats greedy 18/18. PPO is the version that transfers to
  new genes. REINFORCE is the strong per-instance optimiser. Facility location and
  multi-seed greedy must appear as baselines in any table.
- **The prospective (blind) version is where the open problem now sits.** RL there only
  matches a static GO heuristic. The measured obstacle is train/deploy mismatch in
  sub-problem scale, not a policy that learns nothing. The next experiments are size-matched
  training sub-problems, training the blind policy on another cell line's full atlas
  (K562 → RPE1), and gene priors richer than GO.
  > **Superseded 2026-11-17.** All three were run and none works; the train/deploy-mismatch
  > diagnosis in this bullet is wrong — the validation advantage it rests on does not
  > survive size matching, which means it was noise. See "The blind regime" above.
- Caveats: 3 splits × 3 seeds; one predictor (GO-kNN), so which genes are informative may
  change with a better predictor; the peek methods read candidate signatures and are not
  prospective design.
  > **Tested 2026-11-23.** No prior-only predictor improves on GO-kNN. Of 20 checked — 12
  > gene representations, three ways of combining neighbours, and learned or recalibrated
  > inner products — none beats it on both top-1 and median rank on both lines; GO-IDF
  > does on RPE1 alone, by 0.08 points of top-1. So GO-kNN is not a weak choice hiding a
  > better acquisition result. What does beat it uses the other cell line's measurements,
  > and only on the genes that line covers (1.7–2.9× top-1 there); over all genes it fails
  > the same bar on RPE1, whose 45% mean-imputed rows push its median rank from 148 to 280.
  > See "The unseen-gene gap is a combiner problem".

Reproduce with `./submit.sh rlacq`, all CPU: cache 2 min, baselines ≤ 45 min, 15 training
tasks ≤ 45 min, report 2 min. Outputs go to
`artifacts/rl_acquire/{report.md,summary.json,records.jsonl}`. Redraw with
`./submit.sh rlacq_report`.

> **The three "next experiments" listed above have now been run. None of them works —
> next section.**

---

## The blind regime: three levers, none of them closes it

**Added 2026-11-17.** The section above ended with the blind regime open and named three
suspects for it: training sub-problems smaller than deployment, a GO-only view of a gene,
and a training atlas too small to fix the first. One variant each, plus the combination,
on the identical splits, predictor and report genes — 4 variants × 2 datasets × 3 splits ×
3 seeds = 72 runs, 0 errors. **All four land on the static floor.**

![RL acquisition](figures/fig15_rl_acquisition.png)

| report MRR ÷ random median | K562 | vs best floor (wins) | RPE1 | vs best floor (wins) |
|---|---:|---:|---:|---:|
| GO facility location (static, GO Jaccard) | 1.23× | — | **1.30×** | — |
| facility location, IDF-weighted GO (static) | **1.24×** | — | 1.24× | — |
| facility location, GO embedding (static) | 1.19× | — | 1.05× | — |
| PPO blind, as before (shrunk sub-problems, GO only) | 1.23× | −0.0035 (4/9) | 1.33× | −0.0016 (4/9) |
| PPO blind, **size-matched** sub-problems | 1.26× | +0.0027 (6/9) | 1.32× | −0.0020 (3/9) |
| PPO blind, **richer gene priors** | 1.20× | −0.0079 (4/9) | 1.30× | −0.0046 (3/9) |
| PPO blind, **trained on the other cell line** | 1.21× | −0.0060 (3/9) | 1.31× | −0.0028 (3/9) |
| PPO blind, other cell line **+ richer priors** | 1.23× | −0.0034 (4/9) | 1.36× | +0.0022 (5/9) |

"Best floor" is the strongest static heuristic on the same split across all three prior
views — the floor a policy that is *given* those views has to clear. Every one of the ten
paired comparisons is **statistically indistinguishable from it**: |t| ≤ 1.4 over 9 paired
runs, win rates 3/9–6/9. The largest blind number anywhere, RPE1 cross-line + rich at
1.36×, is t = +0.54 with 5/9 wins. That is a coin flip, not a result.

**The scale hypothesis is not merely unconfirmed, it is refuted.** Size matching worked as
intended — training sub-problems went from 183 candidates / budget 42 to **437 / 100**,
deployment's own numbers, and the cross-line variant trains at 437/100 with 307 reward and
799 visible genes, deployment scale on all three sets. The diagnostic that decides it is
the policy's advantage over facility location **on its own validation sub-problems**,
i.e. before any transfer:

| val MRR ÷ facility location, at training scale | K562 | RPE1 |
|---|---:|---:|
| shrunk sub-problems (as before) | 1.085× | 1.088× |
| size-matched | **1.028×** | 1.081× |
| richer priors | 1.100× | 1.107× |
| other cell line | 1.086× | 1.036× |
| other cell line + richer priors | 1.104× | 1.042× |

Matching the scale **lowered** it on K562 and left it flat on RPE1. In every configuration
it sits at 1.03–1.11×. The advantage was never large enough to survive anything — it is not
being destroyed in transfer, **it was never there**. The earlier reading, that a 5–13%
validation gain died at deployment scale, was reading noise in a small validation set.

**Richer priors do not help statically either, which is the cleaner statement.** Facility
location under the IDF-weighted view reaches 1.24× / 1.24× and under the 32-dimension term
co-occurrence embedding 1.19× / 1.05×, against plain Jaccard's 1.23× / 1.30×. Two different
richer similarity views, neither better than Jaccard on both lines. The predictor is
unchanged throughout (GO-kNN on Jaccard), so every number stays comparable; only the
*policy's* view was enriched. GO similarity was not the binding representation here in the
way gap 0 suggests it is for the *prediction* problem.

### What this means

- **The peek result is unaffected and remains the project's RL finding.** 1.35–1.59×
  random, 85 of 90 paired wins over greedy, with the critic diagnostic (r 0.17 → 0.26)
  explaining why. That is atlas compression, and it stands.
- **The blind regime should be reported as a measured near-ceiling, not an open
  engineering problem.** Prior annotation alone appears to carry about **1.2–1.3× random**
  of acquisition signal, and a classical greedy facility-location heuristic — no learning,
  no data, seconds to run — already extracts essentially all of it. Five different learned
  policies, three information settings and two cell lines do not beat it.
- **The honest way to state the project's result** is therefore a separation: *knowing the
  candidates' signatures is worth ~1.35–1.59×; prior knowledge alone is worth ~1.23–1.30×,
  and a 1970s heuristic already gets that.* The gap between them is the value of the
  measurement, not of the method.
- The open problem that survives is **not** policy architecture. It is the input: a
  prospective policy needs a gene representation that predicts *effect*, and GO, IDF-GO and
  GO co-occurrence all fail to. Sequence, expression and pathway-topology priors are
  untested here, and gap 0 says the same thing from the prediction side.

### Caveats

- 3 splits × 3 seeds per variant (9 runs), one predictor (GO-kNN), one budget (100 of 437).
  A negative result at this n rules out effects of the size the peek methods showed
  (+0.02–0.03 MRR, 100% win rates), not arbitrarily small ones.
- `ppo_blind_match` needs `act ∪ aux` as its training pool to reach deployment scale, so
  deployment-candidate signatures enter its training **reward** (never its features). It is
  the leakier variant and it still does not beat the floor, which only strengthens the
  negative. `ppo_blind_xline` has no such leak: nothing of the deployment line enters
  training or checkpoint selection.
- The `ppo_blind` row's "train scale" prints as `static` in `report.md` because those runs
  predate the field; its real scale is 183/42 (K562) and 247/57 (RPE1).
- The two new static floors were added by re-running the baselines with `PJ_RLA_FORCE=1`;
  all 25 pre-existing rows reproduced exactly, score and chosen set, so no earlier number
  moved. The generalised facility-location path reproduces `go_facility` under the Jaccard
  view on all 6 splits.

Reproduce with `PJ_RLA_FORCE=1 ./submit.sh rlacq_base` (the static floors) and
`PJ_RLA_METHODS="ppo_blind_match ppo_blind_rich ppo_blind_xline ppo_blind_xline_rich"
./submit.sh rlacq_runs` (~2.5 h, all CPU).

---

## Related work on the same task

**Added 2026-11-18.** Every comparison above is against baselines we wrote. This section
runs the published methods for this problem on the **identical task**: the same splits,
the same budget (100 of 437, spent in 4 rounds of 25), the same GO-kNN predictor and the
same report genes. Every chosen set is re-scored by `rl_report.py` beside every RL run.
Only the selection rule changes. 270 runs, 0 errors.

![Related work](figures/fig17_related_work.png)

**What was run** (`scripts/related_work.py`):

| regime | method | how |
|---|---|---|
| blind | **IterPert** (Huang, Lopez, Hütter, Kudo, Rios, Regev; RECOMB 2024) | the closest prior work: sequential design of Perturb-seq screens, benchmarked on this same Replogle K562 screen. Run through **IterPert's own code**, configured line for line from `iterpert.py`: MaxDist (k-centre) on the mean of max-normalised kernels, i.e. its 8 released prior kernels plus the model's kernel |
| blind | Core-Set, BALD, BatchBALD, BADGE, LCMD, ACS-FW | IterPert's published benchmark, through the same code (its fork of `bmdal_reg`) with IterPert's exact selection/transform settings |
| blind | k-means sampling (GeneDisco), TypiClust | ported from IterPert's `query_strategies` |
| peek | TMC Data Shapley, Data Banzhaf (MSR), datamodels | data valuation, the standard answer to "which training points make a predictor good". Each runs on greedy's and REINFORCE's own reward (MRR on aux) with **REINFORCE's budget of 19,200 reward evaluations**, and keeps the top 100 |
| peek | exemplar facility location, Core-Set, both on the true signatures | "pick representative signatures" |

Two adaptations were unavoidable. **The model.** IterPert's kernels come from GEARS's
per-perturbation output. Here the model is the deployed predictor's own rule: a gene is
represented by its GO-kNN predicted signature from every measured gene (aux plus the genes
chosen so far, leave-one-out), refitted after each round. A blind method receives a
signature matrix whose unmeasured rows are NaN, so it cannot read a hidden signature by
accident. **The protocol.** IterPert's benchmark starts from a random labelled batch, then
runs acquisition rounds. Scaled to this budget, that is 25 random and then 3 × 25 by the
method. It is also the only protocol the reference code supports: BALD, BatchBALD and
BADGE need labelled genes for their posterior transform. `IterPert, no random first batch`
measures what that batch costs.

### Blind: every published method sits below the static floor

| report MRR ÷ random median | K562 | vs GO facility floor (wins, t) | RPE1 | vs floor (wins, t) |
|---|---:|---:|---:|---:|
| GO facility location (static, ours) | **1.23×** | — | **1.30×** | — |
| PPO blind (ours) | 1.23× | −0.004 (4/9, −0.8) | 1.33× | −0.002 (4/9, −0.4) |
| **IterPert, its 8 released priors** | **1.02×** | −0.040 (0/9, −8.6) | **1.09×** | −0.026 (0/9, −9.3) |
| IterPert, GO prior only | 1.08× | −0.030 (3/9, −2.9) | 1.14× | −0.021 (0/9, −4.3) |
| IterPert, no random first batch | 0.99× | −0.045 (0/3, −3.7) | 1.14× | −0.021 (0/3, −3.4) |
| BatchBALD | 1.13× | −0.022 (2/9, −2.1) | 1.18× | −0.016 (1/9, −3.4) |
| ACS-FW | 1.12× | −0.023 (1/9, −3.4) | 1.17× | −0.018 (1/9, −2.4) |
| Core-Set | 1.08× | −0.030 (2/9, −3.7) | 1.17× | −0.018 (1/9, −3.1) |
| LCMD | 1.08× | −0.030 (0/9, −4.2) | 1.11× | −0.024 (1/9, −3.2) |
| k-means sampling (GeneDisco) | 1.08× | −0.031 (2/9, −3.1) | 1.01× | −0.034 (0/9, −7.1) |
| TypiClust | 1.06× | −0.033 (0/9, −7.0) | 1.13× | −0.021 (2/9, −3.4) |
| BALD | 1.04× | −0.036 (0/9, −7.0) | 1.15× | −0.019 (1/9, −4.1) |
| BADGE | 1.03× | −0.038 (0/9, −5.7) | 1.03× | −0.031 (1/9, −4.2) |

Differences are MRR, paired by split against the best static floor on that split (the
strongest of the three prior views), with a one-sample t over runs. In all 22 cells
(11 methods × 2 lines) the published method is below the floor, at t from −2.1 to −9.3.
PPO blind beats every one of them, by 0.014–0.042 MRR. **IterPert itself is statistically
indistinguishable from choosing at random on K562** (1.02×, 1% of the cheat's margin). It
ties the benchmark it was published against (1.01–1.18×), and the random first batch is
not the cause (0.99× / 1.14× without it).

**The rule, not the priors, is what loses.** Four static, prior-only variants: no model
kernel, no random batch, nothing learned.

| report MRR ÷ random median, K562 / RPE1 | GO Jaccard | IterPert's 8 priors |
|---|---:|---:|
| k-centre (IterPert's MaxDist rule) | 1.14× / 1.02× | 1.03× / 1.11× |
| facility location (our floor's rule) | **1.23× / 1.30×** | **1.21× / 1.31×** |

Switching the rule from k-centre to facility location gains **+0.09 to +0.28×** in every
column. Switching the prior from GO to IterPert's eight moves the score by −0.11 to +0.09×
under k-centre, with no consistent sign, and by −0.02 / +0.01 under facility location. One
reading of why: k-centre minimises the distance of the *worst-covered* gene, so it buys
outliers, while facility location maximises *total* coverage, which is what a kNN
reference atlas needs. BALD (max posterior variance) and BADGE (distance-weighted sampling)
share k-centre's pull toward the far tail. That reading is not separately measured here.

**This closes the representation question the blind regime left open.** "The blind regime"
ended on gene priors richer than GO (sequence, expression, pathway topology) as the untested
input. IterPert's priors are exactly those: PoPS gene features, ESM protein-language-model
embeddings, BioGPT text embeddings, node2vec on the GEARS GO graph, three optical pooled
screens, and the other cell line's Perturb-seq. Under the best static rule they tie GO
Jaccard on both lines (1.21× vs 1.23×, 1.31× vs 1.30×). That extends the 2026-11-17
negative from GO-derived views to multimodal ones. The priors enter only the selection; the
predictor stays GO-kNN, as everywhere in this section. A predictor that consumes the priors
is gap 0's question, not this one.

### Peek: data valuation beats greedy, but not the RL methods

| report MRR ÷ random median | K562 | vs REINFORCE (wins, t) | RPE1 | vs REINFORCE (wins, t) |
|---|---:|---:|---:|---:|
| greedy, all aux genes | 1.24× | −0.020 (0/9, −10.4) | 1.26× | −0.033 (0/9, −7.5) |
| **REINFORCE, per-gene logits (ours)** | **1.35×** | — | **1.59×** | — |
| **critic-shrunk greedy (ours)** | **1.38×** | +0.004 (5/9, +1.4) | **1.56×** | −0.003 (5/9, −0.9) |
| PPO feature policy, peek (ours) | 1.35× | −0.000 (5/9, −0.1) | 1.54× | −0.005 (2/9, −1.9) |
| TMC Data Shapley | 1.31× | −0.008 (3/9, −1.4) | 1.43× | −0.016 (1/9, −3.3) |
| Data Banzhaf (MSR) | 1.24× | −0.020 (0/9, −4.9) | 1.51× | −0.008 (5/9, −2.0) |
| datamodels (l1 surrogate) | 1.22× | −0.023 (0/9, −4.7) | 1.47× | −0.012 (2/9, −2.5) |
| exemplar facility location, signatures | 1.13× | −0.039 (0/3, −4.3) | 1.26× | −0.034 (0/3, −13.5) |
| Core-Set on true signatures | 0.99× | −0.064 (0/3, −4.9) | 1.22× | −0.037 (0/3, −4.2) |

- **Data valuation is the strongest published family, and it still trails RL.** All three
  methods beat greedy on RPE1 (89–100% wins); on K562 only Shapley does (7/9). The best
  valuation method on each line comes within 0.008 MRR of REINFORCE, which is not
  significant at n = 9 (t = −1.4 and −2.0). But it is a different method on each line:
  Shapley on K562, where Banzhaf is level with greedy, and Banzhaf on RPE1, where Shapley
  trails REINFORCE at t = −3.3. The three RL methods are the only ones in the
  1.35–1.38× / 1.54–1.59× band on both lines.
- **The reward is mostly additive, and the rest is what RL buys.** A linear model of the
  size-100 reward on inclusion indicators explains **60%** of its variance (datamodels,
  5-fold CV R²). Ranking genes by those coefficients still loses to REINFORCE by
  0.023 / 0.012 MRR. The unexplained part is interaction (one gene's value depends on which
  neighbours are already in), which is what optimising the set jointly captures. This is
  the "search" explanation from "RL on the acquisition gap", now with a number on it.
- **Seeing the signatures is not enough by itself.** Choosing representative signatures
  (facility location or k-centre on the true signatures) lands at or below greedy:
  0.99–1.13× on K562, 1.22–1.26× on RPE1. The value comes from optimising the predictor's
  own retrieval reward, not from coverage of signature space.

### What this means

- **The project now has its related-work table, and both RL conclusions survive it.**
  Peek: RL ≥ every published data-selection method at REINFORCE's evaluation budget,
  clearly so against all but the best one per line. Blind: no learned method, ours or
  published, beats the static floor. The published active-learning methods sit
  significantly *below* it, and PPO blind beats every one of them.
- **Frame the published methods' numbers fairly.** IterPert and GeneDisco were built for a
  different objective: the error of a trained model (GEARS) on unseen perturbations. Here
  the objective is retrieval with a GO-kNN reference set. "Below the floor here" says that
  diversity-seeking acquisition is the wrong bias for this objective. It does not say the
  methods are broken: the same code reproduces its own selection exactly (checks below).
- The blind separation now reads: *prior knowledge, GO or eight richer modalities, is worth
  ~1.2–1.3× random, and facility location already extracts it; IterPert's rule recovers
  almost none of it.*

### Caveats

- The model view (GO-kNN predicted signatures) stands in for GEARS's embeddings. A
  different representation might help the model-based methods. The static 2×2 does not
  depend on it.
- IterPert released priors only for K562. On RPE1 the same recipe is applied: the authors'
  own mean imputation for genes a source lacks, which covers 84% of RPE1 candidates.
  `rpe1_kernel` is dropped there (it is the deployment screen's own signatures, i.e. the
  answer). A K562 Perturb-seq prior built the same way is added, covering 55% of
  candidates. On K562 all eight priors cover 99.5% of candidates.
- Omitted: BAIT (`iterpert.py` marks it "there is bug somehow"); ProbCover (its radius is set
  by k-means purity against a number of *classes* this task does not have, and its soft
  relative, facility location, is the floor); GeneDisco's ensemble-uncertainty methods
  (BALD and BatchBALD are the GP-posterior versions in the same benchmark);
  BioDiscoveryAgent (an LLM agent with a different objective, hit discovery).
- n = 9 per stochastic method and n = 3 per deterministic one, per line. One predictor, one
  budget. The valuation budget is matched to REINFORCE's 19,200 evaluations, not to PPO's or
  the critic's.
- Library drift: sklearn 1.9 rather than the authors' (its KMeans `n_init` default changed);
  IterPert's `dill` import is stubbed (used only by save/load helpers that never run here).
- `report.md` also carries a separate, in-progress mechanism diagnostic ("Why the published
  blind methods lose": GO coverage vs reference coherence). It was added independently and
  is not summarised here.

**Fidelity checks.** The kernel zip matches Dataverse's MD5. Every released kernel equals
feat featᵀ to 3×10⁻⁷, so rebuilding it on our genes is the same prior. A numpy replica of
IterPert's MaxDist picks the same genes as IterPert's own code on 100% of 72 rounds
(99.9% on 54 GO-only rounds, min 96%). No bmdal method hit its random-fill fallback. The
third-party pickles load through an unpickler that admits only numpy arrays.

Reproduce with `./submit.sh related` (fetch ~1 min, prior alignment ~1 min, a 39-task CPU
array of ≤ 10 min, then the report). Outputs go to
`artifacts/rl_acquire/related/{runs/,priors_*.npz,priors_check.json}`, the "Related work on
the same task" section of `artifacts/rl_acquire/report.md`, and fig17.

---

## The unseen-gene gap is a combiner problem, not a knowledge problem

**Added 2026-11-22.** Gap 0 reports one number per predictor — 0.8–1.9% top-1 against a
32.5–88.9% ceiling — and diagnoses it as *fidelity without discrimination*. The blind-regime
section closes by naming the gene representation as the one surviving open problem. This
section takes that diagnosis apart into causes that have different consequences: the
predictor **class**, the **similarity** that picks neighbours, and the **scoring geometry**.

The task is held fixed at `story_cases.case_gap`'s — every gene held out in turn, its
signature predicted from the *other* genes' half-A signatures, its held-out queries ranked
against all K predictions. Our GO-Jaccard row reproduces `rl_headroom.go_knn_predict` to
max |Δ| = **0.0**, and `rl_headroom.build` reproduces the RL cache, so every number below
is comparable to the ones above.

### The predictor class was never the limit

| top-1, all queries | K562 | RPE1 |
|---|---:|---:|
| mean effect (no gene information) | 0.0% | 0.0% |
| **GO-kNN, k=10 — the predictor every gap-0 number uses** | **2.9%** | **1.5%** |
| same predictor, similarity = *true* signature cosine | 12.5% | 14.1% |
| same predictor, best 10 atlas genes by reconstruction | **38.9%** | **41.4%** |
| the gene's **own** measured half-A signature (atlas ceiling) | 36.0% | 44.0% |

A uniform average of ten *other* genes' measured signatures reaches **38.9% / 41.4%**,
against **36.0% / 44.0%** for genes whose signature *has* been measured. Being unseen
costs almost nothing in principle. The whole shortfall is in choosing and weighting the ten,
and it is large: GO-kNN delivers **2.9% / 1.5%**, a 13–27× gap inside the same predictor class.

> The atlas average is a **denoiser**, and that is quartile-dependent rather than a clean
> win over self-measurement. Split by the gene's own split-half reliability, reconstruction
> beats the gene's own signature on the noisy quartiles (K562 q0 median rank 8 vs 28) and
> loses on the cleanest (q3 top-1 34% vs 53%); it is strictly better for 54% / 51% of genes.
> The aggregate above is the net of those two effects.

### GO is nearly uninformative about what it is asked to predict

- **K562**: Spearman between GO Jaccard and true signature cosine **0.124**;
  a gene's true nearest signature neighbour sits at GO rank **82** of
  1092; GO's top-10 recovers **14.3%** of the true top-10.
- **RPE1**: Spearman between GO Jaccard and true signature cosine **0.076**;
  a gene's true nearest signature neighbour sits at GO rank **349** of
  1543; GO's top-10 recovers **9.6%** of the true top-10.

This is the quantitative form of a conclusion the field has reached independently — that GO
annotations are too coarse for gene-level perturbation prediction.

### Scoring geometry is ruled out, with the method designed for it

Framing A killed the rank-reward idea using centring and whitening. The standard correction
for retrieval *between two embedding spaces* is CSLS (Conneau et al., ICLR 2018), which was
not tested. It does not help:

| top-1 | K562 | RPE1 |
|---|---:|---:|
| GO-kNN | 2.9% | 1.5% |
| GO-kNN + centred | 2.6% | 1.3% |
| GO-kNN + csls | 2.3% | 1.3% |

Hubness is in fact *lower* in the predicted space than the measured one (N₁₀ skew
1.78 vs 2.96 on K562, 2.69 vs 6.96 on RPE1), so hub candidates are not
absorbing the queries. The discrimination is not in the prediction waiting to be scored
differently — now shown against the correction a reviewer would name, not only whitening.

### Where it fails, and where the failure is irreducible

| K562, median rank by the gene's own split-half reliability | q0 (noisiest) | q1 | q2 | q3 (cleanest) |
|---|---:|---:|---:|---:|
| GO-kNN | 84 | 50 | 25 | 18 |
| true-signature similarity | 10 | 7 | 6 | 13 |
| the gene's own measured signature | 28 | 6 | 3 | 1 |

GO-kNN collapses on noisy genes (RPE1: median rank 24 → 457 from the cleanest quartile to
the noisiest). A correct similarity is flat across reliability. The one place it does *worse*
is for genes that have a near-duplicate in the atlas: stratified by best-available-neighbour
cosine, median rank is 18 for the top quartile (cosine 0.83) against 6 for the bottom (0.33).
Two members of one protein complex are not separable from the transcriptome, so the duplicate
competes with the right answer. That part is a ceiling, not a modelling failure.

### No published prior representation beats GO Jaccard

IterPert's eight released multimodal kernels are already aligned to these candidates by
`scripts/related_work.py`, so they drop straight into the predictor — the swap the blind-regime
section never made, because it enriched only the *policy's* view. K562 has 99.5% prior
coverage and carries the conclusion.

| similarity (K562) | top-1 | top-10 | MRR | median rank | Spearman vs signature | recall@10 |
|---|---:|---:|---:|---:|---:|---:|
| **go_jaccard** | 2.9% | 27.7% | 0.101 | 34 | 0.123 | 14.3% |
| go_idf | 2.0% | 28.6% | 0.095 | 29 | 0.124 | 15.3% |
| go_emb | 1.5% | 19.0% | 0.071 | 43 | 0.084 | 14.0% |
| pops_kernel | 2.5% | 24.0% | 0.088 | 48 | 0.070 | 13.3% |
| node2vec_kernel | 1.9% | 23.5% | 0.086 | 39 | 0.168 | 16.2% |
| esm_kernel | 0.6% | 6.4% | 0.028 | 260 | 0.004 | 3.6% |
| biogpt_kernel | 0.5% | 12.9% | 0.041 | 180 | 0.030 | 9.7% |
| ops_A549_kernel | 0.6% | 4.4% | 0.022 | 378 | 0.021 | 1.9% |
| ops_HeLa_HPLM_kernel | 0.9% | 7.1% | 0.033 | 208 | 0.099 | 4.0% |
| ops_HeLa_DMEM_kernel | 0.6% | 6.3% | 0.030 | 193 | 0.073 | 3.3% |
| learned_priors | 2.4% | 28.1% | 0.099 | 25 | 0.174 | 17.9% |
| rpe1_kernel* | 4.5% | 30.9% | 0.131 | 26 | 0.262 | 19.9% |
| oracle_sim* | 12.5% | 56.3% | 0.257 | 8 | 1.000 | 100.0% |

`*` = uses a *measurement* of perturbation effect (another cell line, or the held-out gene
itself), not prior knowledge.

The learned non-negative combination improves the **ordering** (Spearman
0.123 → 0.174, recall@10 14.3% → 17.9%, median rank
34 → 25) without improving top-1. On RPE1 it gives GO Jaccard all of the
weight (0.389) and the other nine views **exactly zero** — there is nothing to add. The
only view that beats GO is the other cell line's measured Perturb-seq, which is a measurement.

**This extends the blind-regime negative from the policy to the predictor**, which is where
gap 0 and the blind-regime section both said the open problem lived. The separation the
project reports becomes sharper: *prior knowledge is worth ~1.2–1.3× in acquisition and
essentially nothing in prediction; what carries value is measurement.*

> **Caveat.** RPE1's prior kernels cover 84% of candidates and `related_work.py` mean-imputes
> the rest, which makes those rows identical to one another and drives their Spearman against
> signature similarity negative. K562 at 99.5% coverage is the clean test and says the same.

![Representation anatomy](figures/fig22_representation_anatomy.png)

<!-- repr-generated: begin -->
### Ranking the neighbours is not the lever; combining them is

Write the prediction as a weighted combination of atlas signatures,
ŷ = Σ_j w_j y_j. Then cos(ŷ, y_g) = (Σ_j w_j ⟨y_j, y_g⟩) / √(wᵀGw), and maximising it
has the closed form **w\* ∝ G⁻¹b**. The Gram matrix G is between *atlas* genes, which
are measured, so redundancy among candidate neighbours is known exactly without knowing
the answer; only b = s(g,·)·‖y‖ needs the representation. kNN averaging ignores G
entirely, which double-counts neighbours that are near-duplicates of each other.
`gls` is that solve with ridge λ; `mmr` is its discrete sibling. λ, the neighbourhood
size m and the MMR penalty are chosen on a **different fold of genes** than the one
being predicted.

| similarity | combiner | K562 top-1 | RPE1 top-1 |
|---|---|---:|---:|
| GO Jaccard | knn_avg | **2.9%** | **1.5%** |
| GO Jaccard | gls | 3.3% | 1.8% |
| GO Jaccard | mmr | 2.8% | 1.8% |
| learned priors | knn_avg | 2.4% | 1.5% |
| learned priors | gls | 3.8% | 1.8% |
| other line's Perturb-seq\* | knn_avg | 4.5% | 2.0% |
| other line's Perturb-seq\* | gls | 4.9% | 3.5% |
| true signature cosine\* | knn_avg | 12.5% | 14.1% |
| true signature cosine\* | mmr | 23.7% | 25.1% |
| true signature cosine\* | gls | **44.4%** | **48.3%** |
| the gene's own measurement\* | — | 36.0% | 44.0% |

`*` uses a measurement of perturbation effect rather than prior knowledge alone.

**Given a good similarity the combiner is worth 3.4×–3.6×** (12.5% → 44.4% on K562, 14.1% → 48.3% on RPE1), clearing even the
ceiling set by a gene's own measured signature.

**Given a realistic similarity the combiner trades rather than vanishes.** On 6 of 6
prior-only and cross-line rows it raises top-1, and on 5 of 6 it makes the median rank
*worse* — on K562, GO goes 2.9% → 3.3% top-1 while its median rank goes
34 → 51, and the learned combination 2.4% → 3.8% while its rank goes
25 → 65. The ridge solve amplifies whatever ordering it is handed:
with a good one that is a large gain, with a poor one it sharpens a few cases and
scrambles the rest — the same shape Framing A found when it whitened the scores. So the
combiner is not free money at today's representations; it buys the top slot and sells
the middle of the ranking.

Paired over **genes** (a gene's queries — ~1.8 on K562, ~1.5 on RPE1 — are not independent evidence), Wilcoxon
signed rank on per-gene rank against `go__knn_avg`. Median rank in this table is per
*gene* — each gene's queries are averaged first — so it differs slightly from the
per-*query* median in the table above (34 vs 35.5 for GO-kNN on K562).

| | K562 median rank · win rate · p | RPE1 median rank · win rate · p |
|---|---|---|
| `xline__gls` | 29 · 53% · 1.7e-02 | 231 · 49% · 2.5e-04 |
| `xline__knn_avg` | 26 · 54% · 1.2e-03 | 237 · 47% · 9.1e-05 |
| `go__gls` | 55 · 52% · 7.1e-02 | 134 · 55% · 2.2e-03 |
| `learned__knn_avg` | 24 · 55% · 2.0e-11 | 125 · identical to baseline |

Read against the win rates, the top-1 numbers are less impressive than they look.
On K562 `xline__gls` moves the per-gene median rank 35.5 → 29.0 and wins on 53.4% of genes, p = 0.017 — a real but narrow effect concentrated at the top of the ranking.
On RPE1 `xline__gls` moves the per-gene median rank 125.0 → 231.0 and wins on 48.5% of genes, p = 0.00025 — significantly **worse** than GO-kNN on rank.
And `learned__knn_avg` improves K562's per-gene median rank to 24.0 (p = 2e-11) while its top-1 is *below* GO's
(2.42% vs 2.87%): the learned combination genuinely improves
the ordering and genuinely does not improve the top slot.

**The cross-line row splits cleanly on whether the other line measured the gene.**
`related_work.py` mean-imputes genes a prior source lacks, so the aggregate mixes a
real measurement with a constant. Separating them, paired within each group:

| line | genes | n | median rank, GO-kNN → xline+ridge | top-1, GO-kNN → xline+ridge |
|---|---|---:|---:|---:|
| K562 | other line measured it | 1085 | 35.0 → 28.5 | 2.4% → 4.0% |
| K562 | mean-imputed | 7 | 146.5 → 350.0 | 0.0% → 0.0% |
| RPE1 | other line measured it | 848 | 38.8 → 20.2 | 2.1% → 6.1% |
| RPE1 | mean-imputed | 695 | 383.0 → 695.0 | 1.0% → 0.0% |

Where the other cell line really measured the gene the improvement holds on both lines — K562 top-1 2.4% → 4.0%, median rank 35.0 → 28.5; RPE1 top-1 2.1% → 6.1%, median rank 38.8 → 20.2.
Where the row is imputed it is destroyed (RPE1 median rank 383 → 695). RPE1's bad aggregate is therefore
an artefact of 45% imputed rows, not evidence against the cross-line signal,
and the mechanism is tested on the mask rather than inferred from the aggregate.

The honest statement of the one thing that moves this metric: **a gene unseen in
*this* cell line but measured in another is identifiable 1.7–2.9× better than GO
gets it** (top-1 2.4% → 4.0% on K562, top-1 2.1% → 6.1% on RPE1, paired within the covered genes). That is gap 0's unseen-*context* axis doing
the work, not prior knowledge, and it is consistent with everything else here:
measurement has value, annotation does not.

### How good would a representation have to be?

A verdict without a target is not actionable, so similarity *quality* is swept
continuously by corrupting the true signature similarity,
S_α = α·z(C) + √(1−α²)·z(E), and retrieval read off at each level.

| K562: ordering quality | Spearman | recall@10 | top-1, kNN avg | top-1, ridge | ridge gain |
|---|---:|---:|---:|---:|---:|
| alpha=0 | -0.002 | 0.8% | 0.00% | 0.05% | — |
| alpha=0.05 | +0.043 | 1.3% | 0.05% | 0.10% | — |
| alpha=0.1 | +0.087 | 1.7% | 0.15% | 0.20% | — |
| alpha=0.15 | +0.132 | 2.5% | 0.30% | 0.61% | — |
| alpha=0.2 | +0.176 | 3.2% | 0.76% | 0.91% | 1.2× |
| alpha=0.3 | +0.265 | 5.5% | 1.66% | 1.56% | 0.9× |
| alpha=0.4 | +0.353 | 8.6% | 2.82% | 2.42% | 0.9× |
| alpha=0.5 | +0.442 | 12.9% | 4.03% | 2.98% | 0.7× |
| alpha=0.65 | +0.580 | 20.8% | 6.20% | 7.46% | 1.2× |
| alpha=0.8 | +0.731 | 32.6% | 9.08% | 14.78% | 1.6× |
| alpha=0.9 | +0.850 | 45.0% | 11.30% | 21.53% | 1.9× |
| alpha=1 | +1.000 | 100.0% | 12.51% | 44.43% | 3.6× |
| **go_jaccard** | **+0.123** | **14.3%** | **2.87%** | **3.33%** | |
| **learned_priors** | **+0.174** | **17.9%** | **2.42%** | **3.78%** | |
| **xline(rpe1_kernel)** | **+0.262** | **19.9%** | **4.54%** | **4.94%** | |
| **learned_with_xline** | **+0.276** | **19.2%** | **1.97%** | **4.03%** | |

Two readings, and the first corrects the obvious one.

**Global rank correlation is the wrong summary.** The sweep point that matches GO
Jaccard's Spearman (+0.123) reaches +0.132 and returns
0.30% top-1 against GO's 2.87% — a factor of 9.5.
The recall column says why: at that Spearman the corruption recovers
2.5% of a gene's true top-10 neighbours and GO recovers
14.3%. Isotropic noise spreads error over the whole ordering; GO is
wrong almost everywhere but concentrates what accuracy it has at the **top** of the
list, the only part a kNN or a ridge solve reads. Matched instead on recall@10
(12.9%), the sweep returns 4.03% against GO's 2.87% — within 1.4×, so recall@k is the
axis these curves should be read on. It is still not exact, and the residual runs
one way on both lines: GO returns *less* than an isotropic corruption at matched
recall, so GO's misses are more adversarial than random — when it picks the wrong
neighbours it picks genes that are genuinely confusable with the target.

**On the sweep, the combiner needs high ordering quality and below it can hurt.**
Its worst point is 0.7× at recall@10 12.9% — the ridge solve is
*worse* than plain averaging there, because it amplifies whatever ordering it is
handed and a middling ordering amplified is still middling.
Only from recall@10 ≈ 33% does every higher level clear 1.3×, rising to
3.6× at the oracle.

**How the real representations sit against the sweep**, matched on recall@10:

| line | representation | recall@10 | kNN: real vs sweep | ridge gain: real vs sweep |
|---|---|---:|---:|---:|
| K562 | go jaccard | 14.3% | 2.87% vs 4.03% | 1.16× vs 0.74× |
| K562 | learned priors | 17.9% | 2.42% vs 6.20% | 1.56× vs 1.20× |
| K562 | xline | 19.9% | 4.54% vs 6.20% | 1.09× vs 1.20× |
| K562 | learned with xline | 19.2% | 1.97% vs 6.20% | 2.05× vs 1.20× |
| RPE1 | go jaccard | 9.6% | 1.54% vs 3.21% | 1.19× vs 2.03× |
| RPE1 | learned priors | 9.6% | 1.54% vs 3.21% | 1.19× vs 2.03× |
| RPE1 | xline | 12.0% | 2.01% vs 3.21% | 1.72× vs 2.03× |
| RPE1 | learned with xline | 9.6% | 1.54% vs 3.21% | 1.19× vs 2.03× |

**One reading holds on both lines.** GO's *kNN* returns less than an isotropic
corruption of matched recall (2.87% vs 4.03% on K562; 1.54% vs 3.21% on RPE1), so GO's
misses are more adversarial than random — when it retrieves the wrong neighbours it
retrieves genes that are genuinely confusable with the target, not arbitrary ones.

**One reading does not.** Whether the *combiner* does better on a real
representation than on a matched corruption goes opposite ways on the two lines:
the real representation's ridge gain beats the sweep's on 3 of 4 K562 rows and 0 of 4 RPE1 rows. For GO alone that is K562 1.16× vs 0.74×; RPE1 1.19× vs 2.03×.
(On RPE1 three of the four rows are the same ranking, because the learned
combinations put all their weight on GO.) A tempting story — that real
mistakes are *redundant*, retrieving several members of one complex, which is exactly
the structure G⁻¹ deconvolves — fits K562 and is refuted by RPE1. So it is recorded
as unexplained rather than asserted, and the isotropic sweep is not a reliable
predictor of the combiner's value on a real representation in either direction.

What *is* consistent: the combiner's large gains need high ordering quality. It reaches
3.6× on K562, 3.4× on RPE1 at the oracle, against 1.1–2.1× on any
available representation.

That is the specification this section buys. A gene representation for this task needs
**top-k neighbour recall**, not global correlation, and it needs **calibrated**
similarity magnitudes: kNN reads only the ordering, but the ridge solve reads
b = s(g,j)‖y_j‖ as a magnitude. Measured on the oracle similarity, standardising it —
same ordering, different magnitudes — moves the ridge combiner's top-1 K562 44.4% → 33.8% (−24%) with kNN unchanged to 0.05 points; RPE1 48.3% → 27.8% (−42%) with kNN unchanged to 0.26 points.
So it should be trained on a top-k ranking objective with calibrated scores, not
fitted to reproduce the whole similarity matrix.

### The combiner reads inner products; the shortfall is estimating them

*All top-1 here is per query, this file's unit. `artifacts/repr_gram/report.md` also
carries the stricter per-gene numbers; do not compare the two (see the evaluation
traps at the end).*

The ridge solve needs b_j = ⟨y_j, y_g⟩. Every row above plugs in b_j = s(g,j)‖y_j‖ for
some similarity s. For the oracle s is the in-line cosine, so the plug-in *is* the true b
up to the per-row constant ‖y_g‖, which cancels in a cosine — the oracle row is not a
better ranking, it is the combiner handed an exact b. That makes neighbourhood choice and
b estimation separable, so `scripts/repr_gram.py`'s first part runs the 2×2: each
source's own neighbourhood, with its plug-in b and with the measured b (which cheats,
and is there only to bound what fixing b could buy). The unclipped oracle plug-in and
the measured b are asserted to agree, as the algebra requires.

| neighbourhood from | b | K562 top-1 | RPE1 top-1 |
|---|---|---:|---:|
| GO Jaccard | plug-in | 3.3% | 1.8% |
| GO Jaccard | measured\* | **38.2%** | **41.1%** |
| learned priors | plug-in | 3.8% | 1.8% |
| learned priors | measured\* | 40.8% | 41.1% |
| other line's Perturb-seq\* | plug-in | 4.9% | 3.5% |
| other line's Perturb-seq\* | measured\* | 37.0% | 39.9% |
| true signature cosine\* | plug-in | 44.4% | 48.3% |
| true signature cosine\* | measured\* | 44.4% | 48.3% |

**GO's own neighbourhood, given the true inner products, reaches 38.2% on K562 and 41.1% on RPE1** — 86% and 85% of the oracle. GO ranks a gene's
top ten badly (recall@10 14% on K562, 10% on RPE1), but the pool it hands the solve already contains
almost everything the oracle uses. The pool size is chosen out of fold, and it is
telling: given the true b the solve takes m = 100 in every fold on both lines,
given GO's plug-in b it takes m = 10 or 25 in 9 of 10 folds -- with a poor b it can only
afford to trust a few neighbours. So the shortfall is not which genes to look at but
how much each one counts: **estimating b inside a GO-chosen pool**, a narrower target
than "find a better similarity".

The method follows: regress the in-line cosine on pair features (every prior view,
its rank in the row and in the column, the atlas gene's norm and split-half
reliability, and — in the second arm — the other line's cosine and its coverage),
fitted out of fold over genes on the top of each gene's ordering plus a random tail.
`iso` is the control: a strictly monotone recalibration of one similarity, which keeps
its neighbour set and changes only magnitudes.

| | K562 top-1 | RPE1 top-1 | K562 vs GO-kNN, paired over genes | RPE1 vs GO-kNN, paired over genes |
|---|---:|---:|---|---|
| GO-kNN (the gap-0 predictor) | 2.9% | 1.5% | — | — |
| other line's Perturb-seq, plug-in b\* | 4.9% | 3.5% | win 53%, p = 2e-02 better | win 49%, p = 3e-04 **worse** |
| learned b, prior views only | 3.5% | 1.7% | win 50%, p = 6e-01 n.s. | win 37%, p = 5e-30 **worse** |
| other line's Perturb-seq, recalibrated b\* | 5.5% | 2.2% | win 53%, p = 6e-02 n.s. | win 46%, p = 5e-07 **worse** |
| learned b, with the other line\* | 6.5% | 2.3% | win 61%, p = 4e-19 better | win 38%, p = 1e-30 **worse** |

**Learning b helps on K562 and does not replicate on RPE1.** 
On K562 it is the best realistic row in this file, 6.5% top-1 against GO-kNN's 2.9%.
On RPE1 it is worse than GO-kNN on rank and worse than simply plugging in the other line's similarity (2.3% vs 3.5%).
The b-quality diagnostic says why, measured where the solve reads it (Pearson with the
true b inside each gene's neighbourhood): learning b moves it K562 0.51 → 0.70; RPE1 0.77 → 0.79.
Where the regression barely improves b, it still reshuffles the ranking, and loses.
This is reported as a K562 observation, not a method.
<!-- repr-generated: end -->

Reproduce the whole chain with `./submit.sh repr` (probe → pred → sel → {curve, calib,
gram} → figs, all CPU, ~1.5 h) → `artifacts/repr_{probe,predict,select,curve,gram}/` and
fig22, then `python3 scripts/repr_splice.py` regenerates this section's generated block.
Individual stages: `reprprobe`, `reprpred`, `reprsel`, `reprcurve`, `reprcalib`,
`reprgram`, `reprfigs`; `recon` re-checks a per-gene reconciliation failure.

---

<!-- sim-generated: begin -->
## Sim-to-real: RL trained inside another cell line's screen

**Added 2026-11-23.** Every blind acquisition method, ours and published, ties GO facility
location, and the one input that ever moved the unseen-gene metric was another cell line's
*measurement* ("The unseen-gene gap is a combiner problem"). So: when one line has been
screened and 100 of 437 genes must be chosen in a new line, can RL use the existing screen
as a **simulator** and choose better than prior knowledge does? That is the realistic way a
screen in a new cell line gets planned: one in another line usually exists already.

The deployment task is unchanged number for number: the same splits, GO-kNN built from the
chosen genes' real signatures in the target line, retrieval MRR on the target's report
genes, the same random-median denominator. No target-line signature of a candidate is read,
and the source line's rows of the target's report genes are excluded from training, reward
and validation alike. The RL methods are the peek-regime ones (REINFORCE on per-gene logits,
critic-shrunk greedy, PPO), run **inside the source line** on the deployment candidates; the
chosen set maps back and is scored in the target by `rl_acquire.Reporter`. Every chosen set
is re-scored in the analysis env; on the development splits the random medians and GO facility
means reproduce `rl_report`'s to max |Δ| = 6e-17 over 8 checks
(the held-out splits are new, so they have nothing to reconcile with).

### What survives held-out splits

The ideas below were developed on splits 4/104/204, so every claim is re-tested, unchanged,
on splits nothing was tuned on (15 splits across up to three fresh sets, 3 seeds
each). Statistics are **per split** (seeds averaged first), paired against the reference on
the same split.

| held-out, per split | K562: vs best prior floor | K562: vs GO facility, same candidates | K562: vs greedy, same reward | RPE1: vs best prior floor | RPE1: vs GO facility, same candidates | RPE1: vs greedy, same reward |
|---|---|---|---|---|---|---|
| REINFORCE in the source line | -0.0050 (7/15, p 0.34) | +0.0094 (9/15, p 0.063) | +0.0210 (15/15, p 5.1e-06) | -0.0006 (8/15, p 0.86) | +0.0037 (9/15, p 0.23) | +0.0055 (11/15, p 0.0062) |
| REINFORCE, simulator + T's GO facility | +0.0002 (9/15, p 0.98) | +0.0145 (13/15, p 0.0049) | +0.0115 (10/15, p 0.038) | +0.0027 (9/15, p 0.36) | +0.0070 (12/15, p 0.01) | +0.0043 (12/15, p 0.065) |
| REINFORCE, simulator + GO facility, all candidates | +0.0052 (3/5, p 0.5) | +0.0122 (5/5, p 0.083) | +0.0322 (5/5, p 0.052) | +0.0021 (3/5, p 0.78) | +0.0069 (4/5, p 0.42) | +0.0100 (5/5, p 0.024) |

Cells: mean MRR difference (splits won / splits, two-sided p of a split-level paired t). A
verdict of *beats* needs p < 0.05 **and** at least 3/4 of splits won — a bar set before the last
held-out set was run, and kept. "Best prior floor" is the
strongest of the three static GO facility views on that split, over all 437 candidates — the
floor every blind method in this file has had to clear.

- **K562**, simulated in RPE1's screen. The pre-registered combined-reward REINFORCE ties the best prior floor over all candidates (+0.0002 (9/15, p 0.98)), beats GO facility over the candidates RPE1 measured (+0.0145 (13/15, p 0.0049)), and is ahead of, without clearing the bar against, greedy on the identical combined reward (+0.0115 (10/15, p 0.038)). Plain REINFORCE on the simulator alone beats greedy on its identical reward (+0.0210 (15/15, p 5.1e-06)) and ties the floor (-0.0050 (7/15, p 0.34)).
- **RPE1**, simulated in K562's screen. The pre-registered combined-reward REINFORCE ties the best prior floor over all candidates (+0.0027 (9/15, p 0.36)), beats GO facility over the candidates K562 measured (+0.0070 (12/15, p 0.01)), and ties greedy on the identical combined reward (+0.0043 (12/15, p 0.065)). Plain REINFORCE on the simulator alone is ahead of, without clearing the bar against, greedy on its identical reward (+0.0055 (11/15, p 0.0062)) and ties the floor (-0.0006 (8/15, p 0.86)).

**Offering every candidate (the hybrid).** On K562 the simulator can only offer the genes
RPE1 also screened. The combined reward over *all* 437 candidates — the simulator scores the
chosen genes it measured, GO facility scores every chosen gene — was introduced after held-out
set A; its first version had a bug (see caveats), and the fixed version ran only on set C: K562 ties the floor (+0.0052 (3/5, p 0.5)); RPE1 ties the floor (+0.0021 (3/5, p 0.78)).

### Why it has this shape

- **The simulator is a noisy judge of a gene set.** Over 100 random sets, the Spearman between a
  set's simulator score and its score in the target is K562 (simulated in RPE1) +0.19 to +0.25 on the simulator's own reward genes and +0.28 to +0.47 on RPE1's rows of the report genes themselves; RPE1 (simulated in K562) +0.03 to +0.32 on the simulator's own reward genes and +0.39 to +0.42 on K562's rows of the report genes themselves. The second
  number is a ceiling no method uses: even a perfect simulator reward over the right genes ranks
  sets only moderately, because the same gene acts differently in the other line.
- **It finds a different set, not a better copy of the same one.** REINFORCE in the simulator
  shares K562 22–30 of 100 with GO facility's set (chance 22) and 30–42 with the peek REINFORCE set, which saw the real signatures (chance 22); RPE1 31–34 of 100 with GO facility's set (chance 24) and 43–51 with the peek REINFORCE set, which saw the real signatures (chance 29). The simulator knows which genes have
  informative signatures; GO facility knows what the target's GO-kNN needs for coverage. That
  complementarity is why the combined reward was tried.
- **The candidates the simulator cannot offer.** A gene the source line never screened cannot
  be simulated. Restricting GO facility itself to the covered candidates costs, against the
  floor on the held-out splits, K562 (78% of candidates covered) -0.0144 (2/15, p 0.0045); RPE1 (53% of candidates covered) -0.0042 (5/15, p 0.084). Every simulator method pays that
  before it starts, which is the gap between its same-candidates and all-candidates columns.

### The development runs: four simulators

Splits 4/104/204, 3 seeds; Δ is per split against the best prior floor (splits won of 3).
`S` rewards on every source-line gene outside the candidates and report genes; `S on T's genes`
only on the source rows of the target's measured atlas; `+ T's GO` also uses the target's GO
Jaccard inside the simulator; `T atlas + imputed` is the target's own peek world with each
candidate's hidden signature imputed (re-centred source signature on the 2,383 shared readout
genes, or GO-kNN when the source never measured it).

| simulator | method | K562 × random | K562 Δ vs floor | RPE1 × random | RPE1 Δ vs floor |
|---|---|---:|---|---:|---|
| S | greedy, same reward | 1.09× | -0.0282 (1/3) | 1.35× | +0.0007 (1/3) |
| S | REINFORCE | 1.25× | -0.0006 (1/3) | 1.45× | +0.0111 (1/3) |
| S | critic-shrunk greedy | 1.19× | -0.0107 (0/3) | 1.39× | +0.0045 (1/3) |
| S | PPO | 1.20× | -0.0082 (1/3) | 1.44× | +0.0097 (2/3) |
| S | REINFORCE, + T's GO facility | 1.28× | +0.0060 (2/3) | 1.44× | +0.0096 (1/3) |
| S on T's genes | greedy, same reward | 1.08× | -0.0291 (0/3) | 1.36× | +0.0013 (2/3) |
| S on T's genes | REINFORCE | 1.16× | -0.0156 (1/3) | 1.41× | +0.0070 (2/3) |
| S on T's genes | critic-shrunk greedy | 1.15× | -0.0172 (1/3) | 1.40× | +0.0054 (2/3) |
| S on T's genes | PPO | 1.18× | -0.0113 (0/3) | 1.42× | +0.0074 (2/3) |
| S on T's genes | REINFORCE, + T's GO facility | 1.23× | -0.0031 (2/3) | 1.45× | +0.0110 (2/3) |
| S on T's genes + T's GO | greedy, same reward | 1.14× | -0.0200 (1/3) | 1.33× | -0.0017 (1/3) |
| S on T's genes + T's GO | REINFORCE | 1.17× | -0.0143 (1/3) | 1.36× | +0.0020 (2/3) |
| S on T's genes + T's GO | critic-shrunk greedy | 1.17× | -0.0134 (1/3) | 1.47× | +0.0127 (2/3) |
| S on T's genes + T's GO | PPO | 1.18× | -0.0118 (1/3) | 1.48× | +0.0138 (2/3) |
| S on T's genes + T's GO | REINFORCE, + T's GO facility | 1.23× | -0.0029 (1/3) | 1.48× | +0.0136 (2/3) |
| T atlas + imputed | greedy, same reward | 1.13× | -0.0202 (0/3) | 0.99× | -0.0363 (0/3) |
| T atlas + imputed | REINFORCE | 1.06× | -0.0332 (0/3) | 1.04× | -0.0311 (0/3) |
| T atlas + imputed | critic-shrunk greedy | 1.22× | -0.0053 (0/3) | 1.32× | -0.0021 (1/3) |
| T atlas + imputed | PPO | 1.11× | -0.0244 (0/3) | 1.16× | -0.0180 (0/3) |
| T atlas + imputed | REINFORCE, + T's GO facility | 1.25× | +0.0002 (2/3) | 1.16× | -0.0184 (0/3) |

References on the same splits, best prior floor / peek REINFORCE (which sees the real
signatures): K562 1.25× / 1.35×; RPE1 1.34× / 1.59×.

### Caveats

- **Many variants were tried before the held-out runs**: four simulators × five RL methods on
  the development splits, then the combined reward, then the hybrid. A development-split win
  means little in that situation, so every claim above is read on splits that chose nothing.
  K562, combined reward vs floor: development +0.0060 (2/3, p 0.6), held-out set A -0.0130 (2/5, p 0.39).
  RPE1, combined reward vs floor: development +0.0096 (1/3, p 0.6), held-out set A +0.0067 (4/5, p 0.11).
- The combined reward's weight (1, in standardised units) was fixed before any run and never
  tuned. The hybrid's first version had a bug — a set with no source-measured gene scored the
  random-set mean, so greedy chose none of them on every split — and is excluded (its runs stay
  on disk); the fixed version scores an empty reference set at chance and ran only on fresh splits.
- Effects are small next to measuring: the combined reward's held-out gain over the floor is
  K562 +0.0002, RPE1 +0.0027 MRR, against K562 +0.0189, RPE1 +0.0248 for peek REINFORCE, which reads the real
  signatures. The simulator recovers a fraction of what measurement is worth.
- One predictor (GO-kNN), one budget (100 of 437), two lines that are each other's only
  source; `T atlas + imputed` uses the 2383 readout genes both
  caches share, recovered and verified by `scripts/rl_readout.py`.

Reproduce with `./submit.sh sim` (development grid, all CPU), the held-out sets with
`PJ_RLA_SPLITS="..." ./submit.sh sim_base` / `sim_runs` and `62_sim_report` with
`PJ_SIM_REPORT_SPLITS` / `PJ_SIM_REPORT_TAG`; `_timp` needs `./submit.sh sim_readout` first.
Outputs: `artifacts/rl_acquire/sim/{report,summary}{,_confirm,_confirm2,_confirm3}.*`; this
section is regenerated by `python3 scripts/sim_splice.py`.
<!-- sim-generated: end -->

### Pre-registration: closing the coverage gap with a genome-wide source (written 2026-11-25, before any run)

The diagnosis above predicts something testable: if the all-candidates tie is caused by
candidates the source never screened, a source that screened all of them should turn the
same-candidates win into an all-candidates win. Replogle 2022's genome-wide K562 screen
(`k562gw`, the authors' normalised pseudobulk; built by `scripts/src_cache.py`, job 64)
covers **100%** of RPE1's candidates on every split, against 53% for K562-essential. Its
gene-pair agreement with RPE1 is Spearman +0.25, against +0.32 for K562-essential on the
genes it covers; against K562-essential (same line, the sanity check) it is +0.60.
Ten LINCS L1000 CRISPR lines (PDGrapher's data) were probed in the same job and are not
used: they cover 15–18% of either target's candidates and their gene-pair agreement with
both targets is ≈ 0 (−0.03 to +0.03).

- **Claim tested:** `sim_pg_combo` (REINFORCE on z(simulator MRR) + 1.0·z(T's GO facility
  objective), the method pre-registered for the first held-out set, unchanged) with
  `k562gw` as the simulator, target RPE1, **beats the best prior floor over all 437
  candidates**.
- **Primary evidence:** 15 splits never used by any job, 1804–3204, 3 seeds each.
  Per-split paired difference (seeds averaged first) against the best of the three static
  GO facility views on that split. Bar: two-sided p < 0.05 **and** at least 12 of 15
  splits won. Splits 304–1704 (used before, but never with this source) are reported
  separately as secondary; 4/104/204 are development only.
- Also reported, not part of the claim: plain REINFORCE in `k562gw` and greedy on the
  identical combined reward. Nothing is tuned between this note and the result.
- `k562gw` is not a legal source for the K562 target (same line), so K562 has no test here.

**Result (jobs 124851 / 124935, reports 125047–125049): the claim fails, and the coverage
hypothesis is refuted for RPE1.** Per split, seeds averaged, RPE1 target, `k562gw` simulator:

| `sim_pg_combo` minus … | primary, 1804–3204 | secondary, 304–1704 | development, 4/104/204 |
|---|---|---|---|
| best prior floor (the pre-registered reference) | −0.0027 (7/15, p 0.41) | +0.0054 (9/15, p 0.13) | +0.0102 (3/3) |
| GO facility, Jaccard | +0.0087 (10/15, p 0.023) | +0.0121 (13/15, p 0.003) | +0.0144 (3/3) |
| GO facility, IDF | +0.0020 (10/15, p 0.56) | +0.0100 (12/15, p 0.008) | +0.0207 (3/3) |
| greedy on the simulator alone | +0.0258 (15/15, p < 1e-6) | +0.0256 (13/15, p < 1e-4) | +0.0301 (3/3) |

Plain REINFORCE in `k562gw` beats greedy on its identical reward by +0.0244 (15/15, p < 1e-6)
on the primary set. So the policy-gradient advantage inside the simulator replicates
exactly as before; what does not move is the floor. With **100%** coverage the
all-candidates result is where it was at 53% (K562-essential source: +0.0027, p 0.36), so
uncovered candidates were not what held RPE1 back. The binding constraint is simulator
fidelity: over 100 random sets, `k562gw`'s reward ranks RPE1's report scores at Spearman
+0.05 to +0.42 (median ≈ +0.24), no better than K562-essential's. The development splits
showed a win (3/3) that fresh splits removed: the third time in this project (see "Caveats").
"Best prior floor" is the maximum of three static views chosen per split *on the report
genes*, so it is an optimistic reference. Against each single pre-specified view, the
combined reward beats Jaccard on both held-out sets and IDF on one. That is
reported, not claimed: the reference was fixed before the run.

### Pre-registration: is REINFORCE more than a black-box optimiser? (written 2026-11-25, before the fresh-split runs)

On the development splits (4/104/204, 3 seeds; `scripts/opt_report.py`, job 66), REINFORCE on
per-gene logits beat two classical optimisers of its own reward, both given at least its
19,200 reward evaluations: simulated annealing with swap moves (`rl_acquire.anneal`, one
schedule fixed in advance) and greedy followed by swap local search (`greedy_swap`, ~40k + 19.2k
evaluations). It won 9/9 runs on the optimised reward and 8–9/9 on report MRR on both lines.
Three development splits are not evidence, so the comparison is re-run unchanged on the 15
fresh splits 1804–3204, 3 seeds, both lines, with annealing given **three** schedules
(T0 × 0.1, × 1, × 10) and credited with the best one per split *as chosen on the report
genes* (`sa_best_oracle`), a choice that can only favour annealing.

- **Claim tested:** REINFORCE (`pg_tab`) beats `sa_best_oracle` and `greedy_swap` on report
  MRR, on each line separately.
- **Bar:** per-split paired difference (seeds averaged first), two-sided p < 0.05 **and** at
  least 12 of 15 splits won, for each (line, optimiser) pair. Optimised-reward differences
  are reported alongside but are not the claim.

**Result (jobs 125057 / 125059; 450 runs, 0 errors): three of the four pre-registered
comparisons clear the bar, and the fourth misses on the split count only.** REINFORCE minus
each optimiser, per split (seeds averaged), 15 fresh splits, every set re-scored in the
analysis env:

| REINFORCE minus … | K562 report MRR | RPE1 report MRR | K562 optimised reward | RPE1 optimised reward |
|---|---|---|---|---|
| annealing, best of 3 schedules per split (oracle) | **+0.0098 (12/15, p 0.002)** ✓ | **+0.0106 (14/15, p 2e-4)** ✓ | +0.0284 (15/15) | +0.0188 (15/15) |
| greedy + swap local search | +0.0136 (11/15, p 0.002) ✗ | **+0.0221 (14/15, p 3e-5)** ✓ | +0.0327 (15/15) | +0.0306 (15/15) |
| annealing, the pre-fixed schedule | +0.0157 (14/15, p 2e-5) | +0.0145 (14/15, p 6e-5) | +0.0238 (15/15) | +0.0178 (15/15) |
| greedy, every candidate | +0.0155 (11/15, p 0.002) | +0.0261 (14/15, p 1e-6) | +0.0449 (15/15) | +0.0405 (15/15) |

Report ratios on the fresh splits: REINFORCE 1.35× / 1.56× random (K562 / RPE1), oracle
annealing 1.29× / 1.45×, greedy + swap 1.27× / 1.33×, greedy 1.26× / 1.30×. The development
numbers held (1.35× / 1.59× there).

- **As an optimiser, REINFORCE wins outright.** On the reward every method maximises it is
  ahead on all 15 splits against every optimiser, on both lines, with fewer evaluations than
  greedy + swap (19.2k vs ~59k). Annealing is not under-tuned in a way that matters: the
  three schedules span 100× in starting temperature, and the oracle best of them still loses
  on every split.
- **As acquisition, it wins on held-out genes too**, by 0.010–0.026 MRR, with K562 vs
  greedy + swap the one cell short of the bar (11/15 splits, though p 0.002).
- This is the peek regime: candidate signatures are visible, as they were for greedy in
  part 4. It shows that policy gradient on the set distribution is a better optimiser of this
  non-submodular retrieval objective than the classical alternatives. It does not change the
  blind-regime result.

### Pre-registration: is it the policy gradient, and does a policy amortise? (written 2026-11-26, before any run)

Two questions a reinforcement-learning reader asks of the result above, each tested on the
same 15 fresh splits (1804–3204), 3 seeds, both lines, paired with the runs already there.

1. **Policy gradient or just a sampling distribution?** The cross-entropy method (`cem`) uses
   REINFORCE's exact sampling distribution (Gumbel top-B on per-gene logits) and evaluation
   budget (600 × 32), but updates it toward the elite samples instead of along the gradient.
   It gets three smoothing rates (α = 0.03, 0.1, 0.3) and is credited with the best one per split,
   chosen on the report genes (`cem_best_oracle`), and with the better of its final mode and its
   best-ever sample. The ablation `pg_tab_nobase` removes REINFORCE's leave-one-out baseline.
   **Claim:** REINFORCE beats `cem_best_oracle` on report MRR on each line. Reported, not claimed:
   the no-baseline ablation (expected to lose, which would show the variance reduction matters).
2. **Amortisation.** `ppo_peek_xline`: one PPO feature policy per seed, trained and
   checkpoint-selected entirely on the OTHER line's screen at deployment scale (437 candidates,
   budget 100), then rolled out once on each of this line's 15 splits. That costs zero reward
   evaluations in the target line, against annealing's 19,200 per split. **Claim:**
   `ppo_peek_xline` beats `sa_best_oracle` on report MRR on each line.

Bar for both claims: per-split paired difference (seeds averaged first), two-sided p < 0.05
**and** at least 12 of 15 splits won, per line.

**Result 1 (job 127281, 360 runs, 0 errors; report 127368): the CEM claim fails. On
held-out genes the gradient step is not what wins; the baseline is essential.**
REINFORCE minus each, per split, 15 fresh splits:

| REINFORCE minus … | K562 report MRR | RPE1 report MRR | K562 optimised reward | RPE1 optimised reward |
|---|---|---|---|---|
| CEM, best of 3 rates per split (oracle) | +0.0051 (11/15, p 0.03) ✗ | −0.0006 (9/15, p 0.77) ✗ | +0.0424 (15/15) | +0.0273 (15/15) |
| REINFORCE without its baseline | +0.0312 (15/15, p 1e-6) | +0.0265 (15/15, p < 1e-6) | +0.0939 (15/15) | +0.0573 (15/15) |

Report ratios: CEM oracle 1.32× / 1.56× (K562 / RPE1), REINFORCE 1.35× / 1.56×, REINFORCE without
a baseline 1.16× / 1.29×, below greedy (1.26× / 1.30×).

- **CEM is a far worse optimiser of the reward and an equally good chooser of genes.** It
  trails REINFORCE on the optimised reward on every split, by more than annealing does, yet ties
  it on the report genes. So what carries over to held-out genes is *searching with a sampling
  distribution over sets*, which REINFORCE and CEM share and annealing and greedy lack. It is
  not the policy-gradient update as such. Both are policy-search methods; the gradient's extra
  reward is partly fitted to the aux genes, which is the reward noise documented in Framing B.
- **The leave-one-out baseline is not optional.** Without it REINFORCE lands below greedy on
  both lines. With raw rewards as advantages every sampled set looks good, because MRR is
  positive, so the gradient mostly reinforces whatever was sampled.

**Result 2 (job 127282: 6 policies × 15 deployments; report 127284): amortisation passes on
K562 and ties on RPE1.** `ppo_peek_xline` minus each method, per split, 15 fresh splits. The
policy never evaluates a reward in the target line:

| amortised PPO minus … | K562 (trained on RPE1) report MRR | RPE1 (trained on K562) report MRR |
|---|---|---|
| annealing, best of 3 schedules (oracle; 19.2k evaluations per split) | **+0.0113 (13/15, p 2e-4)** ✓ | +0.0023 (9/15, p 0.25) ✗ |
| greedy + swap (~59k evaluations per split) | +0.0151 (13/15, p 6e-4) | +0.0139 (14/15, p 1e-4) |
| greedy, every candidate (~40k) | +0.0170 (14/15, p 6e-4) | +0.0178 (15/15, p < 1e-6) |
| CEM, best of 3 rates (oracle; 19.2k) | +0.0067 (10/15, p 0.08) | −0.0088 (3/15, p 0.002) |
| REINFORCE on the target's own reward (19.2k) | +0.0015 (7/15, p 0.69) | −0.0083 (3/15, p 0.005) |

Report ratios: amortised PPO 1.36× / 1.47× random (K562 / RPE1), against REINFORCE 1.35× / 1.56×.

> **Update 2026-12-02.** On a second fresh set (3304–4704), the win over the annealing
> oracle does not replicate at the bar: 9/15 splits, p 0.09. REINFORCE's own win holds at
> 11/15 (p 0.011). Pooled over 30 splits, both remain significant (p ≤ 1e-4), but they win
> about 3/4 of splits, not 4/5. See "the cleaner PPO on new splits" below.

- **On K562, one policy trained on another cell line's screen matches per-problem REINFORCE
  and beats every classical optimiser, with zero target-line reward evaluations.**
  Annealing and greedy + swap each spent 19k–59k evaluations of the target's own reward on
  every split.
- **On RPE1 it beats greedy and greedy + swap but only ties annealing**, and trails
  REINFORCE and CEM. The K562-trained policy carries over less well into RPE1 than the
  reverse; K562's screen has fewer genes (1,092 vs 1,543) to train on.
- **It scores far lower on the target's aux reward than every optimiser (0/15 splits) and
  higher on the report genes than most.** This is the reward-noise finding from Framing B in its
  clearest form: much of what a per-problem optimiser gains on the visible reward genes does
  not transfer, while a policy that learned *which kind of gene to pick* carries over, even
  across cell lines.

### Pre-registration: the same fresh splits against published methods (written 2026-11-27, before any run)

The published-methods comparison ("Related work on the same task") ran on the development
splits only, where the strongest family, data valuation, came within 0.008 MRR of REINFORCE
(not significant). Every claim since then rests on the fresh splits 1804–3204, so the
published peek methods are re-run there unchanged (`scripts/related_work.py`, job 45; same
19,200-evaluation budget, same splits, seeds 0–2): TMC Data Shapley, Data Banzhaf and
datamodels, plus the two exemplar methods on signatures. IterPert, the published method for
this exact task, runs too. It is blind, so it is context, not a claim.

- **Claim A:** REINFORCE beats the best data-valuation method per split, chosen on the report
  genes (`dv_best_oracle`), on report MRR on each line.
- **Claim B:** the amortised cross-line PPO (`ppo_peek_xline`, zero target-line reward
  evaluations) beats `dv_best_oracle` on report MRR on each line.
- Bar: per-split paired difference (seeds averaged first), two-sided p < 0.05 and at least 12
  of 15 splits won, per line. Development-split evidence for Claim A was a tie, so a failure
  here is as plausible as a pass.

**Result (job 127647: 420 runs, 0 errors; report 127648): both claims pass on K562 and fail
on RPE1.** Per split, 15 fresh splits, report MRR:

| method minus … | K562 | RPE1 |
|---|---|---|
| **REINFORCE** − data valuation, oracle best of 3 (Claim A) | **+0.0158 (14/15, p 7e-6)** ✓ | +0.0037 (9/15, p 0.18) ✗ |
| REINFORCE − TMC Data Shapley | +0.0198 (14/15) | +0.0092 (12/15, p 0.005) |
| REINFORCE − Data Banzhaf | +0.0253 (14/15) | +0.0080 (10/15) |
| REINFORCE − datamodels | +0.0237 (15/15) | +0.0087 (11/15) |
| REINFORCE − exemplar facility location on signatures | +0.0300 (14/15, p 2e-4) | +0.0185 (15/15, p 2e-4) |
| REINFORCE − IterPert (blind; context) | +0.0567 (15/15) | +0.0405 (15/15) |
| **amortised PPO** − data valuation, oracle best of 3 (Claim B) | **+0.0173 (15/15, p 1e-4)** ✓ | −0.0046 (4/15, p 0.045) ✗ |

Report ratios on the fresh splits: REINFORCE 1.35× / 1.56× (K562 / RPE1), amortised PPO
1.36× / 1.47×, data-valuation oracle 1.25× / 1.52×, best single valuation method 1.23× (Shapley) /
1.48× (Banzhaf), IterPert 1.02× / 1.15×.

- **On K562 every RL method beats every published method**, by 0.016–0.057 MRR. That includes
  the policy that never evaluates a K562 reward.
- **On RPE1, REINFORCE beats each valuation method on its own (10–12 of 15 splits) but ties
  the per-split oracle across the three.** The amortised policy loses to that oracle narrowly.
  This is the same line-level pattern as CEM: on RPE1 the sampling-based methods cluster within
  ~0.005 MRR of each other, and the RL edge is real only against methods that edit one set at a
  time.
- The development-split tie (within 0.008, n.s.) was a tie of a different shape: there the
  best valuation method per line was close on both lines. On fresh splits K562 separates
  clearly; RPE1 does not.

### RPE1: the sampling methods share a plateau, and it is not reward noise (2026-11-27)

Why do REINFORCE, CEM and data valuation tie on RPE1 when REINFORCE separates on K562? Two
levers aimed at overfitting the reward genes, then a direct test of the mechanism. All of it
ran on splits 304–1704, which no peek method had used, so the fresh splits stay untouched.
RPE1 only, 3 seeds (jobs 127756 / 127757: 540 runs, 0 errors).

| vs CEM, best of 3 rates per split (oracle), report MRR | Δ | splits won |
|---|---|---|
| REINFORCE | +0.0018 | 10/15 |
| max-entropy REINFORCE, c = 0.1 / 0.3 / 1.0 | +0.0025 / +0.0014 / −0.0097 | 9 / 10 / 2 of 15 |
| REINFORCE on the wide reward (aux + unchosen candidates) | +0.0017 | 11/15 |
| max-entropy (c = 0.3) on the wide reward | −0.0006 | 8/15 |
| CEM oracle on the wide reward | +0.0004 over CEM oracle | |

- **Neither lever moves the plateau.** No variant differs from the CEM oracle by more than
  0.0025 MRR; strong entropy only hurts. No variant was carried to fresh splits, since none
  was a credible candidate.
- **There is no early peak to stop at either.** REINFORCE's report MRR plateaus by iteration
  ~250 on both lines while its optimised reward keeps rising to iteration 600 (curve files,
  fresh splits): the extra optimisation is fitted to the reward genes, but harmlessly.
- **Mechanism test (`pg_ceiling`, job 127862, both lines, 180 runs):** halve each split's
  report genes; train REINFORCE on aux alone and on aux plus half A; score both on half B.
  If reward noise limited the plateau, 128 more reward genes from the held-out distribution
  would lift it.

| | reward genes | half-B MRR, aux only | + half A | splits won | t |
|---|---|---:|---:|---|---:|
| K562 | 473 → 564 | 0.3203 | **+0.0085 (+2.7%)** | 10/15 | +2.35 |
| RPE1 | 849 → 977 | 0.2154 | +0.0007 (+0.3%) | 8/15 | +0.28 |

**On RPE1 the reward-noise hypothesis is refuted:** more representative reward genes do not
help, so the plateau that REINFORCE, CEM and data valuation all reach is a property of
100-gene sets under the GO-kNN predictor, not of any optimiser. On K562, with half as many
reward genes, reward noise still binds. That is exactly where the RL methods separate from the
published ones. The RPE1 tie is therefore not a weakness of RL to engineer around. Moving
it would take a different predictor or budget, both of which are fixed by the task definition.

### Pre-registration: which parts of the amortised PPO are needed? (written 2026-11-28, before any run)

The amortised PPO (`ppo_peek_xline`, Result 2 above) inherited engineering from the blind
regime that is hard to motivate in the peek regime it now runs in:

- **4 reward rounds with per-round credit.** In peek, nothing is revealed between rounds,
  so the rounds exist only to evaluate the reward 4 times per episode.
- **17 hand-made features.**
- **A 2 × 32 MLP.**
- **PPO's clipped multi-epoch surrogate.**
- **Proxy targets sub-sampled to 400 in training** but not at deployment, so features are
  computed differently in the two.
- **A checkpoint picked on validation sub-problems.**

(The ±15 % jitter of the sub-problem proportions is inert here: with size matching, the
candidate count and budget are fixed and the jitter is never used.)

Each variant below removes one piece (`rl_acquire.PPO_XL`). Everything else is unchanged:
trained on the other line at deployment scale, seeds 0–2, and deployed on the same 15
fresh splits (1804–3204), both lines.

| variant | removes |
|---|---|
| `ppo_xl_full` | nothing. It re-runs `ppo_peek_xline` and must choose the same sets. |
| `ppo_xl_terminal` | per-round credit: 1 round, advantage = group z-score of the final reward |
| `ppo_xl_reinforce` | the clipped surrogate: 1 epoch, 1 minibatch, i.e. vanilla policy gradient with the group baseline |
| `ppo_xl_linear` | the MLP: logit = w · features |
| `ppo_xl_tfull` | target sub-sampling: training features computed exactly as at deployment |
| `ppo_xl_nonb` / `_nopeek` / `_noctx` | the 3 neighbourhood / 4 own-signature / 4 context features |
| `ppo_xl_go` | every signature feature: the 6 GO features only (plus context) |
| `ppo_xl_simple` | all three of: rounds, surrogate, MLP. That leaves a linear score on 13 features, i.e. 14 parameters (context features cancel in a linear softmax). |

Every variant also deploys its **last iterate**: this is the checkpoint-selection
ablation, and it needs no extra training.

**Bar (the original one).** Report MRR on K562 against `sa_best_oracle` and against
`dv_best_oracle`: per-split paired difference (seeds averaged first), two-sided p < 0.05
**and** ≥ 12/15 splits won.

**Decision rules.**

- A piece is **unnecessary** if its ablation still clears the bar against both baselines.
  It is **needed** if the ablation fails either one.
- **Adoption:** if `ppo_xl_simple` clears both, it becomes the presented amortised
  method, with the full method kept beside it. If it fails, the full method stays, and
  each piece that the single-piece ablations found to be needed is named as the reason.
- RPE1 is reported but decides nothing, since the full method already ties there.
- The paired difference against `ppo_xl_full` is reported, not claimed.

**Result (jobs 130618 smoke, 130619: 60 runs × 15 deployments, 0 errors; report 130620).**
The reproduction is exact: `ppo_xl_full` chose `ppo_peek_xline`'s set in 90/90 runs. Each
row is one ablation on K562, report MRR, paired per split (seeds averaged first). "Bar" means
the pre-registered test against both oracles: p < 0.05 and at least 12/15 splits won.

| K562, ablation | ÷ random | vs annealing oracle | vs data-valuation oracle | vs full | verdict |
|---|---:|---|---|---|---|
| full (reproduction) | 1.356× | +0.0113 (13/15, p 2e-4) | +0.0173 (15/15, p 1e-4) | — | passes |
| − checkpoint selection (last iterate) | 1.345× | +0.0093 (12/15, p 0.009) | +0.0153 (12/15, p 0.002) | −0.0020 (5/15, p 0.33) | **unnecessary** |
| − per-round credit (terminal reward) | 1.353× | +0.0107 (13/15, p 0.003) | +0.0167 (13/15, p 3e-4) | −0.0006 (7/15, p 0.75) | **unnecessary** |
| − target sub-sampling | 1.341× | +0.0086 (12/15, p 0.012) | +0.0145 (13/15, p 0.003) | −0.0028 (7/15, p 0.24) | **unnecessary** |
| − context features | 1.350× | +0.0101 (**11**/15, p 0.004) | +0.0161 (13/15, p 4e-4) | −0.0012 (7/15, p 0.54) | needed by the rule (misses by one split) |
| − neighbourhood features | 1.315× | +0.0043 (9/15, p 0.23) | +0.0103 (12/15, p 0.006) | −0.0070 (4/15, p 0.03) | needed |
| − MLP (linear scores) | 1.263× | −0.0045 (2/15) | +0.0015 (7/15) | −0.0158 (0/15, p 4e-7) | needed |
| − clipped multi-epoch surrogate (vanilla PG) | 1.197× | −0.0158 (1/15) | −0.0098 (4/15) | −0.0271 (0/15, p 4e-10) | needed (but see below) |
| − own-signature features | 1.204× | −0.0145 (3/15) | −0.0085 (3/15) | −0.0258 (0/15, p 4e-9) | needed |
| GO features only | 1.227× | −0.0108 (2/15) | −0.0048 (5/15) | −0.0221 (0/15, p 1e-6) | needed |
| **simple** (linear + vanilla PG + terminal) | 1.050× | −0.0412 (0/15) | −0.0352 (1/15) | −0.0525 (0/15, p 1e-8) | **fails: full method stays** |

- **Three pieces of the inherited engineering can go** without losing the claim: the
  4-round credit assignment, the validation-selected checkpoint, and the training-only
  target sub-sampling. In each case the difference from the full method is under 0.003 MRR
  and not significant.
- **The pre-registered simple method fails badly.** It finishes below greedy + swap, and
  below the GO facility baseline even on its own training-line validation
  (0.109 vs 0.117). So the full method stays, as the rule says.
- **The policy needs its capacity and its signature features.** A linear score plateaus in
  training (validation 0.128 vs 0.142 for the MLP, flat from iteration 60 to 120), so it is
  capacity-limited, not undertrained. Dropping the candidate's own-signature features costs
  the most of any single ablation: what transfers across lines is reading the candidate's
  signature, not GO structure (GO alone gives 1.23×).
- **The vanilla-PG ablation confounds two things.** Besides removing the clip, it takes
  1 gradient step per batch where PPO takes 32 (4 epochs × 8 minibatches). Its validation was
  still rising at iteration 120 (0.108 → 0.124 from iteration 60), so the result shows that
  **reusing samples** matters at this budget. It does not show that the clip itself does; that
  would need a matched-update control.

Reported, not claimed. Both are post hoc, chosen after seeing these splits:

- **Combining two removable pieces.** The terminal-reward run deployed at its last iterate
  (no per-round credit and no checkpoint selection) gets K562 +0.0120 vs the annealing oracle
  (15/15, p 1e-4) and +0.0180 vs the data-valuation oracle (15/15, p 3e-5).
- **Terminal reward is slightly better on RPE1** than the full method: +0.0029 (13/15, p 0.03).
  With it, RPE1 also beats the annealing oracle (+0.0052, 14/15, p 0.013), though not data
  valuation (−0.0016).

A cleaner "PPO, terminal reward, last iterate" would need fresh splits to be claimed.

### Pre-registration: the cleaner PPO on new splits, and a matched-update control (written 2026-11-28, before any run)

**1. Confirmation on new splits.** These are 15 splits, 3304–4704, that no method has
touched. The cross-line policies are trained exactly as before: `ppo_xl_full` and
`ppo_xl_terminal`, seeds 0–2, on the other line. Training never sees a target split, so
these are the same policies; only the deployment splits are new.

Re-run on the new splits, both lines, seeds 0–2:

- annealing, 3 schedules (`sa_best_oracle`);
- data valuation, 3 methods (`dv_best_oracle`);
- REINFORCE;
- greedy + swap.

**Claim C1:** `ppo_xl_terminal_last` clears the original bar on K562 against both oracles.
This is the variant with terminal reward and the last iterate, i.e. no per-round credit and
no checkpoint selection, which was chosen post hoc above.

- If C1 passes, it replaces the full method as the presented amortised PPO.
- Reported, not claimed: `ppo_xl_full` against the oracles (a replication of Result 2),
  REINFORCE against the oracles (a replication of the REINFORCE claim), and RPE1.

**2. Matched-update control for the vanilla-PG ablation.** This runs on splits 1804–3204,
where the ablation ran, both lines. It is a diagnostic, not a claim.

| run | what it does | what it tests |
|---|---|---|
| `ppo_xl_noclip` | PPO's 4 epochs × 8 minibatches with an unclipped ratio | the clip, at matched sample reuse |
| `ppo_xl_reinforce_x4` | vanilla PG, 4× the iterations | whether vanilla PG was undertrained. It gets 4× the samples, but still 1/8 of PPO's gradient steps (32× would take ~32 h per run). |

Readings, on K562 report MRR, split-level p < 0.05:

- **The clip is needed** if `ppo_xl_noclip` < `ppo_xl_full`. If not, sample reuse is what
  matters.
- **Vanilla PG was undertrained** if `ppo_xl_reinforce_x4` > `ppo_xl_reinforce`.

**Result 1 (jobs 132042 / 132043 / 132044, 40 tasks, 0 errors; report 132045): C1 fails, and
the full method's win over annealing does not replicate either.** Every method has all 45 runs
per line. K562, report MRR on the new splits 3304–4704, per split (seeds averaged first):

| K562, new splits, minus … | annealing oracle | data-valuation oracle | ÷ random |
|---|---|---|---:|
| **cleaner PPO** (terminal reward, last iterate), C1 | +0.0072 (**9**/15, p 0.02) ✗ | +0.0148 (12/15, p 4e-4) ✓ | 1.377× |
| full PPO (replicating Result 2) | +0.0048 (9/15, p 0.09) ✗ | +0.0124 (13/15, p 5e-4) ✓ | 1.364× |
| REINFORCE (replicating its claim) | +0.0104 (**11**/15, p 0.011) ✗ by one split | +0.0179 (14/15, p 4e-5) ✓ | 1.397× |
| annealing oracle itself | — | +0.0076 (11/15, p 0.008) | 1.336× |

- **C1 fails** against the annealing oracle, because too few splits are won. Under the
  pre-registered rule the full method stays the presented one.
- The cleaner variant and the full method do not differ: +0.0024 (11/15, p 0.34).
- **Neither cross-line PPO replicates its win over annealing on this second set of splits.**
  REINFORCE's win stays significant but falls one split short of the bar.
- **Every RL method beats data valuation again.** On this set the annealing oracle is the
  harder baseline of the two.
- On RPE1 the picture is unchanged:
  - REINFORCE beats the annealing oracle (+0.0116, 14/15, p 4e-4) and greedy + swap.
  - REINFORCE vs data valuation is +0.0077 (11/15, p 0.014).
  - Both cross-line PPOs tie both oracles.

Reported, not claimed: pooled over both fresh sets (30 splits, post hoc).

| pooled, 30 splits | K562 vs annealing oracle | K562 vs data-valuation oracle | RPE1 vs annealing oracle |
|---|---|---|---|
| REINFORCE | +0.0101 (23/30, p 6e-5) | +0.0169 (28/30, p 8e-10) | +0.0111 (28/30, p 2e-7) |
| full PPO, cross-line | +0.0080 (22/30, p 1e-4) | +0.0148 (28/30, p 2e-7) | +0.0029 (20/30, p 0.07) |
| cleaner PPO, cross-line | +0.0096 (24/30, p 1e-5) | +0.0164 (27/30, p 2e-8) | +0.0033 (23/30, p 0.03) |

**What the claims become.** On K562, every RL method beats the annealing oracle by about
0.008–0.010 MRR, with tiny p-values, but it wins about three quarters of splits, not the
four fifths the bar asks for. On the first fresh set that was just enough; on the second it
was not.

The supportable statements are:

- On K562, RL beats both oracles on average and beats data valuation on almost every split.
- The amortised policy matches per-problem REINFORCE on K562: −0.0032, 8/15, p 0.41 on the
  new set.
- "Wins ≥ 12/15 splits against annealing" is not reproducible for any method.

**Result 2 (job 132041, 12 runs, 0 errors; report 132046): the clip is needed, and so is
sample reuse.** Both diagnostics fire on K562.

| K562, splits 1804–3204 | Δ report MRR | splits | p |
|---|---|---|---|
| no clip (same reuse), minus full | −0.0087 | 2/15 | 3e-4 |
| … deployed at its last iterate, minus full | −0.0229 | 0/15 | 6e-8 |
| vanilla PG 4× longer, minus vanilla PG | **+0.0196** | 14/15 | 4e-5 |
| vanilla PG 4× longer, minus full | −0.0075 | 3/15 | 0.005 |

- **Reusing samples without the clip is unstable.** The last iterate collapses (1.22×), and
  even the validation-selected checkpoint loses to the clipped policy.
- **Vanilla PG was mainly undertrained.** Four times the samples recover about 70 % of
  its gap to PPO (−0.027 → −0.0075), still with 1/8 of PPO's gradient steps.
- So the clipped multi-epoch surrogate earns its place: it is how this policy class gets
  enough updates from a fixed sample budget without diverging.
- RPE1 points the same way, more weakly: no clip −0.0031 (p 0.13); vanilla PG ×4 +0.0040
  (p 0.013).

### Pre-registration: a published RL baseline, Kool et al.'s Attention Model (written 2026-12-02, before any run)

**Why.** The published comparisons so far are data valuation, exemplar selection and
IterPert. None of them is a reinforcement-learning method. The standard published RL method
for combinatorial selection is the Attention Model (Kool, van Hoof & Welling, ICLR 2019).
`scripts/rl_am.py` implements it and lists which parts are Kool's and which are adapted:

- **Kool's:**
  - the encoder (3 × 8-head attention layers, d = 128);
  - the glimpse decoder, with tanh clipping (C = 10) and masking of chosen genes;
  - REINFORCE with the greedy-rollout baseline (paired t-test update);
  - Adam at 1e-4, the final model;
  - greedy decoding and best-of-1,280 sampling at test time.
- **Adapted:**
  - Nodes are genes. Each node's input is its signature (PCA fit on the split's visible
    genes) and its GO embedding.
  - The aux atlas is encoded too, as non-selectable tokens.
  - The context is the mean embedding of all nodes plus that of the chosen ones.
  - Training instances are the split's own peek sub-problems, at near-deployment scale.
- **Budget:** 20 epochs × 50 iterations × 16 instances, i.e. 16,000 training episodes plus
  16,000 baseline rollouts. That is more than REINFORCE's 19,200 reward evaluations.
  Best-of-1,280 sampling picks its set on the aux reward, like every per-split optimiser.

**Runs.** New splits 3304–4704 (set C), where every baseline already exists. Both lines,
seeds 0–2, one training run per (line, split, seed), yielding `am_greedy` and `am_sample`.

**Claim.** REINFORCE beats `am_sample`, the stronger of the AM's two decoders, on report MRR.
Bar, per line: per-split paired difference (seeds averaged first), two-sided p < 0.05 **and**
at least 12/15 splits won.

**Also reported:**
- `am_sample` and `am_greedy` against the annealing oracle, the data-valuation oracle,
  greedy + swap and the cross-line PPO.
- If the AM **beats** REINFORCE on a line, it is the strongest published baseline there, and
  the poster says so.

### Pre-registration: a published RL *active-learning* method, Bachman et al. 2017 (written 2026-12-02, before any run)

**Why.** The Attention Model is RL for combinatorial optimisation. The objection it leaves open:
our policy is "standard RL-based acquisition", and a published RL acquisition method might be
better. The closest one to this task is Bachman, Sordoni & Trischler, *Learning Algorithms for
Active Learning* (ICML 2017). It learns, by actor-critic, which item to query next, given what
has been queried. `scripts/rl_bachman.py` implements it and lists which parts are theirs,
which are adapted, and which the paper leaves unstated.

- **Theirs:**
  - the context-sensitive bidirectional-LSTM encoder;
  - the selection module exactly as written: controller-item features `x'' ⊙ W_b h`, six
    item-item cosine features (max/mean/min to the labelled and to the unlabelled items), a
    sigmoid gate on the controller state, a linear logit, softmax over unchosen items;
  - the layer-normalised LSTM controller, which reads [item, label] after each pick;
  - the Eq. 3 reward: dense (prediction on the still-unlabelled support items) plus terminal
    (prediction on held-out items);
  - actor-critic with GAE, Adam.
- **Adapted:**
  - Items are genes. The item input is the AM's (signature PCA + GO embedding). The label read
    is the gene's signature.
  - The visible atlas passes through the encoder as non-selectable tokens, as in the AM.
  - The predictor is GO-kNN, **fixed**. Their predictors are learned jointly; ours is the
    project's, so only the selection policy and its encoders are trained.
  - The dense reward is MRR on the unchosen candidates, paid at the 4 round boundaries rather
    than after every pick. The terminal reward is MRR on the sub-problem's hidden reward genes.
  - Training episodes are the split's own peek sub-problems, as for the AM.
- **Unstated by the paper, fixed here before any run:**
  - d = 128; Adam 1e-4; 16 episodes × 1,000 updates = 16,000 episodes (the AM's count);
  - γ = 1, λ = 0.95, no entropy bonus, advantages normalised per update;
  - the final model;
  - greedy decoding and best-of-1,280 sampling on the aux reward (the AM's two decoders).
  - Their oracle-imitation speed-up is named but not specified, so it is not used.

**Runs.** The same splits as the AM, 3304–4704 (set C), where every baseline already exists.
No setting was tuned on them: the only run before this one is a code-path smoke on split 4.
Both lines, seeds 0–2; each run yields `bachman_greedy` and `bachman_sample`.

**Claim.** REINFORCE beats `bachman_sample` on report MRR. Bar, per line: per-split paired
difference (seeds averaged first), two-sided p < 0.05 **and** at least 12/15 splits won.

**If it fails the other way** (Bachman beats REINFORCE on a line, by the same bar), then a
published RL acquisition method is the better acquisition algorithm on that line. It then
replaces REINFORCE as the method the poster presents there, credited to its authors.

**Also reported:**
- both decoders against the annealing oracle, the data-valuation oracle, greedy + swap, the
  AM and the cross-line PPO.

### Pre-registration: does a per-gene policy transfer? (written 2026-12-03, before any run)

**Why.** The poster is to present the two RL methods by *transferability*, not by update
rule. REINFORCE learns one score per gene ID and is retrained on every split. PPO scores a
gene from its GO and effect statistics and is deployed zero-shot on the other line. The claim
"the update rule does not decide transfer, the policy's input does" has one half measured:
the feature policy trained with vanilla policy gradient (`ppo_xl_reinforce`) still deploys
zero-shot, only weaker. The other half, "a per-gene policy does not transfer", is an
argument, not a measurement. A per-gene table is keyed by gene name, other splits of the same
line share genes with it, and K562 and RPE1 share 848 genes. So it can be deployed on them.

**Runs** (`scripts/table_transfer.py`, jobs 67-68):
- **Train:** `pg_tab`, seed 0, on each set-B split (1804–3204) of both lines, unchanged, with
  its learned per-gene scores saved. Each run must reproduce the existing run's chosen set.
- **Deploy** on each set-C split (3304–4704), keyed by gene name, with no training on the
  target. A gene the table never scored gets 0, the policy's starting value. The top 100
  are taken, ties broken at random, seeds 0–2.
  - `tab_xs_one`: same line, one source split (the i-th split of B for the i-th of C);
  - `tab_xs_pool`: same line, the scores averaged over all 15 set-B splits;
  - `tab_xl_one`, `tab_xl_pool`: the same from the other line, matched by gene name.
- Every set is re-scored by `opt_report.py` beside the existing set-C runs.

**Claims.** Bar for each, per line: per-split paired difference in report MRR (seeds averaged
first), two-sided p < 0.05 **and** at least 12/15 splits won.
- **C1 (across lines):** the cross-line PPO (`ppo_xl_full`) beats `tab_xl_pool`.
- **C2 (across splits):** REINFORCE trained on the target split (`pg_tab`) beats `tab_xs_one`.

**If C1 fails**, a gene-name table moves across lines as well as the feature policy does.
The poster then may not say the features are what transfer. **If C2 fails**, the per-gene
scores carry over between splits of one line, and "it does not transfer across splits" is
false.

**Also reported:**
- all four against REINFORCE on the target, greedy, and the random median;
- coverage: the share of target candidates, and of the chosen 100, that the table scored.
- `tab_xs_pool` is **flattered**. The set-B reward genes include genes that are report genes
  in set C, so its scores have seen reward on the target's held-out genes. It is an upper
  bound on within-line transfer, never evidence for it. The cross-line variants share this
  with the cross-line PPO, which trains on all of the other line's genes.

**Result (jobs 140939 / 140940; 30 tables, 360 deployed runs, 0 errors): both claims pass on
both lines.** Reconciliation: all 30 retrained source runs chose exactly the original
`pg_tab` set, and `pg_tab` / `ppo_xl_full` re-score to the poster's set-C ratios. Report MRR ÷
random median, set C, with split-level paired differences (seeds averaged, 15 splits, two-sided):

| | K562 | RPE1 |
|---|---:|---:|
| REINFORCE trained on the target split (`pg_tab`) | 1.40× | 1.58× |
| cross-line PPO, zero-shot (`ppo_xl_full`) | 1.36× | 1.50× |
| greedy, every candidate | 1.27× | 1.30× |
| table, one split of the same line (`tab_xs_one`) | 1.18× | 1.14× |
| table, one split of the other line (`tab_xl_one`) | 1.07× | 1.08× |
| table, 15 splits of the other line (`tab_xl_pool`) | 1.24× | 1.37× |
| table, 15 splits of the same line (`tab_xs_pool`, flattered) | 1.44× | 1.59× |
| **C1** `ppo_xl_full` − `tab_xl_pool` | **+0.021 (12/15, p 5e-4)** ✓ | **+0.013 (12/15, p 0.005)** ✓ |
| **C2** `pg_tab` − `tab_xs_one` | **+0.036 (14/15, p 6e-5)** ✓ | **+0.044 (15/15, p 1e-9)** ✓ |
| `pg_tab` − `tab_xs_pool` | −0.007 (6/15, p 0.12) | −0.001 (7/15, p 0.85) |

- **A trained per-gene policy does not transfer.** Moved to another split of the same line it
  falls below greedy (7/15 and 3/15 splits). Moved to the other line it is near random
  (1.07×, 1.08×). One table scores only 41% / 30% of a new split's candidates (24% / 23%
  across lines), and has no opinion on the rest.
- **Pooling 15 source tables of the other line helps but does not reach the feature policy.**
  PPO beats it on 12/15 splits on each line, which is exactly the bar. The pooled table ties
  greedy (5/15, 9/15).
- **Pooling 15 tables of the same line ties REINFORCE trained on the target**, but those
  tables were rewarded on the target's own held-out genes (see above). That says a gene's
  average usefulness within one line is stable. It is not a deployable method, because it
  needs 15 screens of the same line.
- So the split the poster draws is the policy's input, not its update rule: per-gene scores
  must be trained on the target split; the feature policy goes to a new line zero-shot. With
  `ppo_xl_reinforce` (a feature policy trained by vanilla PG still deploys zero-shot), both
  halves are now measured.

### Pre-registration: are the sets better atlases, or only better at retrieval? (written 2026-12-03, before any run)

**Why.** Every comparison so far scores a chosen set by retrieval MRR on held-out genes:
does a gene's GO-kNN prediction sit closer to its own measured effect than to the other
held-out genes' effects? The task as stated is "measure some genes, predict the rest", so a
reader expects prediction error. Every policy was trained on MRR. If the per-split policy's
sets also predict held-out effects better, they are better atlases. If not, the gain is
specific to identification.

**Metric.** For each held-out gene g, predict ĝ exactly as `Reporter` does (GO-kNN, k = 10,
from the chosen genes only). Score the **centred cosine** cos(ĝ − μ, y_g − μ). Here y_g is
g's measured effect (the cached signature `Y`), and μ is the mean effect of the split's
non-held-out genes (candidates ∪ aux). μ is one vector per split, shared by every method.
Average over held-out genes for each run. Centring is needed because effects share a large
common component: on Norman (Summary) the *average* effect alone reaches raw cosine 0.696. A
raw metric would reward a set that captures that component without predicting any gene's
specific effect. Raw cosine and MSE are reported beside it, with the mean predictor (ĝ = μ)
as a reference row.

**Runs** (`scripts/heldout_error.py`, jobs 77–78). No training: every chosen set already on
disk is re-scored, on set B (1804–3204), set C (3304–4704) and the dev splits (4/104/204,
the only splits with blind runs). Oracles (`sa_best_oracle`, `dv_best_oracle`,
`cem_best_oracle`) pick the best setting per split **on the centred cosine itself**, which
can only flatter the baseline.

**Gate (inside job 77).** Before any new number is read, the script recomputes each set's
held-out MRR. The gate then checks that every recomputed value equals what is on record:
- the per-run value in `opt/summary_s*.json` (sets B, C);
- the per-method mean in `rl_acquire/summary.json` (dev).

The tolerance is |Δ| ≤ 1e-9. Any mismatch fails the job.

**Claims.** Split-level paired difference (seeds averaged first), two-sided p < 0.05 **and**
≥ 12/15 splits won, per line:
- **E1 (set B):** the per-split policy (`pg_tab`) beats `sa_best_oracle` on centred cosine.
- **E2 (set B):** `pg_tab` beats `greedy_from_swap` on centred cosine.
- **Replication (set C):** E1 and E2 re-run unchanged.

**Also reported:**
- the transfer policy (`ppo_xl_full`) against greedy, the annealing oracle and the
  data-valuation oracle;
- `pg_tab` against `dv_best_oracle`;
- blind PPO (`ppo_blind`) against GO facility location and the published blind methods on the
  dev splits (3 splits, so descriptive only);
- across runs, the rank correlation between held-out MRR and centred cosine.

**If E1 or E2 fails**, the poster must not say the per-split policy picks better *atlases*.
It may say it picks sets that identify held-out genes better.

**Result (jobs 140966–140967, 2026-12-03). The gate passed, and E1 and E2 fail. The poster
may not say "better atlases".** Every recomputed held-out MRR equals the record: 2,490 sets
on set B and 1,640 on set C exactly, and 74 method means on dev to 6e-17. Centred cosine,
`pg_tab` minus each, per split:

| claim | set | K562 | RPE1 |
|---|---|---|---|
| E1: − annealing oracle | B | +0.0043 (12/15, p 0.12) ✗ | −0.0073 (4/15, p 0.07) ✗ |
| E1 | C | +0.0062 (11/15, p 0.03) ✗ | −0.0110 (3/15, p 0.015) ✗ |
| E2: − greedy | B | **+0.0228 (14/15, p 4e-4) ✓** | −0.0114 (3/15, p 0.02) ✗ |
| E2 | C | **+0.0298 (15/15, p 6e-7) ✓** | −0.0202 (2/15, p 0.004) ✗ |
| (reported) − data-valuation oracle | B / C | +0.022 / +0.025 (15/15) | +0.031 / +0.031 (14–15/15) |

Means on set B (C within 0.007):

| centred cosine | K562 | RPE1 |
|---|---:|---:|
| random sets, median | 0.274 | 0.164 |
| greedy | 0.300 | 0.197 |
| annealing oracle | 0.319 | 0.193 |
| **REINFORCE (`pg_tab`)** | **0.323** | 0.186 |
| transfer PPO (`ppo_xl_full`) | 0.318 | **0.132** |
| data-valuation oracle | 0.301 | 0.155 |

- **K562: the sets are better atlases too.** REINFORCE beats greedy on centred cosine on
  both fresh sets. It is ahead of annealing but not significantly. Across runs, held-out
  MRR and centred cosine agree (Spearman +0.48 on B, +0.78 on C).
- **RPE1: identification and prediction come apart.** Greedy and annealing predict held-out
  effects better than REINFORCE, which identifies them better (MRR +0.026 vs greedy, 14/15).
  The transfer PPO is worse still: its centred cosine is *below random sets* (0.132 vs 0.164)
  and its MSE is worse than the mean predictor's (0.0118 vs 0.0114). Yet its MRR is 1.47×
  random. Across runs MRR and centred cosine barely agree (Spearman +0.16 / +0.27).
- **Raw cosine is uninformative on RPE1.** The mean predictor alone reaches 0.601, against
  0.59–0.61 for every method. That is the shared component the pre-registration centred out.
- **Blind (dev, 3 splits, descriptive).** On centred cosine, blind PPO is below GO facility
  location on both lines (−0.026, −0.025). It is above IterPert, Core-Set and BALD, as on MRR.
- **Why RPE1 differs is not measured here.** One candidate: MRR rewards predictions that
  differ from each other, so a set of genes with large, distinctive effects identifies
  well but can predict a typical gene's direction worse. That is a hypothesis, not a result.
  Testing it needs per-gene diagnostics, which are saved (`per_gene_ccos` in the rows).

Outputs: `artifacts/rl_acquire/heldout_error/{rows,report,summary}_{B,C,dev}`. Redraw the
tables with `./submit.sh heldout_report`.

#### Pre-registration: the same ground truth as MRR, and where RPE1's MRR gain sits (written 2026-12-03, after the result above, before any of this runs)

The result above compared predictions with `Y` (each gene's effect over all its cells, against
the full control mean). MRR compares them with the held-out-cell queries `Q` (subsampled
pseudobulks, against half the controls). So part of the MRR / cosine disagreement may be a
change of ground truth, not of metric. These are the only two follow-ups. Both are fixed here,
and both are reported whatever they show. No further metric is added to rescue a claim.

**D1: cosine against the queries (`qcos`).** For held-out gene g, average cos(q, ĝ) over g's
queries q. This is exactly the similarity MRR ranks by (`score`'s diagonal `t`, before
rounding). The only difference from MRR is absolute versus ranked.
- Claims E1q and E2q are E1 and E2 with `qcos` in place of centred cosine. They use the same
  bar, set B is primary, and set C replicates.
- Also reported: the transfer policy, the data-valuation and CEM oracles, and blind PPO on dev.
  Oracles pick on `qcos`.

**D2: is RPE1's MRR gain concentrated in few genes?** Per held-out gene, the per-split policy
is compared with greedy (`pg_tab − greedy_from_swap`). Seeds are averaged within a split, and
genes are pooled over the 15 splits of a set. For each gene, compute Δ reciprocal rank and Δ
centred cosine. Then report:
- the share of the summed ΔRR that comes from the 10% of genes with the largest ΔRR;
- the fraction of genes whose Δ centred cosine is below 0;
- the per-gene Spearman correlation of ΔRR and Δ centred cosine.

The **trade hypothesis** holds on a line and set if both hold:
- the top-10% share is at least 0.5;
- more than half the genes lose centred cosine.

The same numbers are reported for the transfer policy against greedy.

Gate: the per-gene reciprocal ranks average exactly to each run's recorded MRR.

**Result (jobs 141064–141066, 2026-12-03). Both gates passed exactly:**
- per-gene reciprocal ranks reproduce every run's MRR (|Δ| = 0 over 4,818 sets);
- held-out MRR reproduces the record (0 on sets B and C, 6e-17 on dev).

**D1: E1q and E2q pass on both lines and both sets.** Cosine to the held-out cells,
`pg_tab` minus each, per split:

| claim | set | K562 | RPE1 |
|---|---|---|---|
| E1q: − annealing oracle | B | **+0.0047 (14/15, p 5e-4) ✓** | **+0.0021 (12/15, p 0.016) ✓** |
| E1q | C | **+0.0056 (12/15, p 7e-4) ✓** | **+0.0028 (13/15, p 0.004) ✓** |
| E2q: − greedy | B | **+0.0202 (15/15) ✓** | **+0.0158 (15/15) ✓** |
| E2q | C | **+0.0225 (15/15) ✓** | **+0.0146 (15/15) ✓** |
| (reported) − data-valuation oracle | B / C | +0.0066 (13/15) ✓ / +0.0057 (11/15) ✗ | −0.0007 (9/15) / +0.0014 (10/15) |
| (reported) − CEM oracle | B | +0.0008 (6/15) | −0.0018 (2/15): CEM ahead |

- **The transfer policy** beats greedy, annealing and data valuation on both lines on set B
  (13–15/15). On set C it holds against data valuation on RPE1 (14/15) but not on K562 (10/15).
- **Blind PPO (dev, 3 splits, descriptive)** beats IterPert, Core-Set, BALD and BADGE in 3/3
  splits on both lines. Against facility location it wins 1/3 on K562 and 3/3 on RPE1.
- **So the earlier failure was about centring.** Against the very ground truth MRR uses, the
  absolute cosine agrees with MRR's verdicts against annealing and greedy. Only centred
  cosine on RPE1 disagrees. RL's RPE1 gain is therefore real in the raw similarity MRR is
  built on, but not in the deviation from the average effect.
- **CEM stays a tie or better.** As on MRR, the sampling methods are level with each other.

**D2: the trade hypothesis is not supported for the per-split policy.** Per held-out gene,
reference minus greedy, pooled over 15 splits:

| reference | line | set | genes losing centred cosine | Spearman(ΔRR, Δccos) | trade? |
|---|---|---|---:|---:|---|
| per-split | K562 | B / C | 0.47 / 0.44 | +0.49 / +0.45 | no / no |
| per-split | RPE1 | B / C | 0.48 / 0.48 | +0.38 / +0.37 | no / no |
| transfer | K562 | B / C | 0.49 / 0.47 | +0.45 / +0.47 | no / no |
| transfer | RPE1 | B / C | 0.50 / 0.51 | +0.26 / +0.25 | yes (barely) / yes (barely) |

- **The top-10% criterion did not discriminate.** ΔRR is negative for many genes, so the top
  decile's sum is 1.6–2.8× the *net* gain. The pre-registered "≥ 0.5" therefore holds
  trivially everywhere. That is reported as written, not redefined. The verdict rests on the
  other criterion, and it fails: fewer than half the genes lose centred cosine.
- **Per gene, identification and prediction move together** (Spearman +0.25 to +0.49). A gene
  RL makes more identifiable is, on average, also better predicted. The RPE1 centred-cosine
  deficit is not a per-gene trade against the MRR gain. Its cause remains unmeasured.

Figures: `poster_fig2_{qcos,cos}`, `poster_fig5_{qcos,cos}` (job 79, `./submit.sh heldout_figs`).

#### Pre-registration: optimise the centred objective, then score on centred cosine (written 2026-12-07, before any of it runs)

The 2026-12-03 sets were all chosen to maximise MRR ranked by **raw** cosine, then scored on
centred cosine. On RPE1 the raw similarity is dominated by the shared component (mean
predictor raw cosine 0.601), so the reward may simply not see the part centred cosine scores.
This is a new optimisation target, not a re-scoring: every method gets the same new reward.

**Change.** Every reward and report ranks by cos(q − μ, p − μ) instead of cos(q, p)
(`rl_acquire.py`, `PJ_RLA_CCOS=1`). μ is the same vector as the centred-cosine metric's: the
mean signature of the split's non-held-out genes (candidates ∪ aux), one per split. Because
the GO-kNN prediction is a convex combination, p − μ = Σ w_c (Y_c − μ), so the code shifts Y
and Q by −μ and nothing else changes. The predictor, budget, splits, seeds, schedules and
iteration counts are those of the set-B/C runs (`pg_tab`, `sa`, `sa_cold`, `sa_hot`,
`greedy_swap`, which also yields `greedy_from_swap`). Sets B and C, both lines, 3 seeds:
900 runs. Results go to `artifacts/rl_acquire_ccos/`; no raw-objective file is touched.

**Gates (job 80, exit 1 on failure).** G1: each new set's held-out centred MRR, recomputed
from the raw cache by an independent path, equals the run's own record (|Δ| ≤ 1e-9). G2: the
raw-objective sets' MRR reproduces `opt/summary_s*.json`. G3: every centred cosine also in
`rows2_<set>.jsonl` (the raw sets, the 100 random sets) is reproduced exactly.

**Claims.** Same bar as E1/E2: split-level paired difference (seeds averaged first),
two-sided p < 0.05 **and** ≥ 12/15 splits, per line. Set B primary, set C replicates.
- **E1c:** `pg_tab` beats the annealing oracle (best of 3 schedules per split, picked on
  centred cosine), both trained on the centred objective, on centred cosine.
- **E2c:** `pg_tab` beats `greedy_from_swap`, both trained on the centred objective, on
  centred cosine.

**Also reported:** the same comparisons on held-out centred MRR (the objective itself);
centred-objective minus raw-objective for `pg_tab`, greedy and the annealing oracle on
centred cosine (does the reward change move the metric?); centred-objective `pg_tab` against
the raw-objective greedy and annealing.

**If E1c/E2c fail on RPE1**, the RPE1 centred-cosine deficit is not a reward mismatch, and the
poster keeps the 2026-12-03 wording. No further objective is tried to rescue it.

`./submit.sh ccosobj` (training array + job 80); `./submit.sh ccosobj_score` redoes the scoring.


---

## Case studies: the gap and the improvement, gene by gene

**Added 2026-11-18.** The sections above report aggregates. These four figures follow named
genes through the same measurements, drawn in journal format: 7-inch width, serif type,
panel letters, captions below. Vector PDFs sit beside the PNGs in [figures/](figures/).
Each figure is redrawn from `artifacts/story/` alone, and each case is chosen by a rule fixed
in code, not by eye.

![The gap, one gene at a time](figures/fig18_gap_crowd.png)

> **Figure 18 | The unseen-gene gap, one gene at a time (Replogle K562).** A held-out
> target (pseudo-bulk of 32 cells) is scored against all 1,092 candidate genes twice. Top
> row of each panel: the candidates' measured signatures, built from the other half of
> the cells. Bottom row: their GO-kNN predictions, each the GO-Jaccard-weighted mean of
> its 10 most GO-similar other genes (leave-one-out). Grey dots are candidates (vertical
> jitter only); the red dot is the true gene, labelled with its rank. **a–c**, the genes
> at the 25th, 50th and 75th percentile of predicted rank, among the 371 genes the
> measurement ranks first. cos(prediction, measured) is the cosine between a gene's
> predicted signature and its own measured signature.

The measurement ranks 34% of genes first. Among those, the predicted rank is
**10 / 57 / 300** at the 25th / 50th / 75th percentile (RPE1: 16 / 183 / 707). The
predictions are not wrong in direction (cosine 0.26–0.51 to the truth for the three genes
shown). They crowd together, so the target cannot pick its own out. Leave-one-out with
every other gene measured gives 3.0% top-1, kinder than gap 0's 5-fold 0.8%, and the
picture is the same.

![Where the RL gain lands](figures/fig19_rescue_flow.png)

> **Figure 19 | Where REINFORCE's gain lands, gene by gene.** Each line is one held-out
> report gene on GAPS part 4's split (budget 100 of 437). It joins the gene's rank among
> all report genes under a typical random atlas (median over the report table's 100
> random draws) to its rank under REINFORCE's atlas (median over 3 seeds). Red: rank
> improved at least 2×. Blue: worsened at least 2×. Grey: within 2×. Black: *ATP6V0C*,
> dissected in Fig. 20. Named genes are the largest rescues. The counts on the rank-1
> line are genes ranked first under each atlas. **a**, K562 (182 report genes).
> **b**, RPE1 (257).

Genes ranked first go from **4 to 16 on K562** and **0 to 23 on RPE1**. More genes rise
≥2× than fall ≥2×: 52 vs 13 of 182, and 92 vs 24 of 257. The losses are real and drawn.
The per-gene numbers reproduce the report table's random median and REINFORCE MRRs to
4×10⁻⁸.

![One rescue dissected](figures/fig20_rescue_anatomy.png)

> **Figure 20 | One rescue dissected: *ATP6V0C* (K562).** *ATP6V0C* is never measured:
> its signature is predicted from the 10 GO-closest genes in the atlas. **a, b**, those
> neighbours in a typical random atlas (the draw whose rank for *ATP6V0C* is the median of
> 100) and in REINFORCE's atlas (the seed with the median rank). Radial distance is
> 1 − GO Jaccard *J* (dashed rings at *J* = 0.25 and 0.50). Marker area and spoke width
> are proportional to the neighbour's kNN weight. Colour is the cosine between the
> neighbour's measured signature and *ATP6V0C*'s. Panel titles give *ATP6V0C*'s rank among
> the 182 report genes and the cosine between its prediction and its measured signature.
> **c**, *ATP6V0C*'s 36 most-changed readout genes: measured, and as predicted from each
> atlas. Each row is scaled to its own maximum |Δ|.

*ATP6V0C* has the largest rank gain among genes REINFORCE ranks first. In the random
atlas its neighbours are a mix of ribosomal, ESCRT and other housekeeping genes, none with
GO overlap above 0.18. REINFORCE's atlas contains **ATP6V1B2**, another V-ATPase subunit:
GO overlap 0.44, 29% of the kNN weight, and a signature that matches *ATP6V0C*'s (cosine
0.66). The prediction's cosine to the truth rises from 0.40 to 0.55 and the rank from #20
to #1. REINFORCE chose *ATP6V1B2* in all 3 seeds, and the static GO facility-location
floor did not choose it. *ATP6V1B2*'s own `coherence` is middling (53rd percentile of
candidates), so this is not PPO's coherence rule at work. It is the reward being optimised
directly: *ATP6V1B2* is worth measuring because of report genes like *ATP6V0C*.

![One greedy decision](figures/fig21_greedy_noise.png)

> **Figure 21 | Greedy's scored gain barely predicts held-out gain (K562).** Greedy
> acquisition: the reward is retrieval MRR on all visible aux genes, every candidate is
> scored, seed 0. **a**, the decision whose correlation is the median (choosing the 75th
> gene). For each of the 363 available candidates: its MRR gain on the genes greedy is
> scored on, against its gain on the held-out report genes. **b**, that correlation at
> each of greedy's 99 decisions (red dot: panel a). **c**, where each of greedy's 99
> actual picks ranked among the available candidates by held-out gain, in deciles. A pick
> that carried no information would be uniform (dashed line).

Greedy's pick at that decision, *SFSWAP*, ranks #203 of 363 on held-out gain. Over all 99
decisions only 12 picks land in the held-out top decile, against about 10 for a random
pick. The median *r* is 0.16 on K562 and 0.11 on RPE1, in line with the *r* = 0.17
reported above. Greedy's atlas still helps held-out genes overall: its picks' cumulative
held-out gain equals the scored gain (0.185 vs 0.186 MRR), because almost any added gene
helps. What it cannot do is tell the better candidates from the rest.

**A check that did not become a figure.** The planned fifth case was "the blind regime is
capped because `coherence`, PPO peek's strongest feature, is invisible before measuring".
It is not invisible. A ridge on features available before measurement (GO degree and
centrality, facility gain, and the agreement, signal and GO mass of the gene's measured
neighbourhood) predicts it at **R² 0.65 on K562 and 0.50 on RPE1**. Spearman with
neighbourhood agreement alone is 0.79 / 0.74. And GO facility location already picks
coherent genes nearly as well as REINFORCE: median coherence 0.40 vs 0.44 on K562, and
0.55 vs 0.55 on RPE1. Whatever caps the blind regime, it is not that coherence cannot be
seen.

Reproduce with `./submit.sh story` (CPU: data ~11 min, figures ~1 min) and redraw with
`./submit.sh storyfigs`.

---

## Gap 1 — The reward oracle is the bottleneck, not the generator

![Inverse-design ladder](figures/fig8_inverse_ladder.png)

Three scorers on one identical task — given a target cell state, rank 230 candidate
perturbations — so the rungs subtract.

- **Ceiling** — rank by the Δ-signature *measured* from labelled cells. Not a usable
  designer, but it bounds what any method could extract from a target state.
- **Oracle** — rank by the Δ-signature GEARS *predicts*. Every oracle-driven method is
  capped by this rung: PDGrapher's inverse map, LabCompass's MAP/Langevin/guidance, and
  any RL policy whose reward is this oracle.
- **Non-conditional** — the average perturbation effect, ignoring which perturbation.

| Cells pooled | Ceiling | GEARS oracle | Gap | Kept | Median rank |
|---:|---:|---:|---:|---:|---|
| 1 | 25.4% | 4.2% | 21.2 pts | 16.6% | 6 → 36 |
| 8 | 59.9% | 8.6% | 51.3 pts | 14.3% | 1 → 15 |
| 32 | 73.9% | 11.4% | 62.5 pts | 15.4% | 1 → 12 |
| **128** | **86.6%** | **8.3%** | **78.3 pts** | **9.6%** | **1 → 13** |

**Read the shape, not the heights** (the y-axis is log, which flatters the oracle). The
ceiling keeps climbing as cells are pooled; the oracle flattens near 10%. More data raises
what is achievable and does nothing for GEARS, because the limit is its prediction error,
not noise in the target.

On fidelity, the oracle does not beat the predictor that ignores perturbation identity:

| Quantity | Value |
|---|---:|
| median cos(GEARS Δ, measured Δ) | 0.691 |
| median cos(average effect, measured Δ) | **0.696** |
| conditions where GEARS wins | **44.8%** |
| median cos(GEARS Δ, average effect) | 0.768 |

Its predictions sit closer to the global average than to the truth.

![Oracle case studies](figures/fig11_oracle_cases.png)

Named cases, each panel labelled with *why* it was chosen so you can see they aren't
cherry-picked. Ask of each: does blue track green, or orange? In the **median case
`S1PR2`** the average effect scores **0.62 against GEARS's 0.60**. In `TSC22D1` the
measured activation of the target is ≈1.0 while GEARS predicts ≈0.05, missing the CRISPRa
target's own induction.

![Retrieval case studies](figures/fig12_retrieval_cases.png)

Ranking is close to noise. For target `CNN1+UBASH3A` the top score is **0.853** and the
correct answer **0.848** — five ranks inside 0.005. `CNN1+UBASH3A` is also GEARS's top
pick for an unrelated target (`IGDCC3+ZBTB25`): it funnels different queries toward the
same few combinations, which is what predicting the average looks like in practice.

---

## Gap 2 — Retrieval success is barcode-reading, not design

![Trivial rule](figures/fig9_trivial_rule.png)

Where the perturbed gene's own |Δ| ranks among all measured genes. Direction-agnostic on
purpose: Norman is CRISPRa (target goes *up*), the others CRISPRi/cutting (target goes
*down*).

| Dataset | Rank 1 | Top 10 | Top 100 | Median rank | Target unmeasured | Direction |
|---|---:|---:|---:|---:|---:|---|
| norman | 18.0% | 54.8% | 84.8% | **8** / 5,045 | 0% | up (CRISPRa) |
| replogle_k562_essential | 39.2% | 61.6% | 80.0% | **3** / 5,000 | 62% | down |
| adamson | 15.1% | 37.2% | 64.0% | 34 / 5,060 | 0% | down |
| replogle_rpe1_essential | 12.3% | 23.4% | 43.5% | 151 / 5,000 | 58% | down |
| **dixit** | 0.0% | 0.0% | **5.3%** | **1,493** / 5,012 | 0% | mixed |

**Retrievability tracks fingerprint strength, and Dixit proves it by exception.** Dixit
leaves no fingerprint — it is CRISPR *cutting*, so the transcript often survives — and it
is the one dataset where retrieval fails (25.8% top-1 over just 19 candidates, median rank
never below 3).

> **The direction correction mattered.** Ranking only by most-downregulated inverted the
> conclusion for Norman, whose CRISPRa targets go *up*: it read rank 5,029 of 5,045 from
> the bottom, which is rank 8 from the top. The first version of this analysis had Norman
> as the *least* barcode-like dataset when it is the most.

![Barcode case studies](figures/fig10_barcode_cases.png)

One named perturbation per dataset, each the case closest to that dataset's *median* rank.
`DLX2` (Norman) is pink near the top going up; `DNTTIP2` (Replogle K562) is the single
largest down bar; `CREB1` (Dixit) has no pink bar at all — rank 1,493, buried.

**Why it matters:** a design task specifies its target by a desired *phenotype*, which
carries no knocked-down-gene fingerprint. The published identification numbers, good or
bad, do not transfer. The relevant baseline for this project is Gap 1's oracle rung, not
the ceiling.

---

## Gap 3 — The target must be a population, not a single cell

![Identifiability](figures/fig2_identifiability.png)

The proposal says "user-specified target cell state" without saying how many cells define
it. That unstated choice is worth more than every published model-vs-model gain combined.

| Dataset | K | 1 cell | Best pooled |
|---|---:|---:|---:|
| norman (canonical) | 236 | 37.7% | **94.8%** |
| adamson | 86 | 33.7% | **94.5%** |
| replogle_rpe1_essential | 1,533 | 11.4% | 81.0% |
| replogle_k562_essential | 1,086 | 12.9% | 72.8% |
| dixit | 19 | 11.6% | 25.8% |

Parameter-free nearest-centroid, no training. Median rank on Replogle RPE1: **90 at one
cell, 1 at 32**.

The cause is single-cell SNR (`fig3`, left panel): the ratio of mean shift to mean
per-cell residual norm has median 0.22–0.35 and sits below 1.0 for every condition in all
five datasets. Below 1 is *expected* in ~5,000 dimensions and means a single cell's
deviation is noise-dominated — not that the perturbation has no effect. Pooling recovers it.

**Two consequences.** Fix the target to a pseudo-bulk of ≥32 cells and say so. And this
baseline costs nothing to run, so it belongs in every results table: an RL method landing
under 94.8% on Norman has no result.

---

## Gap 4 — No published learned method beats a statistical test

![Published gap](figures/fig7_published_gap.png)

The cross-method check, run because one paper's weak numbers could be that paper's
artifact. They are not. From [CDN (Wu et al., ICML 2025)](https://arxiv.org/abs/2410.03380)
Table 1, five Perturb-seq datasets, normalized rank where **0.5 is chance**:

| Method | Range | Kind |
|---|---:|---|
| Linear | 0.45 – 0.51 | deep-learning baseline |
| MLP | 0.45 – 0.53 | deep-learning baseline |
| GenePt | **0.31** – 0.52 | deep-learning baseline |
| GEARS | 0.45 – 0.56 | our proposed oracle |
| PDGrapher | 0.48 – 0.54 | published inverse SOTA |
| *chance* | *0.50* | — |
| **Wilcoxon + BH** | **0.79 – 0.89** | a statistical test |
| CDN | 0.92 – 0.98 | shortlisted, non-trivial subset |

GenePt (0.31) and PDGrapher (0.39 unseen cell line) fall *below* chance. The authors state
it directly: *"no other deep learning method exceeds simple statistical tests."*

CDN's own 0.92–0.98 needs its conditions attached: it ranks inside a ≤1,000-gene shortlist
that already contains the answer, reports **no top-1 accuracy anywhere on real data**, and
excludes the majority of perturbations as "trivial" (the target simply *is* the most-changed
gene). On that trivial subset CDN scores 0.99 and every deep-learning baseline is still
0.40–0.60.

PDGrapher's own extended-data figure agrees on bulk LINCS. Its genetic panels plot **nine
methods together** and the axis ceilings bound all of them: accurately predicted samples
**0–1.5%**, nDCG **0–0.12**, recall@1/@10/@100 within **0–0.14**, over ~10,716 candidate
genes. The caption concedes scGen — not PDGrapher — leads on nDCG, and that PDGrapher
recovers targets "at comparable rates". The one absolute pair given is **1.37% vs 0.28%**
on Ovary-ES2.

STATE corroborates on the forward side: on genetic data it *"matched the performance of
the perturbation mean baseline"*, and a linear model beat it on DE overlap by 20%.

---

## Gap 5 — The design space is too small for the proposed machinery

![Action space](figures/fig1_action_space.png)

| Source | Perturbable genes |
|---|---:|
| PDGrapher evaluation (BioGRID PPI nodes) | **10,716** |
| replogle_rpe1_essential | 1,543 |
| replogle_k562_essential | 1,092 |
| **norman** | **105** (→ 152 single + 131 combo) |
| adamson | 86 |
| dixit | 19 |

Against ~20,000 protein-coding genes. Norman's 131 combinations cover **2.4%** of the
5,460 possible pairs from its 105 genes. The 7×–500× mismatch between what a model is
*scored* over and what it has *labels* for is a large part of why recall@1 is under 1%.

At this scale the problem is a contextual bandit, where a softmax policy gradient — or
simply scoring every arm through the oracle — beats post-training a flow model. **Either
commit to k-gene subsets over the full genome, where enumeration is impossible and a
generator is justified, or accept this is a bandit and use the simple method.** The middle
ground is the one place the proposed machinery has no advantage.

---

## Gap 6 — Cycle consistency cannot separate right from nearly-right

![Effect and confusability](figures/fig3_effect_and_confusability.png)

Median cosine between a perturbation's Δ-signature and that of its **nearest other**
perturbation (middle panel, read where each line crosses 50%):

| adamson | dixit | norman | replogle_rpe1 | replogle_k562 |
|---:|---:|---:|---:|---:|
| 0.91 | 0.93 | 0.85 | 0.74 | 0.58 |

For a typical perturbation some *different* perturbation produces a near-identical
signature, so reproducing the target does not prove you found the cause. `fig12` shows the
same thing from the other side: top five candidates separated by 0.005.

**PDGrapher ablates this exact mechanism and reports against it.** `PDGrapher-Super`
"achieves the highest performance in predicting correct perturbagens", while the shipped
`PDGrapher-SuperCycle` has "slightly lower performance in pinpointing targets". Adding the
cycle term *traded away* target accuracy. (Their ablation was chemical-only.)

If the term is kept: whiten or decorrelate the signature space first, or score only on each
condition's own DE-gene subset, and report cycle consistency as a **rank** against all
candidates rather than an absolute distance.

The right panel carries a separate warning: stronger perturbations move more genes, so a
sparsity reward fights biology rather than selecting for cleanliness.

---

## Gap 7 — Most of the large action spaces are invisible to the oracle

Right panel of [`fig1_action_space.png`](figures/fig1_action_space.png). Fraction of
perturbed genes that are themselves measured:

| norman | adamson | dixit | replogle_k562 | replogle_rpe1 |
|---:|---:|---:|---:|---:|
| 100% | 100% | 100% | **38%** | **42%** |

The first three read 100% only because GEARS filtered them to measured genes — and they
are the small ones. On the only two datasets with an action space above ~100 genes, the
oracle cannot report the expression of the gene you perturbed for most actions. An
on-target-knockdown or cycle-consistency reward is not merely weak there, it is
**unmeasurable**.

Note the collision with Gap 2: Replogle K562 has the strongest fingerprint of any dataset
(median rank 3 of 5,000) and simultaneously the weakest coverage (38%). The signal that
makes retrieval easy is unavailable across most of its action space.

---

## Novelty re-scoping

LabCompass's code was released **2026-10-28**, after the proposal was written. Reading it
narrows the claim. In `code/LabCompass/src/labcompass/`:

- `inverse/loss_guidance.py` → `LossGuidedFlow` steers a pretrained flow toward
  `loss_fn(x1) + c·Σ reg_fn(x1)`. That is penalties from biological restraints, already
  weighted and composable.
- `inverse/kkt.py` + `inverse/implicit_dual_opt.py` → `KKTConditions`,
  `ImpliciDualGuidedFlow` implement **inequality constraints `g_i(x1) ≤ 0`** with Lagrange
  multipliers by least squares. Hard constraints arguably fit biological restraints better
  than reward weights — "stay under k perturbed genes", "avoid this pathway" are
  constraints, not preferences, and KKT needs no weight tuning.
- `models/inverse.py` → `InverseModel(inverse_method=...)` takes `"map"`, `"langevin"` and
  **`"neural"`**. The last predicts perturbation covariates directly, so "replacing search
  with learning" already ships.

Guidance and KKT both differentiate the objective w.r.t. the generated variable. What is
genuinely left, and worth claiming precisely:

1. **Non-differentiable, black-box rewards** — a selectivity score that is a rank statistic
   over oracle output, sparsity as an L0 count, pathway avoidance as set membership, or any
   call to a non-differentiable simulator. RL needs only a scalar. *The proposal does not
   currently claim this, and it is the strongest claim available.*
2. **Discrete action spaces** — gene sets are discrete; continuous guidance needs a
   relaxation, a discrete policy does not.
3. **Reward composition at training time** rather than per-target re-tuning of weights.

That reframing fixes the headline experiment: **our RL policy vs LabCompass guidance on a
differentiable reward** (the control, should be comparable) **and on a reward that is not**
(where only RL can run).

Two related points. PDGrapher is not a drop-in baseline for this framing — its genetic task
is disease→treated across 10 cell lines with one target phenotype per line, so it cannot be
asked for an arbitrary target state. And three 2026 works occupy adjacent ground, all
uncited because they postdate the proposal: **PertMind** (arXiv 2608.16419, RL on
perturbation data via an LLM), a **NeurIPS 2026** paper on compositional perturbation
planning with a generative structural causal world model, and **U-Pert** (bioRxiv
2026.06.30.735555, inverse design for target gene programs, no public code found).

---

## Recommendations

In priority order; the first gates the rest.

1. **Measure the oracle held-out before designing any reward.** Run
   `jobs/22_retrain_oracle.sbatch` (retrains GEARS under `split='simulation'`, re-probes on
   held-out conditions). Every number here is from a checkpoint trained on all of Norman,
   so the regime RL will actually explore is unmeasured. If the held-out margin over the
   non-conditional baseline is thin, switch the oracle to STATE (already cloned) first.
2. **Fix the target to a pseudo-bulk of ≥32 cells** and state it. Report the
   nearest-centroid baseline in every results table as the floor.
3. **Read ceiling − oracle before committing to the RL plan.** If it remains most of the
   headroom, this project should be about the oracle, not the generator — a publishable
   finding in its own right, not a failure.
4. **Pick a side on the action space**: k-gene subsets over the full genome, or accept this
   is a bandit.
5. **Re-scope the novelty** to non-differentiable reward and discrete actions; make the
   LabCompass comparison the headline experiment.
6. **Treat cycle consistency as a design constraint, not a given.**
7. **Drop Dixit.** Norman for combinations, Replogle RPE1 for action-space scale, Adamson
   as the easy-case sanity check.

One framing note: honest absolute numbers on this task will be small, and the field's
published numbers are small too. The write-up needs a well-chosen metric and relative gains
against a stated floor, or correct work will read as failure.

---

## Caveats

- Every GEARS number is from `gears_misc_umi_no_test`, trained with `split='no_test'` on
  **all** Norman perturbations. Train-set numbers, an optimistic bound.
- PDGrapher's genetic axis ceilings were read from tick labels of its extended-data vector
  PDF. Tick labels are text, bar heights are paths — so those bound the plotted bars rather
  than being them.
- **STATE has no inverse task in its preprint**, only two forward tasks. An earlier draft
  of this review claimed otherwise from an unverified search summary; withdrawn. The Cell
  version is paywalled.
- CDN's Table 1 was transcribed, not reproduced by us. Its normalized-rank metric is not
  comparable to our top-1 accuracies.
- `fig6_oracle_quality` (DE-gene Pearson probe) has not completed; it needs one clean solo
  GPU run.

### Evaluation traps found the hard way

- **Raw Pearson is inflated.** Correlating predicted against measured *expression* rather
  than deltas reads ~0.99 for any predictor, including one that predicts no change — with
  ~5,000 genes sharing one baseline profile you are mostly measuring that both vectors
  describe a human cell. This is frequently the number reported.
- **Duplicate condition encodings.** Norman lists the same single-gene perturbation as both
  `X+ctrl` and `ctrl+X`; **47 of 283** conditions are twins. Scoring them separately
  inflates K and marks a correct answer wrong when the model picks the twin. Correcting it
  moved Norman's ceiling 71.7% → 86.6% and widened the headline gap 62 → 78 points. All
  numbers here are post-correction.
- **Ensembl vs gene name.** `uns['top_non_dropout_de_20']` stores Ensembl IDs while
  `adata.var` carries both `gene_id` and `gene_name`. Matching the wrong one empties every
  DE set and the probe still reports `status: ok` with zero rows.
- **Two units of top-1.** Every table in this file counts top-1 *per query*: a query is a
  hit if its own gene ranks first. Averaging a gene's queries first and counting the gene
  only if that mean rank is 1 -- *per gene*, the unit of the paired tests and the coverage
  strata -- weights genes instead of queries and usually comes out lower, by up to 9.3
  points on the same row (the oracle combiner is 44.4% per query and 35.3% per gene on
  K562); not always, since a gene with few queries counts as much as one with many. An unlabelled per-gene column once read as a
  contradiction of this file; it was the same measurement, and all 14 shared rows
  reconcile exactly per query. Label the unit on every top-1.
- **Tie-aware ranks are not bit-reproducible across processes.** The metric rounds scores
  to 6 decimals and ranks ties at their midpoint, so a last-bit float difference between
  two runs can create or break a tie. A recompute disagreed with a saved artifact on one
  gene of 1,092 (CCT3, per-gene rank 6.25 saved vs 6.0 live): one of its queries scores
  0.22 float32 ulp past a rounding bin from CCT6A, a subunit of the same chaperonin
  complex. Not the code (every dependency predates the artifact), not the thread count (an
  8-thread rerun on the same node reproduces the live value). Reconcile per-gene ranks with
  a tie-boundary tolerance and aggregates exactly; `scripts/repr_recon_check.py` measures
  whether a mismatch is this.
- **A number lifted from a run whose artefacts were later overwritten is not a result.**
  "Standardising the similarity costs the combiner about a fifth" came from a run that a
  bug fix overwrote. Re-measured as its own saved ablation it is 24% on K562 and 42% on
  RPE1 -- the first figure understated RPE1 by half.

See [README.md](README.md) for the download inventory, job list and cluster gotchas.
