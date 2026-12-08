#!/usr/bin/env bash
# Submitter for the 10703_pj baseline-acquisition + gap-analysis pipeline.
# It ONLY calls sbatch. It does no work of its own.
#
# Config travels as ONE timestamped env file passed as a POSITIONAL ARGUMENT.
# We never use `sbatch --export`: any explicit export list makes sbatch set
# SLURM_GET_USER_ENV=1, slurmd fails to rebuild the login env on the compute
# node, and the job is requeued+held, stranding every dependent on Dependency.
#
# Usage:
#   ./submit.sh                      # full DAG
#   ./submit.sh fetch                # downloads + env build only
#   ./submit.sh analyze              # profile + figures only (data already there)
#   ./submit.sh figures              # redraw figures from existing artifacts
#   ./submit.sh gen                  # generalization headroom (unseen gene/combo/context) + figures
#   ./submit.sh rl                   # is the unseen-gene gap RL-shaped? objective + acquisition headroom
#   ./submit.sh genfigs              # redraw only the generalization figures
#   ./submit.sh rlacq                # RL on the acquisition gap: cache, baselines, training array, report
#   ./submit.sh rlacq_train          # same, reusing the cache; rlacq_report redraws the report only
#   ./submit.sh rlacq_runs           # training array + report only (baselines already there)
#   PJ_RLA_SMOKE=1 ./submit.sh rlacq_smoke   # training array only, 3 iterations: code-path check
#   ./submit.sh related              # published methods on the RL task: fetch, priors, array, report
#   ./submit.sh related_runs         # same, reusing the fetched code/kernels and aligned priors
#   ./submit.sh related_fetch        # fetch + prior alignment only
#   PJ_REL_SMOKE=1 ./submit.sh related_smoke  # array only, 300 reward evaluations, separate output dir
#   ./submit.sh story                # gap/improvement case studies: data (CPU) -> fig18-fig21
#   ./submit.sh storyfigs            # redraw fig18-fig21 from artifacts/story/ only (cheap)
#   ./submit.sh paperfigs            # re-render fig13/15/16/17 in the fig18-21 journal style (cheap)
#   ./submit.sh posterfigs           # poster figures at printed size + poster_numbers.json (cheap)
#   ./submit.sh tabxfer              # does a per-gene policy transfer? train tables (set B) -> deploy on set C + opt report
#                                    (PJ_TX_AFTER=<jobid> also waits for that job, e.g. a running opt report)
#   ./submit.sh posterpdf            # compile poster/poster.tex + preview png (cheap)
#   ./submit.sh heldout              # held-out prediction error of every saved set + cosine panels (jobs 77-79, CPU)
#   ./submit.sh heldout_report       # redo only the tests/tables from the saved rows
#   ./submit.sh ccosobj              # optimise on centred-cosine MRR (sets B, C), then score on centred cosine (job 80)
#   ./submit.sh ccosobj_score        # redo only the scoring/report of that experiment
#   ./submit.sh poster               # posterfigs, then posterpdf
#   ./submit.sh repr                 # the whole representation-anatomy chain: probe -> pred -> sel -> {curve, calib, gram} -> figs
#   ./submit.sh reprprobe            # why the unseen-gene predictor fails: class ceiling / GO ordering / geometry
#   ./submit.sh reprpred             # swap the predictor's gene representation: priors vs GO vs learned
#   ./submit.sh reprsel              # ranking neighbours vs combining them: knn average vs ridge vs MMR
#   ./submit.sh reprcurve            # how good must a representation be? similarity quality -> retrieval
#   ./submit.sh reprfigs             # fig22 + paired significance tests, from saved artifacts (cheap)
#   ./submit.sh reprcalib            # calibration ablation: oracle similarity raw vs standardised
#   ./submit.sh reprgram             # estimate the combiner's inner-product input b instead of plugging it in
#   ./submit.sh recon                # bisect a reconciliation failure: two code paths + the artifact on disk
#     then: python3 scripts/repr_splice.py   # regenerate GAPS.md's repr block from the artifacts (login node, no compute)
#   ./submit.sh sim                  # sim-to-real acquisition: RL trained in the other cell line -> baselines + runs -> report
#   ./submit.sh sim_train            # same, baselines already there (runs + report)
#   PJ_RLA_SMOKE=1 PJ_RLA_SPLITS=4 PJ_RLA_SEEDS=0 ./submit.sh sim_smoke   # runs only, 3 iterations
#   ./submit.sh sim_runs             # training array only (no report)
#   ./submit.sh sim_report           # redraw the sim table from saved runs (cheap)
#   ./submit.sh src                  # extra simulator sources (genome-wide K562, 10 LINCS lines) -> caches + probe
#   PJ_SIM_SOURCE=k562gw PJ_RLA_DATASETS=replogle_rpe1_essential ./submit.sh sim   # sim-to-real with that source -> rl_acquire/sim__k562gw/
#   ./submit.sh sim_readout          # readout gene names behind the caches, verified (needed by the _timp simulator)
#   ./submit.sh search_probe         # closed-loop blind phenotype search: is feedback worth anything? (headroom probe)
#   PJ_SR_NVIS=25 PJ_SR_ITERS=120 PJ_RLA_SEEDS='0 1' ./submit.sh search_fast   # probe + runs + report in ONE debug job (fast reading)
#   ./submit.sh search_report        # search tables from saved probe rows + runs (cheap)
#   ./submit.sh search_train         # PPO acquisition policy for that search (PJ_SR_NVIS=50 = cold-start pilot)
#   FETCH_PDG_CHEMICAL=1 ./submit.sh # also pull the 37 GB chemical tarball
set -euo pipefail

PJ_HOME="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PJ_SCRATCH="${PJ_SCRATCH:-/zfsauton/scratch/yixiz/10703_pj}"
STAGE="${1:-all}"

mkdir -p "$PJ_SCRATCH/envfiles" "$PJ_SCRATCH/logs"

# Scrub SLURM_* from our own environment: if submit.sh is run from inside an
# allocation, inherited SLURM_* vars confuse the child job's accounting.
for v in $(env | sed -n 's/^\(SLURM_[A-Z_]*\)=.*/\1/p'); do unset "$v" || true; done

STAMP="$(date +%Y%m%d_%H%M%S)"
ENVFILE="$PJ_SCRATCH/envfiles/env_${STAMP}_$$.sh"   # PID: two submissions in one second must not share a file

cat > "$ENVFILE" <<EOF
# generated by submit.sh at $(date -Is) on $(hostname) -- do not edit
export PJ_HOME='$PJ_HOME'
export PJ_SCRATCH='$PJ_SCRATCH'
export PJ_RUN_STAMP='$STAMP'
export FETCH_PDG_CHEMICAL='${FETCH_PDG_CHEMICAL:-0}'
export PJ_PY_TORCH='${PJ_PY_TORCH:-/zfsauton/scratch/yixiz/envs/pertrl/bin/python}'
export PJ_RL_PARTS='${PJ_RL_PARTS:-}'
export PJ_RL_RANDOM_ONLY='${PJ_RL_RANDOM_ONLY:-}'
EOF
# RL-acquisition knobs: write ONLY the ones set here, so env/common.sh stays the
# single source of their defaults (an empty export would override a default).
for v in PJ_REPR_KNN PJ_RLA_DATASETS PJ_RLA_SPLITS PJ_RLA_METHODS PJ_RLA_SEEDS PJ_RLA_PER_TASK PJ_RLA_MAXPAR \
         PJ_RLA_SMOKE PJ_RLA_FORCE PJ_RLA_CCOS PJ_RLA_DEPLOY_SPLITS PJ_RLA_PPO_ITERS PJ_RLA_PPO_UNIV PJ_RLA_PPO_GROUP \
         PJ_RLA_PPO_EPOCHS PJ_RLA_PPO_LR PJ_RLA_PPO_ENT PJ_RLA_NVAL PJ_RLA_VAL_EVERY \
         PJ_RLA_PG_ITERS PJ_RLA_CRITIC_UNIV PJ_RLA_CRITIC_EPOCHS \
         PJ_REL_METHODS PJ_REL_SEEDS PJ_REL_PER_TASK PJ_REL_MAXPAR PJ_REL_NEVAL PJ_REL_SMOKE PJ_REL_FORCE \
         PJ_STORY_FORCE PJ_SIM_METHODS PJ_SIM_POPS PJ_SIM_PER_TASK PJ_SIM_MAXPAR PJ_SIM_FORCE \
         PJ_SIM_REPORT_SPLITS PJ_SIM_REPORT_TAG PJ_SIM_SOURCE PJ_SRC_FORCE \
         PJ_XF_METHODS PJ_XF_PER_TASK PJ_XF_MAXPAR PJ_XF_FORCE PJ_XF_SOURCE PJ_XF_REPORT_SPLITS PJ_XF_REPORT_TAG \
         PJ_TX_SRC_SPLITS PJ_TX_TGT_SPLITS PJ_TX_SEEDS PJ_TX_FORCE \
         PJ_SR_SPLITS PJ_SR_METHODS PJ_SR_ROUNDS PJ_SR_ITERS PJ_SR_ETA PJ_SR_NVIS PJ_SR_PER_TASK PJ_SR_MAXPAR PJ_SR_FORCE PJ_SR_HIT PJ_SR_REPORT_SPLITS PJ_SR_SKIP_PROBE; do
  if [ -n "${!v:-}" ]; then printf "export %s='%s'\n" "$v" "${!v}" >> "$ENVFILE"; fi
done

echo "env file : $ENVFILE"
cat "$ENVFILE" | sed 's/^/           /'
echo ""

J="$PJ_HOME/jobs"
sub() { # sub <script> [dep-spec]
  local script="$1"; shift
  local dep=("$@")
  local cmd=(sbatch --parsable)
  [ ${#dep[@]} -gt 0 ] && cmd+=("${dep[@]}")
  cmd+=("$script" "$ENVFILE")
  echo "+ ${cmd[*]}" >&2
  "${cmd[@]}"
}

declare -A ID

if [ "$STAGE" = "all" ] || [ "$STAGE" = "fetch" ]; then
  # Independent siblings -> queue concurrently.
  ID[code]=$(sub "$J/10_fetch_code.sbatch")
  ID[gears]=$(sub "$J/11_fetch_gears_data.sbatch")
  ID[pdg]=$(sub "$J/12_fetch_pdgrapher_data.sbatch")
  ID[env]=$(sub "$J/13_build_torch_env.sbatch")
  echo ""
  printf '  %-10s %s\n' code "${ID[code]}" gears "${ID[gears]}" pdg "${ID[pdg]}" env "${ID[env]}"
fi

if [ "$STAGE" = "all" ]; then
  # Profiling needs the GEARS h5ads (afterok) and benefits from PDGrapher splits
  # (afterany: a PDGrapher failure must not block the perturb-seq profiling).
  ID[profile]=$(sub "$J/20_profile.sbatch" \
      "--dependency=afterok:${ID[gears]},afterany:${ID[pdg]}:${ID[code]}")
  # Oracle probe needs data + env; both afterany, the job gates internally.
  ID[oracle]=$(sub "$J/21_oracle_probe.sbatch" \
      "--dependency=afterany:${ID[gears]}:${ID[env]}")
  # Figures read artifacts only; afterany so partial results still get drawn.
  ID[figs]=$(sub "$J/30_figures.sbatch" \
      "--dependency=afterany:${ID[profile]}:${ID[oracle]}")
  echo ""
  printf '  %-10s %s\n' profile "${ID[profile]}" oracle "${ID[oracle]}" figures "${ID[figs]}"
fi

if [ "$STAGE" = "analyze" ]; then
  ID[profile]=$(sub "$J/20_profile.sbatch")
  ID[oracle]=$(sub "$J/21_oracle_probe.sbatch")
  ID[figs]=$(sub "$J/30_figures.sbatch" \
      "--dependency=afterany:${ID[profile]}:${ID[oracle]}")
  printf '  %-10s %s\n' profile "${ID[profile]}" oracle "${ID[oracle]}" figures "${ID[figs]}"
fi

if [ "$STAGE" = "gen" ]; then
  # Headroom along the unseen-gene / unseen-combo / unseen-context axes, then
  # its figures. afterany: the figure job gates on the artifact itself.
  ID[gen]=$(sub "$J/25_generalization.sbatch")
  ID[genfig]=$(sub "$J/33_generalization_figures.sbatch" "--dependency=afterany:${ID[gen]}")
  printf '  %-10s %s\n' gen "${ID[gen]}" genfig "${ID[genfig]}"
fi

if [ "$STAGE" = "rl" ]; then
  # Is the unseen-gene gap RL-shaped? objective headroom + acquisition headroom.
  ID[rl]=$(sub "$J/26_rl_headroom.sbatch")
  printf '  %-10s %s\n' rl "${ID[rl]}"
fi

# Grid sizes for the RL-acquisition arrays, read from the SAME defaults and
# overrides the jobs will see (env/common.sh, then this submission's env file).
rla_grid() {  # rla_grid train|base -> "<n_tasks> <maxpar>"
  ( set +u
    # shellcheck disable=SC1091
    . "$PJ_HOME/env/common.sh"
    # shellcheck disable=SC1090
    . "$ENVFILE"
    nd=$(wc -w <<<"$PJ_RLA_DATASETS"); ns=$(wc -w <<<"$PJ_RLA_SPLITS")
    nm=$(wc -w <<<"$PJ_RLA_METHODS"); nz=$(wc -w <<<"$PJ_RLA_SEEDS")
    # one array task runs PJ_RLA_PER_TASK grid entries (array tasks count against the QOS submit limit)
    n=$((nd * ns * nm * nz)); per=$PJ_RLA_PER_TASK
    if [ "$1" = train ]; then echo "$(((n + per - 1) / per)) $PJ_RLA_MAXPAR"; else echo "$((nd * ns)) 0"; fi )
}

if [ "$STAGE" = "rlcache" ]; then
  # cache + reproduction check only
  ID[rlcache]=$(sub "$J/40_rl_cache.sbatch")
  printf '  %-10s %s\n' rlcache "${ID[rlcache]}"
fi

if [ "$STAGE" = "rlacq" ] || [ "$STAGE" = "rlacq_train" ] || [ "$STAGE" = "rlacq_runs" ]; then
  # RL on the acquisition gap. rlacq builds the cache first; rlacq_train reuses it;
  # rlacq_runs submits only training + report (baselines already done or running).
  # Baselines and training are siblings (both only need the cache); the report
  # reads whatever finished (afterany) and says what is missing.
  read -r NT MAXPAR < <(rla_grid train)
  read -r NB _ < <(rla_grid base)
  DEP=()
  if [ "$STAGE" = "rlacq" ]; then
    ID[rlcache]=$(sub "$J/40_rl_cache.sbatch")
    DEP=("--dependency=afterok:${ID[rlcache]}")
  fi
  AFTER=""
  if [ "$STAGE" != "rlacq_runs" ]; then
    ID[rlbase]=$(sub "$J/41_rl_baselines.sbatch" ${DEP[@]+"${DEP[@]}"} "--array=0-$((NB - 1))")
    AFTER=":${ID[rlbase]}"
  fi
  ID[rltrain]=$(sub "$J/42_rl_train.sbatch" ${DEP[@]+"${DEP[@]}"} "--array=0-$((NT - 1))%${MAXPAR}")
  ID[rlreport]=$(sub "$J/43_rl_report.sbatch" "--dependency=afterany${AFTER}:${ID[rltrain]}")
  printf '  %-10s %s\n' rlcache "${ID[rlcache]:-<reused>}" rlbase "${ID[rlbase]:-<not submitted>}" \
    rltrain "${ID[rltrain]} (${NT} tasks, ${MAXPAR} at a time)" rlreport "${ID[rlreport]}"
fi

if [ "$STAGE" = "rlacq_base" ]; then
  # Baselines array only. Needed on its own because PJ_RLA_FORCE is read by BOTH the
  # baselines and the training job, so re-running the baselines to add a strategy
  # must not also redo every finished RL run. The baselines are deterministic (fixed
  # seeds), so a forced re-run reproduces the existing rows and adds the new ones.
  read -r NB _ < <(rla_grid base)
  ID[rlbase]=$(sub "$J/41_rl_baselines.sbatch" "--array=0-$((NB - 1))")
  printf '  %-10s %s\n' rlbase "${ID[rlbase]} (${NB} tasks)"
fi

if [ "$STAGE" = "rlacq_smoke" ]; then
  # Training array only, no report: a cheap end-to-end check of the RL code paths
  # (and, since PJ_RLA_SMOKE shrinks only the ITERATION COUNT and not the
  # sub-problems, a measurement of per-iteration cost at real scale, which is how
  # the real run's --time is sized). Results land in artifacts/rl_acquire_smoke/.
  read -r NT MAXPAR < <(rla_grid train)
  ID[rltrain]=$(sub "$J/42_rl_train.sbatch" "--array=0-$((NT - 1))%${MAXPAR}")
  printf '  %-10s %s\n' rltrain "${ID[rltrain]} (${NT} tasks, ${MAXPAR} at a time)"
fi

# Related work on the RL acquisition task (scripts/related_work.py). Array size from the
# same defaults + overrides the job sees, like rla_grid.
rel_grid() {  # -> "<n_tasks> <maxpar>"
  ( set +u
    # shellcheck disable=SC1091
    . "$PJ_HOME/env/common.sh"
    # shellcheck disable=SC1090
    . "$ENVFILE"
    n=$(( $(wc -w <<<"$PJ_RLA_DATASETS") * $(wc -w <<<"$PJ_RLA_SPLITS") \
        * $(wc -w <<<"$PJ_REL_METHODS") * $(wc -w <<<"$PJ_REL_SEEDS") ))
    echo "$(((n + PJ_REL_PER_TASK - 1) / PJ_REL_PER_TASK)) $PJ_REL_MAXPAR" )
}

if [ "$STAGE" = "related" ] || [ "$STAGE" = "related_runs" ] || [ "$STAGE" = "related_smoke" ]; then
  # related:       fetch code + IterPert kernels -> align priors -> run array -> report
  # related_runs:  run array -> report (fetch and priors already there)
  # related_smoke: run array only, PJ_REL_SMOKE=1 recommended (300 reward evaluations,
  #                results to artifacts/rl_acquire/related_smoke/, never read by the report)
  # The report runs afterany so it prints partial results and lists failed runs.
  read -r NT MAXPAR < <(rel_grid)
  DEP=()
  if [ "$STAGE" = "related" ]; then
    ID[relfetch]=$(sub "$J/14_fetch_related.sbatch")
    ID[relprep]=$(sub "$J/44_related_prep.sbatch" "--dependency=afterok:${ID[relfetch]}")
    DEP=("--dependency=afterok:${ID[relprep]}")
  fi
  ID[relrun]=$(sub "$J/45_related_run.sbatch" ${DEP[@]+"${DEP[@]}"} "--array=0-$((NT - 1))%${MAXPAR}")
  if [ "$STAGE" != "related_smoke" ]; then
    ID[rlreport]=$(sub "$J/43_rl_report.sbatch" "--dependency=afterany:${ID[relrun]}")
  fi
  printf '  %-10s %s\n' relfetch "${ID[relfetch]:-<reused>}" relprep "${ID[relprep]:-<reused>}" \
    relrun "${ID[relrun]} (${NT} tasks, ${MAXPAR} at a time)" rlreport "${ID[rlreport]:-<not submitted>}"
fi

if [ "$STAGE" = "related_fetch" ]; then
  # fetch + prior alignment only
  ID[relfetch]=$(sub "$J/14_fetch_related.sbatch")
  ID[relprep]=$(sub "$J/44_related_prep.sbatch" "--dependency=afterok:${ID[relfetch]}")
  printf '  %-10s %s\n' relfetch "${ID[relfetch]}" relprep "${ID[relprep]}"
fi

if [ "$STAGE" = "rlacq_report" ]; then
  ID[rlreport]=$(sub "$J/43_rl_report.sbatch")
  printf '  %-10s %s\n' rlreport "${ID[rlreport]}"
fi

if [ "$STAGE" = "story" ]; then
  # Case-study data (per-gene ranks, neighbourhoods, greedy's per-step gains), then the
  # figures. afterany: the figure job gates on the npz itself and says what is missing.
  ID[storydata]=$(sub "$J/46_story_data.sbatch")
  ID[storyfigs]=$(sub "$J/47_story_figs.sbatch" "--dependency=afterany:${ID[storydata]}")
  printf '  %-10s %s\n' storydata "${ID[storydata]}" storyfigs "${ID[storyfigs]}"
fi

if [ "$STAGE" = "storyfigs" ]; then
  ID[storyfigs]=$(sub "$J/47_story_figs.sbatch")
  printf '  %-10s %s\n' storyfigs "${ID[storyfigs]}"
fi

if [ "$STAGE" = "paperfigs" ]; then
  # Re-render fig13/fig15/fig16/fig17 in the journal style of fig18-fig21, from
  # saved artifacts only (so every figure in a write-up looks the same). Cheap.
  ID[paperfigs]=$(sub "$J/48_paper_figs.sbatch")
  printf '  %-10s %s\n' paperfigs "${ID[paperfigs]}"
fi

if [ "$STAGE" = "posterfigs" ]; then
  # Poster figures drawn at printed size, and every number the poster quotes, from the
  # fresh-split opt reports (1804-3204, 3304-4704) only. Cheap.
  ID[posterfigs]=$(sub "$J/49_poster_figs.sbatch")
  printf '  %-10s %s\n' posterfigs "${ID[posterfigs]}"
fi

if [ "$STAGE" = "posterpdf" ]; then
  ID[posterpdf]=$(sub "$J/50_poster_pdf.sbatch")
  printf '  %-10s %s\n' posterpdf "${ID[posterpdf]}"
fi

if [ "$STAGE" = "poster" ]; then
  # Redraw the poster figures, copy them into poster/figures, then compile the poster.
  ID[posterfigs]=$(sub "$J/49_poster_figs.sbatch")
  ID[posterpdf]=$(sub "$J/50_poster_pdf.sbatch" "--dependency=afterok:${ID[posterfigs]}")
  printf '  %-10s %s\n' posterfigs "${ID[posterfigs]}" posterpdf "${ID[posterpdf]}"
fi

if [ "$STAGE" = "tabxfer" ]; then
  # Per-gene REINFORCE tables trained on set B, deployed by gene name on set C (same line and
  # other line), then the set-C opt report. afterany: the deploy job gates on every table.
  # array size from the SAME defaults and overrides the jobs will see (as rla_grid does)
  NS=$( ( set +u; . "$PJ_HOME/env/common.sh" >/dev/null; . "$ENVFILE"; echo $(( 2 * $(wc -w <<<"$PJ_TX_SRC_SPLITS") )) ) )
  ID[tabtrain]=$(sub "$J/67_tab_train.sbatch" "--array=0-$((NS - 1))%10")
  ID[tabdeploy]=$(sub "$J/68_tab_deploy.sbatch" "--dependency=afterany:${ID[tabtrain]}${PJ_TX_AFTER:+:$PJ_TX_AFTER}")
  printf '  %-10s %s\n' tabtrain "${ID[tabtrain]} (${NS} tasks)" tabdeploy "${ID[tabdeploy]}"
fi

if [ "$STAGE" = "repr" ]; then
  # The whole representation-anatomy chain, in order. Each stage gates on the artifact
  # the previous one writes and exits 0 if it is missing, so a failure reports the gap
  # rather than stranding its dependents.
  ID[reprprobe]=$(sub "$J/50_repr_probe.sbatch")
  ID[reprpred]=$(sub "$J/51_repr_predict.sbatch" "--dependency=afterok:${ID[reprprobe]}")
  ID[reprsel]=$(sub "$J/52_repr_select.sbatch" "--dependency=afterok:${ID[reprpred]}")
  ID[reprcurve]=$(sub "$J/53_repr_curve.sbatch" "--dependency=afterok:${ID[reprsel]}")
  ID[reprcalib]=$(sub "$J/55_repr_calib.sbatch")
  # repr_gram reconciles against repr_select's saved per-gene ranks, so it follows reprsel
  ID[reprgram]=$(sub "$J/56_repr_gram.sbatch" "--dependency=afterok:${ID[reprsel]}")
  ID[reprfigs]=$(sub "$J/54_repr_figs.sbatch" "--dependency=afterany:${ID[reprcurve]}:${ID[reprcalib]}")
  printf '  %-10s %s\n' reprprobe "${ID[reprprobe]}" reprpred "${ID[reprpred]}" \
         reprsel "${ID[reprsel]}" reprcurve "${ID[reprcurve]}" reprcalib "${ID[reprcalib]}" \
         reprgram "${ID[reprgram]}" reprfigs "${ID[reprfigs]}"
fi

if [ "$STAGE" = "reprprobe" ]; then
  # Failure anatomy of the unseen-gene predictor: predictor-class ceiling vs GO's
  # ordering vs scoring geometry. Reads the RL cache + the GEARS h5ad only. CPU.
  ID[reprprobe]=$(sub "$J/50_repr_probe.sbatch")
  printf '  %-10s %s\n' reprprobe "${ID[reprprobe]}"
fi

if [ "$STAGE" = "reprpred" ]; then
  # Swap the unseen-gene predictor's similarity: GO Jaccard vs IterPert's released
  # multimodal priors vs a learned out-of-fold combination, against the ceilings.
  ID[reprpred]=$(sub "$J/51_repr_predict.sbatch")
  printf '  %-10s %s\n' reprpred "${ID[reprpred]}"
fi

if [ "$STAGE" = "reprsel" ]; then
  # Ranking the neighbours vs combining them: {GO, learned priors, oracle} x
  # {knn average, ridge over the atlas Gram, MMR}, hyper-parameters chosen out of fold.
  ID[reprsel]=$(sub "$J/52_repr_select.sbatch")
  printf '  %-10s %s\n' reprsel "${ID[reprsel]}"
fi

if [ "$STAGE" = "reprcurve" ]; then
  # Similarity quality -> retrieval transfer function, so "get a better representation"
  # becomes a number a future representation can be measured against.
  ID[reprcurve]=$(sub "$J/53_repr_curve.sbatch")
  printf '  %-10s %s\n' reprcurve "${ID[reprcurve]}"
fi

if [ "$STAGE" = "reprcalib" ]; then
  # Calibration ablation: oracle similarity raw vs standardised, so the cost of an
  # uncalibrated similarity to the ridge combiner is reproducible from saved data.
  ID[reprcalib]=$(sub "$J/55_repr_calib.sbatch")
  printf '  %-10s %s\n' reprcalib "${ID[reprcalib]}"
fi

if [ "$STAGE" = "reprgram" ]; then
  # Estimate the combiner's inner-product input b instead of plugging in a similarity.
  # Needs repr_select's result on disk: its two kNN rows are the reconciliation point.
  ID[reprgram]=$(sub "$J/56_repr_gram.sbatch")
  printf '  %-10s %s\n' reprgram "${ID[reprgram]}"
fi

if [ "$STAGE" = "recon" ]; then
  # Bisect a reconciliation failure: build a retrieval row two ways in one process and
  # compare every intermediate, then both against the artifact on disk. PJ_RECON_DS picks
  # the dataset. Diagnostic only, writes nothing.
  ID[recon]=$(sub "$J/57_recon_check.sbatch")
  printf '  %-10s %s\n' recon "${ID[recon]}"
fi

if [ "$STAGE" = "reprfigs" ]; then
  # fig22 + paired significance tests, from artifacts/repr_*/ only (cheap, redrawable).
  ID[reprfigs]=$(sub "$J/54_repr_figs.sbatch")
  printf '  %-10s %s\n' reprfigs "${ID[reprfigs]}"
fi

# Sim-to-real acquisition (scripts/rl_sim.py). Array size from the same defaults +
# overrides the jobs see, like rla_grid.
sim_grid() {  # sim_grid train|base -> "<n_tasks> <maxpar>"
  ( set +u
    # shellcheck disable=SC1091
    . "$PJ_HOME/env/common.sh"
    # shellcheck disable=SC1090
    . "$ENVFILE"
    nd=$(wc -w <<<"$PJ_RLA_DATASETS"); ns=$(wc -w <<<"$PJ_RLA_SPLITS")
    nm=$(wc -w <<<"$PJ_SIM_METHODS"); nz=$(wc -w <<<"$PJ_RLA_SEEDS"); np_=$(wc -w <<<"$PJ_SIM_POPS")
    n=$((nd * ns * nm * nz)); per=$PJ_SIM_PER_TASK
    if [ "$1" = train ]; then echo "$(((n + per - 1) / per)) $PJ_SIM_MAXPAR"; else echo "$((nd * ns * np_)) 0"; fi )
}

if [ "$STAGE" = "sim" ] || [ "$STAGE" = "sim_train" ] || [ "$STAGE" = "sim_smoke" ] || [ "$STAGE" = "sim_runs" ]; then
  # sim:       baselines array + training array (siblings) -> report (afterany)
  # sim_train: training array -> report (baselines already on disk)
  # sim_smoke: training array only; with PJ_RLA_SMOKE=1 it writes to rl_acquire/sim_smoke/
  # sim_runs:  training array only (submit the report yourself, e.g. after a running baselines array)
  read -r NT MAXPAR < <(sim_grid train)
  read -r NB _ < <(sim_grid base)
  AFTER=""
  if [ "$STAGE" = "sim" ]; then
    ID[simbase]=$(sub "$J/60_sim_base.sbatch" "--array=0-$((NB - 1))")
    AFTER=":${ID[simbase]}"
  fi
  ID[simtrain]=$(sub "$J/61_sim_train.sbatch" "--array=0-$((NT - 1))%${MAXPAR}")
  if [ "$STAGE" != "sim_smoke" ] && [ "$STAGE" != "sim_runs" ]; then
    ID[simreport]=$(sub "$J/62_sim_report.sbatch" "--dependency=afterany${AFTER}:${ID[simtrain]}")
  fi
  printf '  %-10s %s\n' simbase "${ID[simbase]:-<not submitted>}" \
    simtrain "${ID[simtrain]} (${NT} tasks, ${MAXPAR} at a time)" simreport "${ID[simreport]:-<not submitted>}"
fi

if [ "$STAGE" = "sim_base" ]; then
  read -r NB _ < <(sim_grid base)
  ID[simbase]=$(sub "$J/60_sim_base.sbatch" "--array=0-$((NB - 1))")
  printf '  %-10s %s\n' simbase "${ID[simbase]} (${NB} tasks)"
fi

if [ "$STAGE" = "sim_readout" ]; then
  # readout gene names behind the caches' columns, verified against the cache (for the
  # imputed-signature simulator, which puts one line's signature beside the other's)
  ID[readout]=$(sub "$J/63_sim_readout.sbatch")
  printf '  %-10s %s\n' readout "${ID[readout]}"
fi

if [ "$STAGE" = "src" ]; then
  # extra sim-to-real sources: genome-wide K562 + 10 LINCS lines -> caches + feasibility probe
  ID[srcbuild]=$(sub "$J/64_src_build.sbatch")
  ID[srcasm]=$(sub "$J/65_src_assemble.sbatch" "--dependency=afterany:${ID[srcbuild]}")
  printf '  %-10s %s\n' srcbuild "${ID[srcbuild]} (11 tasks)" srcasm "${ID[srcasm]}"
fi

if [ "$STAGE" = "sim_report" ]; then
  ID[simreport]=$(sub "$J/62_sim_report.sbatch")
  printf '  %-10s %s\n' simreport "${ID[simreport]}"
fi

# Cross-line features (scripts/rl_xfeat.py): probe (floors, feature transfer, zero-shot
# peek policies) and the training array are independent siblings.
xf_grid() {  # -> "<n_train_tasks> <maxpar> <n_probe>"
  ( set +u
    # shellcheck disable=SC1091
    . "$PJ_HOME/env/common.sh"
    # shellcheck disable=SC1090
    . "$ENVFILE"
    nd=$(wc -w <<<"$PJ_RLA_DATASETS"); ns=$(wc -w <<<"$PJ_RLA_SPLITS")
    nm=$(wc -w <<<"$PJ_XF_METHODS"); nz=$(wc -w <<<"$PJ_RLA_SEEDS")
    n=$((nd * ns * nm * nz)); per=$PJ_XF_PER_TASK
    echo "$(((n + per - 1) / per)) $PJ_XF_MAXPAR $((nd * ns))" )
}
if [ "$STAGE" = "xf" ] || [ "$STAGE" = "xf_probe" ] || [ "$STAGE" = "xf_runs" ]; then
  read -r NT MAXPAR NP < <(xf_grid)
  if [ "$STAGE" != "xf_runs" ]; then ID[xfprobe]=$(sub "$J/70_xf_probe.sbatch" "--array=0-$((NP - 1))"); fi
  if [ "$STAGE" != "xf_probe" ]; then ID[xftrain]=$(sub "$J/71_xf_train.sbatch" "--array=0-$((NT - 1))%${MAXPAR}"); fi
  printf '  %-10s %s\n' xfprobe "${ID[xfprobe]:-<not submitted>} (${NP} tasks)" xftrain "${ID[xftrain]:-<not submitted>} (${NT} tasks)"
fi

if [ "$STAGE" = "xf_report" ]; then
  ID[xfreport]=$(sub "$J/72_xf_report.sbatch")
  printf '  %-10s %s\n' xfreport "${ID[xfreport]}"
fi

# Closed-loop phenotype search (scripts/rl_search.py): headroom probe, one task per (dataset, split).
if [ "$STAGE" = "search_probe" ]; then
  NP=$( ( set +u; . "$PJ_HOME/env/common.sh"; . "$ENVFILE"; echo $(( $(wc -w <<<"$PJ_RLA_DATASETS") * $(wc -w <<<"$PJ_SR_SPLITS") )) ) )
  ID[srprobe]=$(sub "$J/73_search_probe.sbatch" "--array=0-$((NP - 1))")
  printf '  %-10s %s\n' srprobe "${ID[srprobe]} (${NP} tasks)"
fi
if [ "$STAGE" = "search_fast" ]; then
  ID[srfast]=$(sub "$J/76_search_fast.sbatch")
  printf '  %-10s %s\n' srfast "${ID[srfast]}"
fi
if [ "$STAGE" = "search_report" ]; then
  ID[srreport]=$(sub "$J/75_search_report.sbatch")
  printf '  %-10s %s\n' srreport "${ID[srreport]}"
fi
if [ "$STAGE" = "search_train" ]; then
  read -r NT MAXPAR < <( ( set +u; . "$PJ_HOME/env/common.sh"; . "$ENVFILE"
    n=$(( $(wc -w <<<"$PJ_RLA_DATASETS") * $(wc -w <<<"$PJ_SR_SPLITS") * $(wc -w <<<"$PJ_SR_METHODS") * $(wc -w <<<"$PJ_RLA_SEEDS") ))
    echo "$(( (n + PJ_SR_PER_TASK - 1) / PJ_SR_PER_TASK )) $PJ_SR_MAXPAR" ) )
  ID[srtrain]=$(sub "$J/74_search_train.sbatch" "--array=0-$((NT - 1))%${MAXPAR}")
  printf '  %-10s %s\n' srtrain "${ID[srtrain]} (${NT} tasks)"
fi

if [ "$STAGE" = "genfigs" ]; then
  ID[genfig]=$(sub "$J/33_generalization_figures.sbatch")
  printf '  %-10s %s\n' genfig "${ID[genfig]}"
fi

# Held-out prediction error of every saved chosen set (scripts/heldout_error.py; GAPS.md 2026-12-03).
if [ "$STAGE" = "ccosobj" ] || [ "$STAGE" = "ccosobj_score" ]; then
  # Centred-cosine objective (GAPS.md pre-registration 2026-12-07): the per-split optimisers of
  # the set-B/C comparison re-run with every reward ranking by centred cosine (PJ_RLA_CCOS=1,
  # results to artifacts/rl_acquire_ccos/), then scored on centred cosine (job 80, CPU).
  # The grid is fixed here so the env file records it; ccosobj_score redoes only the scoring.
  # 24 runs per task (1 thread each): 900 runs = 38 array tasks, under qos_cpu's 50-job limit.
  cat >> "$ENVFILE" <<EOV
export PJ_RLA_CCOS='1'
export PJ_RLA_METHODS='pg_tab sa sa_cold sa_hot greedy_swap'
export PJ_RLA_SPLITS='1804 1904 2004 2104 2204 2304 2404 2504 2604 2704 2804 2904 3004 3104 3204 3304 3404 3504 3604 3704 3804 3904 4004 4104 4204 4304 4404 4504 4604 4704'
export PJ_RLA_SEEDS='0 1 2'
export PJ_RLA_PER_TASK='24'
EOV
  if [ "$STAGE" = "ccosobj" ]; then
    read -r NT MAXPAR < <(rla_grid train)
    ID[ccostrain]=$(sub "$J/42_rl_train.sbatch" "--array=0-$((NT - 1))%${MAXPAR}")
    PJ_CCOS_AFTER_B="${ID[ccostrain]}"; PJ_CCOS_AFTER_C="${ID[ccostrain]}"
    printf '  %-10s %s\n' ccostrain "${ID[ccostrain]} (${NT} tasks)"
  fi
  # Sets B and C are scored and drawn separately, so set B (primary) is ready first. Each score
  # job waits for its set's runs to be visible on NFS. PJ_CCOS_AFTER_{B,C}: dependency job ids
  # (colon-separated, array tasks as <id>_<task>) for ccosobj_score on a running training array.
  for t in B C; do
    dv="PJ_CCOS_AFTER_$t"; dep=()
    [ -n "${!dv:-}" ] && dep=("--dependency=afterany:${!dv}")
    ID[ccosscore$t]=$(sbatch --parsable ${dep[@]+"${dep[@]}"} "$J/80_ccos_score.sbatch" "$ENVFILE" "PJ_CCOS_SET=$t")
    echo "+ sbatch --parsable ${dep[*]:-} $J/80_ccos_score.sbatch $ENVFILE PJ_CCOS_SET=$t" >&2
    ID[ccosfigs$t]=$(sbatch --parsable "--dependency=afterok:${ID[ccosscore$t]}" "$J/81_ccos_figs.sbatch" "$ENVFILE" "PJ_CCOS_SET=$t")
    echo "+ sbatch --parsable --dependency=afterok:${ID[ccosscore$t]} $J/81_ccos_figs.sbatch $ENVFILE PJ_CCOS_SET=$t" >&2
    printf '  %-10s %s\n' "score $t" "${ID[ccosscore$t]}" "figs $t" "${ID[ccosfigs$t]}"
  done
fi

if [ "$STAGE" = "heldout" ]; then
  ID[hescore]=$(sub "$J/77_he_score.sbatch")
  ID[hereport]=$(sub "$J/78_he_report.sbatch" "--dependency=afterok:${ID[hescore]}")
  ID[hefigs]=$(sub "$J/79_he_figs.sbatch" "--dependency=afterok:${ID[hereport]}")
  printf '  %-10s %s\n' hescore "${ID[hescore]}" hereport "${ID[hereport]}" hefigs "${ID[hefigs]}"
fi
if [ "$STAGE" = "heldout_figs" ]; then
  ID[hefigs]=$(sub "$J/79_he_figs.sbatch")
  printf '  %-10s %s\n' hefigs "${ID[hefigs]}"
fi
if [ "$STAGE" = "heldout_report" ]; then
  ID[hereport]=$(sub "$J/78_he_report.sbatch")
  printf '  %-10s %s\n' hereport "${ID[hereport]}"
fi

if [ "$STAGE" = "figures" ]; then
  ID[figs]=$(sub "$J/30_figures.sbatch")
  printf '  %-10s %s\n' figures "${ID[figs]}"
fi

echo ""
echo "logs: $PJ_SCRATCH/logs/"
echo "watch: squeue -u \$USER -o '%.8i %.9P %.16j %.8T %.10M %R'"
