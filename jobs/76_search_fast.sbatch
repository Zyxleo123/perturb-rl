#!/usr/bin/env bash
#SBATCH --job-name=pj_srfast
#SBATCH --partition=debug
#SBATCH --cpus-per-task=32
#SBATCH --mem=80G
#SBATCH --time=02:00:00
#SBATCH --output=/zfsauton/scratch/yixiz/10703_pj/logs/%x_%j.out
#SBATCH --error=/zfsauton/scratch/yixiz/10703_pj/logs/%x_%j.out

# FAST READING of closed-loop blind search in one job (debug: 32 CPUs/user, 2 jobs, 2 h max;
# the cpu partition was fully allocated on 2026-12-02). Runs, one thread each, in parallel:
# every probe task of the grid (rl_search.py probe) and every training run
# (rl_search_train.py train), then the report. Same scripts, same outputs as jobs 73-75,
# so anything finished here is reused (resumable) by the full grid later.
set -euo pipefail

PREAMBLE="${SLURM_SUBMIT_DIR:-/zfsauton2/home/yixiz/10703_pj}/env/common.sh"
[ -f "$PREAMBLE" ] || PREAMBLE=/zfsauton2/home/yixiz/10703_pj/env/common.sh
# shellcheck disable=SC1090
. "$PREAMBLE"
pj_consume_args "$@"
pj_banner
pj_mkdirs
NP=$(( $(wc -w <<<"$PJ_RLA_DATASETS") * $(wc -w <<<"$PJ_SR_SPLITS") ))
NT=$(( NP * $(wc -w <<<"$PJ_SR_METHODS") * $(wc -w <<<"$PJ_RLA_SEEDS") ))
echo "request  : debug cpu x32, 80G, 2h; ${NP} probe tasks + ${NT} training runs, 1 thread each; nvis=${PJ_SR_NVIS:-all} rounds=${PJ_SR_ROUNDS} iters=${PJ_SR_ITERS:-default} methods=${PJ_SR_METHODS} seeds=${PJ_RLA_SEEDS}"
CK="$PJ_ARTIFACTS/rl_acquire/cache_check.json"
[ -s "$CK" ] || pj_gate_fail "missing $CK (did jobs/40_rl_cache.sbatch run?)"
[ -x "$PJ_PY_TORCH" ] || pj_gate_fail "RL python not executable: $PJ_PY_TORCH"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

pids=()
[ "${PJ_SR_SKIP_PROBE:-}" = 1 ] && { echo "PJ_SR_SKIP_PROBE=1: probe rows already on disk, not re-run"; NP=0; }
for i in $(seq 0 $((NP - 1))); do
  ( "$PJ_PY_TORCH" -I "$PJ_HOME/scripts/rl_search.py" probe --cache-dir "$PJ_ARTIFACTS/rl_acquire" \
      --out-dir "$PJ_ARTIFACTS" --task-index "$i" 2>&1 | sed -u "s/^/[p${i}] /" ) &
  pids+=($!)
done
for i in $(seq 0 $((NT - 1))); do
  ( "$PJ_PY_TORCH" -I "$PJ_HOME/scripts/rl_search_train.py" train --cache-dir "$PJ_ARTIFACTS/rl_acquire" \
      --out-dir "$PJ_ARTIFACTS" --task-index "$i" --threads 1 2>&1 | sed -u "s/^/[t${i}] /" ) &
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
echo "=== runs finished (rc=$rc) ==="
for M in recall30 closure; do
  "$PJ_PY_ANALYSIS" -I "$PJ_HOME/scripts/search_report.py" --art "$PJ_ARTIFACTS/rl_search" \
    --splits "$PJ_SR_SPLITS" --metric "$M" || rc=1
done
echo "=== DONE (rc=$rc) ==="
exit "$rc"
