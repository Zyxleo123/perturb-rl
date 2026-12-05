#!/usr/bin/env bash
#SBATCH --job-name=pj_srprobe
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=/zfsauton/scratch/yixiz/10703_pj/logs/%x_%A_%a.out
#SBATCH --error=/zfsauton/scratch/yixiz/10703_pj/logs/%x_%A_%a.out

# Closed-loop phenotype search, blind (scripts/rl_search.py probe), one array task per
# (dataset, split): random, static/adaptive GO-kNN, GP-UCB grid. Is feedback worth anything,
# and how strong is the best tuned non-RL baseline? Exits 1 if the kNN reconciliation fails.
set -euo pipefail

PREAMBLE="${SLURM_SUBMIT_DIR:-/zfsauton2/home/yixiz/10703_pj}/env/common.sh"
[ -f "$PREAMBLE" ] || PREAMBLE=/zfsauton2/home/yixiz/10703_pj/env/common.sh
# shellcheck disable=SC1090
. "$PREAMBLE"
pj_consume_args "$@"
pj_banner
pj_mkdirs
echo "request  : cpu x4, 24G, 2h, array task ${SLURM_ARRAY_TASK_ID:-<none>}, splits=${PJ_SR_SPLITS}"
CK="$PJ_ARTIFACTS/rl_acquire/cache_check.json"
[ -s "$CK" ] || pj_gate_fail "missing $CK (did jobs/40_rl_cache.sbatch run?)"
[ -x "$PJ_PY_TORCH" ] || pj_gate_fail "RL python not executable: $PJ_PY_TORCH"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
"$PJ_PY_TORCH" -I "$PJ_HOME/scripts/rl_search.py" probe \
  --cache-dir "$PJ_ARTIFACTS/rl_acquire" --out-dir "$PJ_ARTIFACTS" \
  --task-index "${SLURM_ARRAY_TASK_ID:?not an array task}"
echo "=== DONE ==="
