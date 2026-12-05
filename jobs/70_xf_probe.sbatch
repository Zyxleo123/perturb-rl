#!/usr/bin/env bash
#SBATCH --job-name=pj_xfprobe
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/zfsauton/scratch/yixiz/10703_pj/logs/%x_%A_%a.out
#SBATCH --error=/zfsauton/scratch/yixiz/10703_pj/logs/%x_%A_%a.out

# Cross-line FEATURE probe (scripts/rl_xfeat.py probe), one array task per (target, split):
# floors, per-gene transfer of the peek features (T vs the other line S), and the saved
# ppo_peek policies deployed zero-shot with S's own-signature features. Exits 1 if a stored
# ppo_peek set is not reproduced with T's real features (a bug, not a gate).
set -euo pipefail

PREAMBLE="${SLURM_SUBMIT_DIR:-/zfsauton2/home/yixiz/10703_pj}/env/common.sh"
[ -f "$PREAMBLE" ] || PREAMBLE=/zfsauton2/home/yixiz/10703_pj/env/common.sh
# shellcheck disable=SC1090
. "$PREAMBLE"
pj_consume_args "$@"
pj_banner
pj_mkdirs
echo "request  : cpu x4, 16G, 2h, array task ${SLURM_ARRAY_TASK_ID:-<none>}, source=${PJ_XF_SOURCE:-<other line>}"
CK="$PJ_ARTIFACTS/rl_acquire/cache_check.json"
[ -s "$CK" ] || pj_gate_fail "missing $CK (did jobs/40_rl_cache.sbatch run?)"
[ -x "$PJ_PY_TORCH" ] || pj_gate_fail "RL python not executable: $PJ_PY_TORCH"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
PJ_RLA_SMOKE= "$PJ_PY_TORCH" -I "$PJ_HOME/scripts/rl_xfeat.py" probe \
  --cache-dir "$PJ_ARTIFACTS/rl_acquire" --out-dir "$PJ_ARTIFACTS" \
  --task-index "${SLURM_ARRAY_TASK_ID:?not an array task}"
echo "=== DONE ==="
