#!/usr/bin/env bash
#SBATCH --job-name=pj_tabtrain
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:30:00
#SBATCH --output=/zfsauton/scratch/yixiz/10703_pj/logs/%x_%A_%a.out
#SBATCH --error=/zfsauton/scratch/yixiz/10703_pj/logs/%x_%A_%a.out

# Does a per-gene policy transfer? (GAPS.md, pre-registration of 2026-12-03.) One array
# task per (line, source split): REINFORCE on per-gene logits, seed 0, unchanged, with its
# learned scores saved to rl_acquire/tabxfer/. 4 threads, as in the original runs
# (42_rl_train: 24 CPUs / 6 runs), so the retrained run can reproduce the original set.
# Array size = 2 lines x |PJ_TX_SRC_SPLITS|. Resumable: a saved table is skipped.
set -euo pipefail

PREAMBLE="${SLURM_SUBMIT_DIR:-/zfsauton2/home/yixiz/10703_pj}/env/common.sh"
[ -f "$PREAMBLE" ] || PREAMBLE=/zfsauton2/home/yixiz/10703_pj/env/common.sh
# shellcheck disable=SC1090
. "$PREAMBLE"
pj_consume_args "$@"
pj_banner
pj_mkdirs
TASK="${SLURM_ARRAY_TASK_ID:?not an array task}"
echo "request  : cpu x4, 8G, 1h30m, array task ${TASK}; source splits: ${PJ_TX_SRC_SPLITS}"

CK="$PJ_ARTIFACTS/rl_acquire/cache_check.json"
[ -s "$CK" ] || pj_gate_fail "missing $CK (did jobs/40_rl_cache.sbatch run?)"
[ -x "$PJ_PY_TORCH" ] || pj_gate_fail "RL python not executable: $PJ_PY_TORCH"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4

"$PJ_PY_TORCH" -I "$PJ_HOME/scripts/table_transfer.py" train \
  --art-dir "$PJ_ARTIFACTS" --task-index "$TASK"
echo "=== DONE ==="
