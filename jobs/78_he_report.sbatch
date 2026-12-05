#!/usr/bin/env bash
#SBATCH --job-name=pj_hereport
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=/zfsauton/scratch/yixiz/10703_pj/logs/%x_%j.out
#SBATCH --error=/zfsauton/scratch/yixiz/10703_pj/logs/%x_%j.out

# Paired split-level tests on held-out prediction error, from job 77's rows only
# (scripts/heldout_error.py report) -> rl_acquire/heldout_error/{report,summary}_<set>.{md,json}.
set -euo pipefail

PREAMBLE="${SLURM_SUBMIT_DIR:-/zfsauton2/home/yixiz/10703_pj}/env/common.sh"
[ -f "$PREAMBLE" ] || PREAMBLE=/zfsauton2/home/yixiz/10703_pj/env/common.sh
# shellcheck disable=SC1090
. "$PREAMBLE"
pj_consume_args "$@"
pj_banner
echo "request  : cpu x1, 4G, 20m; sets=$PJ_HE_SETS"

ls "$PJ_ARTIFACTS"/rl_acquire/heldout_error/rows_*.jsonl >/dev/null 2>&1 \
  || pj_gate_fail "no heldout_error rows: job 77 never ran (or NFS has not shown them yet, up to 10 min)"
[ -x "$PJ_PY_ANALYSIS" ] || pj_gate_fail "analysis python not executable: $PJ_PY_ANALYSIS"

"$PJ_PY_ANALYSIS" -I "$PJ_HOME/scripts/heldout_error.py" report --art-dir "$PJ_ARTIFACTS" --sets "$PJ_HE_SETS"
echo "=== DONE ==="
