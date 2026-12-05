#!/usr/bin/env bash
#SBATCH --job-name=pj_hescore
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/zfsauton/scratch/yixiz/10703_pj/logs/%x_%j.out
#SBATCH --error=/zfsauton/scratch/yixiz/10703_pj/logs/%x_%j.out

# Re-score every saved chosen set by GO-kNN prediction error on the held-out genes
# (scripts/heldout_error.py score; GAPS.md pre-registration 2026-12-03). No training.
# Resumable: rows already in rl_acquire/heldout_error/rows_<set>.jsonl are skipped.
# Exits 1 if the recomputed held-out MRR does not reproduce the record (a bug, not a gate).
set -euo pipefail

PREAMBLE="${SLURM_SUBMIT_DIR:-/zfsauton2/home/yixiz/10703_pj}/env/common.sh"
[ -f "$PREAMBLE" ] || PREAMBLE=/zfsauton2/home/yixiz/10703_pj/env/common.sh
# shellcheck disable=SC1090
. "$PREAMBLE"
pj_consume_args "$@"
pj_banner
pj_mkdirs
echo "request  : cpu x2, 16G, 1h; sets=$PJ_HE_SETS"

[ -d "$PJ_ARTIFACTS/rl_acquire/runs" ] || pj_gate_fail "no rl_acquire runs (upstream never ran)"
[ -s "$PJ_ARTIFACTS/rl_acquire/cache_check.json" ] || pj_gate_fail "no rl_acquire cache_check.json"
[ -x "$PJ_PY_ANALYSIS" ] || pj_gate_fail "analysis python not executable: $PJ_PY_ANALYSIS"

"$PJ_PY_ANALYSIS" -I "$PJ_HOME/scripts/heldout_error.py" score --art-dir "$PJ_ARTIFACTS" --sets "$PJ_HE_SETS"
echo "=== DONE ==="
