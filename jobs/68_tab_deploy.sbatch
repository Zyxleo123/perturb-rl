#!/usr/bin/env bash
#SBATCH --job-name=pj_tabdeploy
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=/zfsauton/scratch/yixiz/10703_pj/logs/%x_%j.out
#SBATCH --error=/zfsauton/scratch/yixiz/10703_pj/logs/%x_%j.out

# Does a per-gene policy transfer? Deploy the saved per-gene tables (67_tab_train) on the
# target splits by gene name, no training there, as run records in rl_acquire/runs/; then
# re-score every method on the target splits with opt_report.py (the same report as job 66,
# restricted to PJ_TX_TGT_SPLITS). Reads saved artifacts only.
set -euo pipefail

PREAMBLE="${SLURM_SUBMIT_DIR:-/zfsauton2/home/yixiz/10703_pj}/env/common.sh"
[ -f "$PREAMBLE" ] || PREAMBLE=/zfsauton2/home/yixiz/10703_pj/env/common.sh
# shellcheck disable=SC1090
. "$PREAMBLE"
pj_consume_args "$@"
pj_banner
pj_mkdirs
echo "request  : cpu x2, 16G, 45m; targets: ${PJ_TX_TGT_SPLITS}"

[ -d "$PJ_ARTIFACTS/rl_acquire/tabxfer" ] || pj_gate_fail "no rl_acquire/tabxfer (67_tab_train never ran)"
[ -x "$PJ_PY_ANALYSIS" ] || pj_gate_fail "analysis python not executable: $PJ_PY_ANALYSIS"

"$PJ_PY_ANALYSIS" -I "$PJ_HOME/scripts/table_transfer.py" deploy --art-dir "$PJ_ARTIFACTS"
PJ_RLA_SPLITS="$PJ_TX_TGT_SPLITS" "$PJ_PY_ANALYSIS" -I "$PJ_HOME/scripts/opt_report.py" --art-dir "$PJ_ARTIFACTS"
echo "=== DONE ==="
