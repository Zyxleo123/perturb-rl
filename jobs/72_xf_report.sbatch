#!/usr/bin/env bash
#SBATCH --job-name=pj_xfreport
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=/zfsauton/scratch/yixiz/10703_pj/logs/%x_%j.out
#SBATCH --error=/zfsauton/scratch/yixiz/10703_pj/logs/%x_%j.out

# rl_xfeat tables from saved artifacts only (scripts/xf_report.py). PJ_XF_REPORT_SPLITS
# restricts the splits, PJ_XF_REPORT_TAG names the output (report_<tag>.md).
set -euo pipefail
PREAMBLE="${SLURM_SUBMIT_DIR:-/zfsauton2/home/yixiz/10703_pj}/env/common.sh"
[ -f "$PREAMBLE" ] || PREAMBLE=/zfsauton2/home/yixiz/10703_pj/env/common.sh
# shellcheck disable=SC1090
. "$PREAMBLE"
pj_consume_args "$@"
pj_banner
echo "request  : cpu x1, 4G, 20 min; source=${PJ_XF_SOURCE:-<other line>} splits=${PJ_XF_REPORT_SPLITS:-all} tag=${PJ_XF_REPORT_TAG:-all}"
ART="$PJ_ARTIFACTS/rl_acquire/xfeat${PJ_XF_SOURCE:+__$PJ_XF_SOURCE}"
[ -d "$ART/probe" ] || pj_gate_fail "no probe rows in $ART"
"$PJ_PY_ANALYSIS" -I "$PJ_HOME/scripts/xf_report.py" --art "$ART" \
  --splits "${PJ_XF_REPORT_SPLITS:-}" --tag "${PJ_XF_REPORT_TAG:-all}"
echo "=== DONE ==="
