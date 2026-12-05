#!/usr/bin/env bash
#SBATCH --job-name=pj_srreport
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=/zfsauton/scratch/yixiz/10703_pj/logs/%x_%j.out
#SBATCH --error=/zfsauton/scratch/yixiz/10703_pj/logs/%x_%j.out

# Tables for closed-loop blind phenotype search (scripts/search_report.py), saved artifacts only.
set -euo pipefail

PREAMBLE="${SLURM_SUBMIT_DIR:-/zfsauton2/home/yixiz/10703_pj}/env/common.sh"
[ -f "$PREAMBLE" ] || PREAMBLE=/zfsauton2/home/yixiz/10703_pj/env/common.sh
# shellcheck disable=SC1090
. "$PREAMBLE"
pj_consume_args "$@"
pj_banner
echo "request  : cpu x1, 4G, 20 min; splits=${PJ_SR_REPORT_SPLITS:-all}"
ART="$PJ_ARTIFACTS/rl_search"
[ -d "$ART" ] || pj_gate_fail "no $ART"
for M in recall30 closure; do
  "$PJ_PY_ANALYSIS" -I "$PJ_HOME/scripts/search_report.py" --art "$ART" \
    --splits "${PJ_SR_REPORT_SPLITS:-}" --metric "$M"
done
echo "=== DONE ==="
