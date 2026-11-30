#!/usr/bin/env bash
#SBATCH --job-name=pj_posterfigs
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=/zfsauton/scratch/yixiz/10703_pj/logs/%x_%j.out
#SBATCH --error=/zfsauton/scratch/yixiz/10703_pj/logs/%x_%j.out

# Poster figures (poster_fig1_motivation, poster_fig2_heldout) drawn at printed size
# for a 48x36 in poster, plus poster_numbers.json: every split-level paired comparison
# the poster quotes, recomputed from the opt reports' per-run records and reconciled
# against their own tests. Reads saved artifacts only. Cheap; rerun any time.
set -euo pipefail

PREAMBLE="${SLURM_SUBMIT_DIR:-/zfsauton2/home/yixiz/10703_pj}/env/common.sh"
[ -f "$PREAMBLE" ] || PREAMBLE=/zfsauton2/home/yixiz/10703_pj/env/common.sh
# shellcheck disable=SC1090
. "$PREAMBLE"
pj_consume_args "$@"
pj_banner
pj_mkdirs
echo "request  : cpu x2, 8G, 20m"

for f in rl_acquire/opt/summary_s1804-3204.json rl_acquire/opt/summary_s3304-4704.json \
         inverse_gap.json generalization/summary.json; do
  [ -s "$PJ_ARTIFACTS/$f" ] || pj_gate_fail "missing $PJ_ARTIFACTS/$f; nothing to draw"
done
[ -x "$PJ_PY_ANALYSIS" ] || pj_gate_fail "analysis python not executable: $PJ_PY_ANALYSIS"

"$PJ_PY_ANALYSIS" -I "$PJ_HOME/scripts/poster_figs.py" \
  --art-dir "$PJ_ARTIFACTS" --fig-dir "$PJ_FIGURES"

ls -la "$PJ_FIGURES"/poster_* | sed 's/^/  /'
echo "=== DONE ==="
