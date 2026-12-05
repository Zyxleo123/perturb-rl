#!/usr/bin/env bash
#SBATCH --job-name=pj_hefigs
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=/zfsauton/scratch/yixiz/10703_pj/logs/%x_%j.out
#SBATCH --error=/zfsauton/scratch/yixiz/10703_pj/logs/%x_%j.out

# Poster panels 4 and 6 on held-out cosine (scripts/heldout_figs.py) from job 78's summaries
# only; copies the new PDFs into poster/figures (existing poster figures are not touched).
set -euo pipefail

PREAMBLE="${SLURM_SUBMIT_DIR:-/zfsauton2/home/yixiz/10703_pj}/env/common.sh"
[ -f "$PREAMBLE" ] || PREAMBLE=/zfsauton2/home/yixiz/10703_pj/env/common.sh
# shellcheck disable=SC1090
. "$PREAMBLE"
pj_consume_args "$@"
pj_banner
pj_mkdirs
echo "request  : cpu x1, 4G, 15m"

for t in B dev; do
  [ -s "$PJ_ARTIFACTS/rl_acquire/heldout_error/summary2_$t.json" ] \
    || pj_gate_fail "no summary2_$t.json: job 78 never ran (or NFS has not shown it yet, up to 10 min)"
done
"$PJ_PY_ANALYSIS" -I "$PJ_HOME/scripts/heldout_figs.py" --art-dir "$PJ_ARTIFACTS" --fig-dir "$PJ_FIGURES"
for f in poster_fig2_qcos poster_fig2_cos poster_fig5_qcos poster_fig5_cos poster_fig_supp_strip; do
  [ -s "$PJ_FIGURES/$f.pdf" ] || { echo "missing $PJ_FIGURES/$f.pdf" >&2; exit 1; }
  cp "$PJ_FIGURES/$f.pdf" "$PJ_HOME/poster/figures/"
done
echo "=== DONE ==="
