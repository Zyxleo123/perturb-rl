#!/usr/bin/env bash
#SBATCH --job-name=pj_posterfigs
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=/zfsauton/scratch/yixiz/10703_pj/logs/%x_%j.out
#SBATCH --error=/zfsauton/scratch/yixiz/10703_pj/logs/%x_%j.out

# Poster figures (poster_fig1_motivation .. poster_fig8_capped) drawn at printed size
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
         inverse_gap.json generalization/summary.json rl_acquire/records.jsonl \
         rl_acquire/summary.json story/story_replogle_k562_essential.npz; do
  [ -s "$PJ_ARTIFACTS/$f" ] || pj_gate_fail "missing $PJ_ARTIFACTS/$f; nothing to draw"
done
[ -x "$PJ_PY_ANALYSIS" ] || pj_gate_fail "analysis python not executable: $PJ_PY_ANALYSIS"
for f in rl_acquire/cache_check.json rl_acquire/baselines/replogle_k562_essential__s4.jsonl; do
  [ -s "$PJ_ARTIFACTS/$f" ] || pj_gate_fail "missing $PJ_ARTIFACTS/$f; nothing to draw"
done

# fig 8: GO vs effect over gene pairs, and each dev-split set's GO-kNN neighbours (seconds)
"$PJ_PY_ANALYSIS" -I "$PJ_HOME/scripts/why_blind.py" --art-dir "$PJ_ARTIFACTS"

"$PJ_PY_ANALYSIS" -I "$PJ_HOME/scripts/poster_figs.py" \
  --art-dir "$PJ_ARTIFACTS" --fig-dir "$PJ_FIGURES"

# fig 7 (section 5): peek case study on fresh split set B -- best annealing schedule vs the
# transfer policy, per-gene ranks reconciled to the opt summary (seconds) -- next to the
# own-reward panel
"$PJ_PY_ANALYSIS" -I "$PJ_HOME/scripts/story_strong.py" --art-dir "$PJ_ARTIFACTS" --mode peek
"$PJ_PY_ANALYSIS" -I "$PJ_HOME/scripts/poster_case.py" \
  --art-dir "$PJ_ARTIFACTS" --fig-dir "$PJ_FIGURES"

ls -la "$PJ_FIGURES"/poster_* | sed 's/^/  /'
# the poster folder compiles on its own (job 50 / Overleaf), so it carries its own copies
for f in poster_fig1_motivation poster_fig2_heldout poster_fig3_wins poster_fig4_ablations \
         poster_fig5_blind poster_fig6_why_blind poster_fig7_case poster_fig8_capped; do
  [ -s "$PJ_FIGURES/$f.pdf" ] || { echo "missing $PJ_FIGURES/$f.pdf" >&2; exit 1; }
  cp "$PJ_FIGURES/$f.pdf" "$PJ_HOME/poster/figures/"
done
cp "$PJ_FIGURES/poster_numbers.json" "$PJ_HOME/poster/figures/"
echo "=== DONE ==="
