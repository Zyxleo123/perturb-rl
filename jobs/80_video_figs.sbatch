#!/usr/bin/env bash
#SBATCH --job-name=pj_videofigs
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=/zfsauton/scratch/yixiz/10703_pj/logs/%x_%j.out
#SBATCH --error=/zfsauton/scratch/yixiz/10703_pj/logs/%x_%j.out

# Figures for the 3-minute video: plots (scripts/video_figs.py) and diagrams (video/diagram_*.tex).
#   compute  artifacts/video/random_sets.json: 1,000 random 100-gene sets per fresh split, both
#            lines (~6 min on 8 CPUs); skipped when it exists unless PJ_VIDEO_FORCE=1; PJ_VIDEO_COMPUTE_ONLY=1
#            stops after it. Its first 100 draws
#            must reproduce the opt summaries' random medians or the script exits 1.
#   draw     plot_* + video_numbers.json from saved artifacts only (seconds)
#   diagram  video/diagram_*.tex -> pdf (tectonic) -> png (gs, 300 dpi)
# Everything is copied to $PJ_HOME/video/. Cheap; rerun any time.
set -euo pipefail

PREAMBLE="${SLURM_SUBMIT_DIR:-/zfsauton2/home/yixiz/10703_pj}/env/common.sh"
[ -f "$PREAMBLE" ] || PREAMBLE=/zfsauton2/home/yixiz/10703_pj/env/common.sh
# shellcheck disable=SC1090
. "$PREAMBLE"
pj_consume_args "$@"
pj_banner
pj_mkdirs
echo "request  : cpu x8, 8G, 60m"

for f in rl_acquire/opt/summary_s1804-3204.json rl_acquire/opt/summary_s3304-4704.json \
         rl_acquire/records.jsonl rl_acquire/cache_replogle_k562_essential.npz \
         rl_acquire/cache_replogle_rpe1_essential.npz; do
  [ -s "$PJ_ARTIFACTS/$f" ] || pj_gate_fail "missing $PJ_ARTIFACTS/$f; nothing to draw"
done
[ -x "$PJ_PY_ANALYSIS" ] || pj_gate_fail "analysis python not executable: $PJ_PY_ANALYSIS"

# one BLAS thread per worker: 8 workers x multithreaded BLAS on 8 CPUs ran ~8x slower (job 145781)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [ "${PJ_VIDEO_FORCE:-0}" = 1 ] || [ ! -s "$PJ_ARTIFACTS/video/random_sets.json" ]; then
  "$PJ_PY_ANALYSIS" -I "$PJ_HOME/scripts/video_figs.py" compute --art-dir "$PJ_ARTIFACTS"
fi
if [ "${PJ_VIDEO_COMPUTE_ONLY:-0}" = 1 ]; then echo "=== DONE (compute only) ==="; exit 0; fi
"$PJ_PY_ANALYSIS" -I "$PJ_HOME/scripts/video_figs.py" draw \
  --art-dir "$PJ_ARTIFACTS" --fig-dir "$PJ_FIGURES"

mkdir -p "$PJ_HOME/video"
for f in "$PJ_FIGURES"/plot_*.png "$PJ_FIGURES"/plot_*.pdf "$PJ_FIGURES/video_numbers.json"; do
  [ -s "$f" ] || { echo "missing $f" >&2; exit 1; }
  cp "$f" "$PJ_HOME/video/"
done

TECTONIC="${PJ_TECTONIC:-/zfsauton/scratch/yixiz/envs/tex/bin/tectonic}"
[ -x "$TECTONIC" ] || { echo "tectonic not executable: $TECTONIC" >&2; exit 1; }
command -v gs >/dev/null || { echo "ghostscript (gs) not on PATH" >&2; exit 1; }
cd "$PJ_HOME/video"
for t in diagram_*.tex; do
  [ "$t" = diagram_style.tex ] && continue
  "$TECTONIC" "$t"
  gs -q -dNOPAUSE -dBATCH -sDEVICE=png16m -dTextAlphaBits=4 -dGraphicsAlphaBits=4 -r300 \
     -sOutputFile="${t%.tex}.png" "${t%.tex}.pdf"
done
ls -la "$PJ_HOME/video" | sed 's/^/  /'
echo "=== DONE ==="
