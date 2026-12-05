#!/usr/bin/env bash
#SBATCH --job-name=pj_posterpdf
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=/zfsauton/scratch/yixiz/10703_pj/logs/%x_%j.out
#SBATCH --error=/zfsauton/scratch/yixiz/10703_pj/logs/%x_%j.out

# Compile poster/poster.tex -> poster/poster.pdf with tectonic, then render
# poster/poster_preview-1.png (60 dpi, 2880x2160) with ghostscript. Reads only the tex and the
# figures already in poster/figures. Cheap; rerun after every poster edit.
set -euo pipefail

PREAMBLE="${SLURM_SUBMIT_DIR:-/zfsauton2/home/yixiz/10703_pj}/env/common.sh"
[ -f "$PREAMBLE" ] || PREAMBLE=/zfsauton2/home/yixiz/10703_pj/env/common.sh
# shellcheck disable=SC1090
. "$PREAMBLE"
pj_consume_args "$@"
pj_banner
pj_mkdirs
echo "request  : cpu x2, 4G, 15m"

TECTONIC="${PJ_TECTONIC:-/zfsauton/scratch/yixiz/envs/tex/bin/tectonic}"
[ -x "$TECTONIC" ] || pj_gate_fail "tectonic not executable: $TECTONIC"
command -v gs >/dev/null || pj_gate_fail "ghostscript (gs) not on PATH"

cd "$PJ_HOME/poster"
"$TECTONIC" --keep-logs poster.tex
grep -nE 'Overfull|Underfull \\vbox|Warning' poster.log | sed 's/^/  log: /' || true
gs -q -dNOPAUSE -dBATCH -sDEVICE=png16m -r60 -sOutputFile=poster_preview-1.png poster.pdf
rm -f poster.log
ls -la poster.pdf poster_preview-1.png | sed 's/^/  /'
echo "=== DONE ==="
