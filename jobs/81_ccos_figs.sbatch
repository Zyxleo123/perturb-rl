#!/usr/bin/env bash
#SBATCH --job-name=pj_ccosfigs
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=/zfsauton/scratch/yixiz/10703_pj/logs/%x_%j.out
#SBATCH --error=/zfsauton/scratch/yixiz/10703_pj/logs/%x_%j.out

# Centred-objective panels (scripts/ccos_figs.py) from job 80's summary_ccosobj_<set>.json only;
# copies the PDFs/PNGs into poster/figures. Set(s) from PJ_CCOS_SET (positional VAR=value arg).
set -euo pipefail

PREAMBLE="${SLURM_SUBMIT_DIR:-/zfsauton2/home/yixiz/10703_pj}/env/common.sh"
[ -f "$PREAMBLE" ] || PREAMBLE=/zfsauton2/home/yixiz/10703_pj/env/common.sh
# shellcheck disable=SC1090
. "$PREAMBLE"
pj_consume_args "$@"
pj_banner
pj_mkdirs
SET="${PJ_CCOS_SET:-B C}"
echo "request  : cpu x1, 4G, 15m; sets=$SET"

for t in $SET; do
  f="$PJ_ARTIFACTS/rl_acquire/heldout_error/summary_ccosobj_$t.json"
  for i in $(seq 0 22); do [ -s "$f" ] && break; sleep 30; done   # NFS listing cache, <= 11 min
  [ -s "$f" ] || pj_gate_fail "no summary_ccosobj_$t.json: job 80 did not finish set $t"
done
"$PJ_PY_ANALYSIS" -I "$PJ_HOME/scripts/ccos_figs.py" --art-dir "$PJ_ARTIFACTS" --fig-dir "$PJ_FIGURES" --sets "$SET"
for t in $SET; do for m in ccos cmrr; do for e in pdf png; do
  f="$PJ_FIGURES/ccos_obj_${m}_${t}.$e"
  [ -s "$f" ] || { echo "missing $f" >&2; exit 1; }
  cp "$f" "$PJ_HOME/poster/figures/"
done; done; done
echo "=== DONE ==="
