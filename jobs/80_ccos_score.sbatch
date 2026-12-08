#!/usr/bin/env bash
#SBATCH --job-name=pj_ccosscore
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/zfsauton/scratch/yixiz/10703_pj/logs/%x_%j.out
#SBATCH --error=/zfsauton/scratch/yixiz/10703_pj/logs/%x_%j.out

# Centred-cosine objective (GAPS.md pre-registration 2026-12-07): score the sets chosen with
# PJ_RLA_CCOS=1 (artifacts/rl_acquire_ccos/runs) and the raw-objective sets of the same methods,
# then the paired tests (scripts/ccos_objective.py score + report). No training.
# Resumable. Exits 1 if a reconciliation gate fails (a bug, not a result).
set -euo pipefail

PREAMBLE="${SLURM_SUBMIT_DIR:-/zfsauton2/home/yixiz/10703_pj}/env/common.sh"
[ -f "$PREAMBLE" ] || PREAMBLE=/zfsauton2/home/yixiz/10703_pj/env/common.sh
# shellcheck disable=SC1090
. "$PREAMBLE"
pj_consume_args "$@"
pj_banner
pj_mkdirs
SET="${PJ_CCOS_SET:-B C}"
echo "request  : cpu x2, 16G, 2h; sets=$SET"

[ -d "$PJ_ARTIFACTS/rl_acquire_ccos/runs" ] || pj_gate_fail "no rl_acquire_ccos runs (training array never ran)"
[ -x "$PJ_PY_ANALYSIS" ] || pj_gate_fail "analysis python not executable: $PJ_PY_ANALYSIS"
# Scratch NFS caches directory listings for up to 600 s, so runs written moments ago on other
# nodes can be invisible here. Wait until every expected run of the set(s) is visible (<= 11 min);
# score nothing partial. A crashed run (.error.json) can never appear: gate out at once.
declare -A SPL=([B]="1804 1904 2004 2104 2204 2304 2404 2504 2604 2704 2804 2904 3004 3104 3204"
                [C]="3304 3404 3504 3604 3704 3804 3904 4004 4104 4204 4304 4404 4504 4604 4704")
pat=$(for t in $SET; do for sp in ${SPL[$t]}; do printf '__s%s__|' "$sp"; done; done); pat="(${pat%|})"
EXP=$(( $(wc -w <<<"$SET") * 2 * 15 * 5 * 3 ))
for i in $(seq 0 22); do
  N=$(ls "$PJ_ARTIFACTS/rl_acquire_ccos/runs" | grep -E "$pat" | grep -cE '__seed[0-9]+\.json$' || true)
  NE=$(ls "$PJ_ARTIFACTS/rl_acquire_ccos/runs" | grep -E "$pat" | grep -c '\.error\.json$' || true)
  echo "[$(date +%T)] centred-objective runs visible for set(s) $SET: $N of $EXP, crashed: $NE"
  [ "$NE" -eq 0 ] || pj_gate_fail "$NE crashed runs in set(s) $SET -- see the pj_rltrain logs"
  [ "$N" -lt "$EXP" ] || break
  [ "$i" -lt 22 ] || pj_gate_fail "only $N of $EXP runs visible after 11 min: training incomplete"
  sleep 30
done

# G1 in the training env (numpy tie-breaking differs across envs); all metrics in the analysis env
# ... and single-threaded like the training runs: BLAS summation order with 2 threads flips a
# 6-decimal tie in ~1% of sets (measured 2026-12-07: diff 0 at 1 thread, up to 7e-4 at 2)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  "$PJ_PY_TORCH" -I "$PJ_HOME/scripts/ccos_objective.py" g1 --art-dir "$PJ_ARTIFACTS" --sets "$SET"
"$PJ_PY_ANALYSIS" -I "$PJ_HOME/scripts/ccos_objective.py" score --art-dir "$PJ_ARTIFACTS" --sets "$SET"
"$PJ_PY_ANALYSIS" -I "$PJ_HOME/scripts/ccos_objective.py" report --art-dir "$PJ_ARTIFACTS" --sets "$SET"
echo "=== DONE ==="
