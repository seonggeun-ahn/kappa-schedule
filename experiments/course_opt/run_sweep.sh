#!/bin/bash
# course_opt kappa-schedule sweep. Restart-safe: a finished run leaves DONE in its folder and is skipped.
#   TASK=25gmm ARMS="zero const switch linear" SEEDS="0 1 2 3 4" PAR=8 bash course_opt/run_sweep.sh
#   TASK=dw4   ARMS="zero const switch linear" SEEDS="0 1 2"     PAR=6 bash course_opt/run_sweep.sh
# Output: results/course_opt/<task>/<arm>/seed<s>/{config.json,log.jsonl,final.json,kappa.csv,stdout.log,DONE|FAILED}
# Long sweeps: run inside a detached tmux session, e.g.
#   tmux new -d -s sweep "cd experiments && TASK=25gmm bash course_opt/run_sweep.sh 2>&1 | tee -a results/course_opt/sweep.log"
set -u
cd "$(dirname "$(readlink -f "$0")")/.."
PY=${PY:-python}
TASK=${TASK:-25gmm}; ARMS=${ARMS:-"zero const switch linear"}; SEEDS=${SEEDS:-"0 1 2 3 4"}
PAR=${PAR:-8}
OUT=results/course_opt/$TASK
TH=$(( $(nproc) / PAR )); [ "$TH" -lt 1 ] && TH=1
export OMP_NUM_THREADS=$TH MKL_NUM_THREADS=$TH CUDA_VISIBLE_DEVICES=${GPU:-0}
if [ "$TASK" = 25gmm ]; then
  BUDGET=${BUDGET:-2000}; NITER=${NITER:-3000}; QE=${QE:-30}
  COMMON="--energy 25gmm --cond maxvar --budget $BUDGET --n_iter $NITER --query_every $QE --n_init 128 \
--eval_every 300 --n_eval 5000 --n_grid 30 --save_final_samples 1"
  CMD="run/toy2d.py"
else
  BUDGET=${BUDGET:-600}; NITER=${NITER:-1000}; QE=${QE:-10}
  COMMON="--system $TASK --query_every $QE --n_init 128 \
--gp_points 4000 --gp_refit_every 1000 --margin 100 --budget $BUDGET --n_iter $NITER \
--eval_every 100 --n_eval 2000"
  CMD="-m boltzmann.mbvgs"
fi

arm_args() {
  case $1 in
    zero|const|switch|linear|cosine) echo "--kappa_schedule $1 --kappa0 1" ;;
    switch25)   echo "--kappa_schedule switch --kappa_switch_frac 0.25 --kappa0 1" ;;
    switch75)   echo "--kappa_schedule switch --kappa_switch_frac 0.75 --kappa0 1" ;;
    const_k2)   echo "--kappa_schedule const --kappa0 2" ;;
    linear_k2)  echo "--kappa_schedule linear --kappa0 2" ;;
    opt_linear) echo "--kappa_schedule linear --kappa0 1 --kappa_sign -1" ;;
    opt_const)  echo "--kappa_schedule const --kappa0 1 --kappa_sign -1" ;;
    opt_unif)   echo "--kappa_schedule const --kappa0 1 --kappa_sign -1 --explore uniform --explore_frac 0.5" ;;
    zero_unif)  echo "--kappa_schedule zero --kappa0 1 --explore uniform --explore_frac 0.5" ;;
    const_unif) echo "--kappa_schedule const --kappa0 1 --explore uniform --explore_frac 0.5" ;;
    *) echo "UNKNOWN_ARM_$1" ;;
  esac
}

one() {  # arm seed
  local arm=$1 s=$2 d=$OUT/$1/seed$2
  mkdir -p "$d"; rm -rf "$d/raw"
  $PY $CMD $COMMON $(arm_args "$arm") --seed "$s" --tag "$arm" --out_dir "$d/raw" > "$d/stdout.log" 2>&1
  local rc=$?
  local raw; raw=$(dirname "$(find "$d/raw" -name final.json 2>/dev/null | head -1)" 2>/dev/null)
  if [ $rc -eq 0 ] && [ -n "$raw" ] && [ -f "$raw/final.json" ]; then
    cp -r "$raw"/. "$d"/ 2>/dev/null; rm -rf "$d/raw"; rm -f "$d/FAILED"; touch "$d/DONE"
    echo "done $TASK $arm seed$s $(date +%H:%M)"; return 0
  fi
  return 1
}

run() {
  local arm=$1 s=$2 d=$OUT/$1/seed$2
  # FORCE=1: run even if a placeholder DONE exists (used to claim a run so another sweep instance skips it)
  [ -z "${FORCE:-}" ] && [ -f "$d/DONE" ] && { echo "skip $TASK $arm seed$s"; return; }
  [ -f "$d/final.json" ] && { touch "$d/DONE"; echo "skip $TASK $arm seed$s (final.json)"; return; }
  echo "start $TASK $arm seed$s $(date +%H:%M)"
  one "$arm" "$s" || { echo "retry $TASK $arm seed$s"; one "$arm" "$s" || { echo "FAILED $TASK $arm seed$s"; rm -f "$d/DONE"; touch "$d/FAILED"; }; }
}

echo "== sweep $TASK arms [$ARMS] seeds [$SEEDS] par $PAR $(date) =="
for s in $SEEDS; do for arm in $ARMS; do
  while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do wait -n; done
  run "$arm" "$s" &
  sleep 1
done; done
wait
echo "== sweep $TASK done $(date) =="
