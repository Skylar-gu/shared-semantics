#!/usr/bin/env bash
# Single-GPU queue for the exploratory studies, preserving previous run directories.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src OMP_NUM_THREADS=2 RAYON_NUM_THREADS=2 HF_HUB_OFFLINE=1
export QWEN_PATH="${QWEN_PATH:-/root/models/Qwen2.5-14B-Instruct}"
logs=runs/part2-logs
mkdir -p "$logs"
exec 8>"$logs/queue.lock"
flock -n 8 || exit 1
progress() { printf '%s %s\n' "$(date -u +%T)" "$*" | tee -a "$logs/queue.log"; }
wait_for_gpu_memory() {
  progress "Waiting for at least 42000 MiB free"
  while true; do
    free_mb=$(nvidia-smi --id=0 --query-gpu=memory.free --format=csv,noheader,nounits)
    if (( free_mb >= 42000 )); then break; fi
    sleep 10
  done
}
if (( $# == 0 )); then set -- gain components part2 qwen-gain one-clause donor-check; fi
fail=0
for job in "$@"; do
  case "$job" in
    gain) cmd=(-m experiments.apertus_gain --out runs/gain-15t --resume);;
    components) cmd=(experiments/component_study.py --out runs/components --resume);;
    qwen-gain) cmd=(experiments/qwen_gain.py --out runs/qwen-gain --resume);;
    one-clause) cmd=(-m experiments.apertus_clause --out runs/one-clause --resume);;
    donor-check) cmd=(-m experiments.apertus_donors --out runs/one-donors --resume);;
    part2) cmd=(-m experiments.part2 --out runs/part2-15t --resume);;
    *) echo "Unknown stage $job" >&2; exit 2;;
  esac
  wait_for_gpu_memory
  progress "$job started"
  if uv run --frozen python -u "${cmd[@]}" >> "$logs/$job.log" 2>&1; then
    progress "$job completed"
  else
    progress "$job failed"
    fail=1
  fi
done
exit "$fail"
