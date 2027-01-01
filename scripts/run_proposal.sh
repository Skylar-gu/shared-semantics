#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src OMP_NUM_THREADS=2 RAYON_NUM_THREADS=2 HF_HUB_OFFLINE=1
mkdir -p runs/proposal-logs
exec 8> runs/proposal-logs/lock
flock -n 8 || exit 1
for model in "${@:-apertus early bloom}"; do
  for ckpt in $model; do
    out="runs/proposal-$ckpt"
    echo "$(date -u +%T) $ckpt" >> runs/proposal-logs/progress.log
    if [[ ! -f "$out/probe_metrics.parquet" ]]; then
      if ! uv run --frozen python -u -m experiments.proposal "$ckpt" --out "$out" --resume >> "runs/proposal-logs/$ckpt.log" 2>&1; then
         echo "$ckpt inference failed" >> runs/proposal-logs/progress.log
         continue
      fi
      if ! uv run --frozen python experiments/proposal_probes.py "$out" >> "runs/proposal-logs/$ckpt.log" 2>&1; then
         echo "$ckpt analysis failed" >> runs/proposal-logs/progress.log
         continue
      fi
    fi
    echo "$(date -u +%T) $ckpt done" >> runs/proposal-logs/progress.log
  done
done
