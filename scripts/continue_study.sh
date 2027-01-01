#!/usr/bin/env bash
# Single-host development queue. Never evaluates a locked split.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
export PYTHONPATH=src QWEN_PATH=/root/models/Qwen2.5-14B-Instruct HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 RAYON_NUM_THREADS=2
queue=runs/study-queue
mkdir -p "$queue" reports/evidence/iteration
exec 8>"$queue/queue.lock"
flock -n 8 || exit 1
exec >>"$queue/controller.log" 2>&1
log(){ printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$queue/progress.log"; }
failures=0
job(){
  local stage="$1" code
  shift
  if [[ -f "$queue/$stage.ok" ]]; then return; fi
  log "START $stage"
  "$@" >>"$queue/$stage.log" 2>&1
  code=$?
  if (( code )); then log "FAILED $stage ($code)"; failures=$((failures+1))
  else date -u >"$queue/$stage.ok"; log "DONE $stage"; fi
}
gpu(){
  local used
  while true; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    if [[ "$used" =~ ^[0-9]+$ ]] && (( used<3000 )); then break; fi
    sleep 10
  done
  job "$@"
}
py=(uv run --frozen python -u)
log "ACTIVE, waiting for existing transport GPU process"
while pgrep -f '^.*/python -u experiments/transport.py --out runs/transport-dev$' >/dev/null; do sleep 8; done
if ! "${py[@]}" -c 'import json; d=json.load(open("runs/transport-dev/status.json")); assert "profile" in d and len(d["results"])==36' 2>/dev/null; then
  gpu transport "${py[@]}" experiments/transport.py --out runs/transport-dev --resume
else log 'DONE transport (existing process)'; fi
job transport_report "${py[@]}" experiments/transport_report.py --transport runs/transport-dev --calibration runs/calibration --behavior runs/behavior-followup --out reports/evidence/iteration
gpu mechanism "${py[@]}" experiments/mechanism.py --out runs/mechanism --resume
if [[ -f runs/mechanism/relational-status.json && ! -f runs/mechanism/relational-metrics.parquet ]]; then
  job probe_analysis "${py[@]}" experiments/relational.py runs/mechanism
fi
gpu kiswahili "${py[@]}" experiments/target_run.py --out runs/target-kiswahili --resume
gpu nemo "${py[@]}" experiments/followup.py replication --out runs/nemo --resume
gpu apertus "${py[@]}" -m experiments.apertus run --out runs/apertus-15t --resume
job validation uv run --frozen pytest -q
job lint uv run --frozen ruff check experiments scripts src tests
job report "${py[@]}" experiments/collect_study.py
log "FINISHED failures=$failures"
exit "$failures"
