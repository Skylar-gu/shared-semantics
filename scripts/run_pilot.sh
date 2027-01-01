#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export TORCH_HOME="${TORCH_HOME:-$HOME/.cache/torch}"
export PYTHONPATH=src
exec .venv/bin/python -u -m shared_computation.cli "${1:-pilot}" "${@:2}"
