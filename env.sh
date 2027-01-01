# source env.sh
export UV_CACHE_DIR=/root/.cache/uv   # /workspace is a FUSE mount that rejects chmod, which breaks uv installs
export HF_HOME=/workspace/.cache/huggingface
export USE_HUB_KERNELS=NO             # no remote fused kernels in transformers: keep standard modules hookable
source "$(dirname "${BASH_SOURCE[0]}")/.venv/bin/activate"
