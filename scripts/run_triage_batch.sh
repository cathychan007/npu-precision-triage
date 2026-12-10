#!/usr/bin/env bash
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
ENV_CONFIG="$PROJECT_ROOT/config/runtime.local.sh"
if [[ -n "$TRIAGE_ENV_CONFIG" ]]; then
    ENV_CONFIG="$TRIAGE_ENV_CONFIG"
fi

if [[ ! -f "$ENV_CONFIG" ]]; then
    echo "Missing runtime config: $ENV_CONFIG" >&2
    echo "Copy config/runtime.example.sh to config/runtime.local.sh and fill in host-local paths." >&2
    exit 2
fi

# This file is intentionally local and must not contain credentials.
source "$ENV_CONFIG"
if [[ -z "$CONDA_SETUP_SCRIPT" || -z "$CONDA_ENV_NAME" || -z "$CANN_SET_ENV_SCRIPT" ]]; then
    echo "Set CONDA_SETUP_SCRIPT, CONDA_ENV_NAME, and CANN_SET_ENV_SCRIPT in the runtime config." >&2
    exit 2
fi

source "$CONDA_SETUP_SCRIPT"
conda activate "$CONDA_ENV_NAME"
source "$CANN_SET_ENV_SCRIPT"

if [[ -z "$PYTHON_BIN" ]]; then
    PYTHON_BIN="python"
fi
if [[ -z "$TRIAGE_DEVICE" ]]; then
    TRIAGE_DEVICE="npu"
fi

export TRITON_KERNEL_DUMP=1
export TRITON_DEBUG=1
export TRITON_ALWAYS_COMPILE=1
export TORCH_COMPILE_DEBUG=1
export TORCHINDUCTOR_FX_GRAPH_CACHE=1
export TORCHINDUCTOR_FORCE_DISABLE_CACHES=1
export TRITON_PRINT_AUTOTUNING=1
export TRIAGE_DEVICE

exec "$PYTHON_BIN" "$PROJECT_ROOT/triage_batch.py" "$@"
