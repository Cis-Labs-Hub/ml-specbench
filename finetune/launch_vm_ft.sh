#!/bin/bash
# Launcher for the fine-tune chain (same pattern as ../launch_vm.sh): CUDA toolkit on PATH (FlashInfer's FP8 GEMM JIT
# needs nvcc), the vLLM venv first on PATH (run_probe.sh and launch_vllm.py start `vllm serve`), uv on PATH, then the
# chain. Env vars given on the command line (FT, W, SPEC, VENV, TVENV, STAGES, GEN_LIMIT, EPOCHS, ...) pass through.
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-13.0}
export PATH=$CUDA_HOME/bin:$HOME/.local/bin:$PATH
[ -n "${VENV:-}" ] && source "$VENV/bin/activate"
cd "$(dirname "$(readlink -f "$0")")" || exit 1
exec bash ./run_finetune.sh
