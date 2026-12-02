#!/bin/bash
# Launcher used for the published H100 run: puts the CUDA toolkit on PATH (FlashInfer's FP8 GEMM JIT needs nvcc on
# that image), activates the vLLM venv if VENV is set, then runs the benchmark chain. Env vars pass through.
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-13.0}
export PATH=$CUDA_HOME/bin:$PATH
[ -n "${VENV:-}" ] && source "$VENV/bin/activate"
cd "$(dirname "$(readlink -f "$0")")" || exit 1
exec bash ./run_probe.sh
