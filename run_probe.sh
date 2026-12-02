#!/bin/bash
# ML-SpecBench chain on one GPU VM: install vLLM 0.34.0, build or reuse data/prompts.jsonl, predownload weights, then
# one process per method (the GPU is freed between runs), then tables. Run it from a copy of this repository.
#
# Usage (all env vars optional):
#   TARGET=qwen3.8-27b METHODS="baseline mtp dflash-zlab dflash-incoai dflash-redhat dspark-redhat" \
#     bash run_probe.sh > specbench.log 2>&1                  # the published H100 run
#   SMOKE=1 TARGET=qwen3.8-27b bash run_probe.sh ...           # 3 langs x 4 prompts, 64 tokens, eager
#   METHODS="..." bash run_probe.sh ...                        # add methods later (completed methods are skipped)
# Log markers: "=== [time] stage", METHOD_FAILED (non-fatal), STAGE_FAILED (fatal), ALL_DONE.
cd "$(dirname "$(readlink -f "$0")")" || exit 1
TARGET=${TARGET:-qwen3.8-27b}
METHODS=${METHODS:-"baseline mtp dflash-zlab dflash-incoai dflash-redhat dspark-redhat"}
OUT=${OUT:-$PWD/runs}
EXTRA=${EXTRA:-}
METHOD_TIMEOUT=${METHOD_TIMEOUT:-5400}
ARGS=""
if [ "$SMOKE" = 1 ]; then
  ARGS="--langs en,th,bn --per-lang 4 --max-tokens 64 --c1-per-lang 1 --eager"
  OUT=$PWD/runs_smoke
  METHOD_TIMEOUT=1200
fi
stamp(){ echo "=== [$(date '+%F %T')] $*"; }
stamp start
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
# vllm first: `pip install vllm` swaps torch, which breaks anything importing torch meanwhile
if ! python -c "import vllm" 2>/dev/null; then stamp install_vllm; pip install -q "vllm==0.34.0" 2>&1 | tail -2; fi
python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__)" || { stamp "STAGE_FAILED install"; exit 1; }
pip list 2>/dev/null | grep -i -E "^(vllm|torch|transformers|flashinfer-python|huggingface.hub) "

stamp prompts
python prompts.py --out data/prompts.jsonl || { stamp "STAGE_FAILED prompts"; exit 1; }

stamp predownload
# Weights once, before any timing (all repos are public; no HF token needed).
python - "$TARGET" $METHODS <<'EOF' || { stamp "STAGE_FAILED predownload"; exit 1; }
import sys, time
from huggingface_hub import snapshot_download
from specbench import TARGETS, METHODS
t = sys.argv[1]
repos = [(TARGETS[t]["model"], TARGETS[t]["revision"])]
repos += [(METHODS[t][m]["model"], METHODS[t][m].get("revision")) for m in sys.argv[2:]
          if METHODS[t].get(m) and METHODS[t][m].get("model")]
for r, rev in dict.fromkeys(repos):
    t0 = time.time()
    snapshot_download(r, revision=rev, allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt", "*.model", "tokenizer*"])
    print(f"[predownload] {r}@{(rev or '')[:7]} {time.time() - t0:.0f}s", flush=True)
EOF

FAILED=""
for M in $METHODS; do
  stamp "run $M"
  timeout "$METHOD_TIMEOUT" python specbench.py run --target "$TARGET" --method "$M" --prompts data/prompts.jsonl \
    --out "$OUT" $ARGS $EXTRA
  rc=$?
  pkill -9 -f "EngineCore" 2>/dev/null   # a hung engine process would hold the GPU
  sleep 5
  echo "[gpu after $M] $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
  if [ $rc -ne 0 ]; then
    if [ "$M" = baseline ]; then stamp "STAGE_FAILED run_baseline rc=$rc"; exit 1; fi
    echo "METHOD_FAILED $M rc=$rc"
    FAILED="$FAILED $M"
  fi
done

stamp tables
TABLES_OK=1
python tables.py --runs "$OUT" --target "$TARGET" --out-json "$OUT/results.json" --out-md "$OUT/specbench_tables.md" \
  || TABLES_OK=0
NAME=specbench_results; [ "$SMOKE" = 1 ] && NAME=specbench_smoke
tar czf "$PWD/$NAME.tgz" -C "$(dirname "$OUT")" "$(basename "$OUT")" data/prompts_stats.json 2>/dev/null \
  || tar czf "$PWD/$NAME.tgz" -C "$(dirname "$OUT")" "$(basename "$OUT")"
ls -la "$PWD/$NAME.tgz"
[ $TABLES_OK = 1 ] || { stamp "STAGE_FAILED tables"; exit 1; }
stamp "ALL_DONE failed=[${FAILED# }]"
