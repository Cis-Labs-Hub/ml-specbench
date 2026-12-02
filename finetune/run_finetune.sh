#!/bin/bash
# Multilingual DFlash2 fine-tune chain for Qwen/Qwen3.8-27B-FP8 on ONE H100 80GB. See README.md.
#   install -> prompts -> predownload -> responses -> convert -> parity_vllm -> prepare -> smoke_train -> train
#   -> export -> specbench (baseline mtp dflash-zlab dflash-cis) -> sanity_en -> tables -> ALL_DONE
# Every stage writes $W/stamps/<stage>.done and is skipped when re-run, so after a preemption (VM stopped,
# disk kept) start the VM and launch the same command again: responses resume per chunk, training resumes from
# its last checkpoint (<= ~20 min lost), the hidden-state server is restarted.
# Markers for watchers: "=== [time] stage", "STAGE_FAILED <stage>", "ALL_DONE".
#
# Env (all optional): W work dir, FT code dir, SPEC bench dir, VENV vLLM venv, TVENV training venv,
#   STAGES (space list, default all), FORCE_STAGES (re-run these), GEN_LIMIT (prompts, smoke), EPOCHS LR MUON_LR
#   SEQ ANCHORS CKPT_FREQ MAX_TRAIN_H HS_GPU_MEM SMOKE_STEPS, SPEC_OUT (bench runs dir), DRY=1 (print commands),
#   AUTO_SHUTDOWN=1 (opt-in: schedule `sudo shutdown` as a hard cap of MAX_VM_MIN minutes, default 780, and
#   POST_DONE_MIN minutes after the chain ends, default 90; off by default).
set -u -o pipefail
FT=${FT:-$(dirname "$(readlink -f "$0")")}   # this directory
SPEC=${SPEC:-$(dirname "$FT")}                 # the benchmark (repository root)
W=${W:-$SPEC/ftwork}                           # work dir: data, checkpoints, exports (~100 GB)
VENV=${VENV:-$SPEC/.venv}                      # vLLM 0.34.0
TVENV=${TVENV:-$SPEC/.venv-spec}               # speculators trainer (created by the install stage)
SPEC_OUT=${SPEC_OUT:-$SPEC/runs}
SPECULATORS_SHA=9a74c673c42b8c255336bf0df4353c71b5b9bb6a
ZLAB_CODE_SHA=07ebd93db9f472af339b644bb70221ad8428328a
TARGET_MODEL=Qwen/Qwen3.8-27B-FP8
TARGET_REV=c3a462cc3d38cf351f3b26cbd763469eeb74ef81
ZLAB=z-lab/Qwen3.8-27B-DFlash2
ZLAB_REV=50307d4c4cde6860d4eee73e2547cd786fe8e8a4
AUX="6 20 34 48 62"            # z-lab target_layer_ids [5,19,33,47,61] + 1 (launch_vllm appends 64 = last layer)
SEQ=${SEQ:-4096}
ANCHORS=${ANCHORS:-512}
EPOCHS=${EPOCHS:-2}
LR=${LR:-5e-5}
MUON_LR=${MUON_LR:-2.5e-4}
CKPT_FREQ=${CKPT_FREQ:-0.125}   # 8 checkpoints per epoch
MAX_TRAIN_H=${MAX_TRAIN_H:-5.0}
SMOKE_STEPS=${SMOKE_STEPS:-40}
HS_GPU_MEM=${HS_GPU_MEM:-0.45}   # 0.42 left 4.44 GiB KV < 4.62 GiB needed for one 4160-token request
HS_PORT=${HS_PORT:-8400}
HS_PATH=${HS_PATH:-/dev/shm/cis_hs}
GEN_LIMIT=${GEN_LIMIT:-0}
DRY=${DRY:-0}
STAGES=${STAGES:-"install prompts predownload responses convert parity_vllm prepare smoke_train train export specbench sanity_en tables"}
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1

mkdir -p "$W"/{stamps,logs,data,results}
stamp(){ echo "=== [$(date '+%F %T')] $*"; }
run(){ if [ "$DRY" = 1 ]; then echo "+ $*"; else "$@"; fi; }
vpy(){ run "$VENV/bin/python" "$@"; }     # vLLM 0.34 venv
tpy(){ run "$TVENV/bin/python" "$@"; }    # speculators venv
BG_PIDS=""
cleanup(){ for p in $BG_PIDS; do kill "$p" 2>/dev/null; done; }
trap cleanup EXIT
fail(){ stamp "STAGE_FAILED $1 ${2:-}"; hs_stop; power_off_later; exit 1; }
power_off_later(){ { [ "$DRY" = 1 ] || [ "${AUTO_SHUTDOWN:-0}" != 1 ]; } && return; sudo shutdown -c 2>/dev/null; sudo shutdown -h "+${POST_DONE_MIN:-90}" 2>/dev/null || true; }

# ------------------------------------------------------------------------------------------------ hidden-state server
hs_up(){ curl -sf "localhost:$HS_PORT/health" >/dev/null 2>&1; }
hs_start(){
  [ "$DRY" = 1 ] && { echo "+ launch_vllm.py train $TARGET_MODEL --target-layer-ids $AUX ... --gpu-memory-utilization $HS_GPU_MEM"; return 0; }
  hs_up && return 0
  rm -rf "$HS_PATH"; mkdir -p "$HS_PATH"
  ( cd "$W/src/speculators/scripts" && exec "$VENV/bin/python" launch_vllm.py train "$TARGET_MODEL" \
      --target-layer-ids $AUX --hidden-states-path "$HS_PATH" -- \
      --revision "$TARGET_REV" --port "$HS_PORT" --max-model-len $((SEQ + 64)) \
      --max-num-batched-tokens $((SEQ + 64)) --max-num-seqs 8 --gpu-memory-utilization "$HS_GPU_MEM" \
      --enforce-eager --language-model-only --no-enable-prefix-caching ) > "$W/logs/hs_server.log" 2>&1 &
  echo $! > "$W/hs.pid"
  for _ in $(seq 1 180); do
    hs_up && { echo "[hs] up: $(grep -m1 -o 'GPU KV cache size: [0-9,]* tokens' "$W/logs/hs_server.log")"; return 0; }
    kill -0 "$(cat "$W/hs.pid")" 2>/dev/null || { tail -n 30 "$W/logs/hs_server.log"; return 1; }
    sleep 5
  done
  return 1
}
hs_stop(){
  [ "$DRY" = 1 ] && return 0
  [ -f "$W/hs.pid" ] && kill "$(cat "$W/hs.pid")" 2>/dev/null
  sleep 8; pkill -9 -f "[l]aunch_vllm.py train" 2>/dev/null; pkill -9 -f "[v]llm serve" 2>/dev/null
  pkill -9 -f "[E]ngineCore" 2>/dev/null; rm -f "$W/hs.pid"; rm -rf "$HS_PATH"; sleep 3
}

# ------------------------------------------------------------------------------------------------ training args
train_args(){  # $1 save path, then extra flags
  local save=$1; shift
  echo --speculator-type dflash2 --verifier-name-or-path "$TARGET_MODEL" --from-pretrained "$W/zlab_spec" \
    --data-path "$W/prep" --vllm-endpoint "http://localhost:$HS_PORT/v1" --hidden-states-backend file \
    --hidden-states-path "$HS_PATH" --on-missing generate --request-timeout 300 --max-retries 3 \
    --total-seq-len "$SEQ" --max-anchors "$ANCHORS" --train-data-ratio 0.98 \
    --loss-fn ce --per-position-loss-weight dpace --selector-miss-policy strict \
    --optimizer muon --lr "$LR" --muon-lr "$MUON_LR" --weight-decay 0.0 --muon-weight-decay 0.0 \
    --scheduler-type cosine --scheduler-warmup-ratio 0.04 --epochs "$EPOCHS" --checkpoint-freq "$CKPT_FREQ" \
    --gradient-checkpointing --num-workers 2 --seed 42 --log-freq 20 --save-path "$save" "$@"
}
killeng(){ [ "$DRY" = 1 ] || pkill -9 -f "[E]ngineCore" 2>/dev/null; sleep 3; }
snap(){ [ "$DRY" = 1 ] && { echo "/hf/$1"; return 0; }; "$TVENV/bin/python" -c "from huggingface_hub import snapshot_download as s; print(s('$1', revision='$2', allow_patterns=['*.json','*.safetensors','*.jinja','*.txt','tokenizer*']))"; }

# ------------------------------------------------------------------------------------------------ stages
stage_install(){
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
  "$VENV/bin/python" -c "import vllm; print('vllm', vllm.__version__)" || { run uv pip install -p "$VENV/bin/python" "vllm==0.34.0" || return 1; }
  if [ ! -d "$W/src/speculators/.git" ]; then
    run git clone -q https://github.com/vllm-project/speculators.git "$W/src/speculators" || return 1
  fi
  run git -C "$W/src/speculators" checkout -q "$SPECULATORS_SHA" || return 1
  if [ ! -d "$W/src/dflash/.git" ]; then run git clone -q https://github.com/z-lab/dflash.git "$W/src/dflash" || return 1; fi
  run git -C "$W/src/dflash" checkout -q "$ZLAB_CODE_SHA" || return 1
  [ -x "$TVENV/bin/python" ] || run uv venv -q -p 3.12 "$TVENV" || return 1
  run uv pip install -q -p "$TVENV/bin/python" -e "$W/src/speculators/hs_connectors" -e "$W/src/speculators" pytest pyarrow || return 1
  run uv pip install -q -p "$TVENV/bin/python" --no-deps -e "$W/src/dflash" || return 1
  tpy -c "import torch, transformers, speculators, dflash.model; from speculators.models.dflash2 import DFlash2DraftModel; print('train venv: torch', torch.__version__, 'transformers', transformers.__version__, 'cuda', torch.cuda.is_available())" || return 1
  { uv pip list -p "$VENV/bin/python"; uv pip list -p "$TVENV/bin/python"; } 2>/dev/null \
    | grep -i -E "^(vllm|torch|transformers|speculators|datasets|flashinfer-python) " || true
}
stage_prompts(){
  if [ -s "$W/data/ft_prompts.jsonl" ] && [ "${REBUILD_PROMPTS:-0}" != 1 ]; then
    echo "[prompts] using existing $W/data/ft_prompts.jsonl ($(wc -l < "$W/data/ft_prompts.jsonl") rows)"; return 0
  fi
  tpy "$FT/build_prompts.py" --out "$W/data/ft_prompts.jsonl" --stats "$W/data/ft_prompts_stats.json" \
    --bench "$SPEC/data/prompts.jsonl"
}
stage_predownload(){
  TDIR=$(snap "$TARGET_MODEL" "$TARGET_REV") && ZDIR=$(snap "$ZLAB" "$ZLAB_REV") || return 1
  echo "[predownload] target $TDIR"; echo "[predownload] z-lab $ZDIR"
}
stage_responses(){
  local lim=(); [ "$GEN_LIMIT" != 0 ] && lim=(--limit "$GEN_LIMIT")
  vpy "$FT/gen_responses.py" --prompts "$W/data/ft_prompts.jsonl" --out "$W/data/responses.jsonl" \
    --stats "$W/data/responses_stats.json" --max-model-len "$SEQ" ${lim[@]+"${lim[@]}"} || return 1
  [ "$DRY" = 1 ] && return 0
  "$VENV/bin/python" - "$W/data/responses_stats.json" "${GEN_LIMIT}" <<'EOF' || return 1
import json, sys
s = json.load(open(sys.argv[1])); lim = int(sys.argv[2])
want = min(s["n_prompts"], lim) if lim else s["n_prompts"]
got = s["n_rows"] + len(s["skipped_too_long"])
print(f"[responses] rows {s['n_rows']} + skipped {len(s['skipped_too_long'])} of {want}; totals {s['totals']}")
sys.exit(0 if got >= want else 1)
EOF
}
stage_convert(){
  tpy "$FT/convert_zlab.py" to-spec --zlab "$ZDIR" --verifier "$TDIR" --out "$W/zlab_spec" || return 1
  tpy "$FT/convert_zlab.py" export --ckpt "$W/zlab_spec" --zlab "$ZDIR" --out "$W/export_untuned" || return 1
  tpy "$FT/convert_zlab.py" verify --a "$ZDIR" --b "$W/export_untuned" --values | tee "$W/results/verify_untuned.json" || return 1
  ( cd "$FT" && tpy -m pytest -q -p no:cacheprovider test_convert_parity.py ) || return 1
  tpy "$FT/parity_real.py" --zlab "$ZDIR" --spec "$W/zlab_spec" --verifier "$TDIR" --out "$W/results/parity_real.json"
}
stage_parity_vllm(){  # our export of the untouched weights must serve exactly like z-lab's repo in vLLM 0.34
  local args=(--target qwen3.8-27b --langs en,th,de --per-lang 4 --max-tokens 128 --c1-per-lang 0 --eager
              --out "$W/parity_runs" --drafter "dflash-cis0=$W/export_untuned")
  rm -rf "$W/parity_runs"
  ( cd "$SPEC" && vpy specbench.py run --method dflash-zlab "${args[@]}" && killeng
    vpy specbench.py run --method dflash-cis0 "${args[@]}" ) > "$W/logs/parity_vllm.log" 2>&1 || { tail -n 30 "$W/logs/parity_vllm.log"; return 1; }
  killeng
  tpy "$FT/ft_tools.py" parity-runs "$W/parity_runs/qwen3.8-27b/dflash-zlab" "$W/parity_runs/qwen3.8-27b/dflash-cis0" \
    | tee "$W/results/parity_vllm.json" || return 1
  [ "$DRY" = 1 ] || rm -rf "$W/export_untuned"     # bitwise = z-lab's release (verified): free 3.9 GB of disk
}
stage_prepare(){
  ( cd "$W" && run "$TVENV/bin/speculators" prepare-data --model "$TDIR" --data "$W/data/responses.jsonl" \
      --output "$W/prep" --seq-length "$SEQ" --num-preprocessing-workers 8 --overwrite ) 2>&1 | tail -n 15
}
stage_smoke_train(){
  hs_start || return 1
  rm -rf "$W/ckpt_smoke" "$W/logs/steps_smoke.tsv"*
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CIS_STEP_LOG="$W/logs/steps_smoke.tsv" tpy "$FT/train_ft.py" $(train_args "$W/ckpt_smoke" --max-steps "$SMOKE_STEPS" \
      --epochs 1 --no-resume-from-checkpoint --log-freq 1) > "$W/logs/train_smoke.log" 2>&1 || { tail -n 40 "$W/logs/train_smoke.log"; return 1; }
  [ "$DRY" = 1 ] && return 0
  grep -E "cis:|Cast |val|loss" "$W/logs/train_smoke.log" | tail -n 12
  tpy "$FT/ft_tools.py" project --step-log "$W/logs/steps_smoke.tsv" --epochs "$EPOCHS" --max-hours "$MAX_TRAIN_H" \
    | tee "$W/results/train_projection.json" || return 1
  local last; last=$(tpy "$FT/ft_tools.py" latest-ckpt "$W/ckpt_smoke") || return 1
  tpy "$FT/convert_zlab.py" export --ckpt "$last" --zlab "$ZDIR" --out "$W/export_smoke" || return 1
  tpy "$FT/convert_zlab.py" verify --a "$ZDIR" --b "$W/export_smoke" | grep -q '"ok": true' || return 1
  nvidia-smi --query-gpu=memory.used,memory.total --format=csv
  rm -rf "$W/ckpt_smoke" "$W/export_smoke"*
}
ckpt_guard(){  # copy each newly completed checkpoint to ckpt_bak (an in-place save can be cut by a preemption)
  local seen=""
  while sleep 60; do
    local d st; d=$("$TVENV/bin/python" "$FT/ft_tools.py" latest-ckpt "$W/ckpt" 2>/dev/null) || continue
    st="$(basename "$d") $(cat "$d/training_state.json" 2>/dev/null)"; [ "$st" = "$seen" ] && continue
    rm -rf "$W/ckpt_bak.tmp"; cp -a "$d" "$W/ckpt_bak.tmp" && "$TVENV/bin/python" "$FT/ft_tools.py" ckpt-ok "$W/ckpt_bak.tmp" \
      && rm -rf "$W/ckpt_bak" && mv "$W/ckpt_bak.tmp" "$W/ckpt_bak" && basename "$d" > "$W/ckpt_bak/NAME" && seen=$st \
      && echo "[guard] backed up $st"
  done
}
restore_ckpt(){  # before (re)starting training: drop partial/interrupted dirs, restore the backup if it is newer
  [ -d "$W/ckpt" ] || return 0
  rm -rf "$W/ckpt/interrupted"
  for d in "$W"/ckpt/[0-9]*; do
    [ -d "$d" ] || continue
    "$TVENV/bin/python" "$FT/ft_tools.py" ckpt-ok "$d" || { echo "[restore] incomplete $d removed"; rm -rf "$d"; }
  done
  if [ -f "$W/ckpt_bak/NAME" ]; then
    local n; n=$(cat "$W/ckpt_bak/NAME")
    if [ ! -d "$W/ckpt/$n" ]; then echo "[restore] restoring $n from ckpt_bak"; cp -a "$W/ckpt_bak" "$W/ckpt/$n"; rm -f "$W/ckpt/$n/NAME"; fi
  fi
}
stage_train(){
  local extra=() ms
  if [ "$DRY" != 1 ]; then
    ms=$("$TVENV/bin/python" -c "import json; print(json.load(open('$W/results/train_projection.json'))['max_steps'])") || return 1
    [ "$ms" != 0 ] && { extra=(--max-steps "$ms"); echo "[train] time cap: --max-steps $ms (${MAX_TRAIN_H} h)"; }
    restore_ckpt
  fi
  hs_start || return 1
  local guard=""
  if [ "$DRY" != 1 ]; then ckpt_guard > "$W/logs/ckpt_guard.log" 2>&1 & guard=$!; BG_PIDS="$BG_PIDS $guard"; fi
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CIS_STEP_LOG="$W/logs/steps_train.tsv" tpy "$FT/train_ft.py" $(train_args "$W/ckpt" ${extra[@]+"${extra[@]}"}) \
    >> "$W/logs/train.log" 2>&1 || { tail -n 40 "$W/logs/train.log"; return 1; }
  [ -n "$guard" ] && kill "$guard" 2>/dev/null
  [ "$DRY" = 1 ] || grep -E "val|Validation|best" "$W/logs/train.log" | tail -n 10
  hs_stop
}
stage_export(){
  hs_stop
  local last; last=$(tpy "$FT/ft_tools.py" latest-ckpt "$W/ckpt") || return 1
  [ "$DRY" = 1 ] && last="$W/ckpt/1"
  echo "[export] from $last ($(cat "$last/training_state.json" 2>/dev/null))"
  tpy "$FT/convert_zlab.py" export --ckpt "$last" --zlab "$ZDIR" --out "$W/export" || return 1
  [ "$DRY" = 1 ] && return 0
  tpy "$FT/convert_zlab.py" verify --a "$ZDIR" --b "$W/export" | tee "$W/results/verify_export.json" | grep -q '"ok": true'
}
stage_specbench(){  # completed methods in $SPEC_OUT are skipped (same VM: baseline/mtp/dflash-zlab from the bench)
  [ "$DRY" = 1 ] || rm -rf "$SPEC_OUT/qwen3.8-27b/dflash-cis"      # never reuse a run of an earlier export
  ( cd "$SPEC" && OUT="$SPEC_OUT" TARGET=qwen3.8-27b METHODS="baseline mtp dflash-zlab dflash-cis" \
      EXTRA="--drafter dflash-cis=$W/export" run bash run_probe.sh ) > "$W/logs/specbench_ft.log" 2>&1
  grep -E "^=== |METHOD_FAILED|specbench. done" "$W/logs/specbench_ft.log" | tail -n 12
  [ "$DRY" = 1 ] && return 0
  grep -q "ALL_DONE failed=\[\]" "$W/logs/specbench_ft.log"
}
stage_sanity_en(){  # thinking-on English (the other serving mode), 25 prompts: AL of z-lab vs ours (informational)
  local args=(--target qwen3.8-27b --thinking --langs en --c1-per-lang 0 --out "$W/runs_think_en"
              --drafter "dflash-cis=$W/export")
  rm -rf "$W/runs_think_en"
  ( cd "$SPEC" && vpy specbench.py run --method dflash-zlab "${args[@]}" && killeng
    vpy specbench.py run --method dflash-cis "${args[@]}" ) > "$W/logs/sanity_en.log" 2>&1 || { tail -n 30 "$W/logs/sanity_en.log"; return 1; }
  killeng
  tpy "$FT/ft_tools.py" al "$W/runs_think_en/qwen3.8-27b/dflash-zlab" "$W/runs_think_en/qwen3.8-27b/dflash-cis" \
    | tee "$W/results/sanity_en_thinking.json"
}
stage_tables(){
  tpy "$FT/ft_tools.py" summary --results "$SPEC_OUT/results.json" --out "$W/results/ft_summary.json" || return 1
  [ "$DRY" = 1 ] && return 0
  cp "$SPEC_OUT/results.json" "$W/results/specbench_results.json"; cp "$SPEC_OUT/specbench_tables.md" "$W/results/"
  cp "$W"/data/*stats*.json "$W/results/" 2>/dev/null; cp "$W"/export.export_info.json "$W/results/" 2>/dev/null
  cp "$W/ckpt/run.yaml" "$W/ckpt/train_command.txt" "$W/results/" 2>/dev/null
  cp "$W"/logs/*.log "$W"/logs/*.tsv "$W"/logs/*.csv "$W/stage_times.tsv" "$W/results/" 2>/dev/null
  tar czf "$W/ft_results.tgz" -C "$W" results && ls -la "$W/ft_results.tgz"
}

# ------------------------------------------------------------------------------------------------ main
stamp "start W=$W stages: $STAGES"
# optional hard cap on VM time (AUTO_SHUTDOWN=1; a stop/start clears scheduled shutdowns)
[ "$DRY" = 1 ] || [ "${AUTO_SHUTDOWN:-0}" != 1 ] || { sudo shutdown -c 2>/dev/null; sudo shutdown -h "+${MAX_VM_MIN:-780}" 2>/dev/null; }
for s in ${FORCE_STAGES:-}; do rm -f "$W/stamps/$s.done"; done
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader -l 30 >> "$W/logs/gpu.csv" 2>/dev/null & BG_PIDS="$BG_PIDS $!"
TDIR=""; ZDIR=""
for s in $STAGES; do
  if [ "$s" != install ] && [ "$s" != prompts ] && [ -z "$TDIR" ] && [ "$DRY" != 1 ]; then
    TDIR=$(snap "$TARGET_MODEL" "$TARGET_REV" 2>/dev/null | tail -n 1); ZDIR=$(snap "$ZLAB" "$ZLAB_REV" 2>/dev/null | tail -n 1)
  fi
  [ "$DRY" = 1 ] && { TDIR=${TDIR:-/hf/target}; ZDIR=${ZDIR:-/hf/zlab}; }
  if [ -f "$W/stamps/$s.done" ]; then stamp "skip $s (done $(cat "$W/stamps/$s.done"))"; continue; fi
  stamp "$s"
  t0=$(date +%s)
  "stage_$s" || fail "$s"
  if [ "$GEN_LIMIT" != 0 ] && [[ " responses prepare smoke_train train " == *" $s "* ]]; then
    echo "[stage] $s ran on a GEN_LIMIT=$GEN_LIMIT subset: not stamped (the full run redoes it, reusing rows)"
  else
    date '+%F %T' > "$W/stamps/$s.done"
  fi
  printf '%s\t%s\n' "$s" "$(( $(date +%s) - t0 ))" >> "$W/stage_times.tsv"
done
hs_stop
power_off_later
stamp "ALL_DONE"
