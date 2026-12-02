# Multilingual fine-tune of z-lab DFlash2 for Qwen3.8-27B

Code for the fine-tuning study in the main [README](../README.md): the target model answers ~40k multilingual prompts,
and `z-lab/Qwen3.8-27B-DFlash2` is fine-tuned on those answers with
[vllm-project/speculators](https://github.com/vllm-project/speculators), then exported back to z-lab's layout and
benchmarked with ML-SpecBench. Results are in `../results/ft_*.json`; the weights are not released.

| file | what |
|---|---|
| `build_prompts.py` | ~40k prompts from WildChat-4.8M (ODC-BY), aya_dataset and oasst2 (Apache-2.0), per-row source, revision and licence; decontaminated against the 500 benchmark prompts |
| `gen_responses.py` | vLLM 0.34 + Qwen3.8-27B-FP8 answers every prompt and writes speculators-format rows (`input_ids`, `loss_mask`); resumes after preemption |
| `convert_zlab.py` | z-lab DFlash2 <-> speculators `dflash2` (`to-spec`, `export`, `verify`) |
| `train_ft.py` | `python -m speculators.train` plus two memory patches for sharing one GPU with the hidden-state server, and a step-time log |
| `parity_real.py` | real-weights parity on the GPU: z-lab reference model vs the converted model, gated in fp32 |
| `parity_diag.py`, `parity_precision.py` | diagnostics: loaded-parameter audit, per-module activation diff, bf16 paths vs fp32 |
| `ft_tools.py` | step-time projection, checkpoint integrity, vLLM parity of two runs, summary against the reference drafter and MTP |
| `run_finetune.sh`, `launch_vm_ft.sh` | the resumable stage chain and its launcher |
| `test_*.py` | CPU tests |

`../specbench.py --drafter NAME=PATH[:METHOD[:K]]` registers a local drafter directory as a benchmark method; the run
records the drafter's sha256 in its `meta.json`.

## Pins

- Target `Qwen/Qwen3.8-27B-FP8` @ `c3a462cc3d38cf351f3b26cbd763469eeb74ef81`; drafter `z-lab/Qwen3.8-27B-DFlash2` @
  `50307d4c4cde6860d4eee73e2547cd786fe8e8a4`.
- speculators @ `9a74c673c42b8c255336bf0df4353c71b5b9bb6a`; z-lab `dflash` code @ `07ebd93db9f472af339b644bb70221ad8428328a`
  (reference model for parity); vLLM 0.34.0 for responses, hidden states and the benchmark.
- Data: `allenai/WildChat-4.8M` @ `c827c6d`, `CohereLabs/aya_dataset` @ `f9ea045`, `OpenAssistant/oasst2` @ `179dd21`
  (full revisions in `build_prompts.py` and `../results/ft_prompts_stats.json`).

## Recipe

- **Data.** 30% English, the 19 benchmark languages, and 20 further languages at 200 prompts each. Decontamination:
  exact match and word 13-grams for every language, character n-grams for zh (10), ja and ko (13) and th (20).
- **Responses.** Temperature 0.7, top-p 0.95, top-k 20, up to 768 new tokens, prompt plus output at most 4,096 tokens,
  thinking on for about 15% of rows (chosen by a hash of the row id). The trainer's targets are the target model's full
  next-token distribution recomputed from hidden states, so sampling only chooses which contexts the drafter sees.
- **Hidden states** come online from a vLLM server (`extract_hidden_states`) on the same GPU, so nothing large is
  written to disk. Auxiliary layers `[6, 20, 34, 48, 62]` (z-lab `target_layer_ids` + 1).
- **Training.** From the converted z-lab weights; loss `ce` with D-PACE position weighting, selector miss policy
  `strict`; Muon (2D weights) at 2.5e-4 and AdamW at 5e-5, weight decay 0, cosine schedule, 4% warmup; 2 epochs,
  sequence length 4,096, 512 anchors, gradient checkpointing, 2% validation, 8 checkpoints per epoch.
- **Memory.** The FP8 hidden-state server and the trainer share one H100 80GB. `train_ft.py` stores the frozen
  embedding in bf16 (`CIS_PRECAST_EMBED`) and ties the frozen verifier LM head to the identical `lm_head` tensor
  (`CIS_TIE_HEADS`); both are on by default and can be switched off with `=0`.
- **Export.** The latest checkpoint is written in z-lab's layout (identical `config.json`, the same 81 tensors in
  bf16) and served by vLLM with `{"method": "dflash"}`.

## Conversion parity

- CPU (`test_convert_parity.py`): a small random DFlash2 with sliding-window non-causal layers gives identical draft
  hidden states, unary logits (fp32, atol 2e-5) and selector paths in z-lab's reference model and in speculators;
  export of untouched weights is bitwise identical. The test fails if causality is flipped or a conv kernel is
  perturbed.
- GPU, real weights (`../results/ft_parity_real.json`): fp32 min cosine 0.99999988, top-1 and selector-path agreement
  100% at context 512 and 3,000.
- vLLM (`../results/ft_parity_vllm.json`): our export of the untouched weights serves with exactly the same
  acceptance histograms and outputs as z-lab's repository on 12 prompts.
- In bf16 on random context features, every path drifts from the fp32 result; at context 3,000 z-lab's SDPA path
  reaches a min cosine of 0.33 and speculators' bf16 paths 0.9955-0.998 (`../results/ft_parity_precision.json`). The
  parity gate is therefore fp32. Diagnostics: `parity_diag.py`, `parity_precision.py`.

## Run

One H100 80GB, CUDA 13, `uv` on `PATH`, after the benchmark has run in the repository root (its `runs/` is reused):

```bash
uv venv .venv -p 3.12 && uv pip install -p .venv "vllm==0.34.0"        # in the repository root, if not done
W=/path/to/workdir bash finetune/run_finetune.sh > ft.log 2>&1
# smoke first: everything up to a 40-step training run on 512 prompts
GEN_LIMIT=512 STAGES="install prompts predownload responses convert parity_vllm prepare smoke_train" \
  W=/path/to/workdir bash finetune/run_finetune.sh > ft_smoke.log 2>&1
```

Stages: `install prompts predownload responses convert parity_vllm prepare smoke_train train export specbench sanity_en
tables`. Each writes a stamp and is skipped on re-run, so after a preemption the same command resumes (responses per
chunk, training from the last checkpoint). Knobs: `EPOCHS`, `LR`, `MUON_LR`, `ANCHORS`, `SEQ`, `MAX_TRAIN_H`,
`HS_GPU_MEM`, `STAGES`, `FORCE_STAGES`, `SPEC_OUT`, `DRY=1` (print commands only), `AUTO_SHUTDOWN=1` (opt-in VM
power-off cap). Outputs: `$W/results/` and `$W/ft_results.tgz`.

## Tests (CPU)

```bash
pip install pytest pandas pyarrow
pytest -q test_build_prompts.py test_finetune_cpu.py test_convert_parity.py
```

Without `torch`, `transformers`, speculators @ `9a74c673` and z-lab `dflash` @ `07ebd93` installed, the parity tests
and the trainer-flag part of the chain test are skipped.
