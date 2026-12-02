# Third-party notices

The code in this repository is released under Apache-2.0 (see `LICENSE`). It downloads, but does not redistribute,
the models, datasets and software below. Revisions are the ones used for the published results.

## Models

| model | revision | licence | role |
|---|---|---|---|
| [`Qwen/Qwen3.8-27B-FP8`](https://huggingface.co/Qwen/Qwen3.8-27B-FP8) | `c3a462cc3d38cf351f3b26cbd763469eeb74ef81` | Apache-2.0 | target model; its built-in MTP head is the `mtp` method |
| [`z-lab/Qwen3.8-27B-DFlash2`](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2) | `50307d4c4cde6860d4eee73e2547cd786fe8e8a4` | Apache-2.0 | drafter; initial weights of the fine-tuning study |
| [`incoai/Qwen3.8-27B-DFlash2`](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2) | `015e795645c74b1a0eeef3b570031fb62e769bc5` | Apache-2.0 | drafter |
| [`RedHatAI/Qwen3.8-27B-speculator.dflash2`](https://huggingface.co/RedHatAI/Qwen3.8-27B-speculator.dflash2) | `2981a6bd815c90f128ebe1e54eefccd484ded5d2` | Apache-2.0 | drafter |
| [`RedHatAI/Qwen3.8-27B-speculator.dspark`](https://huggingface.co/RedHatAI/Qwen3.8-27B-speculator.dspark) | `87ca2fdc67f316f6c1f9ebc7ef7bbb0ad299a4ce` | Apache-2.0 | drafter |

`specbench.py` also registers configurations for `Qwen/Qwen3.5-9B`, `google/gemma-4-26B-A4B-it` and their public
drafters (revisions pinned in the file). They are not part of the published results.

## Benchmark prompts (`prompts.py`, `data/prompts.jsonl`)

Each of the 500 rows records its source, source id, dataset revision, licence and a licence note.

| dataset | revision | licence | rows | notes |
|---|---|---|---:|---|
| [`CohereLabs/m-ArenaHard`](https://huggingface.co/datasets/CohereLabs/m-ArenaHard) | `ab393a96cd0b134a1acfa96e080af31e5e73a393` | Apache-2.0 | 160 | Google-Translate (v3) translations of lmarena arena-hard-auto v0.1 prompts |
| [`CohereLabs/aya_evaluation_suite`](https://huggingface.co/datasets/CohereLabs/aya_evaluation_suite) | `e69f652e99144bf9e5019caa6c940fa1e9a24ba3` | Apache-2.0 | 150 | 200 prompts selected from databricks-dolly-15k (CC-BY-SA-3.0), machine-translated with NLLB; `dolly_human_edited` post-edited by fluent speakers |
| [`CohereLabs/Global-MMLU`](https://huggingface.co/datasets/CohereLabs/Global-MMLU) | `0e619dbeb34206cd48705a1a0ea7fb21cae09993` | Apache-2.0 | 90 | translations (machine translation and community post-edits) of MMLU (MIT) |
| [`google/wmt24pp`](https://huggingface.co/datasets/google/wmt24pp) | `fd7405c06494bc66a57b25f55d217a72f96e60dc` | Apache-2.0 | 100 | WMT24++ English sources with human reference translations |

## Fine-tuning study data (`finetune/build_prompts.py`)

The prompts and the target model's responses used for the fine-tuning study are not redistributed, and the fine-tuned
weights are not released. `results/ft_prompts_stats.json` records counts and filters only.

| dataset | revision | licence | rows used | notes |
|---|---|---|---:|---|
| [`allenai/WildChat-4.8M`](https://huggingface.co/datasets/allenai/WildChat-4.8M) | `c827c6df8fcf008219ffaffa4d1dd77491099367` | ODC-BY | 36,082 | first user turn; conversations flagged toxic or redacted are dropped |
| [`CohereLabs/aya_dataset`](https://huggingface.co/datasets/CohereLabs/aya_dataset) | `f9ea04583f02a8f86404ff6c58bf75fe637df8a2` | Apache-2.0 | 3,905 (with oasst2) | human-written `inputs`, train split |
| [`OpenAssistant/oasst2`](https://huggingface.co/datasets/OpenAssistant/oasst2) | `179dd21fc55192153d94adb0e0ce8f69e222bf75` | Apache-2.0 | (above) | root prompter messages: not deleted, review passed, not synthetic |

## Software

| software | version | licence | use |
|---|---|---|---|
| [vLLM](https://github.com/vllm-project/vllm) | 0.34.0 | Apache-2.0 | serving, speculative decoding, metrics, hidden-state extraction |
| [speculators](https://github.com/vllm-project/speculators) | commit `9a74c673c42b8c255336bf0df4353c71b5b9bb6a` | Apache-2.0 | DFlash2 training (cloned by `finetune/run_finetune.sh`) |
| [z-lab/dflash](https://github.com/z-lab/dflash) | commit `07ebd93db9f472af339b644bb70221ad8428328a` | MIT | reference DFlash2 model code for conversion parity (cloned by `finetune/run_finetune.sh`) |
| PyTorch, Transformers, FlashInfer, huggingface_hub, pandas, pyarrow, matplotlib, pytest | as installed | BSD-3-Clause / Apache-2.0 / Apache-2.0 / Apache-2.0 / BSD-3-Clause / Apache-2.0 / PSF-based / MIT | runtime and tests |

The resource classes follow Joshi et al. (2020), "The State and Fate of Linguistic Diversity and Inclusion in the
NLP World" (ACL 2020).
