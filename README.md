# ML-SpecBench

Public speculative-decoding drafters for Qwen3.8-27B lose most of their advantage outside English. Across 20 languages on one H100 with vLLM 0.34, the strongest public drafter (z-lab DFlash2) accepts 3.88 tokens per verification step in English and 2.61 on average in the other 19 languages, below the model's built-in MTP head (2.97 and 2.70); at concurrency 8 it is slower than the MTP head in 17 of 20 languages. Fine-tuning that drafter on multilingual data raises its non-English mean to 2.78 and leaves it faster than the MTP head in 4 of 20 languages.

## Results

Mean accepted length (tokens per verification step, including the bonus token) and the number of languages in which output throughput at concurrency 8 exceeds the MTP head's. Target `Qwen/Qwen3.8-27B-FP8`, greedy decoding, thinking off.

| method | k | English | non-English (mean of 19) | faster than MTP at c8 |
|---|---:|---:|---:|---:|
| MTP head built into the target | 3 | 2.97 | 2.70 | reference |
| [z-lab/Qwen3.8-27B-DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2) @ `50307d4` | 7 | 3.88 | 2.61 | 3 of 20 |
| [incoai/Qwen3.8-27B-DFlash2](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2) @ `015e795` | 7 | 3.88 | 2.61 | 3 of 20 |
| [RedHatAI/Qwen3.8-27B-speculator.dflash2](https://huggingface.co/RedHatAI/Qwen3.8-27B-speculator.dflash2) @ `2981a6b` | 7 | 3.77 | 2.27 | 1 of 20 |
| [RedHatAI/Qwen3.8-27B-speculator.dspark](https://huggingface.co/RedHatAI/Qwen3.8-27B-speculator.dspark) @ `87ca2fd` | 7 | 3.63 | 2.12 | 1 of 20 |
| z-lab DFlash2 + multilingual fine-tune (study, not released) | 7 | 3.92 | 2.78 | 4 of 20 |

The z-lab and incoai repositories hold the same weights and give identical acceptance in every language. On the content-identical subset (instruct and translation items, the same source text in all 20 languages), z-lab DFlash2 goes from 3.96 in English to 2.33 elsewhere, and the MTP head from 3.02 to 2.60. Danish and Swahili are among the three lowest languages for every public drafter.

Per language, for the MTP head, z-lab DFlash2 and the fine-tune: accepted length, MTP output tokens/s at concurrency 8, and each drafter's throughput relative to it. Class is the Joshi et al. (2020) resource class.

| language | class | MTP | z-lab DFlash2 | fine-tune | MTP tok/s | z-lab vs MTP | fine-tune vs MTP |
|---|---:|---:|---:|---:|---:|---:|---:|
| English (en) | 5 | 2.97 | 3.88 | 3.92 | 827 | +19.0% | +17.1% |
| Chinese (zh) | 5 | 2.83 | 3.05 | 3.02 | 790 | −10.8% | −8.8% |
| Spanish (es) | 5 | 2.86 | 3.59 | 3.53 | 783 | +12.8% | +6.0% |
| French (fr) | 5 | 2.86 | 3.56 | 3.55 | 797 | +11.7% | +9.5% |
| German (de) | 5 | 2.74 | 3.12 | 3.14 | 791 | −2.5% | −0.1% |
| Japanese (ja) | 5 | 2.65 | 2.65 | 2.65 | 719 | −8.2% | −10.1% |
| Arabic (ar) | 5 | 2.66 | 2.68 | 2.74 | 704 | −7.3% | −6.8% |
| Portuguese (pt) | 4 | 2.79 | 3.01 | 3.12 | 805 | −4.8% | +0.3% |
| Russian (ru) | 4 | 2.83 | 2.89 | 2.91 | 800 | −12.9% | −12.1% |
| Korean (ko) | 4 | 2.67 | 2.45 | 2.56 | 715 | −17.7% | −11.9% |
| Hindi (hi) | 4 | 2.75 | 2.48 | 2.80 | 807 | −18.5% | −5.9% |
| Turkish (tr) | 4 | 2.70 | 2.26 | 2.51 | 750 | −24.7% | −18.1% |
| Vietnamese (vi) | 4 | 2.84 | 2.81 | 2.97 | 802 | −14.3% | −7.8% |
| Polish (pl) | 4 | 2.77 | 2.37 | 2.62 | 758 | −25.1% | −18.3% |
| Indonesian (id) | 3 | 2.77 | 2.72 | 2.90 | 800 | −16.9% | −10.5% |
| Ukrainian (uk) | 3 | 2.80 | 2.36 | 2.73 | 834 | −28.6% | −17.2% |
| Danish (da) | 3 | 2.36 | 1.87 | 2.06 | 625 | −26.9% | −21.1% |
| Thai (th) | 3 | 2.42 | 1.94 | 2.15 | 649 | −23.9% | −17.6% |
| Bengali (bn) | 3 | 2.68 | 1.98 | 2.55 | 702 | −29.7% | −13.7% |
| Swahili (sw) | 2 | 2.28 | 1.88 | 2.24 | 621 | −22.3% | −8.1% |

![Accepted length by language](figures/fig1_accepted_length.png)

![Throughput at concurrency 8 relative to the MTP head](figures/fig2_c8_vs_mtp.png)

![English and non-English accepted length for every method](figures/fig3_en_vs_non_en.png)

Every method, every language, concurrency 1 and 8, acceptance histograms, accepted length by prompt kind and output equality are in [`results/`](results/): `specbench_tables.md` (all tables), `specbench_results.json` (raw), `per_language.csv` and `summary.csv`.

## Method

**Target and serving.** `Qwen/Qwen3.8-27B-FP8` @ `c3a462cc3d38cf351f3b26cbd763469eeb74ef81` (Apache-2.0) on one NVIDIA H100 80GB HBM3, vLLM 0.34.0, torch 2.14.0+cu130, transformers 5.22.2, FlashInfer 0.7.3, Python 3.12.3. Greedy decoding, at most 384 output tokens, thinking off, prefix caching off, `max_model_len` 8192, `max_num_seqs` 8, GPU memory utilization 0.90. Each method runs in its own process.

**Methods.** No speculation; the target's built-in MTP head (`{"method": "mtp", "num_speculative_tokens": 3}`); and four public drafters at pinned revisions with `num_speculative_tokens` 7, as their cards recommend:

| drafter | method | revision | licence |
|---|---|---|---|
| `z-lab/Qwen3.8-27B-DFlash2` | `dflash` | `50307d4c4cde6860d4eee73e2547cd786fe8e8a4` | Apache-2.0 |
| `incoai/Qwen3.8-27B-DFlash2` | `dflash` | `015e795645c74b1a0eeef3b570031fb62e769bc5` | Apache-2.0 |
| `RedHatAI/Qwen3.8-27B-speculator.dflash2` | `dflash` | `2981a6bd815c90f128ebe1e54eefccd484ded5d2` | Apache-2.0 |
| `RedHatAI/Qwen3.8-27B-speculator.dspark` | `dspark` | `87ca2fdc67f316f6c1f9ebc7ef7bbb0ad299a4ce` | Apache-2.0 |

**Prompts.** 20 languages (English, Chinese, Spanish, French, German, Japanese, Arabic, Portuguese, Russian, Korean, Hindi, Turkish, Vietnamese, Polish, Indonesian, Ukrainian, Danish, Thai, Bengali, Swahili) x 25 prompts = 500, built by `prompts.py` from four Apache-2.0 dataset releases at pinned revisions. Each block uses the same source items in every language:

| kind | per language | source | licence |
|---|---:|---|---|
| chat | 10 | `CohereLabs/m-ArenaHard` (machine-translated arena-hard-auto v0.1 prompts) | Apache-2.0 |
| instruct | 5 | `CohereLabs/aya_evaluation_suite`, Dolly subset (NLLB translations; human-edited for ar, es, fr, hi, ru) | Apache-2.0 (Dolly-15k: CC-BY-SA-3.0) |
| reasoning | 5 | `CohereLabs/Global-MMLU`, with a "think step by step, answer in <language>" instruction | Apache-2.0 (MMLU: MIT) |
| translation | 5 | `google/wmt24pp`, English into the target language | Apache-2.0 |

Bengali and Swahili lack m-ArenaHard, and Danish and Thai also lack Global-MMLU; those slots take additional Dolly items (10 rows in bn and sw, 15 in da and th). Every row records its source, source id, dataset revision, licence and licence note. The set is deterministic; its content hash is recorded in `data/prompts_stats.json`. The prompts are also published as the [`Cis-Labs/ML-SpecBench`](https://huggingface.co/datasets/Cis-Labs/ML-SpecBench) dataset.

**Metrics.**
- *Accepted length* = 1 + accepted draft tokens / verification steps, from vLLM's per-request speculative-decoding histograms (`per_request_spec_decode_metrics="summary"`), measured over all 25 prompts per language. vLLM's aggregate Prometheus counters, read before and after each language, agree with the per-request values in every run (maximum absolute difference 0.000).
- *Non-English* is the unweighted mean over the 19 languages other than English.
- *Throughput at concurrency 8*: all 25 prompts of a language in static waves of 8 requests; output tokens divided by wall time.
- *Throughput at concurrency 1*: 3 prompts per language (chat, instruct, translation), one at a time. Reported in `results/`.
- *Faster than MTP at c8*: the method's concurrency-8 output tokens/s for that language exceeds the MTP head's.
- Output equality against the no-speculation run and the share of answers in the prompt's language are reported per language in `results/specbench_tables.md`.

## Fine-tuning study

We fine-tuned `z-lab/Qwen3.8-27B-DFlash2` on the target model's own answers to multilingual prompts, to test whether the non-English gap is a property of the drafter's training data.

- **Prompts:** 39,987 first user turns: 12,000 English, 23,987 across the 19 benchmark languages, and 200 in each of 20 further languages. 36,082 come from `allenai/WildChat-4.8M` (ODC-BY) and 3,905 from `CohereLabs/aya_dataset` and `OpenAssistant/oasst2` (Apache-2.0). All were decontaminated against the 500 benchmark prompts (exact match, word 13-grams, character n-grams for zh, ja, ko and th).
- **Responses:** the FP8 target answered 39,983 of them (four exceeded the length limit) with 20,804,482 output tokens, sampled at temperature 0.7, top-p 0.95, top-k 20, at most 768 tokens, thinking on for 5,905 rows.
- **Training:** `vllm-project/speculators` @ `9a74c673`, initialised from the z-lab weights, with target hidden states served online by vLLM from the same FP8 checkpoint. 2 epochs of 7,398 steps, sequence length 4,096, 512 anchors, cross-entropy with D-PACE position weighting and the strict selector policy, Muon at 2.5e-4 and AdamW at 5e-5, no weight decay, cosine schedule with 4% warmup, on one H100. The exported checkpoint has z-lab's configuration and tensor layout and is served by vLLM with `method: dflash`, `k` 7.

Results, from the same benchmark run conditions:

- English accepted length 3.92 (z-lab 3.88); non-English mean 2.78 (z-lab 2.61, MTP head 2.70).
- The largest gains are in the languages where the public drafter was weakest: Bengali 1.98 to 2.55, Ukrainian 2.36 to 2.73, Swahili 1.88 to 2.24, Hindi 2.48 to 2.80.
- Chinese, Spanish, French, German, Japanese and Russian, where the public drafter was already strong, change by between −0.06 and +0.03.
- Accepted length is above the MTP head's in 11 of 20 languages, but concurrency-8 throughput is above it in 4 (English, Spanish, French, Portuguese; the Portuguese margin is 0.3%).
- With thinking on, on the 25 English prompts, accepted length is 3.75 against z-lab's 3.72.

The study shows that targeted multilingual data recovers part of the gap without costing English, and that acceptance gains of this size do not yet translate into wins over the MTP head at concurrency 8, where the one-layer MTP draft is cheap. The fine-tuned weights are not released. Code, configuration and summaries are in [`finetune/`](finetune/) and [`results/`](results/) (`ft_*.json`).

## Reproduce

Benchmark, on a machine with one H100 80GB and CUDA 13:

```bash
git clone https://github.com/Cis-Labs-Hub/ml-specbench && cd ml-specbench
uv venv .venv -p 3.12 && uv pip install -p .venv "vllm==0.34.0" huggingface_hub pandas pyarrow
source .venv/bin/activate
python prompts.py --out data/prompts.jsonl          # rebuilds the 500 prompts; the content sha256 it prints (also in data/prompts_stats.json) must be 57b92c21f34c..., the file's sha256 7c144e94462a...
TARGET=qwen3.8-27b METHODS="baseline mtp dflash-zlab dflash-incoai dflash-redhat dspark-redhat" \
  bash run_probe.sh > specbench.log 2>&1         # writes runs/results.json and runs/specbench_tables.md
```

`launch_vm.sh` wraps the same chain with the CUDA toolkit on `PATH`, which FlashInfer's FP8 GEMM JIT needed on our image. A single method: `python specbench.py run --target qwen3.8-27b --method dflash-zlab --prompts data/prompts.jsonl --out runs`.

Fine-tuning study, on one H100 80GB after the benchmark run (it reuses `runs/`):

```bash
W=/path/to/workdir bash finetune/run_finetune.sh > ft.log 2>&1
```

See [`finetune/README.md`](finetune/README.md) for stages, knobs and resumption after preemption.

Derived tables, figures and the number check, on any CPU machine:

```bash
python results/export_tables.py      # per_language.csv, summary.csv, readme_tables.md, hf_dataset/results.jsonl
python results/check_numbers.py      # asserts every number in this README against results/specbench_results.json
python figures/make_figures.py       # needs matplotlib
python test_cpu.py                   # harness tests against a fake vllm module (needs data/prompts.jsonl)
```

## Limitations

- One target model, one GPU type, one serving stack (vLLM 0.34.0), FP8 weights. The drafters were trained against bf16 hidden states.
- Thinking off throughout; the only thinking-on measurement is the 25-prompt English check of the fine-tune.
- 25 prompts per language, one run per method. Two separate runs of the same weights (z-lab and incoai) differ by at most 0.13% in concurrency-8 throughput per language.
- Concurrency 8 uses static waves, not a continuous-arrival server load. Concurrency 1 uses 3 prompts per language.
- `k` is fixed at the cards' value (7 for drafters, 3 for MTP) and not tuned per language.
- Speculative outputs match the no-speculation output exactly for 10-15% of prompts; FP8 batched verification is not batch-invariant, and the no-speculation run at concurrency 1 and 8 agrees on 10% of prompts. Accepted length is therefore measured on slightly different continuations per method.
- Most non-English prompts are machine-translated. The answer is in the prompt's language for 83.3% of Chinese and 87.5% of Japanese and Korean prompts in the no-speculation run, and for at least 95.8% elsewhere.
- The fine-tune uses the speculators DFlash2 objective, not z-lab's unpublished one, and a single training run.

## Citation

```bibtex
@misc{cislabs2026mlspecbench,
  title  = {{ML-SpecBench}: Speculative Decoding Across 20 Languages},
  author = {{Cis Labs}},
  year   = {2026},
  url    = {https://github.com/Cis-Labs-Hub/ml-specbench}
}
```

Third-party models, datasets and software, with licences and pinned revisions, are listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). Please cite them when you use the corresponding results:

```bibtex
@misc{qwen38_27b_fp8,       title = {Qwen3.8-27B-FP8}, author = {{Qwen Team}}, year = {2026},
                            url = {https://huggingface.co/Qwen/Qwen3.8-27B-FP8}}
@misc{zlab_dflash2_qwen38,  title = {Qwen3.8-27B-DFlash2}, author = {{z-lab}}, year = {2026},
                            url = {https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2}}
@misc{redhat_speculators,   title = {Qwen3.8-27B-speculator.dflash2 and Qwen3.8-27B-speculator.dspark},
                            author = {{Red Hat AI}}, year = {2026},
                            url = {https://huggingface.co/RedHatAI/Qwen3.8-27B-speculator.dflash2}}
@misc{speculators,          title = {speculators}, author = {{vLLM Project}}, year = {2026},
                            url = {https://github.com/vllm-project/speculators}}
@inproceedings{kwon2023vllm, title = {Efficient Memory Management for Large Language Model Serving with PagedAttention},
                            author = {Kwon, Woosuk and others}, booktitle = {SOSP}, year = {2023}}
@misc{m_arenahard,          title = {m-ArenaHard}, author = {{Cohere Labs}},
                            url = {https://huggingface.co/datasets/CohereLabs/m-ArenaHard}}
@misc{aya_eval_suite,       title = {Aya Evaluation Suite}, author = {{Cohere Labs}},
                            url = {https://huggingface.co/datasets/CohereLabs/aya_evaluation_suite}}
@misc{global_mmlu,          title = {Global {MMLU}: Understanding and Addressing Cultural and Linguistic Biases in Multilingual Evaluation},
                            author = {Singh, Shivalika and others}, year = {2024},
                            url = {https://huggingface.co/datasets/CohereLabs/Global-MMLU}}
@misc{wmt24pp,              title = {{WMT24++}: Expanding the Language Coverage of {WMT24} to 55 Languages and Dialects},
                            author = {Deutsch, Daniel and others}, year = {2025},
                            url = {https://huggingface.co/datasets/google/wmt24pp}}
@inproceedings{joshi2020state, title = {The State and Fate of Linguistic Diversity and Inclusion in the {NLP} World},
                            author = {Joshi, Pratik and Santy, Sebastin and Budhiraja, Amar and Bali, Kalika and Choudhury, Monojit},
                            booktitle = {ACL}, year = {2020}}
```

Fine-tuning data: `allenai/WildChat-4.8M` (Zhao et al., WildChat), `CohereLabs/aya_dataset` (Singh et al., Aya Dataset), `OpenAssistant/oasst2` (Köpf et al., OpenAssistant Conversations).

---

Cis Labs is an AI research lab. Towards intelligence for everyone.
[cislabsai.com](https://cislabsai.com) · [Hugging Face](https://huggingface.co/Cis-Labs) · [GitHub](https://github.com/Cis-Labs-Hub)
