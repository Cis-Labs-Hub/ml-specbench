# Results

| file | contents |
|---|---|
| `specbench_results.json` | raw output of `tables.py` for all seven runs (six methods plus the fine-tune): per-language rows, method summaries, run settings and software versions |
| `specbench_tables.md` | every table `tables.py` produces: acceptance, throughput at concurrency 1 and 8, accepted length by prompt kind, output equality, output language, run info |
| `per_language.csv`, `summary.csv` | flat exports of the above (`export_tables.py`) |
| `readme_tables.md` | the two tables in the main README (`export_tables.py`) |
| `ft_summary.json` | fine-tune vs z-lab DFlash2 vs MTP, per language |
| `ft_prompts_stats.json`, `ft_responses_stats.json` | fine-tuning data: sources, revisions, licences, filters, per-language counts, token totals |
| `ft_train_config.yaml`, `ft_train_command.txt`, `ft_train_projection.json` | training configuration, exact trainer command, measured step time |
| `ft_export_info.json`, `ft_verify_*.json` | export provenance (sha256 of the unreleased weights) and layout checks |
| `ft_parity_*.json` | conversion parity: real weights in fp32, bf16 paths, and serving in vLLM |
| `ft_sanity_en_thinking.json` | thinking-on English check, 25 prompts |
| `check_numbers.py` | asserts the numbers in the main README against these files |

Generated text is not included. Paths inside the JSON files (`/content/...`) are the run machine's.
