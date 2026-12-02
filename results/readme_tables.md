| method | k | English | non-English (mean of 19) | faster than MTP at c8 |
|---|---:|---:|---:|---:|
| MTP head built into the target | 3 | 2.97 | 2.70 | reference |
| [z-lab/Qwen3.8-27B-DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2) @ `50307d4` | 7 | 3.88 | 2.61 | 3 of 20 |
| [incoai/Qwen3.8-27B-DFlash2](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2) @ `015e795` | 7 | 3.88 | 2.61 | 3 of 20 |
| [RedHatAI/Qwen3.8-27B-speculator.dflash2](https://huggingface.co/RedHatAI/Qwen3.8-27B-speculator.dflash2) @ `2981a6b` | 7 | 3.77 | 2.27 | 1 of 20 |
| [RedHatAI/Qwen3.8-27B-speculator.dspark](https://huggingface.co/RedHatAI/Qwen3.8-27B-speculator.dspark) @ `87ca2fd` | 7 | 3.63 | 2.12 | 1 of 20 |
| z-lab DFlash2 + multilingual fine-tune (study, not released) | 7 | 3.92 | 2.78 | 4 of 20 |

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
