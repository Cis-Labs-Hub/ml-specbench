"""Derived tables from results/specbench_results.json (the raw output of tables.py for all seven runs).

Writes:
  results/per_language.csv        one row per (method, language): acceptance, throughput, output equality
  results/summary.csv             one row per method: English / non-English acceptance, wins over MTP
  results/readme_tables.md        the two tables shown in README.md (check_numbers.py asserts they match)
  hf_dataset/results.jsonl        per-language, per-method metrics for the Hub dataset

Usage: python results/export_tables.py
"""
from __future__ import annotations

import csv
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(HERE, "specbench_results.json")

# method id in the raw results -> (display name, drafter repo, revision, kind)
METHODS = {
    "baseline": ("No speculation", None, None, "baseline"),
    "mtp": ("MTP head (built into the target)", "Qwen/Qwen3.8-27B-FP8", "c3a462cc3d38cf351f3b26cbd763469eeb74ef81",
            "public"),
    "dflash-zlab": ("z-lab DFlash2", "z-lab/Qwen3.8-27B-DFlash2", "50307d4c4cde6860d4eee73e2547cd786fe8e8a4",
                    "public"),
    "dflash-incoai": ("incoai DFlash2", "incoai/Qwen3.8-27B-DFlash2", "015e795645c74b1a0eeef3b570031fb62e769bc5",
                      "public"),
    "dflash-redhat": ("RedHat DFlash2", "RedHatAI/Qwen3.8-27B-speculator.dflash2",
                      "2981a6bd815c90f128ebe1e54eefccd484ded5d2", "public"),
    "dspark-redhat": ("RedHat DSpark", "RedHatAI/Qwen3.8-27B-speculator.dspark",
                      "87ca2fdc67f316f6c1f9ebc7ef7bbb0ad299a4ce", "public"),
    "dflash-cis": ("z-lab DFlash2, multilingual fine-tune (study)", None, None, "study"),
}
HEADLINE_ORDER = ["mtp", "dflash-zlab", "dflash-incoai", "dflash-redhat", "dspark-redhat", "dflash-cis"]
LANG_NAMES = {"en": "English", "zh": "Chinese", "es": "Spanish", "fr": "French", "de": "German", "ja": "Japanese",
              "ar": "Arabic", "pt": "Portuguese", "ru": "Russian", "ko": "Korean", "hi": "Hindi", "tr": "Turkish",
              "vi": "Vietnamese", "pl": "Polish", "id": "Indonesian", "uk": "Ukrainian", "da": "Danish", "th": "Thai",
              "bn": "Bengali", "sw": "Swahili"}


def load(path: str = RESULTS) -> dict:
    return json.load(open(path))


def rows_by(d: dict) -> dict:
    return {(r["method"], r["lang"]): r for r in d["rows"]}


def faster_than_mtp_c8(d: dict, method: str) -> list[str]:
    """Languages where the method's output tok/s at concurrency 8 is above the MTP head's."""
    R = rows_by(d)
    return [l for l in d["langs"] if R[(method, l)]["tok_s_c8"] > R[("mtp", l)]["tok_s_c8"]]


def method_summary(d: dict, m: str) -> dict:
    s = d["summary"][m]
    return {"method": m, "name": METHODS[m][0], "drafter": METHODS[m][1], "revision": METHODS[m][2],
            "k": s["k"], "al_en": s["al_en"], "al_non_en": s["al_non_en"],
            "al_matched_en": s["al_matched_en"], "al_matched_non_en": s["al_matched_non_en"],
            "speedup_c8_en": s["speedup_c8_en"], "speedup_c8_non_en": s["speedup_c8_non_en"],
            "speedup_c1_en": s["speedup_c1_en"], "speedup_c1_non_en": s["speedup_c1_non_en"],
            "langs_faster_than_mtp_c8": None if m == "mtp" else len(faster_than_mtp_c8(d, m)),
            "langs_al_above_mtp": None if m == "mtp" else s.get("beats_mtp_al")}


def per_language_records(d: dict) -> list[dict]:
    R = rows_by(d)
    out = []
    for m in METHODS:
        for l in d["langs"]:
            r = R[(m, l)]
            mtp = R[("mtp", l)]
            out.append({
                "method": m, "method_name": METHODS[m][0], "drafter": METHODS[m][1], "drafter_revision": METHODS[m][2],
                "k": r["k"], "lang": l, "lang_name": LANG_NAMES[l], "joshi_class": r["joshi"], "n_prompts": r["n"],
                "mean_output_tokens": r["mean_out"],
                "accepted_length": r["al"], "acceptance_rate": r["rate"],
                "accepted_length_at_3": (r["al_at"] or {}).get("3"),
                "accepted_length_matched": r["al_matched"],
                "accepted_length_by_kind": r["kinds"] if r["al"] is not None else None,
                "tok_s_c1": r["tok_s_c1"], "tok_s_c8": r["tok_s_c8"],
                "speedup_c1": r["speedup_c1"], "speedup_c8": r["speedup_c8"],
                "tok_s_c8_vs_mtp": r["tok_s_c8"] / mtp["tok_s_c8"],
                "output_equals_baseline_c1": r["match_c1"], "output_equals_baseline_c8": r["match_c8"],
                "common_prefix_share": r["prefix_agree"], "answer_in_prompt_language": r["lang_ok"],
                "acceptance_histogram": r["hist"] or None,
            })
    return out


def f2(x: float) -> str:
    return f"{x:.2f}"


def pct(ratio: float) -> str:
    """Relative difference, signed, one decimal ("+19.0%", "-0.1%")."""
    return f"{(ratio - 1) * 100:+.1f}%".replace("-", "−")


def readme_tables(d: dict) -> str:
    R = rows_by(d)
    n = len(d["langs"])
    lines = ["| method | k | English | non-English (mean of 19) | faster than MTP at c8 |",
             "|---|---:|---:|---:|---:|"]
    for m in HEADLINE_ORDER:
        s = method_summary(d, m)
        name, repo, rev, kind = METHODS[m]
        if m == "mtp":
            label = "MTP head built into the target"
        elif kind == "study":
            label = "z-lab DFlash2 + multilingual fine-tune (study, not released)"
        else:
            label = f"[{repo}](https://huggingface.co/{repo}) @ `{rev[:7]}`"
        wins = "reference" if m == "mtp" else f"{s['langs_faster_than_mtp_c8']} of {n}"
        lines.append(f"| {label} | {s['k']} | {f2(s['al_en'])} | {f2(s['al_non_en'])} | {wins} |")
    t1 = "\n".join(lines)

    lines = ["| language | class | MTP | z-lab DFlash2 | fine-tune | MTP tok/s | z-lab vs MTP | fine-tune vs MTP |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for l in d["langs"]:
        mtp, z, c = R[("mtp", l)], R[("dflash-zlab", l)], R[("dflash-cis", l)]
        lines.append(f"| {LANG_NAMES[l]} ({l}) | {mtp['joshi']} | {f2(mtp['al'])} | {f2(z['al'])} | {f2(c['al'])} | "
                     f"{mtp['tok_s_c8']:.0f} | {pct(z['tok_s_c8'] / mtp['tok_s_c8'])} | "
                     f"{pct(c['tok_s_c8'] / mtp['tok_s_c8'])} |")
    t2 = "\n".join(lines)
    return t1 + "\n\n" + t2 + "\n"


def main() -> None:
    d = load()
    recs = per_language_records(d)
    flat_cols = [k for k in recs[0] if k not in ("accepted_length_by_kind", "acceptance_histogram")]
    with open(os.path.join(HERE, "per_language.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=flat_cols, extrasaction="ignore")
        w.writeheader()
        for r in recs:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k in flat_cols})
    summ = [method_summary(d, m) for m in HEADLINE_ORDER]
    with open(os.path.join(HERE, "summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summ[0]))
        w.writeheader()
        for r in summ:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    open(os.path.join(HERE, "readme_tables.md"), "w").write(readme_tables(d))
    os.makedirs(os.path.join(ROOT, "hf_dataset"), exist_ok=True)
    with open(os.path.join(ROOT, "hf_dataset", "results.jsonl"), "w") as fh:
        for r in recs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[export] {len(recs)} per-language rows, {len(summ)} method rows")


if __name__ == "__main__":
    main()
