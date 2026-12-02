"""Aggregate ML-SpecBench runs into results.json + specbench_tables.md.

Reads runs/<target>/<method>/{meta.json,requests.jsonl} written by specbench.py. Definitions (per language, over all
requests of the all-prompts pass at concurrency C):
  AL      mean acceptance length = tokens emitted per verify step incl. the bonus token
          = 1 + sum(accepted draft tokens) / sum(verify steps), from summed per-request histograms
  rate    accepted draft tokens / proposed draft tokens
  AL@k'   AL if verification had stopped after k' draft tokens: 1 + sum_j hist[j]*min(j,k') / steps. Exact for chain
          drafters (MTP, EAGLE-3: same first k' drafts); an approximation for DFlash, whose block size changes drafts
  match   share of requests whose greedy token ids equal the baseline's at the same concurrency
  prefix  mean (common-prefix length / longer length) vs the baseline
  matched AL over the `instruct` + `translation` items only: identical content in all 20 languages

Usage: python tables.py --runs runs --target qwen3.5-9b --out-json results.json --out-md specbench_tables.md
"""
from __future__ import annotations

import argparse
import json
import os
import statistics as st
import sys

METHOD_ORDER = ["baseline", "mtp", "dflash", "dflash-b8", "dflash-b16", "dflash-v1", "eagle3", "eagle3-sharegpt"]
MATCHED_KINDS = ("instruct", "translation")


def load_runs(runs: str, target: str) -> dict:
    base = os.path.join(runs, target)
    out = {}
    if not os.path.isdir(base):
        return out
    for m in sorted(os.listdir(base)):
        mp, rp = os.path.join(base, m, "meta.json"), os.path.join(base, m, "requests.jsonl")
        if not (os.path.exists(mp) and os.path.exists(rp)):
            continue
        meta = json.load(open(mp))
        reqs = [json.loads(l) for l in open(rp, encoding="utf-8")]
        out[m] = {"meta": meta, "reqs": reqs}
    order = {m: i for i, m in enumerate(METHOD_ORDER)}
    return dict(sorted(out.items(), key=lambda kv: (order.get(kv[0], 99), kv[0])))


def agg_hist(reqs: list[dict]):
    hist, drafted = [], 0
    for r in reqs:
        s = r.get("spec")
        if not s:
            continue
        h = s.get("acceptance_histogram") or s.get("histogram") or []
        if len(h) > len(hist):
            hist += [0] * (len(h) - len(hist))
        for j, c in enumerate(h):
            hist[j] += c
        drafted += s.get("num_draft_tokens", 0)
    return hist, drafted


def al_from_hist(hist: list[int], kmax: int | None = None):
    steps = sum(hist)
    if not steps:
        return None
    acc = sum(min(j, kmax if kmax is not None else j) * c for j, c in enumerate(hist))
    return 1 + acc / steps


def rate_from_hist(hist, drafted):
    acc = sum(j * c for j, c in enumerate(hist))
    return acc / drafted if drafted else None


def common_prefix(a: list[int], b: list[int]) -> float:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    m = max(len(a), len(b))
    return n / m if m else 1.0


def mean(xs):
    xs = [x for x in xs if x is not None]
    return st.mean(xs) if xs else None


def fmt(x, nd=2, pct=False):
    if x is None:
        return "–"
    return f"{100 * x:.{max(nd - 1, 0)}f}%" if pct else f"{x:.{nd}f}"


def compute(runs: dict, langs_meta: dict) -> dict:
    if "baseline" not in runs:
        raise SystemExit("no baseline run found")
    base = runs["baseline"]
    conc_full = base["meta"]["full_conc"][0]
    base_by = {(r["id"], r["conc"]): r for r in base["reqs"]}
    langs = list(dict.fromkeys(r["lang"] for r in base["reqs"]))
    rows, ks = [], {}
    for m, run in runs.items():
        spec = run["meta"]["llm_kwargs"].get("speculative_config") or {}
        k = spec.get("num_speculative_tokens")
        ks[m] = k
        for l in langs:
            full = [r for r in run["reqs"] if r["lang"] == l and r["conc"] == conc_full]
            c1 = [r for r in run["reqs"] if r["lang"] == l and r["conc"] == 1]
            hist, drafted = agg_hist(full)
            mh, _ = agg_hist([r for r in full if r["kind"] in MATCHED_KINDS])
            pl = run["meta"]["per_lang"]
            bpl = base["meta"]["per_lang"]
            tok_c = (pl.get(f"{l}@c{conc_full}") or {}).get("tok_s")
            tok_1 = (pl.get(f"{l}@c1") or {}).get("tok_s")
            btok_c = (bpl.get(f"{l}@c{conc_full}") or {}).get("tok_s")
            btok_1 = (bpl.get(f"{l}@c1") or {}).get("tok_s")
            prom = (pl.get(f"{l}@c{conc_full}") or {}).get("prom") or {}
            nd = prom.get("vllm:spec_decode_num_drafts")
            na = prom.get("vllm:spec_decode_num_accepted_tokens")
            eq_c, pre_c, eq_1 = [], [], []
            for r in full + c1:
                b = base_by.get((r["id"], r["conc"]))
                if b is None:
                    continue
                same = r["token_ids"] == b["token_ids"]
                (eq_1 if r["conc"] == 1 else eq_c).append(same)
                if r["conc"] != 1:
                    pre_c.append(common_prefix(r["token_ids"], b["token_ids"]))
            lc = [r["lang_check"]["ok"] for r in full if r.get("lang_check", {}).get("ok") is not None]
            cov = [r["draft_vocab_cov"] for r in full if "draft_vocab_cov" in r]
            row = {"method": m, "lang": l, "k": k, "joshi": langs_meta.get(l, {}).get("joshi"),
                   "n": len(full), "n_out": sum(r["n_out"] for r in full),
                   "mean_out": mean([r["n_out"] for r in full]),
                   "al": al_from_hist(hist), "rate": rate_from_hist(hist, drafted),
                   "al_at": {str(kk): al_from_hist(hist, kk) for kk in (1, 3, 7) if k and kk <= k},
                   "al_matched": al_from_hist(mh), "hist": hist,
                   "al_prom": (1 + na / nd) if nd else None,
                   f"tok_s_c{conc_full}": tok_c, "tok_s_c1": tok_1,
                   f"speedup_c{conc_full}": (tok_c / btok_c) if tok_c and btok_c else None,
                   "speedup_c1": (tok_1 / btok_1) if tok_1 and btok_1 else None,
                   f"match_c{conc_full}": mean([float(x) for x in eq_c]), "match_c1": mean([float(x) for x in eq_1]),
                   "prefix_agree": mean(pre_c),
                   "lang_ok": mean([float(x) for x in lc]),
                   "draft_vocab_cov": mean(cov),
                   "kinds": {}}
            for kind in ("chat", "instruct", "reasoning", "translation"):
                h, _ = agg_hist([r for r in full if r["kind"] == kind])
                row["kinds"][kind] = al_from_hist(h)
            rows.append(row)
    # baseline noise floor: baseline c1 vs baseline c<full> on the c1 subset
    b1 = [r for r in base["reqs"] if r["conc"] == 1]
    floor = mean([float(r["token_ids"] == base_by[(r["id"], conc_full)]["token_ids"])
                  for r in b1 if (r["id"], conc_full) in base_by])
    summary = {}
    for m in runs:
        if m == "baseline":
            continue
        mr = {r["lang"]: r for r in rows if r["method"] == m}
        en = mr.get("en", {})
        non = [mr[l] for l in langs if l != "en"]
        s = {"k": ks[m], "al_en": en.get("al"), "al_non_en": mean([r["al"] for r in non]),
             "al_matched_en": en.get("al_matched"), "al_matched_non_en": mean([r["al_matched"] for r in non])}
        s["gap"] = (1 - s["al_non_en"] / s["al_en"]) if s["al_en"] and s["al_non_en"] else None
        s["gap_matched"] = ((1 - s["al_matched_non_en"] / s["al_matched_en"])
                            if s["al_matched_en"] and s["al_matched_non_en"] else None)
        # excess acceptance (AL - 1) gap: the part speculation actually adds
        s["gap_excess"] = ((1 - (s["al_non_en"] - 1) / (s["al_en"] - 1))
                           if s["al_en"] and s["al_non_en"] and s["al_en"] > 1 else None)
        for tier, lo, hi in (("al_joshi5", 5, 5), ("al_joshi4", 4, 4), ("al_joshi_le3", 0, 3)):
            s[tier] = mean([r["al"] for r in mr.values() if r["joshi"] is not None and lo <= r["joshi"] <= hi])
        worst = sorted([r for r in non if r["al"] is not None], key=lambda r: r["al"])[:3]
        s["worst"] = [(r["lang"], round(r["al"], 2)) for r in worst]
        s[f"speedup_c{conc_full}_en"] = en.get(f"speedup_c{conc_full}")
        s[f"speedup_c{conc_full}_non_en"] = mean([r.get(f"speedup_c{conc_full}") for r in non])
        s["speedup_c1_en"] = en.get("speedup_c1")
        s["speedup_c1_non_en"] = mean([r.get("speedup_c1") for r in non])
        s[f"match_c{conc_full}"] = mean([r.get(f"match_c{conc_full}") for r in mr.values()])
        s["match_c1"] = mean([r.get("match_c1") for r in mr.values()])
        if "mtp" in runs and m != "mtp":
            mt = {r["lang"]: r for r in rows if r["method"] == "mtp"}
            for key in ("speedup_c1", f"speedup_c{conc_full}", "al"):
                s[f"beats_mtp_{key}"] = sum(1 for l in langs if mr[l].get(key) and mt[l].get(key)
                                            and mr[l][key] > mt[l][key])
        s["go_gap_ge_25pct"] = (s["gap"] >= 0.25) if s["gap"] is not None else None
        summary[m] = s
    return {"conc_full": conc_full, "langs": langs, "rows": rows, "summary": summary, "noise_floor_c1_vs_full": floor,
            "n_langs": len(langs)}


def to_md(res: dict, runs: dict, target: str) -> str:
    C = res["conc_full"]
    langs, rows, S = res["langs"], res["rows"], res["summary"]
    methods = list(runs)
    spec_methods = [m for m in methods if m != "baseline"]
    R = {(r["method"], r["lang"]): r for r in rows}
    bm = runs["baseline"]["meta"]
    v = bm.get("versions", {})
    L = [f"# ML-SpecBench: {target}", "",
         f"Target `{bm['llm_kwargs']['model']}` @ `{bm['llm_kwargs'].get('revision', '')[:10]}`, quantization "
         f"`{bm['llm_kwargs'].get('quantization')}`; vLLM {v.get('vllm', '?')}, torch {v.get('torch', '?')}, "
         f"GPU {v.get('gpu', '?')}. Greedy (temperature 0), max {bm['max_tokens']} output tokens, thinking "
         f"{'on' if bm.get('thinking') else 'off'}. {len(langs)} languages x {bm['n_prompts'] // max(len(langs), 1)} "
         f"prompts; acceptance from the all-prompts pass at concurrency {C} (static waves of {C}); c1 = "
         f"{bm['c1_per_lang']} prompts/language one at a time.", ""]
    L += ["| method | drafter | k |", "|---|---|---:|"]
    for m in methods:
        sp = runs[m]["meta"]["llm_kwargs"].get("speculative_config") or {}
        rev = f" @ {sp['revision'][:7]}" if sp.get("revision") else ""
        L.append(f"| {m} | {sp.get('model', 'target MTP head' if sp else '–')}{rev} | "
                 f"{sp.get('num_speculative_tokens', '–')} |")
    L += ["", "## Summary: English vs non-English", "",
          f"Gap = 1 - mean(non-English AL) / English AL ({len(langs) - 1} languages, macro mean). Excess gap uses "
          "AL-1 (the tokens speculation adds). Matched = instruct + translation items only (same content in every "
          "language).", "",
          f"| method | k | AL en | AL non-en | gap | excess gap | matched gap | AL Joshi 5 / 4 / ≤3 | worst 3 | "
          f"speedup c1 en / non-en | speedup c{C} en / non-en | output = baseline (c1 / c{C}) |",
          "|---|---:|---:|---:|---:|---:|---:|---|---|---|---|---|"]
    for m in spec_methods:
        s = S[m]
        L.append(f"| {m} | {s['k']} | {fmt(s['al_en'])} | {fmt(s['al_non_en'])} | {fmt(s['gap'], pct=True)} | "
                 f"{fmt(s['gap_excess'], pct=True)} | {fmt(s['gap_matched'], pct=True)} | "
                 f"{fmt(s['al_joshi5'])} / {fmt(s['al_joshi4'])} / {fmt(s['al_joshi_le3'])} | "
                 f"{', '.join(f'{l} {a}' for l, a in s['worst'])} | "
                 f"{fmt(s['speedup_c1_en'])}x / {fmt(s['speedup_c1_non_en'])}x | "
                 f"{fmt(s[f'speedup_c{C}_en'])}x / {fmt(s[f'speedup_c{C}_non_en'])}x | "
                 f"{fmt(s['match_c1'], pct=True)} / {fmt(s[f'match_c{C}'], pct=True)} |")
    if "mtp" in runs:
        L += ["", "Languages (of %d) where a drafter beats native MTP:" % len(langs), "",
              f"| method | AL | speedup c1 | speedup c{C} |", "|---|---:|---:|---:|"]
        for m in spec_methods:
            if m == "mtp":
                continue
            s = S[m]
            L.append(f"| {m} | {s.get('beats_mtp_al')} | {s.get('beats_mtp_speedup_c1')} | "
                     f"{s.get(f'beats_mtp_speedup_c{C}')} |")
    L += ["", f"Baseline noise floor: baseline c1 output equals baseline c{C} output for "
              f"{fmt(res['noise_floor_c1_vs_full'], pct=True)} of the c1 prompts (batch-shape numerics; speculative "
              f"runs cannot be expected to match more often than this).", ""]
    # per-language acceptance
    L += ["## Mean acceptance length per language", "",
          "AL (acceptance rate). AL@3 in brackets for drafters with k > 3 (comparable with MTP k=3).", "",
          "| lang | Joshi | " + " | ".join(spec_methods) + " |", "|---|---:|" + "---:|" * len(spec_methods)]
    for l in langs:
        cells = []
        for m in spec_methods:
            r = R[(m, l)]
            at3 = r["al_at"].get("3") if (r["k"] or 0) > 3 else None
            cells.append(f"{fmt(r['al'])} ({fmt(r['rate'], 1, pct=True)})" + (f" [{fmt(at3)}]" if at3 else ""))
        L.append(f"| {l} | {R[(spec_methods[0], l)]['joshi'] if spec_methods else ''} | " + " | ".join(cells) + " |")
    # throughput
    L += ["", f"## Output tokens/s per language (speedup vs baseline)", "",
          "| lang | baseline c1 | " + " | ".join(f"{m} c1" for m in spec_methods) + f" | baseline c{C} | "
          + " | ".join(f"{m} c{C}" for m in spec_methods) + " |",
          "|---|" + "---:|" * (2 * len(methods))]
    for l in langs:
        b = R[("baseline", l)]
        c1 = [f"{fmt(R[(m, l)]['tok_s_c1'], 1)} ({fmt(R[(m, l)]['speedup_c1'])}x)" for m in spec_methods]
        cc = [f"{fmt(R[(m, l)][f'tok_s_c{C}'], 1)} ({fmt(R[(m, l)][f'speedup_c{C}'])}x)" for m in spec_methods]
        L.append(f"| {l} | {fmt(b['tok_s_c1'], 1)} | " + " | ".join(c1) + f" | {fmt(b[f'tok_s_c{C}'], 1)} | "
                 + " | ".join(cc) + " |")
    # by kind
    L += ["", "## AL by prompt kind (macro mean over languages)", "",
          "| method | chat | instruct | reasoning | translation |", "|---|---:|---:|---:|---:|"]
    for m in spec_methods:
        L.append(f"| {m} | " + " | ".join(fmt(mean([R[(m, l)]["kinds"][k] for l in langs]))
                                          for k in ("chat", "instruct", "reasoning", "translation")) + " |")
    # equality + language check + cross-check
    L += ["", "## Output equality vs baseline, output language, metric cross-check", "",
          f"| lang | baseline: answer in prompt language | mean output tokens | " +
          " | ".join(f"{m} match c1/c{C} (prefix)" for m in spec_methods) + " | max abs(AL - AL_prom) |",
          "|---|---:|---:|" + "---|" * len(spec_methods) + "---:|"]
    for l in langs:
        b = R[("baseline", l)]
        eq = [f"{fmt(R[(m, l)]['match_c1'], pct=True)} / {fmt(R[(m, l)][f'match_c{C}'], pct=True)} "
              f"({fmt(R[(m, l)]['prefix_agree'], pct=True)})" for m in spec_methods]
        diffs = [abs(R[(m, l)]["al"] - R[(m, l)]["al_prom"]) for m in spec_methods
                 if R[(m, l)]["al"] is not None and R[(m, l)]["al_prom"] is not None]
        L.append(f"| {l} | {fmt(b['lang_ok'], pct=True)} | {fmt(b['mean_out'], 0)} | " + " | ".join(eq) +
                 f" | {fmt(max(diffs), 3) if diffs else '–'} |")
    cov_methods = [m for m in spec_methods if any(R[(m, l)]["draft_vocab_cov"] is not None for l in langs)]
    if cov_methods:
        L += ["", "## EAGLE-3 draft-vocabulary coverage of the target's output tokens", "",
              "Tokens outside the drafter's reduced vocabulary can never be drafted.", "",
              "| lang | " + " | ".join(cov_methods) + " |", "|---|" + "---:|" * len(cov_methods)]
        for l in langs:
            L.append(f"| {l} | " + " | ".join(fmt(R[(m, l)]["draft_vocab_cov"], pct=True) for m in cov_methods) + " |")
    L += ["", "## Run info", "", "| method | load s | total s | GPU KV blocks | skipped (too long) |",
          "|---|---:|---:|---:|---:|"]
    for m in methods:
        mm = runs[m]["meta"]
        L.append(f"| {m} | {mm.get('load_s')} | {mm.get('elapsed_s')} | {mm.get('num_gpu_blocks')} | "
                 f"{len(mm.get('skipped_too_long', []))} |")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--target", default="qwen3.5-9b")
    ap.add_argument("--out-json", default="results.json")
    ap.add_argument("--out-md", default="specbench_tables.md")
    a = ap.parse_args(argv)
    runs = load_runs(a.runs, a.target)
    if not runs:
        print(f"no runs under {a.runs}/{a.target}", file=sys.stderr)
        return 1
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from prompts import LANG_INFO
    res = compute(runs, LANG_INFO)
    res["target"] = a.target
    res["methods"] = {m: {k: r["meta"].get(k) for k in ("llm_kwargs", "versions", "load_s", "elapsed_s", "num_gpu_blocks",
                                                       "max_tokens", "thinking", "full_conc", "c1_per_lang", "n_prompts")}
                      for m, r in runs.items()}
    json.dump(res, open(a.out_json, "w"), indent=1, ensure_ascii=False)
    md = to_md(res, runs, a.target)
    open(a.out_md, "w", encoding="utf-8").write(md)
    print(f"[tables] {len(runs)} methods x {res['n_langs']} langs -> {a.out_json}, {a.out_md}")
    for m, s in res["summary"].items():
        print(f"[tables] {m}: AL en {fmt(s['al_en'])} non-en {fmt(s['al_non_en'])} gap {fmt(s['gap'], pct=True)} "
              f"match c1 {fmt(s['match_c1'], pct=True)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
