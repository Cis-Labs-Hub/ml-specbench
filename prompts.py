"""ML-SpecBench prompt set: 20 languages x 25 prompts, content-matched across languages, with per-row provenance.

Every block uses parallel data, so the same items appear in every language. Differences in acceptance length
between languages then come from the language itself, not from different content.

  kind         n   source (all Apache-2.0 dataset releases, pinned revisions)
  chat        10   CohereLabs/m-ArenaHard (same 10 question_ids in every language). Languages without m-ArenaHard
                   (bn, sw, da, th) use 10 extra Dolly items instead (fallback, recorded per row)
  instruct     5   CohereLabs/aya_evaluation_suite Dolly prompts (same 5 source_ids everywhere; the human-edited
                   subset where it exists: ar, es, fr, hi, ru)
  reasoning    5   CohereLabs/Global-MMLU (same 5 sample_ids) + an English "think step by step, answer in <lang>"
                   suffix. da and th (not in Global-MMLU) use 5 extra Dolly items
  translation  5   google/wmt24pp (same 5 English source segments) "Translate from English into <lang>";
                   English rows translate the German reference (en-de_DE) into English

Deterministic: items are chosen by sha1(seed:id) order under length filters, so rebuilding gives the same set.
Only huggingface_hub + pandas/pyarrow are needed (no `datasets`), so it runs on any CPU machine.

Usage:  python prompts.py --out data/prompts.jsonl            # builds (or reuses) the cached set, writes stats
        python prompts.py --out data/prompts.jsonl --check    # rebuild and verify the cached file is identical
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter

SEED = "mlspecbench-v1"

# code, name, aya (ISO 639-3), m-ArenaHard, Global-MMLU, WMT24++ pair, script, Joshi et al. (2020) class (0-5, approx.)
LANGS = [
    ("en", "English", "eng", "en", "en", None, "Latn", 5),
    ("zh", "Chinese", "zho", "zh", "zh", "en-zh_CN", "Hans", 5),
    ("es", "Spanish", "spa", "es", "es", "en-es_MX", "Latn", 5),
    ("fr", "French", "fra", "fr", "fr", "en-fr_FR", "Latn", 5),
    ("de", "German", "deu", "de", "de", "en-de_DE", "Latn", 5),
    ("ja", "Japanese", "jpn", "ja", "ja", "en-ja_JP", "Jpan", 5),
    ("ar", "Arabic", "arb", "ar", "ar", "en-ar_SA", "Arab", 5),
    ("pt", "Portuguese", "por", "pt", "pt", "en-pt_BR", "Latn", 4),
    ("ru", "Russian", "rus", "ru", "ru", "en-ru_RU", "Cyrl", 4),
    ("ko", "Korean", "kor", "ko", "ko", "en-ko_KR", "Hang", 4),
    ("hi", "Hindi", "hin", "hi", "hi", "en-hi_IN", "Deva", 4),
    ("tr", "Turkish", "tur", "tr", "tr", "en-tr_TR", "Latn", 4),
    ("vi", "Vietnamese", "vie", "vi", "vi", "en-vi_VN", "Latn", 4),
    ("pl", "Polish", "pol", "pl", "pl", "en-pl_PL", "Latn", 4),
    ("id", "Indonesian", "ind", "id", "id", "en-id_ID", "Latn", 3),
    ("uk", "Ukrainian", "ukr", "uk", "uk", "en-uk_UA", "Cyrl", 3),
    ("da", "Danish", "dan", None, None, "en-da_DK", "Latn", 3),
    ("th", "Thai", "tha", None, None, "en-th_TH", "Thai", 3),
    ("bn", "Bengali", "ben", None, "bn", "en-bn_IN", "Beng", 3),
    ("sw", "Swahili", "swh", None, "sw", "en-sw_KE", "Latn", 2),
]
LANG_INFO = {c: dict(name=n, aya=a, mah=m, gmmlu=g, wmt=w, script=s, joshi=j) for c, n, a, m, g, w, s, j in LANGS}
DOLLY_HUMAN_EDITED = {"arb", "fra", "hin", "rus", "spa"}  # (+ srp, unused)

SOURCES = {
    "mah": dict(repo="CohereLabs/m-ArenaHard", rev="ab393a96cd0b134a1acfa96e080af31e5e73a393", license="apache-2.0",
                note="Google-Translate (v3) translations of lmarena arena-hard-auto v0.1 prompts"),
    "aya": dict(repo="CohereLabs/aya_evaluation_suite", rev="e69f652e99144bf9e5019caa6c940fa1e9a24ba3",
                license="apache-2.0",
                note="200 prompts hand-picked from databricks-dolly-15k (CC-BY-SA-3.0), machine-translated with NLLB; "
                     "dolly_human_edited = post-edited by fluent speakers"),
    "gmmlu": dict(repo="CohereLabs/Global-MMLU", rev="0e619dbeb34206cd48705a1a0ea7fb21cae09993", license="apache-2.0",
                  note="translations (MT + community post-edits) of MMLU (MIT)"),
    "wmt": dict(repo="google/wmt24pp", rev="fd7405c06494bc66a57b25f55d217a72f96e60dc", license="apache-2.0",
                note="WMT24++ English sources with human reference translations"),
}

N_CHAT, N_INSTRUCT, N_REASON, N_TRANS = 10, 5, 5, 5
MAX_PROMPT_CHARS = 2000

REASON_SUFFIX = "\n\nThink step by step, then give the letter of the correct answer. Write your answer in {name}."
TRANS_TEMPLATE = "Translate the following text from {src} into {tgt}. Reply with the translation only.\n\n{text}"


def _h(x) -> str:
    return hashlib.sha1(f"{SEED}:{x}".encode()).hexdigest()


def _dl(key: str, filename: str) -> str:
    from huggingface_hub import hf_hub_download
    s = SOURCES[key]
    return hf_hub_download(s["repo"], filename, repo_type="dataset", revision=s["rev"])


def _parquet(key: str, filename: str):
    import pandas as pd
    return pd.read_parquet(_dl(key, filename))


def _row(lang, kind, key, subset, source_id, prompt, fallback=False):
    s = SOURCES[key]
    li = LANG_INFO[lang]
    return {"id": f"{lang}-{kind}-{subset}-{source_id}", "lang": lang, "lang_name": li["name"], "kind": kind,
            "source": f"{s['repo']}:{subset}", "source_id": str(source_id), "source_revision": s["rev"],
            "license": s["license"], "license_note": s["note"], "fallback": fallback,
            "script": li["script"], "joshi_class": li["joshi"], "prompt": prompt}


def pick_mah(langs):
    """10 question_ids present in every m-ArenaHard language we use, short in all of them, distinct clusters."""
    frames = {l: _parquet("mah", f"{LANG_INFO[l]['mah']}/test-00000-of-00001.parquet") for l in langs}
    common = set.intersection(*(set(f.question_id) for f in frames.values()))
    by = {l: f.set_index("question_id") for l, f in frames.items()}
    ok = [q for q in common if all(len(by[l].loc[q, "prompt"]) <= 1500 for l in langs)]
    ok.sort(key=_h)
    chosen, clusters = [], set()
    for q in ok:
        c = by["en"].loc[q, "cluster"] if "en" in by else None
        if c in clusters:
            continue
        chosen.append(q)
        clusters.add(c)
        if len(chosen) == N_CHAT:
            break
    return chosen, by


def pick_dolly(langs):
    mt = _parquet("aya", "dolly_machine_translated/test-00000-of-00001.parquet")
    he = _parquet("aya", "dolly_human_edited/test-00000-of-00001.parquet")
    # zho has Hans + Hant and arb has Arab + Latin-transliterated rows: keep the standard script only
    mt = mt[~((mt.language == "zho") & (mt.script != "Hans")) & ~((mt.language == "arb") & (mt.script != "Arab"))]
    table = {}
    for l in langs:
        a = LANG_INFO[l]["aya"]
        src = he if a in DOLLY_HUMAN_EDITED else mt
        sub = "dolly_human_edited" if a in DOLLY_HUMAN_EDITED else "dolly_machine_translated"
        d = src[src.language == a].drop_duplicates("source_id").set_index("source_id")
        table[l] = (sub, d)
    common = set.intersection(*(set(d.index) for _, d in table.values()))
    en = table["en"][1]
    ok = [s for s in common if 25 <= len(en.loc[s, "inputs"]) <= 600
          and all(len(d.loc[s, "inputs"]) <= MAX_PROMPT_CHARS for _, d in table.values())]
    ok.sort(key=_h)
    need = N_INSTRUCT + N_CHAT + N_REASON
    if len(ok) < need:
        raise RuntimeError(f"only {len(ok)} usable Dolly items, need {need}")
    return ok[:N_INSTRUCT], ok[N_INSTRUCT:N_INSTRUCT + N_CHAT], ok[N_INSTRUCT + N_CHAT:need], table


def pick_gmmlu(langs):
    frames = {l: _parquet("gmmlu", f"{LANG_INFO[l]['gmmlu']}/test-00000-of-00001.parquet") for l in langs}
    by = {l: f.drop_duplicates("sample_id").set_index("sample_id") for l, f in frames.items()}
    common = set.intersection(*(set(d.index) for d in by.values()))

    def text(d, s):
        r = d.loc[s]
        return f"{r.question}\n\nA. {r.option_a}\nB. {r.option_b}\nC. {r.option_c}\nD. {r.option_d}"

    ok = [s for s in common if len(text(by["en"], s)) <= 700]
    ok.sort(key=_h)
    chosen, subjects = [], set()
    for s in ok:
        subj = by["en"].loc[s, "subject"]
        if subj in subjects:
            continue
        chosen.append(s)
        subjects.add(subj)
        if len(chosen) == N_REASON:
            break
    return chosen, by, text


def pick_wmt(langs):
    segs = {}
    for l in langs:
        lp = LANG_INFO[l]["wmt"]
        rows = [json.loads(x) for x in open(_dl("wmt", f"{lp}.jsonl"), encoding="utf-8")]
        segs[l] = {(r["document_id"], r["segment_id"]): r for r in rows}
    common = set.intersection(*(set(s) for s in segs.values()))
    ok = [k for k in common if all(not s[k]["is_bad_source"] for s in segs.values())
          and 60 <= len(segs[langs[0]][k]["source"]) <= 600]
    ok.sort(key=lambda k: _h(f"{k[0]}#{k[1]}"))
    # round-robin over domains, one segment per document
    by_dom = {}
    for k in ok:
        by_dom.setdefault(segs[langs[0]][k]["domain"], []).append(k)
    chosen, docs = [], set()
    doms = sorted(by_dom)
    while len(chosen) < N_TRANS and any(by_dom.values()):
        for d in doms:
            while by_dom[d]:
                k = by_dom[d].pop(0)
                if k[0] not in docs:
                    chosen.append(k)
                    docs.add(k[0])
                    break
            if len(chosen) == N_TRANS:
                break
    return chosen, segs


def build() -> list[dict]:
    codes = [c for c, *_ in LANGS]
    mah_langs = [c for c in codes if LANG_INFO[c]["mah"]]
    gm_langs = [c for c in codes if LANG_INFO[c]["gmmlu"]]
    wmt_langs = [c for c in codes if LANG_INFO[c]["wmt"]]
    mah_ids, mah = pick_mah(mah_langs)
    d_core, d_chat_fb, d_reason_fb, dolly = pick_dolly(codes)
    gm_ids, gm, gm_text = pick_gmmlu(gm_langs)
    wmt_ids, wmt = pick_wmt(wmt_langs)
    rows = []
    for l in codes:
        li = LANG_INFO[l]
        sub, d = dolly[l]
        if li["mah"]:
            rows += [_row(l, "chat", "mah", li["mah"], q, mah[l].loc[q, "prompt"]) for q in mah_ids]
        else:
            rows += [_row(l, "chat", "aya", sub, s, d.loc[s, "inputs"], fallback=True) for s in d_chat_fb]
        rows += [_row(l, "instruct", "aya", sub, s, d.loc[s, "inputs"]) for s in d_core]
        if li["gmmlu"]:
            rows += [_row(l, "reasoning", "gmmlu", li["gmmlu"], s, gm_text(gm[l], s) + REASON_SUFFIX.format(name=li["name"]))
                     for s in gm_ids]
        else:
            rows += [_row(l, "reasoning", "aya", sub, s, d.loc[s, "inputs"], fallback=True) for s in d_reason_fb]
        for k in wmt_ids:
            sid = f"{k[0]}#{k[1]}"
            if l == "en":  # reverse direction: German reference -> English
                txt = wmt["de"][k]["target"]
                rows.append(_row(l, "translation", "wmt", "en-de_DE(reversed)", sid,
                                 TRANS_TEMPLATE.format(src="German", tgt="English", text=txt)))
            else:
                rows.append(_row(l, "translation", "wmt", li["wmt"], sid,
                                 TRANS_TEMPLATE.format(src="English", tgt=li["name"], text=wmt[l][k]["source"])))
    for r in rows:
        r["prompt"] = str(r["prompt"]).strip()
    return rows


def stats(rows) -> dict:
    per_lang = Counter(r["lang"] for r in rows)
    return {"n": len(rows), "seed": SEED, "per_lang": dict(per_lang),
            "per_kind": dict(Counter(r["kind"] for r in rows)),
            "fallback_rows": dict(Counter(r["lang"] for r in rows if r["fallback"])),
            "per_source": dict(Counter(r["source"].split(":")[0] for r in rows)),
            "licenses": dict(Counter(r["license"] for r in rows)),
            "max_prompt_chars": max(len(r["prompt"]) for r in rows),
            "sources": SOURCES,
            "sha256": hashlib.sha256("\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True)
                                               for r in rows).encode()).hexdigest()}


def validate(rows):
    codes = [c for c, *_ in LANGS]
    per = Counter(r["lang"] for r in rows)
    want = N_CHAT + N_INSTRUCT + N_REASON + N_TRANS
    assert set(per) == set(codes), f"languages {sorted(per)}"
    assert all(per[c] == want for c in codes), per
    assert len({r["id"] for r in rows}) == len(rows), "duplicate ids"
    assert all(r["prompt"] and len(r["prompt"]) <= MAX_PROMPT_CHARS + 200 for r in rows)
    assert all(r["license"] and r["source"] and r["source_revision"] for r in rows)
    # content-matched: each (kind, source_id) set is identical across languages that use the same block
    for kind in ("instruct", "translation"):
        ids = {c: {r["source_id"] for r in rows if r["lang"] == c and r["kind"] == kind} for c in codes}
        assert len({frozenset(v) for v in ids.values()}) == 1, f"{kind} not parallel"


def load(path: str) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/prompts.jsonl")
    ap.add_argument("--rebuild", action="store_true", help="ignore the cached file")
    ap.add_argument("--check", action="store_true", help="rebuild and compare with the cached file")
    a = ap.parse_args(argv)
    if os.path.exists(a.out) and not (a.rebuild or a.check):
        rows = load(a.out)
        validate(rows)
        print(f"[prompts] cached {a.out}: {len(rows)} rows")
        return 0
    rows = build()
    validate(rows)
    if a.check and os.path.exists(a.out):
        old = load(a.out)
        same = old == rows
        print(f"[prompts] rebuild {'IDENTICAL to' if same else 'DIFFERS from'} {a.out}")
        return 0 if same else 1
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    st = stats(rows)
    json.dump(st, open(os.path.splitext(a.out)[0] + "_stats.json", "w"), indent=1, ensure_ascii=False)
    print(f"[prompts] wrote {a.out}: {st['n']} rows, kinds {st['per_kind']}, fallback {st['fallback_rows']}, "
          f"sha256 {st['sha256'][:12]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
