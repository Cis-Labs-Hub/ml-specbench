"""ML-SpecBench runner: one (target, method) per process, so each run starts with a clean GPU.

For every prompt it records the greedy output token ids (for output equality against the baseline), per-request
speculative-decoding acceptance (vLLM 0.34 `per_request_spec_decode_metrics="summary"`, a histogram of accepted
draft tokens per verify step), a check that the answer is in the prompt's language, and timings.

Two passes per method:
  full  all prompts, language by language, in static waves of C requests (C = --full-conc, default 8).
        Acceptance metrics come from this pass. Wall time per language gives output tok/s at concurrency C.
  c1    a fixed subset (--c1-per-lang per language, mixed kinds), one request at a time: tok/s at concurrency 1.

Aggregate Prometheus counters (`llm.get_metrics()`, needs disable_log_stats=False) are snapshotted before and after
each language batch as a cross-check of the per-request numbers.

Usage (VM):
  python specbench.py run --target qwen3.5-9b --method dflash --prompts data/prompts.jsonl --out runs
  python specbench.py config --target qwen3.5-9b --method dflash          # print the LLM kwargs (CPU)
  python specbench.py list                                               # targets and methods
  python specbench.py run --target qwen3.8-27b --method dflash-cis --drafter dflash-cis=ftwork/export ...
                                                   # a local (unpublished) drafter directory, z-lab layout
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

# ----------------------------------------------------------------------------------------------------------------
# Registry. Revisions are pinned (HF commit shas read 2026-11-30).
# ----------------------------------------------------------------------------------------------------------------
TARGETS = {
    # L4 (22.5 GiB): bf16 weights (~19 GB with the vision tower) leave no room for KV + drafter, so fp8 online quant.
    "qwen3.5-9b": dict(model="Qwen/Qwen3.5-9B", revision="c202236235762e1c871ad0ccb60c8ee5ba337b9a",
                       quant="fp8", max_model_len=4096, gpu_mem=0.92, max_num_batched_tokens=4096,
                       mm_limits={"image": 0, "video": 0, "audio": 0}, gpu="L4", license="apache-2.0"),
    # H100 80GB. Official FP8 checkpoint (28 GB), the most-downloaded Qwen3.8-27B variant.
    "qwen3.8-27b": dict(model="Qwen/Qwen3.8-27B-FP8", revision="c3a462cc3d38cf351f3b26cbd763469eeb74ef81",
                        quant=None, max_model_len=8192, gpu_mem=0.90, max_num_batched_tokens=8192,
                        mm_limits={"image": 0, "video": 0, "audio": 0}, gpu="H100", license="apache-2.0"),
    # H100 80GB only (optional): bf16 26B-A4B MoE is ~52 GB.
    "gemma4-26b-a4b": dict(model="google/gemma-4-26B-A4B-it", revision="4d7ae4984b7db7de8f8457170b3f1a419ee76d52",
                           quant=None, max_model_len=8192, gpu_mem=0.90, max_num_batched_tokens=8192,
                           mm_limits={"image": 0, "video": 0, "audio": 0}, gpu="H100", license="apache-2.0"),
}

# speculative_config per method (None = no speculation). `k` = num_speculative_tokens.
METHODS = {
    "qwen3.5-9b": {
        "baseline": None,
        # Native MTP: 1 MTP layer in the checkpoint (text_config.mtp_num_hidden_layers=1, 15 `mtp.*` tensors).
        # vLLM maps model_type qwen3_5 -> qwen3_5_mtp / Qwen3_5MTP; "qwen3_5_mtp" is a deprecated alias of "mtp".
        "mtp": {"method": "mtp", "num_speculative_tokens": 3},
        # z-lab DFlash, Modal retrain (2026-06-19): 6 layers (5 SWA causal + 1 full bidirectional), block 16,
        # target layers [1,5,...,29]. k=7 (block 8) is z-lab's recommended serving block for batched use and halves
        # the per-request Gated-DeltaNet state copies vLLM keeps for speculation versus k=15 (L4 memory).
        "dflash": {"method": "dflash", "model": "z-lab/Qwen3.5-9B-DFlash",
                   "revision": "5fc3b3d474760f18c516db87d84c37edbfd3ede6", "num_speculative_tokens": 7},
        "dflash-b16": {"method": "dflash", "model": "z-lab/Qwen3.5-9B-DFlash",
                       "revision": "5fc3b3d474760f18c516db87d84c37edbfd3ede6", "num_speculative_tokens": 15},
        # Pre-retrain z-lab release (2026-04-07): 5 full-attention layers, target layers [1,8,15,22,29].
        "dflash-v1": {"method": "dflash", "model": "z-lab/Qwen3.5-9B-DFlash",
                      "revision": "492f4b532a957a50561e1418e5a3f31690f127f4", "num_speculative_tokens": 7},
        # EAGLE-3, 1 layer, draft vocab 50k (top tokens of UltraChat), trained on open-perfectblend. Apache-2.0.
        "eagle3": {"method": "eagle3", "model": "yuyijiong/Qwen3.5-9B-Eagle3",
                   "revision": "714ce5fc15d0f67c2cda74ca5d692865c49f5374", "num_speculative_tokens": 7},
        # EAGLE-3, draft vocab 32k, ShareGPT. Apache-2.0.
        "eagle3-sharegpt": {"method": "eagle3", "model": "BLR2/Qwen3.5-9B-Eagle3-ShareGPT",
                            "revision": "1ae65e83069078712a2877c5790706e71bea629b", "num_speculative_tokens": 7},
    },
    "qwen3.8-27b": {
        "baseline": None,
        # Qwen3.8-27B ships 1 MTP layer (text_config.mtp_num_hidden_layers=1); vLLM chains it for k>1.
        "mtp": {"method": "mtp", "num_speculative_tokens": 3},
        # Public drafters, all Apache-2.0, all DFlash2DraftModel/DSparkDraftModel (vLLM 0.34 registry), k=7 per cards.
        "dflash-incoai": {"method": "dflash", "model": "incoai/Qwen3.8-27B-DFlash2",
                          "revision": "015e795645c74b1a0eeef3b570031fb62e769bc5", "num_speculative_tokens": 7},
        "dflash-zlab": {"method": "dflash", "model": "z-lab/Qwen3.8-27B-DFlash2",
                        "revision": "50307d4c4cde6860d4eee73e2547cd786fe8e8a4", "num_speculative_tokens": 7},
        "dflash-redhat": {"method": "dflash", "model": "RedHatAI/Qwen3.8-27B-speculator.dflash2",
                          "revision": "2981a6bd815c90f128ebe1e54eefccd484ded5d2", "num_speculative_tokens": 7},
        "dspark-redhat": {"method": "dspark", "model": "RedHatAI/Qwen3.8-27B-speculator.dspark",
                          "revision": "87ca2fdc67f316f6c1f9ebc7ef7bbb0ad299a4ce", "num_speculative_tokens": 7},
    },
    "gemma4-26b-a4b": {
        "baseline": None,
        # Gemma 4 MTP = Google's assistant checkpoint (model_type gemma4_assistant -> Gemma4MTPModel, shares KV
        # with the target). Docs show k=1; k=3 chains it. Untested here.
        "mtp": {"method": "mtp", "model": "google/gemma-4-26B-A4B-it-assistant",
                "revision": "6e5aaaf4c42b98394530b8fda2e95cadd65c151c", "num_speculative_tokens": 3},
        # z-lab card (vLLM PR #41703 build) adds "attention_backend": "flash_attn" for the drafter; 0.34 default here.
        "dflash": {"method": "dflash", "model": "z-lab/gemma-4-26B-A4B-it-DFlash",
                   "revision": "77d4202772dfe50b2396ec7bac9cfffc7b9e7057", "num_speculative_tokens": 15},
        "dflash-b8": {"method": "dflash", "model": "z-lab/gemma-4-26B-A4B-it-DFlash",
                      "revision": "77d4202772dfe50b2396ec7bac9cfffc7b9e7057", "num_speculative_tokens": 7},
        "eagle3": {"method": "eagle3", "model": "RedHatAI/gemma-4-26B-A4B-it-speculator.eagle3",
                   "revision": "226b2692d48029aae52adc1d0021a9d58709d33c", "num_speculative_tokens": 3},
    },
}

SMOKE_LANGS = ["en", "th"]


def register_local_drafters(target: str, specs: list[str]) -> list[str]:
    """Add methods for local drafter directories (e.g. our fine-tuned DFlash2 export), without touching the pinned
    registry entries. Each spec is NAME=PATH[:METHOD[:K]] (METHOD default dflash, K default 7); comma-separated
    specs are also accepted (env SPECBENCH_DRAFTERS). Returns the registered names."""
    names = []
    for item in (x.strip() for s in specs for x in s.split(",")):
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"--drafter expects NAME=PATH[:METHOD[:K]], got {item!r}")
        name, rest = item.split("=", 1)
        parts = rest.split(":")
        path, method = parts[0], (parts[1] if len(parts) > 1 and parts[1] else "dflash")
        k = int(parts[2]) if len(parts) > 2 else 7
        if name in METHODS[target] and not METHODS[target][name].get("local"):
            raise ValueError(f"{name!r} is a pinned method; pick another name for a local drafter")
        METHODS[target][name] = {"method": method, "model": os.path.abspath(path), "num_speculative_tokens": k,
                                 "local": True}
        names.append(name)
    return names


def drafter_fingerprint(spec: dict | None) -> dict | None:
    """sha256 of a local drafter's config.json + weights (provenance for unpublished checkpoints)."""
    if not spec or not spec.get("local"):
        return None
    import hashlib
    out = {"path": spec["model"]}
    for f in sorted(os.listdir(spec["model"])):
        if f == "config.json" or f.endswith(".safetensors"):
            h = hashlib.sha256()
            with open(os.path.join(spec["model"], f), "rb") as fh:
                for b in iter(lambda: fh.read(1 << 22), b""):
                    h.update(b)
            out[f] = h.hexdigest()
    return out


def llm_kwargs(target: str, method: str, a) -> dict:
    t = TARGETS[target]
    spec = METHODS[target][method]
    kw = dict(model=t["model"], revision=t["revision"], quantization=t["quant"],
              max_model_len=a.max_model_len or t["max_model_len"],
              gpu_memory_utilization=a.gpu_mem or t["gpu_mem"],
              max_num_seqs=max(a.full_conc),
              max_num_batched_tokens=t["max_num_batched_tokens"],
              limit_mm_per_prompt=t["mm_limits"],
              # Hybrid (Gated-DeltaNet) targets: prefix caching switches Mamba state to "align" mode; prompts are
              # distinct anyway, so keep it off for every method (same engine settings for all).
              enable_prefix_caching=False,
              seed=0,
              disable_log_stats=False)                      # needed for llm.get_metrics()
    if spec is not None:
        # CompletionOutput.spec_decode_metrics; vLLM rejects this flag without a speculative_config (baseline).
        kw["per_request_spec_decode_metrics"] = "summary"
    if a.kv_cache_gib:
        kw["kv_cache_memory_bytes"] = int(a.kv_cache_gib * 2**30)
    if a.eager:
        kw["enforce_eager"] = True
    if spec is not None:
        spec = {k: v for k, v in spec.items() if k != "local"}   # registry-only flag, not a vLLM field
        if a.k:
            spec["num_speculative_tokens"] = a.k
        kw["speculative_config"] = spec
    return kw


# ----------------------------------------------------------------------------------------------------------------
# Output-language check (cheap heuristic; flags answers that drift into English or another script)
# ----------------------------------------------------------------------------------------------------------------
_SCRIPT_RE = {
    "Hans": re.compile(r"[一-鿿]"), "Jpan": re.compile(r"[぀-ヿ一-鿿]"),
    "Hang": re.compile(r"[가-힯ᄀ-ᇿ]"), "Arab": re.compile(r"[؀-ۿ]"),
    "Deva": re.compile(r"[ऀ-ॿ]"), "Beng": re.compile(r"[ঀ-৿]"),
    "Thai": re.compile(r"[฀-๿]"), "Cyrl": re.compile(r"[Ѐ-ӿ]"),
}
_LETTER = re.compile(r"[^\W\d_]", re.U)
_STOP = {
    "en": "the and is of to in that it for with are this you be on".split(),
    "es": "que de la el en los para una es por las con del se".split(),
    "fr": "le la les des est et une pour que dans du en vous sur".split(),
    "de": "der die und ist nicht das mit ein eine zu den sie es auf".split(),
    "pt": "que de não uma para com os em é do da no se as".split(),
    "tr": "ve bir bu için ile da de olarak daha çok gibi olan ne".split(),
    "vi": "của và là có các một những được cho không trong với này".split(),
    "id": "dan yang di untuk dengan ini dari dalam tidak adalah akan itu atau".split(),
    "sw": "na ya wa kwa ni katika za la hii kuwa au cha vya".split(),
    "da": "og at det er en til på som med ikke af for den har".split(),
    "pl": "i w nie na się jest do że z to jak dla od".split(),
}


def lang_check(text: str, lang: str, script: str) -> dict:
    """{'ok': bool|None, 'score': float}. Non-Latin scripts: share of letters in the expected script (ok >= 0.5;
    code and Latin terms are common, hence the low bar). Latin: target stopwords vs English stopwords."""
    text = re.sub(r"```.*?```", " ", text, flags=re.S)  # ignore code blocks
    if script in _SCRIPT_RE:
        letters = _LETTER.findall(text)
        if len(letters) < 5:
            return {"ok": None, "score": 0.0}
        share = len(_SCRIPT_RE[script].findall(text)) / len(letters)
        if script == "Hans":  # Chinese must not contain kana
            share = 0.0 if re.search(r"[぀-ヿ]", text) else share
        return {"ok": share >= 0.5, "score": round(share, 3)}
    words = re.findall(r"[^\W\d_]+", text.lower(), re.U)
    if len(words) < 5:
        return {"ok": None, "score": 0.0}
    en = sum(w in _STOP["en"] for w in words)
    if lang == "en":
        return {"ok": en > 0, "score": round(en / len(words), 3)}
    tgt = sum(w in _STOP.get(lang, []) for w in words)
    return {"ok": tgt >= en and tgt > 0, "score": round(tgt / len(words), 3)}


# ----------------------------------------------------------------------------------------------------------------
def c1_subset(rows: list[dict], n: int) -> list[dict]:
    """Per language: round-robin over kinds (chat, instruct, translation, reasoning), first unused item each."""
    order = ["chat", "instruct", "translation", "reasoning"]
    out = []
    langs = list(dict.fromkeys(r["lang"] for r in rows))
    for l in langs:
        pools = {k: [r for r in rows if r["lang"] == l and r["kind"] == k] for k in order}
        picked, i = [], 0
        while len(picked) < n and any(pools.values()):
            k = order[i % len(order)]
            if pools[k]:
                picked.append(pools[k].pop(0))
            i += 1
        out += picked
    return out


def prom_snapshot(llm) -> dict:
    names = ("vllm:spec_decode_num_drafts", "vllm:spec_decode_num_draft_tokens",
             "vllm:spec_decode_num_accepted_tokens", "vllm:generation_tokens", "vllm:prompt_tokens")
    out = {}
    try:
        for m in llm.get_metrics():
            if m.name in names:
                out[m.name] = out.get(m.name, 0) + m.value
            elif m.name == "vllm:spec_decode_num_accepted_tokens_per_pos":
                prev = out.get(m.name, [])
                vals = list(m.values)
                out[m.name] = [(prev[i] if i < len(prev) else 0) + (vals[i] if i < len(vals) else 0)
                               for i in range(max(len(prev), len(vals)))]
    except Exception as e:  # metrics are a cross-check only
        out["error"] = repr(e)[:200]
    return out


def prom_delta(a: dict, b: dict) -> dict:
    d = {}
    for k, v in b.items():
        if k == "error":
            continue
        if isinstance(v, list):
            p = a.get(k, [])
            d[k] = [v[i] - (p[i] if i < len(p) else 0) for i in range(len(v))]
        else:
            d[k] = v - a.get(k, 0)
    return d


def spec_dict(c) -> dict | None:
    m = getattr(c, "spec_decode_metrics", None)
    if m is None:
        return None
    if hasattr(m, "to_dict"):
        return m.to_dict()
    return {"histogram": list(getattr(m, "histogram", [])), "num_draft_tokens": getattr(m, "num_draft_tokens", 0)}


def req_metrics(o) -> dict:
    m = getattr(o, "metrics", None)
    if m is None:
        return {}
    try:
        items = vars(m).items()
    except TypeError:
        return {}
    return {k: v for k, v in items if isinstance(v, (int, float)) and not isinstance(v, bool)}


def draft_vocab(spec: dict | None):
    """EAGLE-3 drafters predict over a reduced vocab: target id = draft id + d2t[draft id]. Returns a set or None."""
    if not spec or spec.get("method") != "eagle3":
        return None
    try:
        from huggingface_hub import hf_hub_download
        from safetensors import safe_open
        p = hf_hub_download(spec["model"], "model.safetensors", revision=spec.get("revision"))
        with safe_open(p, "pt") as f:
            if "d2t" not in f.keys():
                return None
            d2t = f.get_tensor("d2t").long()
        import torch
        return set((torch.arange(len(d2t)) + d2t).tolist())
    except Exception as e:
        print(f"[warn] draft vocab unavailable: {e!r}", flush=True)
        return None


def run(a) -> int:
    rows = [json.loads(l) for l in open(a.prompts, encoding="utf-8")]
    if a.langs:
        keep = a.langs.split(",")
        rows = [r for r in rows if r["lang"] in keep]
    if a.per_lang:
        rows = [r for l in dict.fromkeys(r["lang"] for r in rows)
                for r in [x for x in rows if x["lang"] == l][:a.per_lang]]
    out_dir = os.path.join(a.out, a.target, a.method)
    os.makedirs(out_dir, exist_ok=True)
    meta_p, req_p = os.path.join(out_dir, "meta.json"), os.path.join(out_dir, "requests.jsonl")
    if os.path.exists(meta_p) and json.load(open(meta_p)).get("complete") and not a.force:
        print(f"[specbench] {a.target}/{a.method} already complete, skipping (use --force)")
        return 0

    kw = llm_kwargs(a.target, a.method, a)
    spec = kw.get("speculative_config")
    fingerprint = drafter_fingerprint(METHODS[a.target][a.method])
    print(f"[specbench] {a.target}/{a.method}: {len(rows)} prompts, LLM kwargs:\n{json.dumps(kw, indent=1)}", flush=True)
    from vllm import LLM, SamplingParams
    import vllm
    t0 = time.time()
    llm = LLM(**kw)
    load_s = time.time() - t0
    tok = llm.get_tokenizer()
    chat_kw = {"chat_template_kwargs": {"enable_thinking": bool(a.thinking)}}
    sp = SamplingParams(temperature=0.0, max_tokens=a.max_tokens, seed=0)
    dvocab = draft_vocab(spec)

    max_len = kw["max_model_len"]
    msgs = {}
    skipped = []
    for r in rows:
        m = [{"role": "user", "content": r["prompt"]}]
        # tokenize=False + encode: transformers 5 returns a dict from apply_chat_template(tokenize=True)
        try:
            s = tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True,
                                        enable_thinking=bool(a.thinking))
            n = len(tok.encode(s, add_special_tokens=False))
        except Exception as e:  # length guard only; never fail the run on it
            print(f"[warn] token count failed ({e!r}); using a byte-length bound", flush=True)
            n = len(r["prompt"].encode("utf-8")) // 2 + 32
        if n + a.max_tokens > max_len:
            skipped.append(r["id"])
            continue
        msgs[r["id"]] = m
    rows = [r for r in rows if r["id"] in msgs]

    # warmup (CUDA graphs, autotuning): two short generations, not recorded
    llm.chat([msgs[rows[0]["id"]], msgs[rows[-1]["id"]]], SamplingParams(temperature=0.0, max_tokens=32),
             use_tqdm=False, **chat_kw)

    fout = open(req_p, "w", encoding="utf-8")

    def record(r, o, conc, wall=None):
        c = o.outputs[0]
        ids = list(c.token_ids)
        rec = {"id": r["id"], "lang": r["lang"], "kind": r["kind"], "conc": conc, "method": a.method,
               "n_prompt": len(o.prompt_token_ids or []), "n_out": len(ids), "finish": c.finish_reason,
               "token_ids": ids, "text": c.text, "spec": spec_dict(c), "lang_check": lang_check(c.text, r["lang"], r["script"]),
               "req_metrics": req_metrics(o)}
        if wall is not None:
            rec["wall_s"] = wall
        if dvocab is not None and ids:
            rec["draft_vocab_cov"] = round(sum(t in dvocab for t in ids) / len(ids), 4)
        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    langs = list(dict.fromkeys(r["lang"] for r in rows))
    per_lang = {}
    for conc in a.full_conc:
        for l in langs:
            lr = [r for r in rows if r["lang"] == l]
            p0, t1, n_out = prom_snapshot(llm), time.time(), 0
            for w in range(0, len(lr), conc):
                wave = lr[w:w + conc]
                outs = llm.chat([msgs[r["id"]] for r in wave], sp, use_tqdm=False, **chat_kw)
                for r, o in zip(wave, outs):
                    n_out += record(r, o, conc)["n_out"]
            dt = time.time() - t1
            per_lang[f"{l}@c{conc}"] = {"wall_s": round(dt, 3), "n_out": n_out, "n_req": len(lr),
                                        "tok_s": round(n_out / dt, 2) if dt else None,
                                        "prom": prom_delta(p0, prom_snapshot(llm))}
            print(f"[specbench] c{conc} {l}: {len(lr)} req, {n_out} tok, {dt:.1f}s, {n_out / max(dt, 1e-9):.1f} tok/s",
                  flush=True)
    sub = c1_subset(rows, a.c1_per_lang) if a.c1_per_lang else []
    for l in langs:
        lr = [r for r in sub if r["lang"] == l]
        if not lr:
            continue
        t1, n_out = time.time(), 0
        for r in lr:
            ts = time.time()
            o = llm.chat([msgs[r["id"]]], sp, use_tqdm=False, **chat_kw)[0]
            n_out += record(r, o, 1, wall=round(time.time() - ts, 4))["n_out"]
        dt = time.time() - t1
        per_lang[f"{l}@c1"] = {"wall_s": round(dt, 3), "n_out": n_out, "n_req": len(lr),
                               "tok_s": round(n_out / dt, 2) if dt else None}
        print(f"[specbench] c1 {l}: {len(lr)} req, {n_out} tok, {dt:.1f}s, {n_out / max(dt, 1e-9):.1f} tok/s", flush=True)
    fout.close()

    cc = getattr(getattr(llm.llm_engine, "vllm_config", None), "cache_config", None)
    meta = {"target": a.target, "method": a.method, "llm_kwargs": kw, "load_s": round(load_s, 1),
            "max_tokens": a.max_tokens, "thinking": bool(a.thinking), "full_conc": a.full_conc,
            "c1_per_lang": a.c1_per_lang, "n_prompts": len(rows), "skipped_too_long": skipped,
            "per_lang": per_lang, "num_gpu_blocks": getattr(cc, "num_gpu_blocks", None),
            "versions": versions(vllm), "prompts_file": os.path.abspath(a.prompts), "local_drafter": fingerprint,
            "elapsed_s": round(time.time() - t0, 1), "complete": True}
    json.dump(meta, open(meta_p, "w"), indent=1)
    print(f"[specbench] done {a.target}/{a.method} in {meta['elapsed_s']}s (load {meta['load_s']}s)", flush=True)
    return 0


def versions(vllm_mod=None) -> dict:
    v = {"python": sys.version.split()[0]}
    for name in ("torch", "transformers", "flashinfer"):
        try:
            v[name] = __import__(name).__version__
        except Exception:
            pass
    if vllm_mod is not None:
        v["vllm"] = vllm_mod.__version__
    try:
        import torch
        v["gpu"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return v


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "config"):
        p = sub.add_parser(name)
        p.add_argument("--target", default="qwen3.5-9b", choices=sorted(TARGETS))
        p.add_argument("--method", default="baseline")
        p.add_argument("--prompts", default="data/prompts.jsonl")
        p.add_argument("--out", default="runs")
        p.add_argument("--max-tokens", type=int, default=384)
        p.add_argument("--full-conc", type=lambda s: [int(x) for x in s.split(",")], default=[8],
                       help="concurrency for the all-prompts pass(es), comma-separated")
        p.add_argument("--c1-per-lang", type=int, default=3, help="prompts per language at concurrency 1 (0 = off)")
        p.add_argument("--langs", default="", help="comma-separated language codes (default all)")
        p.add_argument("--per-lang", type=int, default=0, help="first N prompts per language (smoke)")
        p.add_argument("--k", type=int, default=0, help="override num_speculative_tokens")
        p.add_argument("--max-model-len", type=int, default=0)
        p.add_argument("--gpu-mem", type=float, default=0)
        p.add_argument("--kv-cache-gib", type=float, default=0, help="fixed KV pool (vLLM kv_cache_memory_bytes)")
        p.add_argument("--eager", action="store_true", help="enforce_eager (smoke tests: skips graph capture)")
        p.add_argument("--thinking", action="store_true", help="enable_thinking=True in the chat template")
        p.add_argument("--force", action="store_true")
        p.add_argument("--drafter", action="append", default=[],
                       help="local drafter method NAME=PATH[:METHOD[:K]] (repeatable; env SPECBENCH_DRAFTERS too)")
    lp = sub.add_parser("list")
    lp.add_argument("--target", default=None, choices=sorted(TARGETS))
    lp.add_argument("--drafter", action="append", default=[])
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    local = list(a.drafter) + ([os.environ["SPECBENCH_DRAFTERS"]] if os.environ.get("SPECBENCH_DRAFTERS") else [])
    if local:
        register_local_drafters(a.target or "qwen3.8-27b", local)
    if a.cmd == "list":
        for t, ms in METHODS.items():
            print(t, TARGETS[t]["model"], f"({TARGETS[t]['gpu']})")
            for m, s in ms.items():
                print(f"  {m:16s} {json.dumps(s)}")
        return 0
    if a.method not in METHODS[a.target]:
        print(f"unknown method {a.method!r} for {a.target}; have {sorted(METHODS[a.target])}", file=sys.stderr)
        return 2
    if a.cmd == "config":
        print(json.dumps(llm_kwargs(a.target, a.method, a), indent=1))
        return 0
    return run(a)


if __name__ == "__main__":  # vLLM spawns its engine process: keep everything behind this guard
    sys.exit(main())
