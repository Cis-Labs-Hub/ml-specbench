"""CPU tests (no GPU, no vLLM): config construction, argument parsing, language check, c1 subset, and a full
specbench.run() -> tables.py pass against a fake `vllm` module with synthetic acceptance histograms.

Usage: python test_cpu.py [--prompts data/prompts.jsonl] [--keep DIR]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import specbench as sb  # noqa: E402
import tables as tb  # noqa: E402


# ------------------------------------------------------------------ fake vllm
class _Spec:
    def __init__(self, hist, drafted):
        self.histogram, self.num_draft_tokens = hist, drafted

    def to_dict(self):  # same keys as vllm.v1.metrics.stats.RequestSpecDecodeMetrics.to_dict
        steps = sum(self.histogram)
        acc = sum(j * c for j, c in enumerate(self.histogram))
        return {"mean_acceptance_length": 1 + acc / steps if steps else 1.0,
                "draft_acceptance_rate": acc / self.num_draft_tokens if self.num_draft_tokens else 0.0,
                "acceptance_histogram": list(self.histogram), "num_spec_steps": steps,
                "num_accepted_draft_tokens": acc, "num_draft_tokens": self.num_draft_tokens,
                "num_spec_tokens": len(self.histogram) - 1}


class _Metric:
    def __init__(self, name, value=None, values=None):
        self.name, self.value, self.values = name, value, values


class FakeLLM:
    # per-language acceptance probability: English high, low-resource low (what we expect to see)
    P = {"en": 0.8, "de": 0.7, "zh": 0.65, "da": 0.3, "th": 0.25, "sw": 0.2, "bn": 0.25}

    def __init__(self, **kw):
        self.kw = kw
        spec = kw.get("speculative_config")
        self.k = spec["num_speculative_tokens"] if spec else 0
        self.method = (spec or {}).get("method", "baseline")
        self.counters = {"vllm:spec_decode_num_drafts": 0, "vllm:spec_decode_num_draft_tokens": 0,
                         "vllm:spec_decode_num_accepted_tokens": 0, "vllm:generation_tokens": 0}
        self.per_pos = [0] * self.k
        self.llm_engine = types.SimpleNamespace(vllm_config=types.SimpleNamespace(
            cache_config=types.SimpleNamespace(num_gpu_blocks=1234)))

    def get_tokenizer(self):
        return types.SimpleNamespace(
            apply_chat_template=lambda m, tokenize, add_generation_prompt, enable_thinking:
            "<|user|>" + m[0]["content"] + "<|assistant|>",
            encode=lambda s, add_special_tokens=False: list(s.encode("utf-8"))[: max(1, len(s) // 3)])

    def get_metrics(self):
        out = [_Metric(k, value=v) for k, v in self.counters.items()]
        if self.k:
            out.append(_Metric("vllm:spec_decode_num_accepted_tokens_per_pos", values=list(self.per_pos)))
        return out

    def chat(self, msgs, sp, use_tqdm=False, chat_template_kwargs=None):
        assert chat_template_kwargs == {"enable_thinking": False}
        outs = []
        for m in msgs:
            text = m[0]["content"]
            h = int(hashlib.md5(text.encode()).hexdigest(), 16)
            n = 20 + h % (sp.max_tokens - 20)
            ids = [(h >> (i % 64)) % 1000 for i in range(n)]
            if self.method == "eagle3" and h % 7 == 0:  # some greedy divergence for the equality metric
                ids[-1] += 1
            spec = None
            if self.k:
                lang = next((l for l in self.P if f"[{l}]" in text), None) or "en"
                rng = random.Random(h)
                p = self.P.get(lang, 0.5)
                hist, emitted, drafted = [0] * (self.k + 1), 0, 0
                while emitted < n:
                    j = 0
                    while j < self.k and rng.random() < p:
                        j += 1
                    hist[j] += 1
                    drafted += self.k
                    emitted += j + 1
                    for i in range(j):
                        self.per_pos[i] += 1
                spec = _Spec(hist, drafted)
                self.counters["vllm:spec_decode_num_drafts"] += sum(hist)
                self.counters["vllm:spec_decode_num_draft_tokens"] += drafted
                self.counters["vllm:spec_decode_num_accepted_tokens"] += sum(j * c for j, c in enumerate(hist))
            self.counters["vllm:generation_tokens"] += n
            c = types.SimpleNamespace(token_ids=ids, text=f"output for {text[:20]}", finish_reason="length",
                                      spec_decode_metrics=spec)
            outs.append(types.SimpleNamespace(outputs=[c], prompt_token_ids=list(range(len(text) // 3)),
                                              metrics=types.SimpleNamespace(arrival_time=1.0, first_token_latency=0.1)))
        return outs


class FakeSP:
    def __init__(self, temperature=0.0, max_tokens=16, seed=None):
        self.temperature, self.max_tokens, self.seed = temperature, max_tokens, seed


def install_fake_vllm():
    mod = types.ModuleType("vllm")
    mod.LLM, mod.SamplingParams, mod.__version__ = FakeLLM, FakeSP, "0.34.0-fake"
    sys.modules["vllm"] = mod


# ------------------------------------------------------------------ tests
def test_configs():
    p = sb.build_parser()
    for t, ms in sb.METHODS.items():
        for m in ms:
            a = p.parse_args(["config", "--target", t, "--method", m])
            kw = sb.llm_kwargs(t, m, a)
            assert kw["model"] == sb.TARGETS[t]["model"] and kw["revision"]
            assert kw["disable_log_stats"] is False and (kw.get("per_request_spec_decode_metrics") == "summary") == ("speculative_config" in kw)
            assert kw["enable_prefix_caching"] is False and kw["max_num_seqs"] == 8
            spec = kw.get("speculative_config")
            assert (spec is None) == (m == "baseline"), m
            if spec:
                assert spec["method"] in ("mtp", "dflash", "eagle3", "dspark") and spec["num_speculative_tokens"] > 0
                assert spec["method"] == "mtp" or len(spec.get("revision", "")) == 40, (t, m)
    a = p.parse_args(["config", "--method", "dflash", "--k", "15", "--kv-cache-gib", "4.5", "--eager",
                      "--full-conc", "8,32"])
    kw = sb.llm_kwargs("qwen3.5-9b", "dflash", a)
    assert kw["speculative_config"]["num_speculative_tokens"] == 15 and kw["kv_cache_memory_bytes"] == int(4.5 * 2**30)
    assert kw["enforce_eager"] and kw["max_num_seqs"] == 32
    assert kw["quantization"] == "fp8" and kw["max_model_len"] == 4096
    # METHODS dict is not mutated by --k
    assert sb.METHODS["qwen3.5-9b"]["dflash"]["num_speculative_tokens"] == 7
    assert sb.main(["config", "--method", "nope"]) == 2
    assert sb.main(["list"]) == 0
    print("ok configs")


def test_lang_check():
    lc = sb.lang_check
    cases = [
        ("The answer is B because the price level and the GDP fell in this case.", "en", "Latn", True),
        ("Die Antwort ist B, weil das Preisniveau und das BIP gesunken sind und es nicht anders ist.", "de", "Latn", True),
        ("The answer is B because the price level and the GDP fell in this case.", "de", "Latn", False),
        ("Jibu ni B kwa sababu kiwango cha bei na pato la taifa vilishuka katika hali hii na ni hivyo.", "sw", "Latn", True),
        ("คำตอบคือ B เพราะระดับราคาและ GDP ลดลงในกรณีนี้", "th", "Thai", True),
        ("The answer is B because the price level fell.", "th", "Thai", False),
        ("উত্তর হল B কারণ মূল্যস্তর এবং জিডিপি কমেছে।", "bn", "Beng", True),
        ("答案是B，因为价格水平和国内生产总值下降了。", "zh", "Hans", True),
        ("答えはBです。物価水準とGDPが低下したためです。", "zh", "Hans", False),
        ("答えはBです。物価水準とGDPが低下したためです。", "ja", "Jpan", True),
        ("الإجابة هي B لأن مستوى الأسعار والناتج المحلي انخفضا.", "ar", "Arab", True),
        ("Відповідь B, тому що рівень цін і ВВП знизилися.", "uk", "Cyrl", True),
        ("ok", "de", "Latn", None),
        ("```python\nprint('hello world this is code')\n```\nDas ist der Code und er ist nicht lang.", "de", "Latn", True),
    ]
    for text, lang, script, want in cases:
        got = lc(text, lang, script)["ok"]
        assert got == want, (text, lang, got)
    print("ok lang_check")


def test_c1_subset(rows):
    sub = sb.c1_subset(rows, 3)
    langs = {r["lang"] for r in rows}
    assert len(sub) == 3 * len(langs)
    for l in langs:
        kinds = [r["kind"] for r in sub if r["lang"] == l]
        assert kinds == ["chat", "instruct", "translation"], kinds
    sub5 = sb.c1_subset(rows, 5)
    assert [r["kind"] for r in sub5 if r["lang"] == "en"] == ["chat", "instruct", "translation", "reasoning", "chat"]
    # same content across languages for the matched kinds
    ids = {l: [r["source_id"] for r in sub if r["lang"] == l and r["kind"] == "translation"] for l in langs}
    assert len({tuple(v) for v in ids.values()}) == 1
    print("ok c1_subset")


def test_prom_delta():
    a = {"vllm:spec_decode_num_drafts": 10, "vllm:spec_decode_num_accepted_tokens_per_pos": [5, 3]}
    b = {"vllm:spec_decode_num_drafts": 25, "vllm:spec_decode_num_accepted_tokens_per_pos": [9, 6, 1]}
    assert sb.prom_delta(a, b) == {"vllm:spec_decode_num_drafts": 15,
                                   "vllm:spec_decode_num_accepted_tokens_per_pos": [4, 3, 1]}
    assert tb.al_from_hist([2, 0, 2]) == 2.0 and tb.al_from_hist([2, 0, 2], 1) == 1.5
    assert tb.common_prefix([1, 2, 3], [1, 2, 4, 5]) == 0.5
    print("ok prom_delta / hist math")


def test_end_to_end(prompts, work, langs="en,de,zh,da,th,sw,bn"):
    install_fake_vllm()
    # never download drafter weights in CPU tests: fake EAGLE-3 draft vocab = target ids < 500
    sb.draft_vocab = lambda spec: set(range(500)) if spec and spec.get("method") == "eagle3" else None
    # tag each prompt with its language so the fake engine can vary acceptance by language
    rows = [json.loads(l) for l in open(prompts, encoding="utf-8")]
    keep = set(langs.split(","))
    fake_p = os.path.join(work, "prompts_fake.jsonl")
    with open(fake_p, "w", encoding="utf-8") as f:
        for r in rows:
            if r["lang"] in keep:
                r = dict(r, prompt=f"[{r['lang']}] " + r["prompt"])
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    runs = os.path.join(work, "runs")
    for m in ("baseline", "mtp", "dflash", "eagle3"):
        rc = sb.main(["run", "--method", m, "--prompts", fake_p, "--out", runs, "--max-tokens", "96",
                      "--c1-per-lang", "2"])
        assert rc == 0, m
    # resume: a complete run is skipped
    assert sb.main(["run", "--method", "mtp", "--prompts", fake_p, "--out", runs]) == 0
    out_json, out_md = os.path.join(work, "results.json"), os.path.join(work, "specbench_tables.md")
    assert tb.main(["--runs", runs, "--out-json", out_json, "--out-md", out_md]) == 0
    res = json.load(open(out_json))
    R = {(r["method"], r["lang"]): r for r in res["rows"]}
    # recompute AL for one cell directly from requests.jsonl and compare
    reqs = [json.loads(l) for l in open(os.path.join(runs, "qwen3.5-9b", "dflash", "requests.jsonl"))]
    th = [r for r in reqs if r["lang"] == "th" and r["conc"] == 8]
    steps = sum(sum(r["spec"]["acceptance_histogram"]) for r in th)
    acc = sum(r["spec"]["num_accepted_draft_tokens"] for r in th)
    assert abs(R[("dflash", "th")]["al"] - (1 + acc / steps)) < 1e-9
    assert abs(R[("dflash", "th")]["al"] - R[("dflash", "th")]["al_prom"]) < 1e-9, "per-request vs Prometheus"
    assert R[("dflash", "en")]["al"] > R[("dflash", "th")]["al"]
    assert R[("mtp", "en")]["k"] == 3 and "7" in R[("dflash", "en")]["al_at"] and "7" not in R[("mtp", "en")]["al_at"]
    assert R[("mtp", "en")]["match_c8"] == 1.0 and R[("eagle3", "en")]["match_c8"] <= 1.0
    s = res["summary"]["dflash"]
    assert s["gap"] > 0.25 and s["go_gap_ge_25pct"] is True
    assert set(res["summary"]) == {"mtp", "dflash", "eagle3"} and "beats_mtp_al" in s
    assert res["noise_floor_c1_vs_full"] == 1.0
    assert 0.3 < R[("eagle3", "en")]["draft_vocab_cov"] < 0.7 and R[("dflash", "en")]["draft_vocab_cov"] is None
    md = open(out_md).read()
    for needle in ("## Summary: English vs non-English", "## Mean acceptance length per language", "| th |",
                   "## Output tokens/s per language", "## AL by prompt kind"):
        assert needle in md, needle
    print("ok end-to-end (fake vllm):", {m: (round(v["al_en"], 2), round(v["al_non_en"], 2), round(v["gap"], 3))
                                        for m, v in res["summary"].items()})
    return out_md


def test_local_drafter(prompts, work):
    """A local (unpublished) drafter dir registers as its own method, keeps pinned entries intact, records sha256s,
    and runs end to end through specbench + tables like any pinned drafter."""
    install_fake_vllm()
    d = os.path.join(work, "export_ft")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "config.json"), "w") as f:
        f.write('{"architectures": ["DFlash2DraftModel"]}')
    with open(os.path.join(d, "model.safetensors"), "wb") as f:
        f.write(b"\0" * 64)
    before = json.dumps(sb.METHODS, sort_keys=True)
    try:
        sb.register_local_drafters("qwen3.8-27b", ["nope"])
        raise AssertionError("bad spec accepted")
    except ValueError:
        pass
    try:
        sb.register_local_drafters("qwen3.8-27b", ["dflash-zlab=/x"])
        raise AssertionError("pinned name overwritten")
    except ValueError:
        pass
    assert json.dumps(sb.METHODS, sort_keys=True) == before
    p = sb.build_parser()
    a = p.parse_args(["config", "--target", "qwen3.8-27b", "--method", "dflash-cis", "--drafter", f"dflash-cis={d}"])
    sb.register_local_drafters("qwen3.8-27b", a.drafter)
    kw = sb.llm_kwargs("qwen3.8-27b", "dflash-cis", a)
    spec = kw["speculative_config"]
    assert spec == {"method": "dflash", "model": os.path.abspath(d), "num_speculative_tokens": 7}, spec
    assert kw["per_request_spec_decode_metrics"] == "summary"
    fp = sb.drafter_fingerprint(sb.METHODS["qwen3.8-27b"]["dflash-cis"])
    assert len(fp["model.safetensors"]) == 64 and len(fp["config.json"]) == 64
    assert sb.drafter_fingerprint(sb.METHODS["qwen3.8-27b"]["dflash-zlab"]) is None
    # env form, comma-separated, with method and k
    os.environ["SPECBENCH_DRAFTERS"] = f"dflash-cis0={d}:dflash:3"
    try:
        assert sb.main(["config", "--target", "qwen3.8-27b", "--method", "dflash-cis0"]) == 0
        assert sb.METHODS["qwen3.8-27b"]["dflash-cis0"]["num_speculative_tokens"] == 3
        # end to end with the fake engine on the 27B target registry
        rows = [json.loads(l) for l in open(prompts, encoding="utf-8")]
        fake_p = os.path.join(work, "prompts_local.jsonl")
        with open(fake_p, "w", encoding="utf-8") as f:
            for r in rows:
                if r["lang"] in ("en", "th"):
                    f.write(json.dumps(dict(r, prompt=f"[{r['lang']}] " + r["prompt"]), ensure_ascii=False) + "\n")
        runs = os.path.join(work, "runs_local")
        for m in ("baseline", "mtp", "dflash-cis"):
            assert sb.main(["run", "--target", "qwen3.8-27b", "--method", m, "--prompts", fake_p, "--out", runs,
                            "--max-tokens", "64", "--c1-per-lang", "1", "--drafter", f"dflash-cis={d}"]) == 0, m
    finally:
        os.environ.pop("SPECBENCH_DRAFTERS", None)
    meta = json.load(open(os.path.join(runs, "qwen3.8-27b", "dflash-cis", "meta.json")))
    assert meta["local_drafter"]["path"] == os.path.abspath(d)
    assert "local" not in meta["llm_kwargs"]["speculative_config"]
    out_json, out_md = os.path.join(work, "results_local.json"), os.path.join(work, "tables_local.md")
    assert tb.main(["--runs", runs, "--target", "qwen3.8-27b", "--out-json", out_json, "--out-md", out_md]) == 0
    md = open(out_md).read()
    assert f"| dflash-cis | {os.path.abspath(d)} | 7 |" in md, md[:600]
    assert "dflash-cis" in json.load(open(out_json))["summary"]
    print("ok local drafter method")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default=os.path.join(HERE, "data", "prompts.jsonl"))
    ap.add_argument("--keep", default="", help="keep the fake run outputs in this directory")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.prompts, encoding="utf-8")]
    test_configs()
    test_lang_check()
    test_c1_subset(rows)
    test_prom_delta()
    work = a.keep or tempfile.mkdtemp(prefix="specbench_test_")
    os.makedirs(work, exist_ok=True)
    try:
        md = test_end_to_end(a.prompts, work)
        test_local_drafter(a.prompts, work)
        if a.keep:
            print("tables:", md)
    finally:
        if not a.keep:
            shutil.rmtree(work, ignore_errors=True)
    print("ALL CPU TESTS PASSED")


if __name__ == "__main__":
    main()
