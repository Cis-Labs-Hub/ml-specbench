"""Target-model responses for drafter training: Qwen/Qwen3.8-27B-FP8 on vLLM 0.34 answers every training prompt.

Output rows are speculator-format (`input_ids`, `loss_mask`) that `speculators prepare-data` passes through
unchanged (data_generation/preprocessing.py:468-493): input_ids = the exact prompt token ids vLLM served (chat
template rendered here, thinking on/off per row) + the generated token ids; loss_mask = 0 on the prompt, 1 on the
response. No re-rendering later, so the trainer sees byte-for-byte the token stream the target produced.

Choices:
  * thinking: deterministic ~15% of rows (sha256 of the row id) render with enable_thinking=True, the rest with
    enable_thinking=False (empty <think></think> block), because users serve both modes; the bench is thinking-off.
  * sampling, not greedy: temperature 0.7, top_p 0.95, top_k 20 (the target's generation_config.json ships
    temperature 1.0 / top_p 0.95 / top_k 20; 0.7 keeps low-resource-language answers from drifting). The trainer's
    targets are the target's full next-token distributions recomputed from hidden states, not the sampled tokens,
    so sampling only diversifies the contexts the drafter sees; greedy data would visit only the argmax path
    (and loops on long outputs). Per-request seeds (from the row id) make every row reproducible.
  * max 768 new tokens; prompts that would exceed --max-model-len are skipped and listed in the stats.
Resumable: rows are appended per chunk (flush + fsync); ids already in --out are skipped, so a preempted VM
restarts where it stopped (at most one chunk is lost). Reports tokens/s per chunk and a projected finish time.

  python gen_responses.py --prompts data/ft_prompts.jsonl --out data/responses.jsonl
  python gen_responses.py ... --limit 64 --chunk 64          # smoke
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

TARGET = "Qwen/Qwen3.8-27B-FP8"
TARGET_REV = "c3a462cc3d38cf351f3b26cbd763469eeb74ef81"


def thinking_for(row_id: str, frac: float) -> bool:
    return int(hashlib.sha256(("think:" + row_id).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < frac


def seed_for(row_id: str) -> int:
    return int(hashlib.sha256(("seed:" + row_id).encode()).hexdigest()[:8], 16)


def done_ids(path: str) -> set[str]:
    out = set()
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                out.add(json.loads(line)["id"])
            except (json.JSONDecodeError, KeyError):
                continue  # a torn last line from a preemption: that row is simply regenerated
    return out


def repair_tail(path: str) -> int:
    """Drop a partially written last line (preemption mid-write). Returns bytes removed."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return 0
    with open(path, "rb+") as f:
        data = f.read()
        if data.endswith(b"\n"):
            return 0
        cut = data.rfind(b"\n") + 1
        f.truncate(cut)
        return len(data) - cut


def build_llm(a):
    from vllm import LLM
    kw = dict(model=a.model, revision=a.revision, max_model_len=a.max_model_len,
              gpu_memory_utilization=a.gpu_mem, max_num_seqs=a.max_num_seqs,
              max_num_batched_tokens=a.max_num_batched_tokens,
              limit_mm_per_prompt={"image": 0, "video": 0, "audio": 0}, seed=0)
    if a.mtp:
        kw["speculative_config"] = {"method": "mtp", "num_speculative_tokens": a.mtp}
    print(f"[gen] LLM kwargs {json.dumps(kw)}", flush=True)
    return LLM(**kw), kw


def run(a) -> int:
    rows = [json.loads(l) for l in open(a.prompts, encoding="utf-8")]
    if a.limit:
        rows = rows[:a.limit]
    repaired = repair_tail(a.out)
    if repaired:
        print(f"[gen] removed a torn last line ({repaired} bytes) from {a.out}", flush=True)
    have = done_ids(a.out)
    todo = [r for r in rows if r["id"] not in have]
    print(f"[gen] {len(rows)} prompts, {len(have)} already done, {len(todo)} to generate", flush=True)
    stats_p = a.stats or os.path.splitext(a.out)[0] + "_stats.json"
    if not todo:
        write_stats(a, stats_p, rows, None, [])
        return 0

    from vllm import SamplingParams
    t0 = time.time()
    llm, kw = build_llm(a)
    tok = llm.get_tokenizer()
    load_s = time.time() - t0

    def render(r, thinking):
        s = tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False,
                                    add_generation_prompt=True, enable_thinking=thinking)
        return tok.encode(s, add_special_tokens=False)

    skipped = []
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fout = open(a.out, "a", encoding="utf-8")
    gen_tok = gen_s = 0
    for c0 in range(0, len(todo), a.chunk):
        chunk = todo[c0:c0 + a.chunk]
        prompts, sps, meta = [], [], []
        for r in chunk:
            th = thinking_for(r["id"], a.thinking_frac)
            ids = render(r, th)
            if len(ids) + a.max_tokens > a.max_model_len:
                skipped.append(r["id"])
                continue
            prompts.append({"prompt_token_ids": ids})
            sps.append(SamplingParams(temperature=a.temperature, top_p=a.top_p, top_k=a.top_k,
                                      max_tokens=a.max_tokens, seed=seed_for(r["id"])))
            meta.append((r, th, ids))
        if not prompts:
            continue
        t1 = time.time()
        outs = llm.generate(prompts, sps, use_tqdm=False)
        dt = time.time() - t1
        n_chunk = 0
        for (r, th, ids), o in zip(meta, outs):
            c = o.outputs[0]
            out_ids = list(c.token_ids)
            n_chunk += len(out_ids)
            rec = {"id": r["id"], "lang": r["lang"], "source": r.get("source"), "license": r.get("license"),
                   "thinking": th, "n_prompt": len(ids), "n_out": len(out_ids), "finish": c.finish_reason,
                   "input_ids": list(ids) + out_ids, "loss_mask": [0] * len(ids) + [1] * len(out_ids),
                   "text": c.text}
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fout.flush()
        os.fsync(fout.fileno())
        gen_tok += n_chunk
        gen_s += dt
        done_n = c0 + len(chunk)
        rate = gen_tok / max(gen_s, 1e-9)
        left = (len(todo) - done_n) * (gen_tok / max(done_n - len(skipped), 1)) / max(rate, 1e-9)
        print(f"[gen] {done_n}/{len(todo)}: chunk {len(prompts)} req, {n_chunk} tok in {dt:.0f}s = "
              f"{n_chunk / max(dt, 1e-9):.0f} tok/s; overall {rate:.0f} tok/s; ~{left / 60:.0f} min left", flush=True)
    fout.close()
    write_stats(a, stats_p, rows, {"llm_kwargs": kw, "load_s": round(load_s, 1), "gen_tokens": gen_tok,
                                   "gen_seconds": round(gen_s, 1),
                                   "tok_per_s": round(gen_tok / max(gen_s, 1e-9), 1)}, skipped)
    return 0


def write_stats(a, path, rows, run_info, skipped):
    by_lang = {}
    n = 0
    with open(a.out, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            n += 1
            s = by_lang.setdefault(r["lang"], {"rows": 0, "prompt_tok": 0, "out_tok": 0, "thinking": 0,
                                                "finish_length": 0})
            s["rows"] += 1
            s["prompt_tok"] += r["n_prompt"]
            s["out_tok"] += r["n_out"]
            s["thinking"] += bool(r["thinking"])
            s["finish_length"] += r["finish"] == "length"
    prev = {}
    if os.path.exists(path):
        try:
            prev = json.load(open(path))
        except json.JSONDecodeError:
            prev = {}
    runs = prev.get("runs", []) + ([run_info] if run_info else [])
    stats = {"target": a.model, "revision": a.revision, "prompts_file": os.path.abspath(a.prompts),
             "n_prompts": len(rows), "n_rows": n, "skipped_too_long": sorted(set(prev.get("skipped_too_long", [])) |
                                                                            set(skipped)),
             "sampling": {"temperature": a.temperature, "top_p": a.top_p, "top_k": a.top_k,
                          "max_tokens": a.max_tokens, "thinking_frac": a.thinking_frac},
             "totals": {k: sum(v[k] for v in by_lang.values()) for k in
                        ("rows", "prompt_tok", "out_tok", "thinking", "finish_length")} if by_lang else {},
             "by_lang": dict(sorted(by_lang.items())), "runs": runs}
    json.dump(stats, open(path, "w"), indent=1)
    print(f"[gen] stats -> {path}: {stats['totals']}", flush=True)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompts", default="data/ft_prompts.jsonl")
    ap.add_argument("--out", default="data/responses.jsonl")
    ap.add_argument("--stats", default="")
    ap.add_argument("--model", default=TARGET)
    ap.add_argument("--revision", default=TARGET_REV)
    ap.add_argument("--max-model-len", type=int, default=4096, help="= trainer --total-seq-len")
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--thinking-frac", type=float, default=0.15)
    ap.add_argument("--gpu-mem", type=float, default=0.92)
    ap.add_argument("--max-num-seqs", type=int, default=192)
    ap.add_argument("--max-num-batched-tokens", type=int, default=16384)
    ap.add_argument("--mtp", type=int, default=0, help="native MTP speculation with k tokens while generating "
                                                     "(lossless for sampling; 0 = off)")
    ap.add_argument("--chunk", type=int, default=2048, help="prompts per generate() call (= max work lost)")
    ap.add_argument("--limit", type=int, default=0)
    return ap


if __name__ == "__main__":  # vLLM spawns its engine: keep everything behind this guard
    sys.exit(run(build_parser().parse_args()))
