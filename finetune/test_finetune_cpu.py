"""CPU tests for the fine-tune pipeline (no GPU, no model downloads).

  gen_responses.py   fake vLLM: speculator-format rows, thinking share, per-row seeds, skip-too-long, torn-line resume
  prepare-data       our rows pass speculators' pretokenized path unchanged (needs speculators; skipped otherwise)
  ft_tools.py        budget projection, checkpoint integrity / latest, vLLM parity of two runs, ship-bar summary
  run_finetune.sh    bash -n; DRY run walks every stage to ALL_DONE; the exact training command it generates runs
                     through the pinned trainer (`--dry-run`, tiny random DFlash2) and the result exports back to
                     z-lab's layout bit-identical (needs speculators + z-lab dflash; skipped otherwise)

  pytest -q test_finetune_cpu.py
"""
from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
import types
import zipfile

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ft_tools  # noqa: E402
import gen_responses as gr  # noqa: E402

RESULTS = os.path.join(HERE, "..", "results", "specbench_results.json")


# ------------------------------------------------------------------------------------------------ fake vLLM
class FakeTok:
    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True):
        think = "<think>\n" if enable_thinking else "<think>\n\n</think>\n\n"
        return f"<|im_start|>user\n{msgs[0]['content']}<|im_end|>\n<|im_start|>assistant\n{think}"

    def encode(self, s, add_special_tokens=False):
        return [ord(c) % 1000 for c in s]


class FakeSP:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class FakeLLM:
    calls = []

    def __init__(self, **kw):
        self.kw = kw

    def get_tokenizer(self):
        return FakeTok()

    def generate(self, prompts, sps, use_tqdm=False):
        FakeLLM.calls.append(len(prompts))
        outs = []
        for p, sp in zip(prompts, sps):
            n = 5 + sp.seed % 7
            ids = [(sp.seed + i) % 997 for i in range(n)]
            c = types.SimpleNamespace(token_ids=ids, text="x" * n, finish_reason="stop" if n < 11 else "length")
            outs.append(types.SimpleNamespace(outputs=[c], prompt_token_ids=p["prompt_token_ids"]))
        return outs


@pytest.fixture
def fake_vllm(monkeypatch):
    mod = types.ModuleType("vllm")
    mod.LLM, mod.SamplingParams = FakeLLM, FakeSP
    monkeypatch.setitem(sys.modules, "vllm", mod)
    FakeLLM.calls = []
    return mod


def _prompts(path, n=400):
    with open(path, "w", encoding="utf-8") as f:
        for i in range(n):
            lang = ["en", "da", "th", "sw"][i % 4]
            p = "hello world " * (400 if i == 7 else 1)        # row 7 is too long for the tiny max-model-len
            f.write(json.dumps({"id": f"t-{lang}-{i:04d}", "lang": lang, "prompt": p + str(i),
                                "source": "fake", "license": "apache-2.0"}) + "\n")


def test_gen_responses_rows_resume_and_stats(tmp_path, fake_vllm):
    pp, out = str(tmp_path / "p.jsonl"), str(tmp_path / "r.jsonl")
    _prompts(pp)
    args = ["--prompts", pp, "--out", out, "--max-model-len", "600", "--max-tokens", "64", "--chunk", "100"]
    a = gr.build_parser().parse_args(args + ["--limit", "250"])
    assert gr.run(a) == 0
    rows = [json.loads(l) for l in open(out)]
    assert len(rows) == 249 and FakeLLM.calls == [99, 100, 50]        # row 7 skipped (too long)
    for r in rows:
        assert len(r["input_ids"]) == len(r["loss_mask"]) == r["n_prompt"] + r["n_out"]
        assert r["loss_mask"][:r["n_prompt"]] == [0] * r["n_prompt"] and all(r["loss_mask"][r["n_prompt"]:])
        assert r["thinking"] == gr.thinking_for(r["id"], 0.15)
    th = sum(r["thinking"] for r in rows) / len(rows)
    assert 0.08 < th < 0.22, th
    # the rendered prompt really used the thinking flag
    r0 = next(r for r in rows if r["thinking"])
    r1 = next(r for r in rows if not r["thinking"])
    assert r0["input_ids"][:r0["n_prompt"]][-3:] != r1["input_ids"][:r1["n_prompt"]][-3:]
    # preemption mid-write: torn last line, then resume the full set
    with open(out, "a") as f:
        f.write('{"id": "t-en-0300", "lang": "en", "inp')
    FakeLLM.calls = []
    assert gr.run(gr.build_parser().parse_args(args)) == 0
    rows2 = [json.loads(l) for l in open(out)]
    # the too-long row 7 is retried (and skipped again) in the first chunk: 99 + 51 prompts generated
    assert len(rows2) == 399 and len({r["id"] for r in rows2}) == 399 and FakeLLM.calls == [99, 51]
    assert rows2[:249] == rows                                           # earlier rows untouched
    st = json.load(open(str(tmp_path / "r_stats.json")))
    assert st["n_rows"] == 399 and st["skipped_too_long"] == ["t-sw-0007"] and len(st["runs"]) == 2
    assert st["totals"]["rows"] == 399 and set(st["by_lang"]) == {"en", "da", "th", "sw"}
    # same seeds -> same outputs on a rerun from scratch
    out3 = str(tmp_path / "r3.jsonl")
    assert gr.run(gr.build_parser().parse_args(args[:2] + ["--out", out3] + args[4:])) == 0
    a3 = {json.loads(l)["id"]: json.loads(l)["input_ids"] for l in open(out3)}
    assert all(a3[r["id"]] == r["input_ids"] for r in rows2)


def test_rows_pass_speculators_prepare(tmp_path, fake_vllm):
    prep = pytest.importorskip("speculators.data_generation.preprocessing")
    pp, out = str(tmp_path / "p.jsonl"), str(tmp_path / "r.jsonl")
    _prompts(pp, 40)
    assert gr.run(gr.build_parser().parse_args(["--prompts", pp, "--out", out, "--max-model-len", "600",
                                                "--max-tokens", "64"])) == 0
    rows = [json.loads(l) for l in open(out)]
    batch = {"input_ids": [r["input_ids"] for r in rows], "loss_mask": [[bool(x) for x in r["loss_mask"]] for r in rows]}
    res = prep._passthrough_pretokenized(batch, max_length=600)
    lst = lambda x: x.tolist() if hasattr(x, "tolist") else list(x)  # noqa: E731
    assert [lst(x) for x in res["input_ids"]] == batch["input_ids"]
    assert [list(map(bool, lst(m))) for m in res["loss_mask"]] == batch["loss_mask"]


# ------------------------------------------------------------------------------------------------ ft_tools
def _fake_ckpt(d, step, broken=False):
    os.makedirs(d, exist_ok=True)
    hdr = json.dumps({"a": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]}}).encode()
    with open(os.path.join(d, "model.safetensors"), "wb") as f:
        f.write(struct.pack("<Q", len(hdr)) + hdr + (b"\0\0" if broken else b"\0\0\0\0"))
    with zipfile.ZipFile(os.path.join(d, "optimizer_state_dict.pt"), "w") as z:
        z.writestr("data.pkl", b"x" * 10)
    json.dump({"epoch": 0, "local_step": step}, open(os.path.join(d, "training_state.json"), "w"))
    json.dump({}, open(os.path.join(d, "config.json"), "w"))


def test_ckpt_tools(tmp_path):
    save = str(tmp_path / "ckpt")
    _fake_ckpt(os.path.join(save, "0"), 100)
    _fake_ckpt(os.path.join(save, "1"), 50, broken=True)            # torn save of epoch 1
    os.makedirs(os.path.join(save, "interrupted"))
    os.symlink("0", os.path.join(save, "epoch0_step100"))
    assert ft_tools.ckpt_ok(os.path.join(save, "0")) and not ft_tools.ckpt_ok(os.path.join(save, "1"))
    assert ft_tools.latest_ckpt(save) == os.path.join(save, "0")
    _fake_ckpt(os.path.join(save, "1"), 60)
    assert ft_tools.latest_ckpt(save) == os.path.join(save, "1")
    assert ft_tools.latest_ckpt(str(tmp_path / "none")) is None


def test_project(tmp_path):
    p = str(tmp_path / "steps.tsv")
    with open(p, "w") as f:
        for i in range(40):
            f.write(f"{i}\t{1000 + 1.2 * i:.3f}\t{50 + i * 0.01:.2f}\n")
    json.dump({"batches_per_epoch": 5000, "grad_accum": 1}, open(p + ".meta.json", "w"))
    r = ft_tools.project(p, epochs=2, max_hours=5.0)
    assert abs(r["step_s_median"] - 1.2) < 1e-6 and r["total_steps"] == 10000
    assert abs(r["projected_hours"] - 3.33) < 0.01 and r["max_steps"] == 0 and r["peak_alloc_gib"] == 50.39
    r = ft_tools.project(p, epochs=2, max_hours=2.0)
    assert r["max_steps"] == 6000 and r["epochs_covered"] == 1.2


def _run_dir(d, al_shift=0):
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "requests.jsonl"), "w") as f:
        for i in range(8):
            h = [3, 2, 1 + (al_shift if i == 0 else 0), 0, 0, 0, 0, 1]
            f.write(json.dumps({"id": f"x{i}", "lang": "en" if i < 4 else "th", "conc": 8, "token_ids": [1, 2, i],
                                "spec": {"acceptance_histogram": h}}) + "\n")


def test_parity_runs(tmp_path):
    a, b, c = (str(tmp_path / n) for n in "abc")
    _run_dir(a), _run_dir(b), _run_dir(c, al_shift=6)
    r = ft_tools.parity_runs(a, b)
    assert r["ok"] and r["same_histogram_share"] == 1.0 and r["n"] == 8
    r = ft_tools.parity_runs(a, c)
    assert not r["ok"] and r["same_histogram_share"] == 7 / 8


@pytest.mark.skipif(not os.path.exists(RESULTS), reason="bench results not present")
def test_summary_on_bench_results(tmp_path):
    r = json.load(open(RESULTS))
    # the published file already contains the real fine-tune run; replace it with a synthetic one
    r["rows"] = [x for x in r["rows"] if x["method"] != "dflash-cis"]
    r["summary"].pop("dflash-cis", None)
    rows = [dict(x, method="dflash-cis", al=x["al"] + (0.0 if x["lang"] == "en" else 0.5),
                 tok_s_c8=x["tok_s_c8"] * (1.0 if x["lang"] == "en" else 1.3))
            for x in r["rows"] if x["method"] == "dflash-zlab"]
    r["rows"] += rows
    r["summary"]["dflash-cis"] = dict(r["summary"]["dflash-zlab"], al_non_en=r["summary"]["dflash-zlab"]["al_non_en"] + 0.5)
    p = str(tmp_path / "results.json")
    json.dump(r, open(p, "w"))
    s = ft_tools.summary(p, "dflash-cis", "dflash-zlab", "mtp")
    assert s["ref_wins_vs_mtp_c8_tok_s"] == 3                       # the published bench: 3/20 languages
    assert s["wins_vs_mtp_c8_tok_s"] > 3 and abs(s["en_change"]) < 1e-9
    assert 0.35 < s["non_en_gap_recovered"] < 0.45                    # 0.5 of the 1.27 en - non-en gap
    assert s["ship_bar"]["english_al_ge_3.7"] and s["ship_bar"]["non_en_al_up"]


# ------------------------------------------------------------------------------------------------ chain
def test_chain_dry_run_and_trainer_flags(tmp_path):
    sh = os.path.join(HERE, "run_finetune.sh")
    assert subprocess.run(["bash", "-n", sh]).returncode == 0
    env = dict(os.environ, DRY="1", W=str(tmp_path / "w"), FT=HERE, SPEC="/content/specbench", VENV="/venv",
               TVENV="/tvenv", PATH="/usr/bin:/bin")
    p = subprocess.run(["bash", sh], env=env, capture_output=True, text=True, timeout=120)
    out = p.stdout
    stages = ["install", "prompts", "predownload", "responses", "convert", "parity_vllm", "prepare", "smoke_train",
              "train", "export", "specbench", "sanity_en", "tables"]
    for s in stages:
        assert f"] {s}\n" in out, (s, out[-2000:])
    assert "STAGE_FAILED" not in out and out.rstrip().endswith("ALL_DONE"), out[-1500:]
    # a second DRY launch skips every completed stage (resumability of the stage runner)
    p2 = subprocess.run(["bash", sh], env=env, capture_output=True, text=True, timeout=120)
    assert all(f"skip {s} (done" in p2.stdout for s in stages)
    cmd = open(tmp_path / "w" / "logs" / "train_smoke.log").read().split("\n")[0]
    assert cmd.startswith("+ /tvenv/bin/python") and "train_ft.py" in cmd
    flags = cmd.split("train_ft.py ", 1)[1].split()
    for f in ("--from-pretrained", "--selector-miss-policy", "--muon-weight-decay", "--checkpoint-freq"):
        assert f in flags
    # the generated flags must parse in the pinned trainer and build the model from a converted z-lab checkpoint
    pytest.importorskip("speculators.models.dflash2")
    zlab = pytest.importorskip("dflash.model")
    import convert_zlab as cz
    import test_convert_parity as tcp
    import torch
    from safetensors.torch import save_file
    from transformers import Qwen3_5Config
    from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
    root = tmp_path / "tiny"
    zdir, vdir, sdir = str(root / "zlab"), str(root / "verifier"), str(root / "spec")
    os.makedirs(zdir), os.makedirs(vdir), os.makedirs(root / "prep")
    torch.manual_seed(0)
    cfg = tcp.zlab_config()
    zm = zlab.DFlash2DraftModel(Qwen3Config(**cfg))
    with torch.no_grad():
        for n, prm in zm.named_parameters():
            prm.copy_(1.0 + 0.1 * torch.randn_like(prm) if n.endswith("norm.weight") else 0.05 * torch.randn_like(prm))
    save_file({k.replace("_codebook.weight", "_codebook"): v.to(torch.bfloat16).contiguous()
               for k, v in zm.state_dict().items() if "rotary" not in k}, os.path.join(zdir, "model.safetensors"))
    json.dump(cfg, open(os.path.join(zdir, "config.json"), "w"), indent=2)
    vc = Qwen3_5Config(text_config=dict(hidden_size=tcp.H, vocab_size=tcp.V, num_hidden_layers=tcp.NT,
                                        intermediate_size=128, num_attention_heads=4, num_key_value_heads=2, head_dim=16),
                       vision_config=dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2,
                                          out_hidden_size=tcp.H))
    vc.architectures = ["Qwen3_5ForConditionalGeneration"]
    vc.save_pretrained(vdir)
    save_file({"model.language_model.embed_tokens.weight": torch.randn(tcp.V, tcp.H).to(torch.bfloat16),
               "lm_head.weight": (0.2 * torch.randn(tcp.V, tcp.H)).to(torch.bfloat16),
               "model.language_model.norm.weight": (0.1 * torch.randn(tcp.H)).to(torch.bfloat16)},
              os.path.join(vdir, "model.safetensors"))
    cz.to_spec(zdir, vdir, sdir)
    w = str(tmp_path / "w")
    sub = {"/hf/Qwen/Qwen3.8-27B-FP8": vdir, f"{w}/zlab_spec": sdir, f"{w}/prep": str(root / "prep"),
           f"{w}/ckpt_smoke": str(root / "ckpt_dry")}
    flags = [sub.get(x, x) for x in flags]
    r = subprocess.run([sys.executable, os.path.join(HERE, "train_ft.py"), *flags, "--dry-run",
                        "--draft-attn-impl", "eager"], cwd=str(root), capture_output=True, text=True, timeout=600,
                       env=dict(os.environ, HF_HUB_OFFLINE="1"))
    assert r.returncode == 0, r.stderr[-3000:]
    assert "verifier_lm_head now shares" in r.stderr
    cz.export(str(root / "ckpt_dry"), zdir, str(root / "export"))
    rep = cz.verify(zdir, str(root / "export"), values=True)
    assert rep["ok"], rep
    shutil.rmtree(root, ignore_errors=True)
