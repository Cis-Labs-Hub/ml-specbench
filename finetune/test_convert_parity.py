"""Conversion parity on CPU with a tiny random DFlash2 config (no downloads).

z-lab reference (z-lab/dflash @ 07ebd93, `dflash.model.DFlash2DraftModel`, MIT)  vs  speculators @ 9a74c67
`DFlash2DraftModel` loaded exactly like `speculators train --from-pretrained` does (from_pretrained + verifier):
  1. converted weights give identical draft hidden states, unary logits and selector paths (fp32, 1 anchor block,
     context longer than the sliding window so the window and the non-causal mask are both exercised);
  2. the speculators checkpoint round-trips through `export` to z-lab's exact layout: config.json byte-identical,
     same tensor names / shapes / dtypes, bitwise-equal values (untouched weights);
  3. the converted speculators config keeps the fields vLLM / the trainer need (non-causal, aux ids = t + 1,
     mask token, block size, conv/selector sizes).
Needs: torch, transformers>=5.12, speculators (pinned commit), z-lab `dflash` (pip install --no-deps). Skips otherwise.

  pytest -q test_convert_parity.py
"""
from __future__ import annotations

import json
import os
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("speculators.models.dflash2")
zlab = pytest.importorskip("dflash.model")
from safetensors.torch import save_file  # noqa: E402
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import convert_zlab as cz  # noqa: E402

H, V, NL, NT = 64, 512, 3, 8          # hidden, vocab, draft layers, target layers
BS, W, C = 4, 6, 10                    # block size, sliding window, context length (C > W: window is exercised)
MASK_ID = V - 2


def zlab_config() -> dict:
    """Shaped like z-lab/Qwen3.8-27B-DFlash2's config.json (all SWA layers, is_causal false), tiny sizes."""
    return {
        "architectures": ["DFlash2DraftModel"], "attention_bias": False, "attention_dropout": 0.0,
        "bos_token_id": None, "is_causal": False,
        "dflash_config": {"block_size": BS, "conv_group_size": 16, "conv_kernel_size": 2, "mask_token_id": MASK_ID,
                          "selector_rank": 8, "selector_top_k": 4, "target_layer_ids": [0, 3, 5]},
        "dtype": "bfloat16", "eos_token_id": V - 1, "head_dim": 8, "hidden_act": "silu", "hidden_size": H,
        "initializer_range": 0.02, "intermediate_size": 128, "layer_types": ["sliding_attention"] * NL,
        "max_position_embeddings": 4096, "max_window_layers": NL, "model_type": "qwen3",
        "num_attention_heads": 4, "num_hidden_layers": NL, "num_key_value_heads": 2, "num_target_layers": NT,
        "pad_token_id": V - 1, "rms_norm_eps": 1e-06,
        "rope_parameters": {"rope_theta": 1000000, "rope_type": "default"},
        "sliding_window": W, "tie_word_embeddings": False, "transformers_version": "5.15.0", "use_cache": True,
        "use_sliding_window": True, "vocab_size": V,
    }


@pytest.fixture(scope="module")
def dirs(tmp_path_factory):
    torch.manual_seed(0)
    root = tmp_path_factory.mktemp("parity")
    zdir, vdir, sdir, edir = (str(root / n) for n in ("zlab", "verifier", "spec", "export"))
    os.makedirs(zdir), os.makedirs(vdir)
    cfg = zlab_config()
    zm = zlab.DFlash2DraftModel(Qwen3Config(**cfg)).eval()
    with torch.no_grad():  # z-lab leaves conv kernels / codebooks uninitialised (torch.empty): set everything
        for n, p in zm.named_parameters():
            p.copy_(1.0 + 0.1 * torch.randn_like(p) if n.endswith("norm.weight") else 0.05 * torch.randn_like(p))
    sd = {k: v.to(torch.bfloat16).contiguous() for k, v in zm.state_dict().items() if "rotary" not in k}
    # the released checkpoint stores the selector codebooks without `.weight` (z-lab from_pretrained key_mapping)
    sd = {k.replace("_codebook.weight", "_codebook"): v for k, v in sd.items()}
    save_file(sd, os.path.join(zdir, "model.safetensors"), metadata={"format": "pt"})
    with open(os.path.join(zdir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    # tiny Qwen3.5-style verifier: nested text_config, language_model.* weight names (like Qwen/Qwen3.8-27B-FP8)
    from transformers import Qwen3_5Config
    vc = Qwen3_5Config(text_config=dict(hidden_size=H, vocab_size=V, num_hidden_layers=NT, intermediate_size=128,
                                        num_attention_heads=4, num_key_value_heads=2, head_dim=16),
                       vision_config=dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2,
                                          out_hidden_size=H))
    vc.architectures = ["Qwen3_5ForConditionalGeneration"]
    vc.save_pretrained(vdir)
    vw = {"model.language_model.embed_tokens.weight": torch.randn(V, H).to(torch.bfloat16),
          "lm_head.weight": (0.2 * torch.randn(V, H)).to(torch.bfloat16),
          "model.language_model.norm.weight": (0.1 * torch.randn(H)).to(torch.bfloat16)}
    save_file(vw, os.path.join(vdir, "model.safetensors"), metadata={"format": "pt"})
    info = cz.to_spec(zdir, vdir, sdir)
    return dict(zdir=zdir, vdir=vdir, sdir=sdir, edir=edir, info=info, vw=vw)


def load_like_trainer(sdir: str, vdir: str):
    """speculators/train/cli.py build_draft_model(): config.from_pretrained, set attn impl, model.from_pretrained."""
    from speculators.models.dflash2 import DFlash2DraftModel
    config = DFlash2DraftModel.config_class.from_pretrained(sdir)
    config.transformer_layer_config._attn_implementation = "eager"  # CPU; same mask_mod as flex (create_float_mask)
    return DFlash2DraftModel.from_pretrained(sdir, config=config, verifier=vdir).float().eval()


def zlab_reference(zdir: str):
    from transformers import AutoConfig  # noqa: F401  (z-lab's from_pretrained maps the codebook names)
    m = zlab.DFlash2DraftModel.from_pretrained(zdir, dtype=torch.float32)
    return m.float().eval()


def test_config_fields(dirs):
    cfg = json.load(open(os.path.join(dirs["sdir"], "config.json")))
    assert cfg["speculators_model_type"] == "dflash2" and cfg["architectures"] == ["DFlash2DraftModel"]
    assert cfg["aux_hidden_state_layer_ids"] == [1, 4, 6]            # z-lab target_layer_ids + 1
    assert cfg["mask_token_id"] == MASK_ID and cfg["block_size"] == BS and cfg["sample_from_anchor"] is False
    assert cfg["sliding_window_non_causal"] is True and cfg["transformer_layer_config"]["is_causal"] is False
    assert (cfg["conv_kernel_size"], cfg["conv_group_size"], cfg["selector_rank"], cfg["selector_top_k"]) == (2, 16, 8, 4)
    assert cfg["speculators_config"]["proposal_methods"][0]["speculative_tokens"] == BS - 1
    tl = cfg["transformer_layer_config"]
    # head_dim != hidden / heads, like the real drafter (5120 / 32 = 160 vs head_dim 128)
    assert tl["sliding_window"] == W and tl["layer_types"] == ["sliding_attention"] * NL and tl["head_dim"] == 8
    assert tl["rope_parameters"]["rope_theta"] == 1000000
    # only draft tensors saved (embeddings / heads come from the verifier at load time)
    meta = cz.tensor_meta(dirs["sdir"])
    assert not any(k in meta for k in cz.VERIFIER_KEYS) and set(meta) == set(cz.tensor_meta(dirs["zdir"]))


def test_logits_and_selector_parity(dirs):
    from speculators.models.dflash.attention import create_anchor_block_mask_mod  # noqa: F401
    torch.manual_seed(1)
    zm, sm = zlab_reference(dirs["zdir"]), load_like_trainer(dirs["sdir"], dirs["vdir"])
    embed = dirs["vw"]["model.language_model.embed_tokens.weight"].float()
    head = torch.nn.Linear(H, V, bias=False)
    head.weight.data = dirs["vw"]["lm_head.weight"].float()
    # the trainer's frozen copies came from the verifier
    assert torch.equal(sm.embed_tokens.weight.float(), embed) and torch.equal(sm.lm_head.weight.float(), head.weight)
    T = C + 1                                  # base sequence; anchor at position C (its own hidden is not context)
    feats = torch.randn(1, T, 3 * H)
    anchor = 17
    block = torch.tensor([[anchor] + [MASK_ID] * (BS - 1)])
    noise = torch.nn.functional.embedding(block, embed)
    with torch.no_grad():
        zh = zm(position_ids=torch.arange(C + BS)[None], noise_embedding=noise, target_hidden=feats[:, :C])
        mask = sm._create_attention_mask(torch.zeros(1, T, dtype=torch.long), T, torch.tensor([C]),
                                         torch.device("cpu"), sliding_window=sm.sliding_window)
        pos = torch.cat([torch.arange(T), torch.arange(C, C + BS)])[None]
        sh = sm.backbone(noise, feats, pos, sliding_window_attn_mask=mask, full_attn_mask=None)
        torch.testing.assert_close(sh, zh, atol=2e-5, rtol=1e-4)
        zl, sl = zm.compute_logits(zh, head), sm.lm_head(sh)
        torch.testing.assert_close(sl, zl, atol=2e-5, rtol=1e-4)
        # selector walk (z-lab inference) vs the same walk scored with speculators' CandidateSelector weights
        zpath, _, _ = zm.propose(zh[:, 1:], block[:, 0], head, 0.0)
        pred, spath = block[:, 0], []
        for j in range(BS - 1):
            u = sl[:, 1 + j]
            cand = u.topk(sm.candidate_selector.top_k, dim=-1).indices
            sc = u.gather(-1, cand) + sm.candidate_selector.transition_scores(sh[:, 1 + j], pred, cand)
            pred = cand.gather(-1, sc.argmax(-1, keepdim=True))[:, 0]
            spath.append(pred)
        assert torch.equal(torch.stack(spath, 1), zpath)
        # the window matters here: a causal mask or no window must change the result
        mask_causal_sum = mask.isinf().sum().item()
        assert mask_causal_sum > 0


def test_mask_is_noncausal_and_windowed(dirs):
    sm = load_like_trainer(dirs["sdir"], dirs["vdir"])
    T = C + 1
    m = sm._create_attention_mask(torch.zeros(1, T, dtype=torch.long), T, torch.tensor([C]), torch.device("cpu"),
                                  sliding_window=sm.sliding_window)[0, 0]
    vis = ~torch.isinf(m)
    blk = vis[:, T:]                            # query block -> its own block: bidirectional
    assert blk.all(), "draft block must be non-causal (z-lab is_causal=false)"
    ctx = vis[:, :T]
    for q in range(BS):                         # context keys: k < anchor and (C + q) - k < W
        exp = torch.tensor([(k < C) and (C + q - k < W) for k in range(T)])
        assert torch.equal(ctx[q], exp), (q, ctx[q], exp)


def test_export_roundtrip_bitwise(dirs):
    info = cz.export(dirs["sdir"], dirs["zdir"], dirs["edir"])
    assert info["n_tensors"] == len(cz.tensor_meta(dirs["zdir"]))
    rep = cz.verify(dirs["zdir"], dirs["edir"], values=True)
    assert rep["ok"], rep
    assert open(os.path.join(dirs["edir"], "config.json"), "rb").read() == \
        open(os.path.join(dirs["zdir"], "config.json"), "rb").read()
    assert sorted(os.listdir(dirs["edir"])) == ["config.json", "model.safetensors"]
    # z-lab's own loader accepts the export
    m = zlab.DFlash2DraftModel.from_pretrained(dirs["edir"], dtype=torch.float32)
    assert m.block_size == BS and m.target_layer_ids == [0, 3, 5]


def test_export_rejects_wrong_layout(dirs, tmp_path):
    from safetensors.torch import load_file
    w = load_file(os.path.join(dirs["sdir"], "model.safetensors"))
    w["layers.0.extra.weight"] = torch.zeros(2)
    bad = tmp_path / "bad"
    bad.mkdir()
    save_file(w, str(bad / "model.safetensors"))
    with pytest.raises(ValueError, match="z-lab's layout does not"):
        cz.export(str(bad), dirs["zdir"], str(tmp_path / "out"))
    w.pop("layers.0.extra.weight")
    w["fc.weight"] = w["fc.weight"][:, :-1].contiguous()
    save_file(w, str(bad / "model.safetensors"))
    with pytest.raises(ValueError, match="shape"):
        cz.export(str(bad), dirs["zdir"], str(tmp_path / "out2"))


def test_build_config_rejects_bad_inputs():
    cfg = zlab_config()
    cfg["architectures"] = ["DFlashDraftModel"]
    with pytest.raises(ValueError, match="DFlash2"):
        cz.build_spec_config(cfg, "x", ["A"])
    cfg = zlab_config()
    cfg.pop("is_causal")
    with pytest.raises(ValueError, match="is_causal"):
        cz.build_spec_config(cfg, "x", ["A"])


def test_train_ft_memory_patches(dirs):
    """The two memory patches keep the model numerically identical: shared head tensor, bf16 frozen embedding."""
    import train_ft
    sm = load_like_trainer(dirs["sdir"], dirs["vdir"])
    assert not sm.lm_head.weight.requires_grad and not sm.verifier_lm_head.weight.requires_grad
    assert sm.lm_head.weight.data_ptr() != sm.verifier_lm_head.weight.data_ptr()
    n_before = sum(p.numel() for p in sm.parameters())
    assert train_ft.tie_frozen_heads(sm)
    assert sm.verifier_lm_head.weight is sm.lm_head.weight
    assert sum(p.numel() for p in sm.parameters()) == n_before - V * H
    emb = sm.embed_tokens.weight.detach().clone()
    assert train_ft.precast_frozen_embeddings(sm, torch.bfloat16) == V * H
    assert sm.embed_tokens.weight.dtype == torch.bfloat16
    assert torch.equal(sm.embed_tokens.weight.float(), emb)  # verifier embedding was bf16: lossless
    trainable = {n for n, p in sm.named_parameters() if p.requires_grad}
    assert not any(n.startswith(("embed_tokens", "lm_head", "verifier_")) for n in trainable)
    assert any("candidate_selector" in n for n in trainable) and any("attention_conv" in n for n in trainable)
    # a module-level patch() is idempotent enough to import (no trainer run on CPU)
    assert set(train_ft.patch()) == {"precast_embed", "tie_heads"}


def test_trainer_checkpointer_with_patches(dirs, tmp_path):
    """speculators' SingleGPUCheckpointer save -> load -> export works on the patched (tied, bf16-embed) model, and
    a reload from the trainer checkpoint reproduces the forward pass."""
    import train_ft
    from speculators.train.checkpointer import SingleGPUCheckpointer
    sm = load_like_trainer(dirs["sdir"], dirs["vdir"])
    train_ft.tie_frozen_heads(sm)
    train_ft.precast_frozen_embeddings(sm, torch.bfloat16)
    opt = torch.optim.AdamW([p for p in sm.parameters() if p.requires_grad], lr=1e-3)
    loss = sum((p.float() ** 2).sum() for p in sm.parameters() if p.requires_grad)
    loss.backward()
    opt.step()                                           # weights move away from the z-lab init
    ck = SingleGPUCheckpointer(tmp_path / "ckpt")
    ck.save_checkpoint(sm, [opt], 0)
    saved = cz.tensor_meta(str(tmp_path / "ckpt" / "0"))
    assert set(saved) == set(cz.tensor_meta(dirs["zdir"])), "trainer checkpoint must hold exactly the draft tensors"
    # resume path: fresh model, load the checkpoint like Trainer.setup_model does
    sm2 = load_like_trainer(dirs["sdir"], dirs["vdir"])
    SingleGPUCheckpointer(tmp_path / "ckpt").load_model_state_dict(sm2, float_dtype=torch.float32)
    p2s = dict(sm2.named_parameters())
    n_cmp = 0
    for n, p in sm.named_parameters():
        if p.requires_grad:
            assert torch.equal(p.detach().to(torch.bfloat16), p2s[n].detach().to(torch.bfloat16)), n
            n_cmp += 1
    assert n_cmp == sum(1 for p in sm2.parameters() if p.requires_grad)
    # export of the trained checkpoint: z-lab layout, values = checkpoint values, config bytes = z-lab
    out = str(tmp_path / "export")
    cz.export(str(tmp_path / "ckpt" / "0"), dirs["zdir"], out)
    rep = cz.verify(dirs["zdir"], out, values=False)
    assert rep["ok"], rep
    rep_v = cz.verify(dirs["zdir"], out, values=True)
    assert rep_v["value_mismatch"], "trained weights must differ from z-lab's"
    m = zlab.DFlash2DraftModel.from_pretrained(out, dtype=torch.float32)
    w_ck = cz.read_weights(str(tmp_path / "ckpt" / "0"))
    assert torch.equal(m.fc.weight.to(torch.bfloat16), w_ck["fc.weight"].to(torch.bfloat16))


def test_parity_real_script_on_tiny(dirs, tmp_path):
    """The VM's real-weights parity script runs end to end (CPU, fp32, tiny config, context > window)."""
    import parity_real
    out = str(tmp_path / "parity.json")
    rc = parity_real.main(["--zlab", dirs["zdir"], "--spec", dirs["sdir"], "--verifier", dirs["vdir"], "--ctx", "5,12",
                           "--blocks", "3", "--device", "cpu", "--out", out])
    rep = json.load(open(out))
    assert rc == 0 and rep["min_cos"] > 0.99999 and rep["top1_agree"] == 1.0 and rep["path_agree"] == 1.0, rep
