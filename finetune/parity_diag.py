"""Localise a parity_real.py failure (debug tool; VM, GPU).

1. Loaded-parameter audit: every tensor of the z-lab checkpoint vs what the z-lab reference model and the converted
   speculators model actually hold after from_pretrained (catches silent re-initialisation / failed key mapping).
2. Activation diff, module by module (fc, hidden_norm, each layer's sublayers, final norm), for several
   (dtype, ctx, z-lab attention impl) settings.

  python parity_diag.py --zlab <z-lab dir> --spec <converted dir> --verifier <target dir> --out diag.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch


def audit(zm, sm, zdir):
    from safetensors.torch import load_file
    w = {}
    for f in os.listdir(zdir):
        if f.endswith(".safetensors"):
            w.update(load_file(os.path.join(zdir, f)))
    zsd = {k.replace("_codebook.weight", "_codebook"): v for k, v in zm.state_dict().items()}
    ssd = {}
    for k, v in sm.state_dict().items():
        ssd[k[len("backbone."):] if k.startswith("backbone.") else k] = v
    rep = {"z_missing": [], "s_missing": [], "z_diff": {}, "s_diff": {}}
    for k, t in w.items():
        t = t.float()
        for side, sd, miss, diff in (("z", zsd, rep["z_missing"], rep["z_diff"]), ("s", ssd, rep["s_missing"], rep["s_diff"])):
            if k not in sd:
                miss.append(k)
                continue
            d = (sd[k].detach().float().cpu() - t).abs().max().item()
            if d > 1e-2 * max(t.abs().max().item(), 1e-6):
                diff[k] = d
    rep["n"] = len(w)
    return rep


def run(zm, sm, C, dt, dev, seed=1):
    acts = {}

    def hook(name):
        def f(m, i, o):
            acts[name] = (o[0] if isinstance(o, tuple) else o).detach().float()
        return f

    zmods = {"fc": zm.fc, "hidden_norm": zm.hidden_norm, "norm": zm.norm}
    smods = {"fc": sm.backbone.fc, "hidden_norm": sm.backbone.hidden_norm, "norm": sm.backbone.norm}
    for i in range(len(zm.layers)):
        for sub in ["input_layernorm", "self_attn", "post_attention_layernorm", "mlp", ""]:
            zmods[f"L{i}.{sub or 'out'}"] = getattr(zm.layers[i], sub) if sub else zm.layers[i]
            smods[f"L{i}.{sub or 'out'}"] = getattr(sm.backbone.layers[i], sub) if sub else sm.backbone.layers[i]
    hs = [m.register_forward_hook(hook("z:" + k)) for k, m in zmods.items()]
    hs += [m.register_forward_hook(hook("s:" + k)) for k, m in smods.items()]
    torch.manual_seed(seed)
    H = zm.config.hidden_size
    nf = len(zm.target_layer_ids) * H
    bs, T = sm.block_size, C + 1
    feats = (torch.randn(1, T, nf, device=dev) * 2).to(dt)
    block = torch.tensor([[min(12345, zm.config.vocab_size - 10)] + [sm.config.mask_token_id] * (bs - 1)], device=dev)
    noise = sm.embed_tokens(block).to(dt)
    with torch.no_grad():
        zh = zm(position_ids=torch.arange(C + bs, device=dev)[None], noise_embedding=noise, target_hidden=feats[:, :C])
        mask = sm._create_attention_mask(torch.zeros(1, T, dtype=torch.long, device=dev), T,
                                         torch.tensor([C], device=dev), dev, sliding_window=sm.sliding_window)
        pos = torch.cat([torch.arange(T, device=dev), torch.arange(C, C + bs, device=dev)])[None]
        sh = sm.backbone(noise, feats, pos, sliding_window_attn_mask=mask, full_attn_mask=None)
    for h in hs:
        h.remove()
    out = {}
    for k in zmods:
        a, b = acts.get("z:" + k), acts.get("s:" + k)
        if a is None or b is None or a.shape[-1] != b.shape[-1]:
            out[k] = "missing"
            continue
        if k in ("fc", "hidden_norm"):
            a, b = a[:, :C], b[:, :C]
        if a.shape != b.shape:
            out[k] = f"shape {tuple(a.shape)} vs {tuple(b.shape)}"
            continue
        cos = torch.nn.functional.cosine_similarity(a.flatten(0, -2), b.flatten(0, -2), dim=-1)
        out[k] = {"min_cos": round(cos.min().item(), 6), "mean_cos": round(cos.mean().item(), 6),
                  "max_abs": float(f"{(a - b).abs().max().item():.4g}"), "mean_abs_a": float(f"{a.abs().mean().item():.4g}")}
    cos = torch.nn.functional.cosine_similarity(zh[0].float(), sh[0].float(), dim=-1)
    out["final_min_cos"] = round(cos.min().item(), 6)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zlab", required=True)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--verifier", required=True)
    ap.add_argument("--out", default="parity_diag.json")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--settings", default="float32:512:sdpa,float32:3000:sdpa,bfloat16:3000:sdpa,float32:512:eager")
    a = ap.parse_args(argv)
    from dflash.model import DFlash2DraftModel as Z
    from speculators.models.dflash2 import DFlash2DraftModel as S
    dev = torch.device(a.device)
    res = {}
    loaded = {}
    for st in a.settings.split(","):
        dtn, C, zimpl = st.split(":")
        dt = getattr(torch, dtn)
        if dtn not in loaded:
            loaded.clear()
            torch.cuda.empty_cache() if dev.type == "cuda" else None
            zm = Z.from_pretrained(a.zlab, dtype=dt).to(dev).eval()
            cfg = S.config_class.from_pretrained(a.spec)
            cfg.transformer_layer_config._attn_implementation = "eager"
            sm = S.from_pretrained(a.spec, config=cfg, verifier=a.verifier).to(dev, dt).eval()
            loaded[dtn] = (zm, sm)
            if "audit" not in res:
                res["audit"] = audit(zm, sm, a.zlab)
                print("audit:", json.dumps({k: (v if not isinstance(v, dict) else dict(list(v.items())[:10])) for k, v in res["audit"].items()}), flush=True)
        zm, sm = loaded[dtn]
        if zimpl == "eager":   # z-lab hard-codes sdpa; patch its attention function for this run
            import dflash.model as dm
            orig = dm.ALL_ATTENTION_FUNCTIONS["sdpa"]
            from transformers.models.qwen3.modeling_qwen3 import eager_attention_forward
            dm.ALL_ATTENTION_FUNCTIONS["sdpa"] = eager_attention_forward
            try:
                res[st] = run(zm, sm, int(C), dt, dev)
            finally:
                dm.ALL_ATTENTION_FUNCTIONS["sdpa"] = orig
        else:
            res[st] = run(zm, sm, int(C), dt, dev)
        print(st, json.dumps({k: (v["min_cos"] if isinstance(v, dict) else v) for k, v in res[st].items()}), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
