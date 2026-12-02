"""Which bf16 path is accurate? Ground truth = fp32 (both implementations agree exactly in fp32, parity_diag.py).
Compares, against fp32, the final draft hidden states and unary top-1 of:
  z-lab bf16 (sdpa), speculators bf16 eager (bf16 scores), speculators bf16 sdpa,
  speculators fp32 weights + bf16 autocast + flex attention (= the trainer's compute path).
  python parity_precision.py --zlab D --spec D --verifier D [--ctx 512,3000] --out precision.json
"""
from __future__ import annotations

import argparse
import json
import sys

import torch


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zlab", required=True)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--verifier", required=True)
    ap.add_argument("--ctx", default="512,3000")
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="precision.json")
    a = ap.parse_args(argv)
    from dflash.model import DFlash2DraftModel as Z
    from speculators.models.dflash2 import DFlash2DraftModel as S
    import speculators.models.dflash.core as core
    from torch.nn.attention.flex_attention import create_block_mask, create_mask
    from speculators.models.attention import create_float_mask
    dev = torch.device(a.device)

    def load_s(impl):
        cfg = S.config_class.from_pretrained(a.spec)
        cfg.transformer_layer_config._attn_implementation = impl
        return S.from_pretrained(a.spec, config=cfg, verifier=a.verifier).to(dev, torch.float32).eval()

    s32 = load_s("eager")                      # fp32 truth (eager fp32 == z-lab fp32 exactly)
    zb = Z.from_pretrained(a.zlab, dtype=torch.bfloat16).to(dev).eval()
    head = s32.lm_head
    variants = {}
    res = {}
    for C in [int(c) for c in a.ctx.split(",")]:
        for b in range(a.blocks):
            torch.manual_seed(100 + b)
            T, bs = C + 1, s32.block_size
            feats = torch.randn(1, T, len(zb.target_layer_ids) * zb.config.hidden_size, device=dev) * 2
            feats = feats.to(torch.bfloat16).float()     # same inputs for every variant
            block = torch.tensor([[int(torch.randint(1000, 200000, (1,)))] + [s32.config.mask_token_id] * (bs - 1)], device=dev)
            noise = s32.embed_tokens(block).float()
            pos = torch.cat([torch.arange(T, device=dev), torch.arange(C, C + bs, device=dev)])[None]
            doc = torch.zeros(1, T, dtype=torch.long, device=dev)
            anc = torch.tensor([C], device=dev)

            def mask_for(model, fn, dtype=None):
                model._create_mask_fn = fn if dtype is None else (lambda *x, **k: fn(*x, **k, dtype=dtype))
                return model._create_attention_mask(doc, T, anc, dev, sliding_window=model.sliding_window)

            with torch.no_grad():
                ref = s32.backbone(noise, feats, pos, sliding_window_attn_mask=mask_for(s32, create_float_mask, torch.float32),
                                   full_attn_mask=None)
                out = {}
                out["zlab_bf16_sdpa"] = zb(position_ids=torch.arange(C + bs, device=dev)[None],
                                           noise_embedding=noise.bfloat16(), target_hidden=feats[:, :C].bfloat16())
                for impl in ("eager", "sdpa"):
                    s32.config.transformer_layer_config._attn_implementation = impl
                    sb = s32.to(torch.bfloat16)
                    fn = create_float_mask if impl == "eager" else create_mask
                    out[f"spec_bf16_{impl}"] = sb.backbone(noise.bfloat16(), feats.bfloat16(), pos,
                                                           sliding_window_attn_mask=mask_for(sb, fn), full_attn_mask=None)
                    s32.to(torch.float32)
                s32.config.transformer_layer_config._attn_implementation = "simple_flex_attention"
                try:
                    m = mask_for(s32, core._compiled_create_block_mask)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        out["spec_fp32w_autocast_flex"] = s32.backbone(noise, feats.bfloat16(), pos,
                                                                       sliding_window_attn_mask=m, full_attn_mask=None)
                except Exception as e:  # noqa: BLE001
                    res.setdefault("errors", []).append(f"flex: {e!r}"[:300])
                s32.config.transformer_layer_config._attn_implementation = "eager"
                rl = head(ref[:, 1:].float()).argmax(-1)
                for k, v in out.items():
                    cos = torch.nn.functional.cosine_similarity(v[0, 1:].float(), ref[0, 1:].float(), dim=-1).min().item()
                    t1 = (head(v[:, 1:].float()).argmax(-1) == rl).float().mean().item()
                    r = res.setdefault(f"{k}@{C}", {"min_cos": [], "top1": []})
                    r["min_cos"].append(cos)
                    r["top1"].append(t1)
    summ = {k: ({"min_cos": round(min(v["min_cos"]), 4), "top1_vs_fp32": round(sum(v["top1"]) / len(v["top1"]), 3)}
                if isinstance(v, dict) else v) for k, v in res.items()}
    print(json.dumps(summ, indent=1))
    json.dump(summ, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
