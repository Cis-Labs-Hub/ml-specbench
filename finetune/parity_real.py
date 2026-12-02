"""Real-weights trainer-side parity (VM, GPU, ~2 min): z-lab's reference DFlash2 (z-lab/dflash @ 07ebd93) on the
released checkpoint vs the converted speculators checkpoint loaded exactly like `speculators train --from-pretrained`.

The gate is exact semantics, checked in fp32 on the real config (head_dim 128 != 5120/32, window 2048, 5 SWA
non-causal layers, real target embeddings / LM head) at every context length in --ctx (> 2048 exercises the window):
min cosine >= 0.9999 on draft hidden states, unary top-1 agreement >= 0.999, selector path agreement >= 0.99.

Why fp32, not bf16 (2026-11-30 debugging, parity_diag.py / parity_precision.py): in fp32 the two implementations
agree exactly (cos 1.000000 in every module, ctx 512 and 3000). In bf16, with these random context features, rounding
is amplified through 5 layers and every bf16 path drifts from the fp32 result, z-lab's own SDPA path most of all
(min cos 0.33 at ctx 3000). So a bf16-vs-bf16 comparison of two different kernels tests numerics, not the conversion.
Precision of the trainer's own compute path (fp32 master weights + bf16 autocast + flex attention) is reported
against the fp32 reference (`trainer_path`, informational, not gated).

  python parity_real.py --zlab <z-lab snapshot dir> --spec ftwork/zlab_spec --verifier <target snapshot dir>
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
    ap.add_argument("--ctx", default="512,3000", help="context lengths (> 2048 exercises the window)")
    ap.add_argument("--blocks", type=int, default=8, help="blocks per context length")
    ap.add_argument("--out", default="")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float32", help="gate dtype; keep float32 (see docstring)")
    ap.add_argument("--no-trainer-path", action="store_true", help="skip the bf16-autocast flex report")
    a = ap.parse_args(argv)
    from dflash.model import DFlash2DraftModel as ZModel
    from speculators.models.dflash2 import DFlash2DraftModel as SModel

    dev, dt = torch.device(a.device), getattr(torch, a.dtype)
    torch.manual_seed(0)
    zm = ZModel.from_pretrained(a.zlab, dtype=dt).to(dev).eval()
    cfg = SModel.config_class.from_pretrained(a.spec)
    # eager + float mask: the same mask_mod the trainer's flex path compiles; avoids flex block-size limits for
    # 8-token query blocks. Mask semantics, not kernels, are what this checks.
    cfg.transformer_layer_config._attn_implementation = "eager"
    sm = SModel.from_pretrained(a.spec, config=cfg, verifier=a.verifier).to(dev, dt).eval()
    H = zm.config.hidden_size
    n_feat = len(zm.target_layer_ids) * H
    bs = sm.block_size
    mask_id = sm.config.mask_token_id
    emb, head = sm.embed_tokens, sm.lm_head
    res = {"cos": [], "top1": [], "path": []}
    flex = {"cos": [], "top1": [], "err": None}
    ctxs = [int(c) for c in str(a.ctx).split(",")]
    with torch.no_grad():
        for b, C in ((b, max(c - b, 2)) for c in ctxs for b in range(a.blocks)):
            T = C + 1
            feats = (torch.randn(1, T, n_feat, device=dev) * 2.0).to(dt)
            anchor = int(torch.randint(0, min(200000, zm.config.vocab_size - 8), (1,)))
            block = torch.tensor([[anchor] + [mask_id] * (bs - 1)], device=dev)
            noise = emb(block)
            zh = zm(position_ids=torch.arange(C + bs, device=dev)[None], noise_embedding=noise,
                    target_hidden=feats[:, :C])
            mask = sm._create_attention_mask(torch.zeros(1, T, dtype=torch.long, device=dev), T,
                                             torch.tensor([C], device=dev), dev, sliding_window=sm.sliding_window)
            pos = torch.cat([torch.arange(T, device=dev), torch.arange(C, C + bs, device=dev)])[None]
            sh = sm.backbone(noise, feats, pos, sliding_window_attn_mask=mask, full_attn_mask=None)
            cos = torch.nn.functional.cosine_similarity(zh[0, 1:].float(), sh[0, 1:].float(), dim=-1)
            zl, sl = head(zh[:, 1:]).float(), head(sh[:, 1:]).float()
            res["cos"].append(cos.min().item())
            res["top1"].append((zl.argmax(-1) == sl.argmax(-1)).float().mean().item())
            zpath, _, _ = zm.propose(zh[:, 1:], block[:, 0], head, 0.0)
            pred, spath = block[:, 0], []
            for j in range(bs - 1):
                u = sl[:, j]
                cand = u.topk(sm.candidate_selector.top_k, dim=-1).indices
                sc = u.gather(-1, cand) + sm.candidate_selector.transition_scores(sh[:, 1 + j], pred, cand).float()
                pred = cand.gather(-1, sc.argmax(-1, keepdim=True))[:, 0]
                spath.append(pred)
            res["path"].append((torch.stack(spath, 1) == zpath).float().mean().item())
            if dev.type == "cuda" and not a.no_trainer_path and flex["err"] is None:
                try:  # the trainer's compute path: fp32 weights, bf16 autocast, compiled flex block mask
                    import speculators.models.dflash.core as core
                    tl = sm.config.transformer_layer_config
                    prev, prev_fn = tl._attn_implementation, sm._create_mask_fn
                    tl._attn_implementation, sm._create_mask_fn = "simple_flex_attention", core._compiled_create_block_mask
                    bm = sm._create_attention_mask(torch.zeros(1, T, dtype=torch.long, device=dev), T,
                                                   torch.tensor([C], device=dev), dev, sliding_window=sm.sliding_window)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        fh = sm.backbone(noise, feats.to(torch.bfloat16), pos, sliding_window_attn_mask=bm,
                                         full_attn_mask=None)
                    tl._attn_implementation, sm._create_mask_fn = prev, prev_fn
                    fcos = torch.nn.functional.cosine_similarity(fh[0, 1:].float(), sh[0, 1:].float(), dim=-1)
                    flex["cos"].append(fcos.mean().item())
                    flex["top1"].append((head(fh[:, 1:].float()).argmax(-1) == sl.argmax(-1)).float().mean().item())
                except Exception as e:  # noqa: BLE001  (report only)
                    flex["err"] = repr(e)[:300]
    rep = {"min_cos": min(res["cos"]), "top1_agree": sum(res["top1"]) / len(res["top1"]),
           "path_agree": sum(res["path"]) / len(res["path"]), "blocks_per_ctx": a.blocks, "ctx": ctxs,
           "dtype": a.dtype}
    rep["ok"] = rep["min_cos"] >= 0.9999 and rep["top1_agree"] >= 0.999 and rep["path_agree"] >= 0.99
    if flex["cos"] or flex["err"]:
        rep["trainer_path"] = {"mean_cos_vs_fp32": sum(flex["cos"]) / max(len(flex["cos"]), 1),
                               "min_block_cos_vs_fp32": min(flex["cos"], default=None),
                               "top1_vs_fp32": sum(flex["top1"]) / max(len(flex["top1"]), 1), "error": flex["err"],
                               "note": "informational: bf16 autocast + flex vs fp32, random context features"}
    txt = json.dumps(rep, indent=1)
    print(txt)
    if a.out:
        open(a.out, "w").write(txt)
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
