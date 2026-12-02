"""z-lab DFlash2 checkpoint <-> vllm-project/speculators `dflash2` checkpoint.

  to-spec   z-lab layout (config.json with dflash_config, flat weights) -> speculators DFlash2DraftModel directory
            (speculators config.json + model.safetensors; embeddings / LM head are re-read from the verifier).
            This is what `speculators train --from-pretrained` starts from.
  export    speculators checkpoint (trainer output `<save>/<n>/model.safetensors`) -> z-lab layout: z-lab's
            config.json copied byte for byte, weights renamed to z-lab's exact 81 tensor names, bf16.
            vLLM 0.34 then loads it exactly like z-lab's release ({"method": "dflash"}, DFlash2DraftModel).
  verify    compare two z-lab-layout directories: config bytes, tensor names / shapes / dtypes, optionally values.

Why our own converter: speculators' `convert --algorithm dflash` only emits DFlash (v1) checkpoints
(convert/dflash/converter.py builds DFlashDraftModel / DFlashSpeculatorConfig); there is no dflash2 converter at
speculators@9a74c67. The DFlash2 module itself is a port of z-lab's model (models/dflash2/model_definitions.py:24-25)
with the same parameter names, so the mapping is a rename of the backbone prefix only.

Index conventions (verified in source):
  z-lab `dflash_config.target_layer_ids` t  ->  hidden_states[t + 1] (z-lab dflash/model.py:37-43)
  speculators `aux_hidden_state_layer_ids` = t + 1 (convert/dflash/converter.py:115-130, same shift)
  vLLM 0.34 serving z-lab format: aux layers = t + 1 (v1/worker/gpu/spec_decode/eagle/eagle3_utils.py:111-114)
  vLLM hidden-state extraction (speculators scripts/launch_vllm.py) uses the same aux ids -> one convention end to end.
Attention: z-lab sets top-level `is_causal: false` with all 5 layers `sliding_attention` (window 2048). We keep
`is_causal` in transformer_layer_config (speculators honours it first, models/dflash/core.py:362-366) and also set
`sliding_window_non_causal=True`; vLLM resolves the exported z-lab config with `_dflash_layer_causal` ->
`is_causal` (model_executor/models/qwen3_dflash.py:86-97) = non-causal, as in z-lab's own release.

Usage (VM, training venv):
  python convert_zlab.py to-spec --zlab z-lab/Qwen3.8-27B-DFlash2 --revision 50307d4c... \
      --verifier Qwen/Qwen3.8-27B-FP8 --out ftwork/zlab_spec
  python convert_zlab.py export --ckpt ftwork/ckpt/1 --zlab z-lab/Qwen3.8-27B-DFlash2 --revision 50307d4c... \
      --out ftwork/export
  python convert_zlab.py verify --a <zlab snapshot dir> --b ftwork/export_untuned --values
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys

ZLAB_REPO = "z-lab/Qwen3.8-27B-DFlash2"
ZLAB_REV = "50307d4c4cde6860d4eee73e2547cd786fe8e8a4"
VERIFIER = "Qwen/Qwen3.8-27B-FP8"
# config.json keys that are not part of the Qwen3 decoder config (cf. speculators convert/dflash/converter.py:31-34)
NON_TRANSFORMER_KEYS = {"architectures", "auto_map", "block_size", "dflash_config", "num_target_layers"}
# keys a speculators checkpoint may carry that z-lab's does not (frozen verifier copies, vocab maps)
VERIFIER_KEYS = {"embed_tokens.weight", "lm_head.weight", "verifier_lm_head.weight", "verifier_norm.weight",
                 "t2d", "d2t"}
BACKBONE_PREFIXES = ("layers.", "fc.", "hidden_norm.", "norm.", "rotary_emb.")


def local_dir(path_or_repo: str, revision: str | None = None) -> str:
    if os.path.isdir(path_or_repo):
        return path_or_repo
    from huggingface_hub import snapshot_download
    return snapshot_download(path_or_repo, revision=revision, allow_patterns=["*.json", "*.safetensors"])


def read_weights(d: str) -> dict:
    from safetensors.torch import load_file
    out = {}
    for f in sorted(os.listdir(d)):
        if f.endswith(".safetensors"):
            out.update(load_file(os.path.join(d, f)))
    if not out:
        raise FileNotFoundError(f"no *.safetensors in {d}")
    return out


def tensor_meta(d: str) -> dict:
    """name -> (dtype, shape) from safetensors headers (no tensor reads)."""
    from safetensors import safe_open
    meta = {}
    for f in sorted(os.listdir(d)):
        if f.endswith(".safetensors"):
            with safe_open(os.path.join(d, f), "pt") as h:
                for k in h.keys():
                    sl = h.get_slice(k)
                    meta[k] = (str(sl.get_dtype()), tuple(sl.get_shape()))
    return meta


def sha256_file(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------------------
def build_spec_config(zcfg: dict, verifier: str, verifier_architectures: list[str] | None = None):
    """speculators DFlash2SpeculatorConfig equivalent to a z-lab DFlash2 config.json dict."""
    from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
    from speculators.config import SpeculatorsConfig, VerifierConfig
    from speculators.models.dflash2 import DFlash2SpeculatorConfig
    from speculators.proposals.greedy import GreedyTokenProposalConfig

    if zcfg.get("architectures") != ["DFlash2DraftModel"]:
        raise ValueError(f"not a z-lab DFlash2 config: architectures={zcfg.get('architectures')}")
    dc = zcfg["dflash_config"]
    block = int(dc.get("block_size", zcfg.get("block_size", 16)))
    n_target = int(zcfg["num_target_layers"])
    aux = [int(t) + 1 for t in dc["target_layer_ids"]]
    if max(aux) >= n_target:  # aux == n_target would collide with the appended last layer (verifier targets)
        raise ValueError(f"target layer {max(aux) - 1} + 1 >= num_target_layers {n_target}")
    tl = {k: v for k, v in zcfg.items() if k not in NON_TRANSFORMER_KEYS}
    is_causal = zcfg.get("is_causal")
    if is_causal is None:
        raise ValueError("z-lab DFlash2 config without explicit is_causal: mask semantics would be ambiguous")
    tl_cfg = Qwen3Config(**tl)
    tl_cfg.is_causal = bool(is_causal)  # honoured first by speculators' mask builder (dflash/core.py:362)
    if verifier_architectures is None:
        verifier_architectures = ["Qwen3_5ForConditionalGeneration"]
    spec = SpeculatorsConfig(
        algorithm="dflash2",
        proposal_methods=[GreedyTokenProposalConfig(speculative_tokens=block - 1)],
        default_proposal_method="greedy",
        verifier=VerifierConfig(name_or_path=verifier, architectures=verifier_architectures),
    )
    return DFlash2SpeculatorConfig(
        transformer_layer_config=tl_cfg,
        draft_vocab_size=int(zcfg["vocab_size"]),
        block_size=block,
        aux_hidden_state_layer_ids=aux,
        mask_token_id=int(dc["mask_token_id"]),
        sliding_window_non_causal=not bool(is_causal),
        sample_from_anchor=False,  # vLLM: anchor = bonus token, k = block - 1 (README / RedHat config)
        conv_kernel_size=int(dc["conv_kernel_size"]),
        conv_group_size=int(dc["conv_group_size"]),
        selector_rank=int(dc["selector_rank"]),
        selector_top_k=int(dc["selector_top_k"]),
        speculators_config=spec,
    )


def to_spec(zdir: str, verifier: str, out: str, verifier_architectures=None, load_verifier=True,
            dtype: str = "bfloat16") -> dict:
    import torch
    from speculators.models.dflash2 import DFlash2DraftModel

    zcfg = json.load(open(os.path.join(zdir, "config.json")))
    if verifier_architectures is None and not os.path.isdir(verifier):
        try:
            from transformers import AutoConfig
            verifier_architectures = AutoConfig.from_pretrained(verifier).architectures
        except Exception as e:  # metadata only
            print(f"[convert] verifier architectures unavailable ({e!r}); using default", flush=True)
    elif verifier_architectures is None:
        vc = json.load(open(os.path.join(verifier, "config.json")))
        verifier_architectures = vc.get("architectures")
    config = build_spec_config(zcfg, verifier, verifier_architectures)
    w = read_weights(zdir)
    model = DFlash2DraftModel(config=config)
    missing, unexpected = model.load_state_dict(model.remap_checkpoint_keys_for_load(w), strict=False)
    if unexpected:
        raise ValueError(f"unexpected keys (layout differs from speculators DFlash2): {unexpected}")
    allowed_missing = VERIFIER_KEYS | {k for k in missing if k.startswith("backbone.rotary_emb.")}
    bad = [k for k in missing if k not in allowed_missing]
    if bad:
        raise ValueError(f"draft weights missing after load: {bad}")
    if load_verifier:
        model.load_verifier_weights()  # embed_tokens / lm_head / verifier_lm_head / verifier_norm (not saved)
    model.to(dtype=getattr(torch, dtype))
    model.save_pretrained(out)
    saved = tensor_meta(out)
    zmeta = tensor_meta(zdir)
    if set(saved) != set(zmeta):
        raise ValueError(f"saved key set differs from z-lab: only-saved={sorted(set(saved) - set(zmeta))[:5]} "
                         f"only-zlab={sorted(set(zmeta) - set(saved))[:5]}")
    info = {"zlab_dir": zdir, "verifier": verifier, "n_tensors": len(saved),
            "aux_hidden_state_layer_ids": config.aux_hidden_state_layer_ids,
            "missing_on_load": sorted(missing)}
    json.dump(info, open(os.path.join(out, "convert_info.json"), "w"), indent=1)
    return info


def export(ckpt: str, zdir: str, out: str, dtype: str = "bfloat16") -> dict:
    """speculators checkpoint dir -> z-lab layout in `out` (config.json bytes from z-lab, exact tensor names)."""
    import torch
    from safetensors.torch import save_file

    zmeta = tensor_meta(zdir)
    w = read_weights(ckpt)
    # speculators saves flat names (DFlashDraftModel.save_pretrained, dflash/core.py:151-186); accept the in-memory
    # `backbone.` prefix too in case a raw state_dict was dumped.
    w = {(k[len("backbone."):] if k.startswith("backbone.") else k): v for k, v in w.items()}
    extra = sorted(k for k in w if k not in zmeta and k not in VERIFIER_KEYS and not k.startswith("rotary_emb."))
    if extra:
        raise ValueError(f"checkpoint has tensors z-lab's layout does not: {extra[:10]}")
    missing = sorted(k for k in zmeta if k not in w)
    if missing:
        raise ValueError(f"checkpoint lacks z-lab tensors: {missing[:10]}")
    td = getattr(torch, dtype)
    outw = {}
    for k, (zdt, zshape) in zmeta.items():
        t = w[k]
        if tuple(t.shape) != zshape:
            raise ValueError(f"{k}: shape {tuple(t.shape)} != z-lab {zshape}")
        if not torch.isfinite(t.float()).all():
            raise ValueError(f"{k}: non-finite values")
        outw[k] = t.to(td).contiguous()
    os.makedirs(out, exist_ok=True)
    save_file(outw, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
    shutil.copyfile(os.path.join(zdir, "config.json"), os.path.join(out, "config.json"))
    info = {"source_checkpoint": os.path.abspath(ckpt), "zlab_config_from": zdir, "n_tensors": len(outw),
            "model_sha256": sha256_file(os.path.join(out, "model.safetensors")),
            "config_sha256": sha256_file(os.path.join(out, "config.json"))}
    # kept beside, not inside, the export dir so the directory matches z-lab's release file set
    json.dump(info, open(out.rstrip("/") + ".export_info.json", "w"), indent=1)
    return info


def verify(a: str, b: str, values: bool = False, atol: float = 0.0) -> dict:
    ca, cb = open(os.path.join(a, "config.json"), "rb").read(), open(os.path.join(b, "config.json"), "rb").read()
    ma, mb = tensor_meta(a), tensor_meta(b)
    rep = {"config_identical": ca == cb, "same_tensor_names": set(ma) == set(mb),
           "shape_dtype_mismatch": sorted(k for k in set(ma) & set(mb) if ma[k] != mb[k]), "n_tensors": len(ma)}
    if values and rep["same_tensor_names"]:
        wa, wb = read_weights(a), read_weights(b)
        diff = {}
        for k in wa:
            d = (wa[k].float() - wb[k].float()).abs().max().item()
            if d > atol:
                diff[k] = d
        rep["value_mismatch"] = diff
    rep["ok"] = (rep["config_identical"] and rep["same_tensor_names"] and not rep["shape_dtype_mismatch"]
                 and not rep.get("value_mismatch"))
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("to-spec")
    p.add_argument("--zlab", default=ZLAB_REPO)
    p.add_argument("--revision", default=ZLAB_REV)
    p.add_argument("--verifier", default=VERIFIER)
    p.add_argument("--out", required=True)
    p.add_argument("--no-verifier-weights", action="store_true", help="skip embed/lm_head load (tests)")
    p = sub.add_parser("export")
    p.add_argument("--ckpt", required=True, help="speculators checkpoint dir (contains model.safetensors)")
    p.add_argument("--zlab", default=ZLAB_REPO)
    p.add_argument("--revision", default=ZLAB_REV)
    p.add_argument("--out", required=True)
    p = sub.add_parser("verify")
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--values", action="store_true")
    p.add_argument("--atol", type=float, default=0.0)
    a = ap.parse_args(argv)
    if a.cmd == "to-spec":
        info = to_spec(local_dir(a.zlab, a.revision), a.verifier, a.out, load_verifier=not a.no_verifier_weights)
    elif a.cmd == "export":
        info = export(a.ckpt, local_dir(a.zlab, a.revision), a.out)
    else:
        info = verify(a.a, a.b, a.values, a.atol)
        print(json.dumps(info, indent=1))
        return 0 if info["ok"] else 1
    print(json.dumps(info, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
