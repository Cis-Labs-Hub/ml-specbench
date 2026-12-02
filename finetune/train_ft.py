"""`python -m speculators.train` (speculators @ 9a74c67) with two memory savings for one shared GPU.

On a single H100 80GB the FP8 target (vLLM hidden-state server, ~31 GB weights) and the trainer share the card.
The stock trainer keeps, besides the fp32 master weights + optimizer state of the ~1.93B trainable drafter params:
  * embed_tokens (248,320 x 5,120, frozen) in fp32: it is an nn.Embedding, and only frozen nn.Linear weights are
    precast to the autocast dtype (speculators train/trainer.py:435-462)                         -> 5.1 GB
  * lm_head AND verifier_lm_head as two separate frozen copies of the same full-vocab verifier head
    (model.py `_load_verifier_weights`: both get `lm_head_weight.detach().clone()`)              -> 2 x 2.5 GB bf16
Patches (each can be switched off with an env var, see below):
  CIS_PRECAST_EMBED=1  frozen nn.Embedding weights are also stored in bf16 (saves 2.5 GB). The embedding output is
                       only an input to the bf16-autocast draft layers, so the values used are unchanged in practice
                       (bf16 copy of a bf16 checkpoint tensor: bitwise identical).
  CIS_TIE_HEADS=1      verifier_lm_head shares lm_head's tensor when they are bitwise equal (full vocab, both frozen;
                       saves 2.5 GB). Neither is saved to checkpoints (`_keys_to_ignore_on_save`), so the checkpoint
                       format does not change.
  CIS_STEP_LOG=path    append "global_step<TAB>unix_time<TAB>peak_alloc_GiB" after every optimizer step and write
                       <path>.meta.json with batches per epoch (used by run_finetune.sh to project training time).
Everything else (CLI flags, data, loss, checkpoints, resume) is the stock trainer. Usage: same args as
`python -m speculators.train ...`.
"""
from __future__ import annotations

import logging
import os

import torch

log = logging.getLogger("cis.train_ft")


def _on(name: str) -> bool:
    return os.environ.get(name, "1") not in ("0", "false", "False", "")


def precast_frozen_embeddings(model: torch.nn.Module, dtype: torch.dtype) -> int:
    n = 0
    for m in model.modules():
        if isinstance(m, torch.nn.Embedding) and not m.weight.requires_grad and m.weight.dtype != dtype:
            m.weight.data = m.weight.data.to(dtype)
            n += m.weight.numel()
    return n


def tie_frozen_heads(model: torch.nn.Module) -> bool:
    lm, vh = getattr(model, "lm_head", None), getattr(model, "verifier_lm_head", None)
    if (lm is not None and vh is not None and not lm.weight.requires_grad and not vh.weight.requires_grad
            and lm.weight.shape == vh.weight.shape and torch.equal(lm.weight, vh.weight)):
        vh.weight = lm.weight
        return True
    return False


def patch() -> list[str]:
    import speculators.train.cli as cli
    import speculators.train.trainer as tr

    applied = []
    if _on("CIS_PRECAST_EMBED"):
        orig_precast = tr.Trainer._precast_frozen_linear_weights

        def precast(self):
            orig_precast(self)
            if self.is_distributed and self.config.fsdp_shard:
                return
            dtype = self.config.hidden_states_dtype
            dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype
            n = precast_frozen_embeddings(self.model, dtype)
            if n:
                log.warning("cis: cast %s frozen embedding parameters to %s", f"{n:,}", dtype)

        tr.Trainer._precast_frozen_linear_weights = precast
        applied.append("precast_embed")
    if _on("CIS_TIE_HEADS"):
        orig_build = cli.build_draft_model

        def build(*args, **kwargs):
            model = orig_build(*args, **kwargs)
            if tie_frozen_heads(model):
                log.warning("cis: verifier_lm_head now shares lm_head's frozen tensor %s",
                            tuple(model.lm_head.weight.shape))
            else:
                log.warning("cis: heads differ or are trainable; not tied")
            return model

        cli.build_draft_model = build
        applied.append("tie_heads")
    step_log = os.environ.get("CIS_STEP_LOG")
    if step_log:
        import json
        import time
        orig_step = tr.Trainer._optimizers_step

        def timed_step(self):
            orig_step(self)
            if not getattr(self, "_cis_meta_written", False):
                self._cis_meta_written = True
                try:
                    n = len(self.train_loader)
                except TypeError:
                    n = None
                with open(step_log + ".meta.json", "w") as f:
                    json.dump({"batches_per_epoch": n, "grad_accum": self.config.gradient_accumulation_steps}, f)
            mem = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
            with open(step_log, "a") as f:
                f.write(f"{getattr(self, 'global_step', -1)}\t{time.time():.3f}\t{mem:.2f}\n")

        tr.Trainer._optimizers_step = timed_step
        applied.append("step_log")
    return applied


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    applied = patch()
    log.warning("cis: patches %s", applied)
    from speculators.train.cli import main as train_main
    from speculators.train.config import TrainConfig
    train_main(TrainConfig.resolve())


if __name__ == "__main__":
    main()
