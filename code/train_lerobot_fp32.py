"""train_lerobot_fp32.py - lerobot-train with an fp32 master copy of every trainable non-fp32 parameter.

[Framework] fix for the bf16 lost-update defect found by tensor test T5 (SmolVLA action-expert RMSNorm
weights are bf16: AdamW updates ~lr are below bf16 resolution near 1.0 and round away). Everything else is
the official lerobot-train (same CLI). Mixed-precision autocast still runs matmuls in bf16.
"""
import logging, sys
import torch
import lerobot.scripts.lerobot_train as LT

_orig = LT.make_policy

def make_policy_fp32(*a, **k):
    policy = _orig(*a, **k)
    cast = [n for n, p in policy.named_parameters() if p.requires_grad and p.dtype != torch.float32]
    for n, p in policy.named_parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()
    logging.info(f"[fp32-master] cast {len(cast)} trainable params to fp32: {cast[:6]}{' ...' if len(cast) > 6 else ''}")
    print(f"[fp32-master] cast {len(cast)} trainable params to fp32", flush=True)
    return policy

LT.make_policy = make_policy_fp32
if __name__ == "__main__":
    LT.main()
