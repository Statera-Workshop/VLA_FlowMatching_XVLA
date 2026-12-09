"""tensor_test_lerobot.py - PAI-SG tensor test T0-T8 + gates G3/G4 for LeRobot policies.

usage: python tensor_test_lerobot.py --name act_pusht --type act --repo lerobot/pusht
       python tensor_test_lerobot.py --name smolvla_base_pusht --path lerobot/smolvla_base --repo lerobot/pusht
writes $VQ_BASE/tensor_tests/<name>.json ; exit 0 if all mandatory items PASS, else 1.
"""
from __future__ import annotations
import argparse, json, os, sys, time, math, platform, hashlib, traceback
from pathlib import Path
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--type", default=None, help="policy type when built from config (act, diffusion, smolvla, xvla ...)")
ap.add_argument("--path", default=None, help="pretrained policy repo/dir (e.g. lerobot/smolvla_base)")
ap.add_argument("--repo", default="lerobot/pusht")
ap.add_argument("--root", default=None, help="local dataset root (synthetic data)")
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--overfit_steps", type=int, default=400)
ap.add_argument("--overfit_lr", type=float, default=1e-4)
ap.add_argument("--bf16", action="store_true", help="autocast bf16 for forward/backward")
ap.add_argument("--rename", default=None, help='JSON dataset->policy key map, e.g. {"observation.image": "observation.images.camera1"}')
ap.add_argument("--cast_bf16", action="store_true", help="cast the whole policy to bf16 after loading (combine with --fp32_trainable)")
ap.add_argument("--fp32_trainable", action="store_true", help="[diagnostic] keep an fp32 copy of bf16 trainable params")
ap.add_argument("--set", nargs="*", default=[], help="config overrides key=value (python literal)")
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
ap.add_argument("--out", default=os.path.join(os.environ.get("VQ_BASE", str(Path.home() / "VLA_Wave1")), "tensor_tests"))
A = ap.parse_args()

R = {"name": A.name, "args": vars(A), "items": {}, "time": time.strftime("%F %T")}
def rec(k, status, **kw):
    R["items"][k] = {"status": status, **kw}
    print(f"[{k}] {status} " + " ".join(f"{a}={b}" for a, b in kw.items() if not isinstance(b, (list, dict)))[:400], flush=True)

def save():
    Path(A.out).mkdir(parents=True, exist_ok=True)
    p = Path(A.out) / f"{A.name}.json"
    p.write_text(json.dumps(R, indent=1, default=str))
    return p

dev = torch.device(A.device)
torch.manual_seed(777)
try:
    import lerobot
    from lerobot.policies.factory import make_policy, make_policy_config, make_pre_post_processors
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata
    from lerobot.datasets.factory import resolve_delta_timestamps

    # ---- T0 environment
    env = dict(python=platform.python_version(), torch=torch.__version__, lerobot=getattr(lerobot, "__version__", "?"),
               cuda=torch.cuda.is_available(), device=str(dev))
    if torch.cuda.is_available():
        env.update(gpu=torch.cuda.get_device_name(0), cuda_rt=torch.version.cuda)
    rec("T0_env", "PASS" if (A.device == "cpu" or torch.cuda.is_available()) else "FAIL", **env)

    # ---- dataset + config
    meta = LeRobotDatasetMetadata(A.repo, root=A.root)
    if A.path:
        cfg = PreTrainedConfig.from_pretrained(A.path)
        cfg.pretrained_path = A.path
    else:
        cfg = make_policy_config(A.type)
    for kv in A.set:
        k, v = kv.split("=", 1)
        try:
            v = eval(v, {"__builtins__": {}}, {})
        except Exception:
            pass
        setattr(cfg, k, v)
    cfg.device = dev.type
    if hasattr(cfg, "push_to_hub"):
        cfg.push_to_hub = False
    delta = resolve_delta_timestamps(cfg, meta)
    ds = LeRobotDataset(A.repo, root=A.root, delta_timestamps=delta)
    rec("G1_count", "PASS" if ds.num_episodes == meta.total_episodes and ds.num_frames == meta.total_frames else "FAIL",
        episodes=ds.num_episodes, frames=ds.num_frames, fps=meta.fps)

    # ---- T1 provenance
    prov = {}
    if A.path and not os.path.isdir(A.path):
        try:
            from huggingface_hub import HfApi
            info = HfApi().model_info(A.path)
            prov = dict(revision=info.sha, license=(info.card_data or {}).get("license") if info.card_data else None)
        except Exception as e:
            prov = dict(error=repr(e))
    rec("T1_provenance", "PASS" if (not A.path or prov.get("revision")) else "INFO", **prov)

    # ---- T2 load (strict for pretrained: compare saved keys vs model keys)
    RMAP = json.loads(A.rename) if A.rename else None
    policy = make_policy(cfg, ds_meta=meta, rename_map=RMAP)
    policy.to(dev)
    if A.cast_bf16:
        policy.to(torch.bfloat16)
        R["cast_bf16"] = True
    if A.fp32_trainable:
        cast = [n for n, p in policy.named_parameters() if p.requires_grad and p.dtype != torch.float32]
        for n, p in policy.named_parameters():
            if p.requires_grad and p.dtype != torch.float32:
                p.data = p.data.float()
        R["fp32_cast"] = {"n": len(cast), "names": cast[:40]}
        print(f"[diag] cast {len(cast)} trainable non-fp32 params to fp32", flush=True)
    n_total = sum(p.numel() for p in policy.parameters())
    n_train = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    if A.path:
        from huggingface_hub import hf_hub_download
        from safetensors import safe_open
        f = os.path.join(A.path, "model.safetensors") if os.path.isdir(A.path) else hf_hub_download(A.path, "model.safetensors")
        with safe_open(f, "pt") as sf:
            saved = set(sf.keys())
            shapes = {k: sf.get_slice(k).get_shape() for k in saved}
        # apply the policy's own key remapping (e.g. X-VLA: vendored Florence-2 layout -> transformers layout)
        mod = sys.modules.get(type(policy).__module__)
        remapped = False
        if mod is not None and hasattr(mod, "_is_vendored_florence_state_dict"):
            d = {k: torch.empty(shapes[k], device="meta") for k in saved}     # real shapes, no memory
            if mod._is_vendored_florence_state_dict(d):
                saved = set(mod._remap_vendored_florence_state_dict(d).keys()); remapped = True
            for a_, b_ in (("model.vlm.language_model.shared.weight", "model.vlm.language_model.encoder.embed_tokens.weight"),):
                if a_ in saved and b_ not in saved: saved.add(b_)
                elif b_ in saved and a_ not in saved: saved.add(a_)
        h = hashlib.sha256(open(f, "rb").read()).hexdigest()
        model_keys = set(policy.state_dict().keys())
        missing, unexpected = sorted(model_keys - saved), sorted(saved - model_keys)
        rec("T2_strict_load", "PASS" if not missing and not unexpected else "FAIL", sha256=h, key_remap=remapped,
            n_missing=len(missing), n_unexpected=len(unexpected), missing=missing[:30], unexpected=unexpected[:30],
            params_total=n_total, params_trainable=n_train)
    else:
        rec("T2_strict_load", "INFO", note="built from config (no pretrained policy weights)",
            params_total=n_total, params_trainable=n_train)

    # ---- processors + one batch
    if A.path:
        pre, post = make_pre_post_processors(cfg, pretrained_path=A.path, preprocessor_overrides={
            "device_processor": {"device": dev.type},
            "normalizer_processor": {"stats": meta.stats, "features": {**policy.config.input_features, **policy.config.output_features},
                                     "norm_map": policy.config.normalization_mapping}},
            postprocessor_overrides={"unnormalizer_processor": {"stats": meta.stats, "features": policy.config.output_features,
                                                                "norm_map": policy.config.normalization_mapping}})
    else:
        pre, post = make_pre_post_processors(cfg, dataset_stats=meta.stats)
    loader = torch.utils.data.DataLoader(ds, batch_size=A.batch, shuffle=True, num_workers=0,
                                         generator=torch.Generator().manual_seed(777))
    raw = next(iter(loader))
    if RMAP:
        raw = {RMAP.get(k, k): v for k, v in raw.items()}
    cams = [RMAP.get(k, k) if RMAP else k for k in meta.camera_keys]
    def prep(b):
        b = dict(b)
        for k in cams:
            if k in b and b[k].dtype == torch.uint8:
                b[k] = b[k].float() / 255.0
        return pre(b)
    batch = prep(raw)
    ac = torch.autocast(dev.type, dtype=torch.bfloat16) if A.bf16 else torch.autocast(dev.type, enabled=False)
    # select_action takes ONE time step; training batches may carry an observation history dim
    # drop the history dim only where a tensor has one more dim than (batch + declared feature shape)
    feat = policy.config.input_features
    def one_step(b):
        out = {}
        for k, v in b.items():
            if torch.is_tensor(v) and k in feat:
                visual = "VISUAL" in str(feat[k].type)
                if (visual and v.dim() == 5) or (not visual and v.dim() == 3):
                    v = v[:, -1]          # [B, T, ...] -> [B, ...]
            out[k] = v
        return out
    sbatch = one_step(batch)

    # ---- T3 shapes / dtype ; T4 numerics
    policy.train()
    with ac:
        loss, out = policy.forward(batch)
    adim = policy.config.output_features["action"].shape[0]
    ok3 = loss.dim() == 0
    policy.eval(); policy.reset()
    with torch.no_grad(), ac:
        torch.manual_seed(1)
        a1 = policy.select_action(dict(sbatch))
        chunk = None  # chunk shape: diffusion/flow policies need their obs queues -> checked via select_action only
    ok3 = ok3 and a1.shape == (A.batch, adim)
    rec("T3_shape", "PASS" if ok3 else "FAIL", loss_shape=tuple(loss.shape), action=tuple(a1.shape),
        chunk=tuple(chunk.shape) if chunk is not None else None, action_dim=adim, param_dtype=str(next(policy.parameters()).dtype))
    policy.train()
    with ac:
        loss, _ = policy.forward(batch)
    loss.backward()
    bad_g = [n for n, p in policy.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    fin = torch.isfinite(loss).item() and torch.isfinite(a1).all().item() and not bad_g
    rec("T4_numeric", "PASS" if fin else "FAIL", loss=float(loss), nonfinite_grads=len(bad_g))

    # ---- T5 update: every trainable param changes, frozen ones bit-identical
    params = [(n, p) for n, p in policy.named_parameters()]
    before = {n: p.detach().to("cpu", copy=True) for n, p in params}
    opt = torch.optim.AdamW([p for _, p in params if p.requires_grad], lr=1e-3, weight_decay=0.0)
    opt.zero_grad(set_to_none=True)
    with ac:
        loss, _ = policy.forward(batch)
    loss.backward(); opt.step()
    unchanged = [n for n, p in params if p.requires_grad and torch.equal(before[n], p.detach().cpu())]
    nograd = [n for n, p in params if p.requires_grad and p.grad is None]
    frozen_changed = [n for n, p in params if not p.requires_grad and not torch.equal(before[n], p.detach().cpu())]
    pd = dict(params)
    zero_g = [n for n in unchanged if pd[n].grad is not None and float(pd[n].grad.abs().sum()) == 0.0]
    lost = [f"{n}|{pd[n].dtype}|g={float(pd[n].grad.norm()):.2e}" for n in unchanged
            if pd[n].grad is not None and float(pd[n].grad.abs().sum()) != 0.0]
    # zero-grad params are not reached by the loss (structural, listed for review); nonzero grad but no change = lost update
    rec("T5_update", "PASS" if not lost and not nograd and not frozen_changed else "FAIL",
        n_unchanged=len(unchanged), n_zero_grad_structural=len(zero_g), zero_grad=zero_g[:60],
        n_lost_update=len(lost), lost_update=lost[:40], n_no_grad=len(nograd), no_grad=nograd[:40],
        n_frozen_changed=len(frozen_changed),
        trainable_dtypes=sorted({str(p.dtype) for _, p in params if p.requires_grad}))
    del before

    # ---- T6 determinism (same seed, eval)
    policy.eval()
    outs = []
    for _ in range(2):
        policy.reset(); torch.manual_seed(5)
        with torch.no_grad(), ac:
            outs.append(policy.select_action(dict(sbatch)).float())
    diff = (outs[0] - outs[1]).abs().max().item()
    tol = 1e-2 if A.bf16 else 1e-5
    rec("T6_determinism", "PASS" if diff <= tol else "FAIL", max_abs_diff=diff, tol=tol)

    # ---- T7 CPU fp32 vs device (first sample) - INFO when no official reference
    rec("T7_reference", "INFO", note="no official reference output for this dataset; GPU/CPU cross-check in Wave report")

    # ---- T8 resources: inference latency batch1, train step peak memory
    b1 = {k: (v[:1] if torch.is_tensor(v) else (v[:1] if isinstance(v, list) else v)) for k, v in sbatch.items()}
    lat = []
    for i in range(23):
        policy.reset()
        if dev.type == "cuda": torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.no_grad(), ac:
            policy.select_action(dict(b1))
        if dev.type == "cuda": torch.cuda.synchronize()
        if i >= 3: lat.append(time.perf_counter() - t)
    lat.sort()
    peak = None
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    policy.train(); opt.zero_grad(set_to_none=True)
    with ac:
        loss, _ = policy.forward(batch)
    loss.backward(); opt.step()
    if dev.type == "cuda":
        peak = torch.cuda.max_memory_allocated() / 2**30
    rec("T8_resource", "PASS" if (peak is None or peak <= 7.0) else "FAIL",
        latency_ms_median=round(1000 * lat[len(lat) // 2], 2), train_peak_GiB=round(peak, 3) if peak else None,
        batch=A.batch, note="reset() before each call -> full chunk inference")

    # ---- G4 small overfit on one fixed batch
    torch.manual_seed(777)
    losses = []
    opt = torch.optim.AdamW([p for _, p in params if p.requires_grad], lr=A.overfit_lr, weight_decay=0.0)
    for s in range(A.overfit_steps):
        opt.zero_grad(set_to_none=True)
        torch.manual_seed(777)   # same noise/timesteps every step -> deterministic objective (diffusion/flow)
        with ac:
            loss, _ = policy.forward(batch)
        loss.backward(); opt.step(); losses.append(float(loss))
    first, last = sum(losses[:20]) / 20, sum(losses[-20:]) / 20
    rec("G4_overfit", "PASS" if last < 0.3 * first else "FAIL", first20=round(first, 5), last20=round(last, 5),
        ratio=round(last / max(first, 1e-12), 4), steps=A.overfit_steps, lr=A.overfit_lr,
        curve=[round(sum(losses[i:i + 10]) / len(losses[i:i + 10]), 5) for i in range(0, len(losses), max(10, len(losses) // 8))])
except Exception as e:
    rec("EXCEPTION", "FAIL", error=repr(e), tb=traceback.format_exc()[-3000:])
    print(traceback.format_exc())

mand = ["T0_env", "G1_count", "T2_strict_load", "T3_shape", "T4_numeric", "T5_update", "T6_determinism", "T8_resource", "G4_overfit"]
fails = [k for k in mand if R["items"].get(k, {}).get("status") == "FAIL" or k not in R["items"]]
fails += [k for k, v in R["items"].items() if k == "EXCEPTION"]
R["verdict"] = "PASS" if not fails else "FAIL"; R["fails"] = fails
p = save()
print(f"TENSOR TEST {A.name}: {R['verdict']} fails={fails} -> {p}")
sys.exit(0 if not fails else 1)
