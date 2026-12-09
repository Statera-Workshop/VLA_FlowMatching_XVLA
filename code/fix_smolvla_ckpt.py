"""fix_smolvla_ckpt.py - make smolvla_base-initialized checkpoints evaluable on PushT.

Training from lerobot/smolvla_base keeps the pretrained input_features (state (6,), camera1..3).
PushT gives state (2,) and one camera (renamed to camera1). With empty_cameras=0, SmolVLA never
padded camera2/3 during training (prepare_images skips missing keys), so dropping them and setting
the real state shape describes exactly what the model was trained on. Weights are untouched.
Original config kept as config.json.orig. Idempotent.
usage: python fix_smolvla_ckpt.py --run pusht_smolvla_base_s777 --state_dim 2 --keep observation.images.camera1
"""
import argparse, json, os, shutil
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--state_dim", type=int, default=2)
ap.add_argument("--keep", nargs="+", default=["observation.images.camera1"], help="camera features actually fed")
A = ap.parse_args()
base = Path(os.environ.get("VQ_BASE", Path.home() / "VLA_Wave1")) / "runs" / A.run / "checkpoints"
n = 0
for ck in sorted(p for p in base.iterdir() if p.name.isdigit()):
    f = ck / "pretrained_model" / "config.json"
    if not f.exists():
        continue
    orig = f.with_suffix(".json.orig")
    if not orig.exists():
        shutil.copy2(f, orig)
    cfg = json.loads(orig.read_text())
    feats = cfg["input_features"]
    before = {k: v["shape"] for k, v in feats.items()}
    for k in list(feats):
        if k.startswith("observation.images.") and k not in A.keep:
            del feats[k]
    if "observation.state" in feats:
        feats["observation.state"]["shape"] = [A.state_dim]
    if cfg.get("empty_cameras", 0) != 0:
        raise SystemExit(f"{f}: empty_cameras={cfg['empty_cameras']} - padding was used, do not drop cameras")
    f.write_text(json.dumps(cfg, indent=4))
    n += 1
    if n == 1:
        print("before:", before)
        print("after :", {k: v["shape"] for k, v in feats.items()})
print(f"FIXED {A.run}: {n} checkpoints")
