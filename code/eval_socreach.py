"""eval_socreach.py - closed-loop SoC-Reach evaluation of every checkpoint of a lerobot run.

Two conditions per checkpoint on the same scenes (test seeds disjoint from training):
  true  : the episode's own instruction            -> success = reach the instructed target
  swap  : instruction names ANOTHER object in scene -> follow = reach the newly named object,
                                                       habit  = reach the original target anyway
A policy that ignores language: success ~ chance-level target choice, follow ~ 0.
Results: runs/<run>/evals_socreach/<step>.json and eval_curve_socreach.json. SIGTERM -> exit 143.
"""
import argparse, json, os, signal, sys, time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from socreach import SocReachEnv, TEMPLATES, MAX_STEPS, SUCCESS_R

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--n", type=int, default=200)
ap.add_argument("--seed0", type=int, default=990_000, help="test scene seeds (training used 777000+)")
ap.add_argument("--batch", type=int, default=50)
ap.add_argument("--every", type=int, default=1)
ap.add_argument("--n_action_steps", type=int, default=0, help="override policy execution length (0 = checkpoint value)")
ap.add_argument("--rename", default="", help='JSON key map, e.g. {"observation.image":"observation.images.camera1"}')
ap.add_argument("--oracle", action="store_true", help="gate: expert actions toward the NAMED object (expect success=follow=1.0)")
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
A = ap.parse_args()

stop = False
def on_term(*_):
    global stop; stop = True
signal.signal(signal.SIGTERM, on_term); signal.signal(signal.SIGINT, on_term)

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

base = Path(os.environ.get("VQ_BASE", Path.home() / "VLA_Wave1"))
run = base / "runs" / A.run
ckdir = run / "checkpoints"
tag = "socreach" + (f"_n{A.n_action_steps}" if A.n_action_steps else "")
evdir = run / f"evals_{tag}"
if not A.oracle: evdir.mkdir(parents=True, exist_ok=True)
RMAP = json.loads(A.rename) if A.rename else {}
steps = sorted(int(p.name) for p in ckdir.iterdir() if p.name.isdigit()) if ckdir.exists() else []
if not steps and not A.oracle:
    print("no checkpoints"); sys.exit(1)
todo = [s for i, s in enumerate(steps) if (i + 1) % A.every == 0 or s == steps[-1]]



def swap_instruction(env, rng):
    others = [o for o in env.world.objects if o is not env.target]
    new = others[int(rng.integers(len(others)))]
    tmpl = TEMPLATES[int(rng.integers(len(TEMPLATES)))]
    return new, tmpl.format(n=env.world.name(new))


def run_condition(policy, pre, post, cond):
    rng = np.random.default_rng(12345)
    res = {"success": 0, "follow": 0, "habit": 0, "n": 0, "steps": []}
    for b0 in range(0, A.n, A.batch):
        envs = [SocReachEnv(A.seed0 + i) for i in range(b0, min(b0 + A.batch, A.n))]
        named = [e.target for e in envs]
        tasks = [e.instruction for e in envs]
        if cond == "swap":
            for k, e in enumerate(envs):
                named[k], tasks[k] = swap_instruction(e, rng)
        done = [False] * len(envs); hit_true = [False] * len(envs); hit_named = [False] * len(envs); t_end = [MAX_STEPS] * len(envs)
        if policy is not None:
            policy.reset()
        for t in range(MAX_STEPS):
            img = torch.from_numpy(np.stack([e.render() for e in envs])).permute(0, 3, 1, 2).float() / 255.0
            st = torch.from_numpy(np.stack([e.pos for e in envs])).float()
            batch = {RMAP.get("observation.image", "observation.image"): img,
                     RMAP.get("observation.state", "observation.state"): st, "task": tasks}
            if policy is None:   # oracle: straight line to the named object
                act = np.stack([np.clip(e.pos + (lambda d: d / max(np.linalg.norm(d), 1e-9) * min(np.linalg.norm(d), 0.04))(
                    e.target_xy(named[k]) - e.pos), 0, 1) for k, e in enumerate(envs)])
            else:
                with torch.no_grad():
                    act = post(policy.select_action(pre(batch)))
                act = act.detach().float().cpu().numpy()
            for k, e in enumerate(envs):
                if done[k]:
                    continue
                e.step(act[k])
                d_true = float(np.linalg.norm(e.pos - e.target_xy()))
                d_named = float(np.linalg.norm(e.pos - e.target_xy(named[k])))
                if d_true < SUCCESS_R: hit_true[k] = True
                if d_named < SUCCESS_R: hit_named[k] = True
                # episode ends on reaching the INSTRUCTED object; in swap, passing the old target is only recorded (habit)
                if (cond == "true" and hit_true[k]) or (cond == "swap" and hit_named[k]):
                    done[k] = True; t_end[k] = t + 1
            if all(done) or stop:
                break
        if stop:
            return None
        res["n"] += len(envs)
        if cond == "true":
            res["success"] += sum(hit_true)
        else:
            res["follow"] += sum(hit_named); res["habit"] += sum(hit_true)
        res["steps"] += t_end
    out = {"n": res["n"], "mean_steps": round(float(np.mean(res["steps"])), 2)}
    if cond == "true":
        out["success"] = round(res["success"] / res["n"], 4)
    else:
        out["follow"] = round(res["follow"] / res["n"], 4); out["habit"] = round(res["habit"] / res["n"], 4)
    return out


if A.oracle:
    r = {"true": run_condition(None, None, None, "true"), "swap": run_condition(None, None, None, "swap")}
    ok = r["true"]["success"] == 1.0 and r["swap"]["follow"] == 1.0
    print(f"SOCREACH ORACLE GATE {'PASS' if ok else 'FAIL'} {r}")
    sys.exit(0 if ok else 1)

fails = 0
for s in todo:
    out = evdir / f"{s:06d}.json"
    if out.exists():
        continue
    ck = next(p for p in ckdir.iterdir() if p.name.isdigit() and int(p.name) == s) / "pretrained_model"
    t0 = time.time()
    try:
        cfg = PreTrainedConfig.from_pretrained(ck)
        cfg.device = A.device
        if A.n_action_steps and hasattr(cfg, "n_action_steps"):
            cfg.n_action_steps = A.n_action_steps
        policy = get_policy_class(cfg.type).from_pretrained(ck, config=cfg).to(A.device).eval()
        pre, post = make_pre_post_processors(cfg, pretrained_path=ck,
                                             preprocessor_overrides={"device_processor": {"device": A.device}})
        r = {"step": s, "true": run_condition(policy, pre, post, "true"), "swap": run_condition(policy, pre, post, "swap")}
    except Exception as e:
        import traceback; traceback.print_exc(); fails += 1; continue
    if stop or r["true"] is None or r["swap"] is None:
        print("SIGTERM -> eval paused", flush=True); sys.exit(143)
    r["sec"] = round(time.time() - t0, 1); r["n_action_steps"] = A.n_action_steps or getattr(cfg, "n_action_steps", None)
    out.write_text(json.dumps(r, indent=1))
    print(f"[socreach] step {s}: success={r['true']['success']} follow={r['swap']['follow']} habit={r['swap']['habit']} ({r['sec']}s)", flush=True)
    del policy
    if A.device == "cuda": torch.cuda.empty_cache()

curve = [json.loads(p.read_text()) for p in sorted(evdir.glob("[0-9]*.json"))]
(run / f"eval_curve_{tag}.json").write_text(json.dumps(curve, indent=1))
print(f"EVAL_SOCREACH {A.run}: {len(curve)} points, fails={fails}")
sys.exit(1 if fails else 0)
