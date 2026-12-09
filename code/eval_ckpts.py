"""eval_ckpts.py - closed-loop eval of every saved checkpoint of a lerobot run (resumable).

usage: python eval_ckpts.py --run pusht_act_s777 --env pusht --n 50
- each checkpoint -> runs/<run>/evals/<step>.json (skipped if present) via lerobot-eval
- --prune: after eval, delete training_state/ (optimizer) of non-last checkpoints (disk)
- SIGTERM (vq.sh pause) -> child killed, current step re-done next time; exit 143
"""
import argparse, shlex, json, os, signal, subprocess, sys, shutil, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--env", default="pusht")
ap.add_argument("--n", type=int, default=50)
ap.add_argument("--batch", type=int, default=10)
ap.add_argument("--seed", type=int, default=100000, help="eval env seed (disjoint from training seeds)")
ap.add_argument("--every", type=int, default=1, help="evaluate every k-th checkpoint (last always)")
ap.add_argument("--prune", action="store_true")
ap.add_argument("--extra", default="", help='extra lerobot-eval args as ONE string, e.g. --extra="--policy.n_action_steps=8"')
ap.add_argument("--rename", default="", help='JSON env->policy key map passed as --rename_map')
ap.add_argument("--tag", default="", help="separate result folder evals_<tag> (e.g. inference-setting variants)")
A = ap.parse_args()

base = Path(os.environ.get("VQ_BASE", Path.home() / "VLA_Wave1"))
run = base / "runs" / A.run
ckdir = run / "checkpoints"
evdir = run / (f"evals_{A.tag}" if A.tag else "evals"); evdir.mkdir(parents=True, exist_ok=True)
child = None

def on_term(*_):
    if child and child.poll() is None:
        child.terminate()
        try: child.wait(60)
        except Exception: child.kill()
    print("SIGTERM -> eval paused", flush=True); sys.exit(143)
signal.signal(signal.SIGTERM, on_term); signal.signal(signal.SIGINT, on_term)

if not ckdir.is_dir():
    print(f"no checkpoints in {ckdir}"); sys.exit(1)
steps = sorted(int(p.name) for p in ckdir.iterdir() if p.name.isdigit())
if not steps:
    print(f"no numbered checkpoints in {ckdir}"); sys.exit(1)
last = steps[-1]
todo = [s for i, s in enumerate(steps) if (i + 1) % A.every == 0 or s == last]
fails = 0
for s in todo:
    out = evdir / f"{s:06d}.json"
    if out.exists():
        continue
    ck = ckdir / f"{s:06d}"
    if not ck.exists():
        ck = next(p for p in ckdir.iterdir() if p.name.isdigit() and int(p.name) == s)
    tmp = evdir / f"tmp_{s:06d}"
    shutil.rmtree(tmp, ignore_errors=True)
    cmd = ["lerobot-eval", f"--policy.path={ck / 'pretrained_model'}", f"--env.type={A.env}",
           f"--eval.n_episodes={A.n}", f"--eval.batch_size={A.batch}", "--policy.device=cuda",
           f"--output_dir={tmp}", f"--seed={A.seed}"] + shlex.split(A.extra) + ([f"--rename_map={A.rename}"] if A.rename else [])
    print(f"[eval] step {s}: {' '.join(cmd)}", flush=True)
    t0 = time.time()
    child = subprocess.Popen(cmd)
    rc = child.wait(); child = None
    info_p = tmp / "eval_info.json"
    if rc != 0 or not info_p.exists():
        print(f"[eval] step {s} FAILED rc={rc}", flush=True); fails += 1; continue
    info = json.loads(info_p.read_text())
    ov = info.get("overall", info.get("aggregated", {}))
    res = {"tag": A.tag, "extra": A.extra, "step": s, "pc_success": ov.get("pc_success"), "pc_success_ci95": ov.get("pc_success_ci95"),
           "avg_sum_reward": ov.get("avg_sum_reward"), "avg_max_reward": ov.get("avg_max_reward"),
           "n_episodes": ov.get("n_episodes", A.n), "eval_seed": A.seed, "sec": round(time.time() - t0, 1)}
    out.write_text(json.dumps(res, indent=1))
    vids = tmp / "videos"
    if s == last and vids.exists():
        shutil.copytree(vids, evdir / "videos_last", dirs_exist_ok=True)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"[eval] step {s}: success={res['pc_success']}% max_reward={res['avg_max_reward']}", flush=True)
    if A.prune and s != last and not A.tag:
        shutil.rmtree(ck / "training_state", ignore_errors=True)

curve = [json.loads(p.read_text()) for p in sorted(evdir.glob("[0-9]*.json"))]
(run / (f"eval_curve_{A.tag}.json" if A.tag else "eval_curve.json")).write_text(json.dumps(curve, indent=1))
print(f"EVAL {A.run}: {len(curve)} points, fails={fails}")
sys.exit(1 if fails else 0)
