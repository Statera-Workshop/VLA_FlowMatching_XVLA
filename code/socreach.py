"""socreach.py - SoC-Reach: language-conditioned reach task on a Level-1 synthetic world.

Scene: synthworld.World (6 primitives, unique shape+color). Agent = black ring.
Instruction picks one target object; 1/6 chance if language is ignored.
state  = agent (x, y) in [0,1];  action = absolute next agent target (x, y) (PushT convention).
success = agent within SUCCESS_R of target centre.
"""
from __future__ import annotations
import argparse, json, math, hashlib, shutil
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from synthworld import World

IMG = 96
STEP = 0.04          # max agent move per step
SUCCESS_R = 0.04
MAX_STEPS = 40
TEMPLATES = ["move to the {n}", "go to the {n}", "reach the {n}", "touch the {n}"]


class SocReachEnv:
    def __init__(self, seed: int, n_objects: int = 6):
        self.rng = np.random.default_rng(seed + 50_000)
        self.world = World(seed, n_objects=n_objects, size=IMG)
        self.target = self.world.objects[int(self.rng.integers(n_objects))]
        self.instruction = TEMPLATES[int(self.rng.integers(len(TEMPLATES)))].format(n=self.world.name(self.target))
        # agent starts away from every object
        for _ in range(1000):
            p = self.rng.uniform(0.05, 0.95, size=2)
            if all(math.hypot(p[0] - o["cx"], p[1] - o["cy"]) > o["r"] + 0.08 for o in self.world.objects):
                break
        self.pos = p.astype(np.float32)
        self.t = 0

    def target_xy(self, obj=None):
        o = obj or self.target
        return np.array([o["cx"], o["cy"]], dtype=np.float32)

    def render(self) -> np.ndarray:
        im = Image.fromarray(self.world.rgb.copy())
        d = ImageDraw.Draw(im)
        x, y = self.pos * IMG
        d.ellipse([x - 4, y - 4, x + 4, y + 4], outline=(0, 0, 0), width=2)
        return np.asarray(im, dtype=np.uint8)

    def obs(self):
        return {"image": self.render(), "state": self.pos.copy(), "task": self.instruction}

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float32).reshape(2), 0.0, 1.0)
        d = a - self.pos
        n = float(np.linalg.norm(d))
        if n > STEP:
            d = d / n * STEP
        self.pos = np.clip(self.pos + d, 0.0, 1.0).astype(np.float32)
        self.t += 1
        dist = float(np.linalg.norm(self.pos - self.target_xy()))
        success = dist < SUCCESS_R
        done = success or self.t >= MAX_STEPS
        return self.obs(), success, done, dist

    def expert(self, noise=0.006):
        """Straight line toward target with small noise; absolute target position."""
        d = self.target_xy() - self.pos
        n = float(np.linalg.norm(d))
        nxt = self.target_xy() if n <= STEP else self.pos + d / n * STEP
        nxt = nxt + self.rng.normal(0, noise, size=2).astype(np.float32)
        return np.clip(nxt, 0, 1).astype(np.float32)


def rollout_expert(seed):
    env = SocReachEnv(seed)
    frames, success = [], False
    o = env.obs()
    while True:
        a = env.expert()
        frames.append((o, a))
        o, success, done, _ = env.step(a)
        if done:
            break
    return env, frames, success


def build(root: Path, n_episodes: int, seed0: int, repo_id: str = "local/socreach"):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    if root.exists():
        shutil.rmtree(root)
    feats = {
        "observation.image": {"dtype": "image", "shape": (IMG, IMG, 3), "names": ["height", "width", "channel"]},
        "observation.state": {"dtype": "float32", "shape": (2,), "names": ["x", "y"]},
        "action": {"dtype": "float32", "shape": (2,), "names": ["x", "y"]},
    }
    ds = LeRobotDataset.create(repo_id=repo_id, fps=10, features=feats, root=root, use_videos=False)
    h = hashlib.md5()
    stats = dict(episodes=0, frames=0, expert_success=0, target_shape={}, target_color={})
    for e in range(n_episodes):
        env, frames, ok = rollout_expert(seed0 + e)
        for o, a in frames:
            ds.add_frame({"observation.image": o["image"], "observation.state": o["state"],
                          "action": a, "task": o["task"]})
            h.update(o["image"].tobytes()); h.update(a.tobytes())
        ds.save_episode()
        stats["episodes"] += 1; stats["frames"] += len(frames); stats["expert_success"] += int(ok)
        for k, v in (("target_shape", env.target["shape"]), ("target_color", env.target["color"])):
            stats[k][v] = stats[k].get(v, 0) + 1
    ds.finalize()
    stats["md5"] = h.hexdigest(); stats["seed0"] = seed0
    (root / "socreach_stats.json").write_text(json.dumps(stats, indent=1))
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path.home() / "VLA_Wave1/data/socreach"))
    ap.add_argument("--episodes", type=int, default=2000)
    ap.add_argument("--seed0", type=int, default=777_000)
    ap.add_argument("--check", type=int, default=0, help="expert self-check on N seeds, no dataset")
    a = ap.parse_args()
    if a.check:
        ok = sum(rollout_expert(a.seed0 + i)[2] for i in range(a.check))
        lens = [len(rollout_expert(a.seed0 + i)[1]) for i in range(min(a.check, 200))]
        print(f"SOCREACH EXPERT success={ok}/{a.check} mean_len={np.mean(lens):.1f} max_len={max(lens)}")
    else:
        print(json.dumps(build(Path(a.root), a.episodes, a.seed0), indent=1))
