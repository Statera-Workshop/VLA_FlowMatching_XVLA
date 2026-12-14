# VLA_FlowMatching_XVLA

**X-VLA (0.9B soft-prompted VLA) on SoC-Reach and PushT - tensor test, data efficiency and a contact-rich failure (PAI-SG VLM/VLA Wave 1)**

Part of the *Physical AI* reference series of the **Statera Working Group** (PAI-SG VLM/VLA Wave 1). Policy repository of the VLM/VLA Wave 1 comparison in [Benchmark_VLM_VLA_Integrity](https://github.com/Statera-Workshop/Benchmark_VLM_VLA_Integrity).

## Method

LeRobot 0.7.0 `XVLAPolicy` initialised from `lerobot/xvla-base` (0.9B; Florence-2 vision-language encoder + soft-prompted flow-matching transformer), `action_mode=auto`, PushT / SoC-Reach camera renamed to `observation.images.image`. To fit 8 GB: vision and language encoders frozen (bf16), the trainable part kept as an fp32 master copy (`code/train_lerobot_fp32.py`), bf16 autocast, **batch 1**. SoC-Reach 2,000 / 10,000 episodes and PushT: 60k steps; 50 / 100 / 200 / 500 episodes: 30k steps (the smaller sets are prefixes of the 2,000-episode set). Held-out loss and checkpoints every 6k (3k) steps. `lerobot-eval` is run with `--policy.dtype=float32`: in bf16 the policy returns bf16 actions, which numpy cannot convert.

## Setup

Ubuntu, one RTX 4070 Laptop GPU (8 GB), Python 3.12, PyTorch 2.10+, LeRobot 0.7.0, transformers 5.22 (exact versions in `code/requirements.lock.txt`). Every job runs from a pause-safe single-GPU queue (`code/vq.sh`).

**PushT** (`lerobot/pusht`, MIT): 206 episodes / 25,650 frames, 96 x 96 image + 2-D state, 2-D target-position action, one instruction; last 10 % of episodes held out for the offline loss (`--dataset.eval_split=0.1`). Closed loop: `lerobot-eval` in `gym-pusht` on every saved checkpoint, env seeds from 100000 (disjoint from training), 50 episodes on the curve and 200 episodes at the published checkpoints; success = target coverage >= 95 %, *max coverage* = mean of the per-episode maximum coverage.

**SoC-Reach** (generated, `code/socreach.py`): Level-1 synthetic scene with six unique (shape, colour) primitives, an agent ring and an instruction naming one object (*move to the red T-shape*); 2,000 expert episodes / 24,947 frames (seeds 777000+). Closed loop on 200 unseen scenes (seeds 990000+): *success* = reach the instructed object; with the instruction swapped to another object of the same scene, *follow* = reach the newly named object and *habit* = reach the original target. A policy that ignores language cannot follow above chance; the expert oracle gives success = follow = 1.000 (evaluation gate).

**Tensor test** (`code/tensor_test_lerobot.py`, `code/tensor_test_hf.py`) - run before any training: T0 environment, T1 provenance (Hub revision, SHA-256, licence), T2 strict load (no missing / unexpected keys), T3 output shapes and dtype, T4 finite loss / gradients, T5 one optimiser step changes every trainable parameter and no frozen one (unchanged ones are split into *zero gradient = structural* and *non-zero gradient but no change = lost update*), T6 determinism and batch consistency, T7 GPU bf16 vs CPU fp32 greedy output, T8 latency and peak memory (training peak <= 7 GB), T9 checkpoint save -> perturb -> restore bit-exact (VLM), G1 dataset counts, G4 overfit a fixed small batch (loss <= 0.3 x start), Z0 zero-shot exact match on the synthetic VQA (VLM, the Delta reference).

## Results

### PushT (mean of seeds; range in brackets)

| Run | Budget (steps) | Seeds | Final success, % (range) | Episodes | Final max coverage | Best success on the 50-episode curve, % (step) | Held-out loss: min (step) -> final |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `pusht_xvla` | 60000 | 2 | 0.0% (0.0) | 50 | 0.413 (0.060) | 3.0 (30000) | 0.189 (45000) -> 0.190 |
| `pusht_xvla` (n8) | 60000 | 2 | 3.0% (6.0) | 50 | 0.366 (0.126) | 3.0 (30000) | 0.189 (45000) -> 0.190 |

**Findings.**

- **Data efficiency on SoC-Reach** (last checkpoint, n8; success / follow / habit): 50 episodes 0.08 / 0.09 / 0.10 (2 seeds); 100 episodes 0.16 / 0.19 / 0.07 (3 seeds); 200 episodes 0.56 / 0.61 / 0.05 (3 seeds); 300 episodes 0.72 / 0.77 / 0.07 (2 seeds); 500 episodes 0.85 / 0.86 / 0.04 (3 seeds); 1,000 episodes 0.94 / 0.92 / 0.04 (2 seeds); 2,000 episodes 0.96 / 0.96 / 0.04 (3 seeds); 10,000 episodes 0.97 / 0.98 / 0.04 (3 seeds).
- **Compared with SmolVLA** (robot-pretrained, batch 8, 80k steps): 2,000 episodes 0.25 / 0.21; 50,000 episodes 0.89 / 0.88. X-VLA trains with batch 1, i.e. it sees 60,000 samples in 60k steps against SmolVLA's 640,000.
- **PushT fails** (contact-rich, one instruction): 0.0 % success, max coverage 0.41 at 60000 steps (2 seeds), n8 3.0 %, against 40.0 % for Diffusion Policy. The held-out loss stops falling at about 36k steps. With frozen encoders and batch 1 the 96 x 96 image may not localise the T precisely enough; unfreezing the encoders needs about 5 GB more than 8 GB allows.

### SoC-Reach language grounding (200 scenes, last checkpoint)

| Run | Execution | Seeds | Success, own instruction (range) | Follow, swapped instruction (range) | Habit, swapped (range) | Best follow (step) |
| --- | --- | --- | --- | --- | --- | --- |
| `socreach100_xvla` | n_action_steps=8 | 3 | 0.157 (0.020) | 0.187 (0.005) | 0.070 (0.025) | 0.215 (16000) |
| `socreach10k_xvla` | n_action_steps=8 | 3 | 0.975 (0.000) | 0.980 (0.010) | 0.042 (0.015) | 0.982 (38000) |
| `socreach1k_xvla` | n_action_steps=8 | 2 | 0.938 (0.005) | 0.917 (0.005) | 0.038 (0.005) | 0.927 (27000) |
| `socreach200_xvla` | n_action_steps=8 | 3 | 0.565 (0.040) | 0.607 (0.035) | 0.053 (0.005) | 0.653 (14000) |
| `socreach300_xvla` | n_action_steps=8 | 2 | 0.720 (0.000) | 0.765 (0.010) | 0.065 (0.010) | 0.775 (21000) |
| `socreach500_xvla` | n_action_steps=8 | 3 | 0.848 (0.060) | 0.857 (0.005) | 0.042 (0.015) | 0.863 (27000) |
| `socreach50_xvla` | n_action_steps=8 | 2 | 0.077 (0.025) | 0.085 (0.000) | 0.098 (0.015) | 0.098 (19500) |
| `socreach_xvla` | n_action_steps=8 | 3 | 0.962 (0.010) | 0.965 (0.010) | 0.043 (0.010) | 0.973 (42000) |

### Tensor test

| Test | Verdict | T0 | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 | T9 | G1 | G4 | Train peak GiB | Zero-shot EM | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `xvla_pusht_v3` | **PASS** | PASS | PASS | PASS | PASS | PASS | PASS | PASS | INFO | PASS | - | PASS | PASS | 6.857 | - | 1 params with exactly zero gradient (structural); same test with an fp32 master copy of 305 bf16 trainable params; X-VLA 0.9B (lerobot/xvla-base): frozen encoders bf16, trainable fp32, batch 1; T2 after LeRobot's Florence-2 key remap |

## Weights

Release **v1.0** (2 files, SHA-256 in `SHA256SUMS.txt`): `socreach_xvla_s777.tar` (60000 steps), `socreach_xvla_s778.tar` (60000 steps) - the LeRobot `pretrained_model` folder of the last checkpoint, including the normaliser statistics. X-VLA checkpoints declare the inputs trained on (`observation.images.image`, 2-D state for PushT) - rename the environment camera to `observation.images.image` and evaluate with `--policy.dtype=float32`. Files above 1.9 GiB are released in parts: `cat <run>.tar.part-* > <run>.tar`.

```python
import tarfile; tarfile.open('socreach_xvla_s777.tar').extractall('.')
from lerobot.policies.factory import get_policy_class
policy = get_policy_class('xvla').from_pretrained('socreach_xvla_s777')
```

**Licence.** Code, documentation and the released weights of this repository: Apache-2.0 (`LICENSE`, `NOTICE`). LeRobot (used unchanged, not included) is Apache-2.0; PushT data MIT. See THIRD_PARTY.md.

## Run

```bash
bash code/setup_env.sh
R='{"observation.image":"observation.images.image"}'
X="--policy.path=lerobot/xvla-base --rename_map=$R --policy.action_mode=auto --policy.dtype=bfloat16 --policy.freeze_vision_encoder=true --policy.freeze_language_encoder=true"
python code/socreach.py --root ~/VLA_Wave1/data/socreach --episodes 2000
LEROBOT_TRAIN="python code/train_lerobot_fp32.py" bash code/run_lerobot.sh socreach_xvla_s777 $X --dataset.repo_id=local/socreach --dataset.root=~/VLA_Wave1/data/socreach --dataset.eval_split=0.1 --eval_steps=6000 --steps=60000 --save_freq=6000 --batch_size=1 --seed=777 --env_eval_freq=0 --accelerator.mixed_precision=bf16
python code/eval_socreach.py --run socreach_xvla_s777 --rename "$R" --n_action_steps 8
python code/fix_smolvla_ckpt.py --run pusht_xvla_s777 --state_dim 2 --keep observation.images.image   # PushT runs only
python code/eval_ckpts.py --run pusht_xvla_s777 --rename "$R" --extra="--policy.dtype=float32"
```
Exact arguments of every run: `results/runs/<run>/train_config.json`.
