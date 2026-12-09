# Third-party code, weights and data

No third-party source code is copied into this repository. X-VLA is the official implementation of
**LeRobot 0.7.0** (Apache-2.0), installed with pip and used unchanged; `code/train_lerobot_fp32.py` only wraps
`lerobot-train` to keep an fp32 copy of the bf16 trainable tensors, and `code/fix_smolvla_ckpt.py` only rewrites the
input declaration of a checkpoint's `config.json` (weights untouched).

| Component | Source | Licence |
| --- | --- | --- |
| X-VLA implementation, training and evaluation scripts | huggingface/lerobot 0.7.0 | Apache-2.0 (`licenses/lerobot_LICENSE.txt`) |
| X-VLA (method) | Zheng et al., *X-VLA: Soft-Prompted Transformer as Scalable Cross-Embodiment Vision-Language-Action Model*, 2025 | - |
| Initial weights | `lerobot/xvla-base` (0.9B) | Apache-2.0 (`licenses/MODEL_LICENSES.md`) |
| PushT simulator | huggingface/gym-pusht | Apache-2.0 (`licenses/gym-pusht_LICENSE.txt`) |

**Data.** `lerobot/pusht` (MIT) is downloaded by LeRobot at run time and not redistributed; SoC-Reach is generated
locally by `code/socreach.py`. **Weights.** The released checkpoints are fine-tunes of `lerobot/xvla-base` (Apache-2.0).
