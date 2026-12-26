# Robot World Model on NVIDIA Cosmos

LoRA fine-tuning of [NVIDIA Cosmos-Predict2.5-2B](https://huggingface.co/nvidia/Cosmos-Predict2.5-2B) so that,
given one camera frame and an instruction, it imagines a **Fourier GR1 humanoid** carrying out the task
with its own arms.

![Base model (left) vs LoRA (right)](assets/demo.gif)

*Same first frame, same instruction, same seed. Left: base model. Right: with the adapter.*

| | |
|---|---|
| Weights | [Hugging Face: anhduck/cosmos-predict2.5-2b-gr1-lora](https://huggingface.co/anhduck/cosmos-predict2.5-2b-gr1-lora) |
| Weights and demo videos (mirror) | [Google Drive](https://drive.google.com/drive/folders/16TJL-Q60SvuW0nXSK7DWf66PXF4dOURn) |
| Adapter | rank 32 LoRA, about 45.9M trainable parameters, 184 MB |
| Training | 60 videos from PhysicalAI-Robotics-GR00T-GR1, 100 epochs (6,000 steps), one A100 40 GB, about 20 GiB peak VRAM |

## Why

A video world model can be used to preview what a robot would do before it moves, or to synthesise
extra training footage. Out of the box, the base model tends to animate *human* hands or move the camera.
The adapter teaches it the embodiment: two GR1 arms, seen from the robot's own viewpoint.

## Results

Qualitative comparison on four prompts from the [EVAL-175](https://huggingface.co/datasets/nvidia/EVAL-175)
`gr1_object` set, which is not used for training.

| Task | Base model | With LoRA | Video |
|---|---|---|---|
| Green pepper into the bag | Human hand appears | Robot hand brings the pepper to the bag | [mp4](assets/demos/green_pepper.mp4) |
| Star fruit to the white shelf | Human hand appears | Robot arm carries the fruit to the shelf | [mp4](assets/demos/star_fruit.mp4) |
| Red pepper to the rack | Viewpoint drifts | Picks up the pepper, stops short of the rack | [mp4](assets/demos/red_pepper.mp4) |
| Cucumber into the bowl | Arms no longer look like GR1 | Keeps GR1 arms, uses both hands, misses the bowl | [mp4](assets/demos/cucumber.mp4) |

The embodiment and viewpoint are learned well. Completing the task is not reliable yet.

![Training loss](assets/loss_curve.png)

Mean loss falls from 0.0576 (first 5 epochs) to 0.0482 (last 5). Per-step loss is noisy because every step
samples a different noise level, so judge the model by its videos.

## How it works

```mermaid
flowchart LR
    V[93-frame clip] --> E[Wan VAE encoder] --> Z[clean latents x0]
    Z --> M[mix with noise at level sigma<br/>first 1 or 2 latent frames stay clean]
    P[instruction] --> T[text encoder, cached once] --> D
    M --> D[Cosmos DiT + LoRA] --> L[MSE to velocity noise - x0<br/>on generated frames only]
```

| Setting | Value |
|---|---|
| Resolution and length | 432 x 768, 93 frames |
| LoRA targets | `to_q`, `to_k`, `to_v`, `to_out.0`, `ff.net.0.proj`, `ff.net.2` |
| Noise level | logit-normal, shift 5 |
| Conditioning frames | 1 or 2 latent frames, equal probability |
| Caption dropout | 0.2 |
| Optimizer | AdamW, peak lr about 2.2e-5, weight decay 0.001, linear warmup and decay |
| Precision | bf16, gradient checkpointing, batch size 1 |

All values are in [`configs/lora_rank32.json`](configs/lora_rank32.json).

## Quickstart

Requirements: Python 3.10+, a CUDA GPU (training used about 20 GiB), and access to the gated NVIDIA models
on Hugging Face (`hf auth login`).

```bash
git clone https://github.com/anhduckkzz/robot-world-model-nvidia-cosmos.git
cd robot-world-model-nvidia-cosmos
pip install -e ".[inference]"
```

Generate a video:

```bash
python -m robot_world_model.infer --image frame.png \
  --prompt "Use the right hand to put the green pepper into the bag." --out out.mp4
```

## Reproduce

```bash
bash scripts/prepare_data.sh                      # GR00T-GR1 (train) and EVAL-175 (test)
python -m robot_world_model.train --data data/gr1_dataset/train --output outputs/lora \
  --config configs/lora_rank32.json
python -m robot_world_model.compare --data data/gr1_dataset/test --output outputs/compare \
  --lora outputs/lora --limit 4
```

Training saves its full state every two epochs; running the same command again resumes it.

## Development

```bash
pip install -e ".[dev]"
pytest        # trains a tiny random Cosmos model on CPU, saves and resumes
ruff check .
python scripts/plot_loss.py
```

```
src/robot_world_model/   config, data, flow-matching loss, training, inference, comparison
configs/               training configuration
scripts/               data preparation, loss plot
tests/                 unit tests and a CPU end-to-end run
results/               per-step loss log
assets/                demo GIF, videos, loss curve
```

## Limitations

- A visual prediction model, not a robot policy: it outputs video, not actions.
- Evaluated by eye on 4 of the 50 `gr1_object` prompts; no quantitative metric yet.
- Small training set (60 videos), one robot and similar table-top scenes.
- Objects can deform or the motion can stop before the goal.

## Roadmap

- Quantitative evaluation over all 50 prompts (FVD, instruction following).
- Compare rank 8, 16, 32 and DoRA.
- Train on more data.

## Credits and license

- Base model: NVIDIA Cosmos-Predict2.5-2B, under the
  [NVIDIA Open Model License](https://developer.download.nvidia.com/licenses/nvidia-open-model-license-agreement-june-2024.pdf).
  **Built on NVIDIA Cosmos.** See [NOTICE](NOTICE).
- Datasets: [PhysicalAI-Robotics-GR00T-GR1](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-GR00T-GR1) and
  [EVAL-175](https://huggingface.co/datasets/nvidia/EVAL-175), CC BY 4.0, NVIDIA. The demo media are generated
  from EVAL-175 first frames.
- Training recipe follows the Cosmos LoRA example in this
  [diffusers branch](https://github.com/terarachang/diffusers/tree/13cfbb039abfb4680bf1ba5269c93e1b6cab5dea/examples/cosmos)
  (Apache 2.0).
