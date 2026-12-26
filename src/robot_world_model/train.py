"""Resumable LoRA training loop.

    python -m robot_world_model.train --data data/gr1_dataset/train --output outputs/lora
"""
import argparse
import csv
import json
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
from diffusers import Cosmos2_5_PredictBasePipeline
from diffusers.optimization import get_linear_schedule_with_warmup
from diffusers.training_utils import cast_training_params
from diffusers.utils import convert_state_dict_to_diffusers
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .config import TrainConfig
from .data import VideoDataset, pick_videos
from .flow import encode_video, flow_matching_loss

TARGET_MODULES = ["to_q", "to_k", "to_v", "to_out.0", "ff.net.0.proj", "ff.net.2"]


class _NoGeneration:
    """Placeholder for the safety checker slot: training only computes a loss and never generates."""

    def to(self, *args, **kwargs):
        return self


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def add_lora(transformer, config):
    transformer.requires_grad_(False)
    transformer.add_adapter(
        LoraConfig(
            r=config.rank,
            lora_alpha=config.rank,
            init_lora_weights=True,
            target_modules=TARGET_MODULES,
            use_dora=config.use_dora,
        )
    )
    cast_training_params(transformer, dtype=torch.float32)
    return [p for p in transformer.parameters() if p.requires_grad]


def build_optimizer(params, config):
    optimizer = torch.optim.AdamW(params, lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=config.warmup_steps,
        num_training_steps=config.scheduler_total_steps,
        f_min=config.scheduler_f_min,
        f_max=config.scheduler_f_max,
    )
    return optimizer, scheduler


def save_adapter(transformer, directory):
    state = convert_state_dict_to_diffusers(get_peft_model_state_dict(transformer))
    Cosmos2_5_PredictBasePipeline.save_lora_weights(
        save_directory=str(directory), transformer_lora_layers=state, safe_serialization=True
    )


def save_state(path, epoch, step, transformer, optimizer, scheduler):
    state = {
        "epoch": epoch,
        "step": step,
        "lora": {n: p.detach().cpu() for n, p in transformer.named_parameters() if p.requires_grad},
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "rng": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        },
    }
    temporary = Path(f"{path}.tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def load_state(path, transformer, optimizer, scheduler):
    # The file is written by save_state above; only resume from files you created yourself.
    state = torch.load(path, map_location="cpu", weights_only=False)
    params = {n: p for n, p in transformer.named_parameters() if p.requires_grad}
    if set(params) != set(state["lora"]):
        raise RuntimeError("Saved state does not match the current LoRA configuration")
    with torch.no_grad():
        for name, value in state["lora"].items():
            params[name].copy_(value)
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    rng = state["rng"]
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    if rng["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng["cuda"])
    return state["epoch"], state["step"]


def append_rows(path, rows):
    new_file = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        if new_file:
            writer.writerow(["step", "epoch", "loss", "lr"])
        writer.writerows(rows)


def train(config, data_dir, output_dir, device="cuda", pipe=None):
    """Train the adapter. `pipe` can be injected (used by the tests); otherwise it is downloaded."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "run_config.json").write_text(json.dumps(config.to_dict(), indent=2), encoding="utf-8")
    seed_everything(config.seed)
    device = torch.device(device)

    videos = pick_videos(data_dir, config.num_videos, config.seed)
    dataset = VideoDataset(
        videos, Path(data_dir) / "metas", config.num_frames, config.height, config.width
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=True, num_workers=config.num_workers)

    if pipe is None:
        pipe = Cosmos2_5_PredictBasePipeline.from_pretrained(
            config.model_id,
            revision=config.revision,
            torch_dtype=torch.bfloat16,
            safety_checker=_NoGeneration(),
        )
    transformer, vae = pipe.transformer, pipe.vae
    vae.requires_grad_(False).to(device)
    transformer.to(device)

    # Encode every prompt once, then free the text encoder to save about 15 GB of VRAM.
    pipe.text_encoder.requires_grad_(False).to(device)
    with torch.no_grad():
        prompt_cache = {
            c: pipe._get_prompt_embeds(prompt=[c], device=device).cpu()
            for c in sorted({dataset.caption(v) for v in videos})
        }
    pipe.text_encoder = None
    torch.cuda.empty_cache()

    params = add_lora(transformer, config)
    transformer.enable_gradient_checkpointing()
    transformer.train()
    optimizer, scheduler = build_optimizer(params, config)

    latents_mean = pipe.latents_mean.float().to(device)
    latents_std = pipe.latents_std.float().to(device)
    padding_mask = torch.zeros(1, 1, config.height, config.width, dtype=transformer.dtype, device=device)

    state_path = output / "training_state.pt"
    start_epoch, step = 0, 0
    if state_path.exists():
        start_epoch, step = load_state(state_path, transformer, optimizer, scheduler)
        print(f"Resumed at epoch {start_epoch}, step {step}")

    steps_per_epoch = math.ceil(len(loader) / config.accumulation_steps)
    print(f"{len(dataset)} videos, {steps_per_epoch} steps per epoch, {sum(p.numel() for p in params):,} params")

    for epoch in range(start_epoch, config.epochs):
        rows, accumulated = [], 0.0
        for index, batch in enumerate(tqdm(loader, desc=f"epoch {epoch + 1}/{config.epochs}", leave=False)):
            latents = encode_video(vae, batch["video"].to(device), latents_mean, latents_std)
            embeds = torch.cat([prompt_cache[c] for c in batch["caption"]]).to(device)
            loss = flow_matching_loss(pipe, latents, embeds, padding_mask, config)
            (loss / config.accumulation_steps).backward()
            accumulated += loss.item() / config.accumulation_steps

            if (index + 1) % config.accumulation_steps == 0 or index + 1 == len(loader):
                torch.nn.utils.clip_grad_norm_(params, config.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                rows.append([step, epoch + 1, f"{accumulated:.6f}", f"{scheduler.get_last_lr()[0]:.3e}"])
                accumulated = 0.0

        append_rows(output / "loss_log.csv", rows)
        print(f"epoch {epoch + 1}: mean loss {sum(float(r[2]) for r in rows) / len(rows):.4f}")
        if (epoch + 1) % config.save_state_every == 0 or epoch + 1 == config.epochs:
            save_state(state_path, epoch + 1, step, transformer, optimizer, scheduler)
            save_adapter(transformer, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="folder with videos/ and metas/")
    parser.add_argument("--output", default="outputs/lora")
    parser.add_argument("--config", help="JSON file overriding the defaults")
    args = parser.parse_args()
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    config = TrainConfig.load(args.config) if args.config else TrainConfig()
    train(config, args.data, args.output)


if __name__ == "__main__":
    main()
