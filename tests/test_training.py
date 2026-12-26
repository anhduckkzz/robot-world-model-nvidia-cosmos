"""End to end on CPU with a tiny randomly initialised Cosmos model: train, save, resume."""
import imageio
import numpy as np
import torch
from diffusers import (
    AutoencoderKLWan,
    Cosmos2_5_PredictBasePipeline,
    CosmosTransformer3DModel,
    UniPCMultistepScheduler,
)

from robot_world_model.config import TrainConfig
from robot_world_model.train import train


class TinyPipe:
    """The parts of Cosmos2_5_PredictBasePipeline that training uses."""

    create_condition_mask = Cosmos2_5_PredictBasePipeline.create_condition_mask

    def __init__(self):
        torch.manual_seed(0)
        self.transformer = CosmosTransformer3DModel(
            in_channels=17, out_channels=16, num_attention_heads=2, attention_head_dim=16, num_layers=2,
            mlp_ratio=2, text_embed_dim=32, adaln_lora_dim=4, max_size=(4, 32, 32), patch_size=(1, 2, 2),
            rope_scale=(2.0, 1.0, 1.0), concat_padding_mask=True, extra_pos_embed_type="learnable",
        )
        self.vae = AutoencoderKLWan(
            base_dim=3, z_dim=16, dim_mult=[1, 1, 1, 1], num_res_blocks=1,
            temperal_downsample=[False, True, True],
        )
        self.scheduler = UniPCMultistepScheduler()
        self.text_encoder = torch.nn.Linear(1, 1)
        self.latents_mean = torch.zeros(1, 16, 1, 1, 1)
        self.latents_std = torch.ones(1, 16, 1, 1, 1)

    def _get_prompt_embeds(self, prompt, device):
        return torch.ones(len(prompt), 8, 32, device=device)


def test_train_and_resume(tmp_path):
    data = tmp_path / "data"
    (data / "videos").mkdir(parents=True)
    (data / "metas").mkdir()
    rng = np.random.default_rng(0)
    for i in range(2):
        frames = rng.integers(0, 255, (9, 64, 64, 3), dtype=np.uint8)
        imageio.mimwrite(data / "videos" / f"{i}.mp4", frames, fps=8)
        (data / "metas" / f"{i}.txt").write_text("pick up the pepper")

    config = TrainConfig(
        height=64, width=64, num_frames=5, num_videos=2, rank=2, epochs=1,
        warmup_steps=1, num_workers=0, save_state_every=1,
    )
    output = tmp_path / "out"
    train(config, data, output, device="cpu", pipe=TinyPipe())
    assert (output / "pytorch_lora_weights.safetensors").exists()

    config.epochs = 2
    train(config, data, output, device="cpu", pipe=TinyPipe())
    rows = (output / "loss_log.csv").read_text().splitlines()
    assert [r.split(",")[0] for r in rows[1:]] == ["1", "2", "3", "4"]
