"""Generate a video from a first frame and an instruction.

    python -m robot_world_model.infer --image frame.png --prompt "Use the right hand to ..." --out out.mp4

The pipeline keeps the official Cosmos guardrail (pip install -e ".[inference]").
"""
import argparse

import torch
from diffusers import Cosmos2_5_PredictBasePipeline
from diffusers.utils import export_to_video, load_image

from .config import TrainConfig

DEFAULT_LORA = "anhduck/cosmos-predict2.5-2b-gr1-lora"


def load_pipeline(lora=None):
    config = TrainConfig()
    pipe = Cosmos2_5_PredictBasePipeline.from_pretrained(
        config.model_id, revision=config.revision, device_map="cuda", torch_dtype=torch.bfloat16
    )
    if lora:
        pipe.load_lora_weights(lora)
        pipe.fuse_lora(lora_scale=1.0)
    return pipe


def generate(pipe, image_path, prompt, seed=0, steps=36):
    config = TrainConfig()
    return pipe(
        image=load_image(str(image_path)),
        prompt=prompt,
        negative_prompt=None,
        num_frames=config.num_frames,
        num_inference_steps=steps,
        height=config.height,
        width=config.width,
        generator=torch.Generator(device="cuda").manual_seed(seed),
    ).frames[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--out", default="out.mp4")
    parser.add_argument("--lora", default=DEFAULT_LORA, help="Hub repo or folder; empty for the base model")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    export_to_video(generate(load_pipeline(args.lora), args.image, args.prompt, args.seed), args.out, fps=16)


if __name__ == "__main__":
    main()
