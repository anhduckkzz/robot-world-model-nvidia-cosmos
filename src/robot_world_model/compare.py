"""Render base vs LoRA side by side for every `<name>.png` + `<name>.txt` pair in a folder.

    python -m robot_world_model.compare --data data/gr1_dataset/test --output outputs/compare
"""
import argparse
from pathlib import Path

from diffusers.utils import export_to_video
from PIL import Image

from .infer import DEFAULT_LORA, generate, load_pipeline


def side_by_side(left, right):
    frames = []
    for a, b in zip(left, right):
        canvas = Image.new("RGB", (a.width + b.width, a.height))
        canvas.paste(a, (0, 0))
        canvas.paste(b, (a.width, 0))
        frames.append(canvas)
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", default="outputs/compare")
    parser.add_argument("--lora", default=DEFAULT_LORA)
    parser.add_argument("--limit", type=int, default=0, help="0 renders every pair")
    args = parser.parse_args()

    images = sorted(p for p in Path(args.data).glob("*.png") if p.with_suffix(".txt").exists())
    images = images[: args.limit] if args.limit > 0 else images
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    pipe = load_pipeline()
    prompts = {p: p.with_suffix(".txt").read_text(encoding="utf-8").strip() for p in images}
    base = {p: generate(pipe, p, prompts[p]) for p in images}
    pipe.load_lora_weights(args.lora)
    pipe.fuse_lora(lora_scale=1.0)
    for image in images:
        frames = side_by_side(base[image], generate(pipe, image, prompts[image]))
        export_to_video(frames, str(output / f"{image.stem}.mp4"), fps=16)


if __name__ == "__main__":
    main()
