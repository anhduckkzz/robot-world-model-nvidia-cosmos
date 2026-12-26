"""GR1 video dataset: `<root>/videos/*.mp4` with one prompt per video in `<root>/metas/*.txt`."""
import random
from pathlib import Path

import numpy as np
from diffusers.utils import load_video
from diffusers.video_processor import VideoProcessor
from torch.utils.data import Dataset


def pick_videos(root, count, seed=0):
    """Return a reproducible subset of the videos that have a prompt (all of them if count <= 0)."""
    root = Path(root)
    names = sorted(p.name for p in (root / "videos").glob("*.mp4"))
    names = [n for n in names if (root / "metas" / f"{Path(n).stem}.txt").exists()]
    if count > 0:
        if count > len(names):
            raise ValueError(f"Only {len(names)} videos have a prompt, {count} requested")
        names = sorted(random.Random(seed).sample(names, count))
    return [root / "videos" / n for n in names]


class VideoDataset(Dataset):
    """Yields a random window of `num_frames` consecutive frames and the matching prompt."""

    def __init__(self, video_paths, meta_dir, num_frames, height, width):
        self.video_paths = [Path(p) for p in video_paths]
        self.meta_dir = Path(meta_dir)
        self.num_frames, self.height, self.width = num_frames, height, width
        self.processor = VideoProcessor(vae_scale_factor=8, resample="bilinear")

    def caption(self, path):
        return (self.meta_dir / f"{Path(path).stem}.txt").read_text(encoding="utf-8").strip()

    def __len__(self):
        return len(self.video_paths)

    def __getitem__(self, index):
        path = self.video_paths[index]
        frames = load_video(str(path))
        if len(frames) < self.num_frames:
            raise ValueError(f"{path} has {len(frames)} frames, {self.num_frames} needed")
        start = np.random.randint(0, len(frames) - self.num_frames + 1)
        video = self.processor.preprocess_video(
            frames[start : start + self.num_frames], height=self.height, width=self.width
        )
        return {"video": video.squeeze(0), "caption": self.caption(path)}
