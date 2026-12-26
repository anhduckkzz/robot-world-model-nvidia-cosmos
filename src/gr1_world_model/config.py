"""Training configuration."""
import json
from dataclasses import asdict, dataclass, fields


@dataclass
class TrainConfig:
    model_id: str = "nvidia/Cosmos-Predict2.5-2B"
    revision: str = "diffusers/base/post-trained"
    height: int = 432
    width: int = 768
    num_frames: int = 93
    num_videos: int = 60
    rank: int = 32
    use_dora: bool = False
    epochs: int = 100
    accumulation_steps: int = 1
    learning_rate: float = 2**-14.5
    weight_decay: float = 0.001
    warmup_steps: int = 652
    scheduler_total_steps: int = 100_000
    scheduler_f_max: float = 0.5
    scheduler_f_min: float = 0.2
    max_grad_norm: float = 1.0
    caption_dropout: float = 0.2
    conditioning_timestep: float = 0.0001
    sigma_shift: float = 5.0
    seed: int = 0
    num_workers: int = 2
    save_state_every: int = 2

    def validate(self):
        if (self.num_frames - 1) % 4:
            raise ValueError("num_frames must be 4k + 1 (temporal VAE compression)")
        if self.height % 16 or self.width % 16:
            raise ValueError("height and width must be multiples of 16")
        return self

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        return cls(**data).validate()

    def to_dict(self):
        return asdict(self)
