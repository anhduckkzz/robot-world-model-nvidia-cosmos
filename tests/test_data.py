import pytest

from robot_world_model.config import TrainConfig
from robot_world_model.data import pick_videos


def make_dataset(root, count):
    (root / "videos").mkdir()
    (root / "metas").mkdir()
    for i in range(count):
        (root / "videos" / f"{i}.mp4").touch()
        (root / "metas" / f"{i}.txt").write_text(f"prompt {i}")


def test_pick_videos_is_reproducible(tmp_path):
    make_dataset(tmp_path, 10)
    assert pick_videos(tmp_path, 4, seed=0) == pick_videos(tmp_path, 4, seed=0)
    assert len(pick_videos(tmp_path, 0)) == 10


def test_pick_videos_rejects_too_many(tmp_path):
    make_dataset(tmp_path, 2)
    with pytest.raises(ValueError):
        pick_videos(tmp_path, 3)


def test_config_rejects_bad_frame_count():
    with pytest.raises(ValueError):
        TrainConfig(num_frames=92).validate()


def test_shipped_config_matches_defaults():
    assert TrainConfig.load("configs/lora_rank32.json") == TrainConfig()
