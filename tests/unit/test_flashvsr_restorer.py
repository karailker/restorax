"""Unit tests for FlashVSRRestorer."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from restorax.core.exceptions import RestorerLoadError
from restorax.core.restorer import RestorerCategory, RestorerParams
from restorax.restorers.super_resolution.flashvsr import FlashVSRRestorer

torch = pytest.importorskip("torch")


class TestFlashVSRRestorerMeta:
    def test_name(self):
        assert FlashVSRRestorer().name == "flashvsr_x4"

    def test_capabilities_scale_factor(self):
        assert FlashVSRRestorer().capabilities.scale_factor == 4

    def test_capabilities_requires_temporal(self):
        assert FlashVSRRestorer().capabilities.requires_temporal is True

    def test_capabilities_category(self):
        assert FlashVSRRestorer().capabilities.category == RestorerCategory.SUPER_RESOLUTION


def test_load_without_a_gpu_says_so() -> None:
    with pytest.raises(RestorerLoadError, match="CUDA"):
        FlashVSRRestorer().load(torch.device("cpu"))


class _Runner:
    """Stands in for the diffusion runner: returns its (already 4x) input."""

    def __init__(self) -> None:
        self.seen: list[tuple[int, int, int]] = []  # frames, height, width

    def run(self, video, context):
        self.seen.append(tuple(video.shape[-3:]))
        return SimpleNamespace(video=video)


def _restorer() -> tuple[FlashVSRRestorer, _Runner]:
    restorer, runner = FlashVSRRestorer(), _Runner()
    restorer._runner, restorer._device = runner, torch.device("cpu")
    return restorer, runner


@pytest.mark.parametrize(("frames", "height", "width"), [(16, 120, 200), (1, 64, 64), (9, 33, 47)])
def test_any_clip_comes_back_at_4x_with_the_same_frame_count(frames, height, width) -> None:
    restorer, runner = _restorer()
    clip = [np.full((height, width, 3), 40 + i, np.uint8) for i in range(frames)]

    out = restorer.process_sequence(clip, RestorerParams())

    assert [o.shape for o in out] == [(height * 4, width * 4, 3)] * frames
    assert [int(o.mean().round()) for o in out] == [40 + i for i in range(frames)]
    # What the model accepts: 4n+1 frames, sides divisible by 128
    for seen_frames, seen_height, seen_width in runner.seen:
        assert seen_frames % 4 == 1
        assert seen_height % 128 == 0 and seen_width % 128 == 0


def test_colour_cast_from_the_model_is_corrected_back_to_the_input() -> None:
    restorer, runner = _restorer()
    runner.run = lambda video, context: SimpleNamespace(video=video + 0.2)  # 0.2 = 25 levels
    clip = [np.full((64, 64, 3), 100, np.uint8) for _ in range(5)]

    out = restorer.process_sequence(clip, RestorerParams())

    assert abs(int(out[0].mean().round()) - 100) <= 1


def test_large_frames_are_tiled() -> None:
    restorer, runner = _restorer()
    clip = [np.full((576, 720, 3), 90, np.uint8) for _ in range(2)]

    out = restorer.process_sequence(clip, RestorerParams())

    assert [o.shape for o in out] == [(2304, 2880, 3)] * 2
    # merge_tiles truncates, so a blended 90 may come back as 89
    assert 89 <= out[0].min() <= out[0].max() <= 90
    assert max(max(h, w) for _, h, w in runner.seen) == 1024
    assert len(runner.seen) > 1


def test_catalog_downloads_the_files_the_adapter_loads() -> None:
    from restorax.models_catalog import CATALOG_BY_NAME
    from restorax.restorers.super_resolution import flashvsr

    entry = CATALOG_BY_NAME["flashvsr"]

    assert entry.urls == {name: url for name, (url, _) in flashvsr._WEIGHTS.items()}
    assert entry.weight_files == list(flashvsr._WEIGHTS)
    assert all(url.startswith("https://") for url in entry.urls.values())
    # pinned to a commit, not to a branch that can move
    assert not any("/main/" in url for url in entry.urls.values())
