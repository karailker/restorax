"""SR restorers must run on CUDA with the default half_precision=True."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

# catalog name -> (module under super_resolution, class, scale)
_CASES = {
    "real_esrgan": ("real_esrgan", "RealESRGANx4Restorer", 4),
    "waifu2x": ("waifu2x", "Waifu2xRestorer", 2),
    "basicvsr_pp": ("basicvsr_pp", "BasicVSRPlusPlusRestorer", 4),
    "vrt": ("vrt", "VRTRestorer", 4),
    "evtexture": ("evtexture", "EvTextureRestorer", 4),
    "mamba_ir": ("mamba_ir", "MambaIRRestorer", 4),
    "flashvsr": ("flashvsr", "FlashVSRRestorer", 4),
}


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
@pytest.mark.parametrize(
    "name", [pytest.param(n, marks=pytest.mark.requires_weights(n)) for n in _CASES]
)
def test_half_precision_on_cuda(name: str) -> None:
    from restorax.core.restorer import RestorerParams

    if name == "mamba_ir":
        # CUDA kernels without a CPU build; see the model's note in models_catalog.py
        pytest.importorskip("mamba_ssm", exc_type=ImportError)
    module, cls, scale = _CASES[name]
    restorer = getattr(
        importlib.import_module(f"restorax.restorers.super_resolution.{module}"), cls
    )()
    rng = np.random.default_rng(0)
    frames = [rng.integers(0, 255, (64, 64, 3), np.uint8) for _ in range(6)]

    restorer.load(torch.device("cuda"))
    try:
        out = restorer.process_sequence(frames, RestorerParams())  # half_precision defaults on
    finally:
        restorer.unload()

    assert out[0].shape == (64 * scale, 64 * scale, 3)


def _vhs_frames(n: int) -> list[np.ndarray]:
    """Grayscale 720x576 face with a slow pan and one moving scratch, like a PAL tape."""
    data = pytest.importorskip("skimage.data")
    color = pytest.importorskip("skimage.color")
    transform = pytest.importorskip("skimage.transform")
    gray = (color.rgb2gray(data.astronaut()) * 255).astype(np.uint8)
    frames = []
    for i in range(n):
        crop = gray[0:384, 3 * (i % 12) : 3 * (i % 12) + 480]
        frame = (transform.resize(crop, (576, 720), order=3) * 255).astype(np.uint8)
        frame[:, 80 + 25 * i : 82 + 25 * i] = 255
        frames.append(np.dstack([frame] * 3))
    return frames


def _pal_frames(n: int) -> list[np.ndarray]:
    """Panning 720x576 photo with a moving scratch.

    A real photo: its bright, moving areas give ProPainter the large masks that cost memory.
    """
    data = pytest.importorskip("skimage.data")
    transform = pytest.importorskip("skimage.transform")
    base = (transform.resize(data.astronaut(), (576, 720 + 4 * n)) * 255).astype(np.uint8)
    frames = [np.ascontiguousarray(base[:, 4 * i : 4 * i + 720]) for i in range(n)]
    for i, frame in enumerate(frames):
        frame[:, 50 + 13 * i : 53 + 13 * i] = 255
    return frames


_needs_10gb = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.mem_get_info()[1] < 9 * 2**30,
    reason="needs a CUDA GPU with about 10 GB",
)

# preset -> the weights its enabled stages load
_PRESETS = {
    "vhs_restoration": ("scratch_removal", "real_esrgan", "codeformer"),
    "classic_film": ("real_esrgan", "ddcolor", "codeformer", "rife"),
}


@pytest.mark.gpu
@_needs_10gb
@pytest.mark.parametrize(
    "preset",
    [
        pytest.param(name, marks=[pytest.mark.requires_weights(w) for w in weights])
        for name, weights in _PRESETS.items()
    ],
)
def test_preset_chunk_fits_a_10gb_gpu(preset: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """All stages stay loaded, as in a real job, while one PAL chunk runs through them."""
    from restorax.api.routers.models import _RESTORER_CLASSES
    from restorax.config import settings
    from restorax.core.pipeline import load_pipeline_from_yaml, process_rgb
    from restorax.core.registry import ModelRegistry

    monkeypatch.setattr(settings, "device", "cuda")  # the test suite defaults to cpu
    registry = ModelRegistry()
    registry.register_all(_RESTORER_CLASSES)
    root = Path(__file__).parents[2]
    pipeline = load_pipeline_from_yaml(root / "configs" / "presets" / f"{preset}.yaml", registry)
    frames = _vhs_frames(pipeline.chunk_size + pipeline.chunk_overlap)
    try:
        for stage in pipeline.stages:
            frames = process_rgb(stage.restorer, frames, stage.params)
    finally:
        registry.unload_all()

    assert frames[0].shape == (576 * 4, 720 * 4, 3)


@pytest.mark.gpu
@_needs_10gb
@pytest.mark.requires_weights("scratch_removal")
def test_scratch_removal_fits_a_pal_chunk_on_a_10gb_gpu() -> None:
    """One vhs_restoration chunk: 20 frames of 720x576. Full precision runs out of memory."""
    from restorax.core.restorer import RestorerParams
    from restorax.restorers.artifact_removal.scratch_removal import ScratchRemovalRestorer

    frames = _pal_frames(20)

    restorer = ScratchRemovalRestorer()
    restorer.load(torch.device("cuda"))
    try:
        out = restorer.process_sequence(frames, RestorerParams())
    finally:
        restorer.unload()

    assert len(out) == 20 and out[0].shape == (576, 720, 3)


@pytest.mark.gpu
@_needs_10gb
@pytest.mark.requires_weights("mamba_ir")
def test_mamba_ir_upscales_a_pal_frame_with_default_params() -> None:
    """Better than bicubic, on a frame too large to run in one piece on 10 GB."""
    pytest.importorskip("mamba_ssm", exc_type=ImportError)
    data = pytest.importorskip("skimage.data")
    transform = pytest.importorskip("skimage.transform")
    from restorax.core.restorer import RestorerParams
    from restorax.restorers.super_resolution.mamba_ir import MambaIRRestorer

    def resize(image: np.ndarray, width: int, height: int) -> np.ndarray:
        out = transform.resize(image, (height, width), order=3, anti_aliasing=True)
        return np.ascontiguousarray((out * 255).clip(0, 255).astype(np.uint8))

    def error(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))

    truth = resize(data.astronaut(), 2880, 2304)
    low = resize(truth, 720, 576)
    restorer = MambaIRRestorer()

    restorer.load(torch.device("cuda"))
    try:
        out = restorer.process_frame(low, RestorerParams())
    finally:
        restorer.unload()

    assert out.shape == truth.shape
    assert error(out, truth) < error(resize(low, 2880, 2304), truth)


@pytest.mark.gpu
@_needs_10gb
@pytest.mark.requires_weights("flashvsr")
def test_flashvsr_upscales_a_pal_clip_with_default_params() -> None:
    """Sharper than bicubic and still faithful, on frames too large to run in one piece.

    A generative model invents detail, so bicubic can score higher on PSNR.
    """
    cv2 = pytest.importorskip("cv2")
    data = pytest.importorskip("skimage.data")
    from restorax.core.restorer import RestorerParams
    from restorax.restorers.super_resolution.flashvsr import FlashVSRRestorer

    def sharpness(image: np.ndarray) -> float:
        return float(cv2.Laplacian(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())

    truth = cv2.resize(data.astronaut(), (2880, 2304), interpolation=cv2.INTER_CUBIC)
    low = cv2.resize(truth, (720, 576), interpolation=cv2.INTER_AREA)
    bicubic = cv2.resize(low, (2880, 2304), interpolation=cv2.INTER_CUBIC)
    restorer = FlashVSRRestorer()

    restorer.load(torch.device("cuda"))
    try:
        out = restorer.process_sequence([low] * 16, RestorerParams())
    finally:
        restorer.unload()

    assert len(out) == 16 and out[-1].shape == truth.shape
    mse = float(np.mean((out[-1].astype(np.float32) - truth) ** 2))
    assert 10 * np.log10(255**2 / mse) > 25.0
    assert sharpness(out[-1]) > sharpness(bicubic)
