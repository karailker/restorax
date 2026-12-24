"""SR restorers must run on CUDA with the default half_precision=True."""

from __future__ import annotations

import importlib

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
}


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
@pytest.mark.parametrize(
    "name", [pytest.param(n, marks=pytest.mark.requires_weights(n)) for n in _CASES]
)
def test_half_precision_on_cuda(name: str) -> None:
    from restorax.core.restorer import RestorerParams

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
