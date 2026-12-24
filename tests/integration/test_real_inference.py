"""
Tier 3: Real inference tests.

All tests are skipped automatically unless:
  - @pytest.mark.requires_weights("model"): weights dir exists
  - @pytest.mark.requires_assets: tests/assets/ has been populated

Run manually after downloading weights:
  restorax download-models --model real_esrgan
  python -m pytest tests/integration/test_real_inference.py -m requires_weights -v
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")


@pytest.mark.requires_weights("vrt")
def test_vrt_beats_bicubic_on_real_photos():
    """VRT with the official REDS weights must clearly beat bicubic upscaling.

    Frames are degraded with anti-aliased bicubic downscaling (the protocol VRT
    was trained for; naive cv2 downscaling aliases and makes any SR look bad).
    """
    cv2 = pytest.importorskip("cv2")
    skimage_data = pytest.importorskip("skimage.data")
    pil = pytest.importorskip("PIL.Image")

    from restorax.core.restorer import RestorerParams
    from restorax.restorers.super_resolution.vrt import VRTRestorer

    def psnr(a: np.ndarray, b: np.ndarray) -> float:
        mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
        return float(10 * np.log10(255**2 / mse))

    height, width = 256, 256
    image = np.ascontiguousarray(skimage_data.astronaut())
    gt = [image[100 + i : 100 + i + height, 120 + 2 * i : 120 + 2 * i + width] for i in range(6)]
    lr = [np.asarray(pil.fromarray(f).resize((width // 4, height // 4), pil.BICUBIC)) for f in gt]

    restorer = VRTRestorer()
    restorer.load(torch.device("cpu"))
    out = restorer.process_sequence(lr, RestorerParams(half_precision=False))
    restorer.unload()

    bicubic = [cv2.resize(f, (width, height), interpolation=cv2.INTER_CUBIC) for f in lr]
    gain = np.mean([psnr(o, g) - psnr(b, g) for o, b, g in zip(out, bicubic, gt, strict=True)])
    assert out[0].shape == (height, width, 3) and out[0].dtype == np.uint8
    assert gain > 1.5, f"VRT only gained {gain:.2f} dB over bicubic"


@pytest.mark.requires_weights("ddcolor")
def test_ddcolor_restores_plausible_color():
    """DDColor must add real chroma and move a gray photo closer to the color original.

    Uses the bundled scikit-image photographs (no downloads), converts them to gray and
    checks that the colorized result is more saturated than gray and has a lower error
    against the original than the gray input does.
    """
    cv2 = pytest.importorskip("cv2")
    skimage_data = pytest.importorskip("skimage.data")

    from restorax.core.restorer import RestorerParams
    from restorax.restorers.colorization.ddcolor import DDColorRestorer

    def psnr(a: np.ndarray, b: np.ndarray) -> float:
        mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
        return float(10 * np.log10(255**2 / mse))

    restorer = DDColorRestorer()
    restorer.load(torch.device("cpu"))
    try:
        gains = []
        for image in (skimage_data.astronaut(), skimage_data.coffee(), skimage_data.chelsea()):
            color = np.ascontiguousarray(image[:256, :256])
            gray = np.repeat(cv2.cvtColor(color, cv2.COLOR_RGB2GRAY)[..., None], 3, axis=-1)
            out = restorer.process_frame(gray, RestorerParams(half_precision=False))
            assert out.shape == gray.shape and out.dtype == np.uint8
            chroma = cv2.cvtColor(out, cv2.COLOR_RGB2LAB)[:, :, 1:].astype(float) - 128
            assert np.abs(chroma).mean() > 3, "output is still (almost) gray"
            gains.append(psnr(out, color) - psnr(gray, color))
        assert np.mean(gains) > 0.5, f"colorization did not approach the original: {gains}"
    finally:
        restorer.unload()


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float(10 * np.log10(255**2 / max(mse, 1e-12)))


def _pan_crops(offsets: list[int], size: int = 256) -> list[np.ndarray]:
    """Crops of one real photo, shifted right: a camera pan with a known middle frame."""
    skimage_data = pytest.importorskip("skimage.data")
    image = skimage_data.astronaut()
    return [
        np.ascontiguousarray(image[100 : 100 + size, 100 + d : 100 + d + size]) for d in offsets
    ]


@pytest.mark.requires_weights("rife")
def test_rife_middle_frame_beats_linear_blend():
    """A trained RIFE follows the motion; random weights or a blend ghost it."""
    from restorax.core.restorer import RestorerParams
    from restorax.restorers.frame_interpolation.rife import RIFERestorer

    frame0, truth, frame1 = _pan_crops([0, 8, 16])
    blend = ((frame0.astype(np.float32) + frame1) / 2).astype(np.uint8)

    restorer = RIFERestorer()
    restorer.load(torch.device("cpu"))
    out = restorer.process_sequence([frame0, frame1], RestorerParams(half_precision=False))
    restorer.unload()

    assert len(out) == 3
    gain = _psnr(out[1], truth) - _psnr(blend, truth)
    assert gain > 5, f"RIFE only gained {gain:.2f} dB over a linear blend"


@pytest.mark.requires_weights("basicvsr_pp")
def test_basicvsr_pp_beats_bicubic():
    """BasicVSR++ with the official REDS4 weights must clearly beat bicubic."""
    cv2 = pytest.importorskip("cv2")
    pil = pytest.importorskip("PIL.Image")

    from restorax.core.restorer import RestorerParams
    from restorax.restorers.super_resolution.basicvsr_pp import BasicVSRPlusPlusRestorer

    truth = _pan_crops([0, 2, 4, 6, 8])
    low = [np.asarray(pil.fromarray(f).resize((64, 64), pil.BICUBIC)) for f in truth]

    restorer = BasicVSRPlusPlusRestorer()
    restorer.load(torch.device("cpu"))
    out = restorer.process_sequence(low, RestorerParams(half_precision=False))
    restorer.unload()

    bicubic = [cv2.resize(f, (256, 256), interpolation=cv2.INTER_CUBIC) for f in low]
    gain = np.mean([_psnr(o, t) - _psnr(b, t) for o, b, t in zip(out, bicubic, truth, strict=True)])
    assert gain > 1.5, f"BasicVSR++ only gained {gain:.2f} dB over bicubic"


def _shrink(frame: np.ndarray, factor: int) -> np.ndarray:
    pil = pytest.importorskip("PIL.Image")
    size = (frame.shape[1] // factor, frame.shape[0] // factor)
    return np.asarray(pil.fromarray(frame).resize(size, pil.BICUBIC))


def _run(restorer, frames: list[np.ndarray]) -> list[np.ndarray]:
    from restorax.core.restorer import RestorerParams

    restorer.load(torch.device("cpu"))
    try:
        return restorer.process_sequence(frames, RestorerParams(half_precision=False))
    finally:
        restorer.unload()


@pytest.mark.requires_weights("real_esrgan")
def test_real_esrgan_upscales_a_photo():
    """A GAN need not beat bicubic on PSNR, but it must reproduce the picture."""
    from restorax.restorers.super_resolution.real_esrgan import RealESRGANx4Restorer

    (truth,) = _pan_crops([0])

    (out,) = _run(RealESRGANx4Restorer(), [_shrink(truth, 4)])

    assert out.shape == truth.shape
    assert _psnr(out, truth) > 20


@pytest.mark.requires_weights("waifu2x")
def test_waifu2x_upscales_a_photo():
    from restorax.restorers.super_resolution.waifu2x import Waifu2xRestorer

    (truth,) = _pan_crops([0])

    (out,) = _run(Waifu2xRestorer(), [_shrink(truth, 2)])

    assert out.shape == truth.shape
    assert _psnr(out, truth) > 25


@pytest.mark.requires_weights("evtexture")
def test_evtexture_beats_bicubic():
    cv2 = pytest.importorskip("cv2")
    from restorax.restorers.super_resolution.evtexture import EvTextureRestorer

    truth = _pan_crops([0, 2, 4, 6, 8])
    low = [_shrink(f, 4) for f in truth]

    out = _run(EvTextureRestorer(), low)

    bicubic = [cv2.resize(f, (256, 256), interpolation=cv2.INTER_CUBIC) for f in low]
    gain = np.mean([_psnr(o, t) - _psnr(b, t) for o, b, t in zip(out, bicubic, truth, strict=True)])
    assert gain > 1.5, f"EvTexture only gained {gain:.2f} dB over bicubic"


@pytest.mark.requires_weights("hdrtvdm")
def test_hdrtvdm_keeps_the_picture():
    """SDR -> HDR preview: a new tone curve, but still the same scene."""
    from restorax.restorers.hdr.hdrtvdm import HDRTVDMRestorer

    (frame,) = _pan_crops([0])

    (out,) = _run(HDRTVDMRestorer(), [frame])

    assert out.shape == frame.shape
    correlation = np.corrcoef(out.mean(axis=2).ravel(), frame.mean(axis=2).ravel())[0, 1]
    assert correlation > 0.9, f"output no longer resembles the input ({correlation:.2f})"


_FACE = (slice(40, 230), slice(150, 300))  # the face in skimage's astronaut photo


@pytest.mark.parametrize(
    ("module", "cls"),
    [
        pytest.param(
            "codeformer", "CodeFormerRestorer", marks=pytest.mark.requires_weights("codeformer")
        ),
        pytest.param("gfpgan", "GFPGANRestorer", marks=pytest.mark.requires_weights("gfpgan")),
        pytest.param(
            "codeformer_pp",
            "CodeFormerPlusPlusRestorer",
            marks=pytest.mark.requires_weights("codeformer_pp"),
        ),
        pytest.param("dicface", "DicFaceRestorer", marks=pytest.mark.requires_weights("dicface")),
    ],
)
def test_face_restorer_keeps_the_face(module: str, cls: str):
    """The restored face must change, yet stay close to the real one.

    Random or mis-fed weights paste back a grey or distorted patch, far further
    from the original than the blurry input is.
    """
    skimage_data = pytest.importorskip("skimage.data")
    pil = pytest.importorskip("PIL.Image")
    restorer_cls = getattr(
        pytest.importorskip(f"restorax.restorers.face_restoration.{module}"), cls
    )
    truth = np.ascontiguousarray(skimage_data.astronaut()[..., ::-1])  # restorers take BGR
    small = pil.fromarray(truth).resize((128, 128), pil.BICUBIC)
    blurry = np.asarray(small.resize((512, 512), pil.BICUBIC))

    out = _run(restorer_cls(), [np.ascontiguousarray(blurry)] * 5)[0]

    assert out.shape == truth.shape
    assert np.abs(out[_FACE].astype(float) - blurry[_FACE]).mean() > 1, "face left untouched"
    loss = _psnr(blurry[_FACE], truth[_FACE]) - _psnr(out[_FACE], truth[_FACE])
    assert loss < 3, f"restored face is {loss:.2f} dB further from the original than the input"


@pytest.mark.requires_weights("scratch_removal")
def test_scratch_removal_repairs_scratched_pixels():
    from restorax.restorers.artifact_removal.scratch_removal import ScratchRemovalRestorer

    truth = _pan_crops([0, 2, 4, 6, 8])
    scratched = [f.copy() for f in truth]
    for i, frame in enumerate(scratched):
        frame[:, 40 + 40 * i : 43 + 40 * i] = 255

    out = _run(ScratchRemovalRestorer(), scratched)

    for i in range(len(truth)):
        column = (slice(None), slice(40 + 40 * i, 43 + 40 * i))
        gain = _psnr(out[i][column], truth[i][column]) - _psnr(
            scratched[i][column], truth[i][column]
        )
        assert gain > 6, f"frame {i}: scratch only improved by {gain:.2f} dB"
