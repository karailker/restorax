"""
RIFE frame interpolation restorer.

Real-Time Intermediate Flow Estimation inserts synthesized frames between
existing frames to increase video frame rate (e.g. 24 → 48 fps) or
generate smooth slow-motion footage.

Model source: https://github.com/hzwer/Practical-RIFE
Paper: "Real-Time Intermediate Flow Estimation for Video Frame
        Interpolation" (ECCV 2022)
Version: RIFE v4.22 (optimised for anime and live-action)

Integration strategy (per PLAN.md):
  Vendor the `model/` directory (4 Python files) from Practical-RIFE into
  restorers/frame_interpolation/rife_arch/. This avoids a pip dependency
  on an unmaintained fork and makes the version explicit.

  Until the arch is vendored, this module uses a stub model that produces
  blended mid-frames — correct contract, lower quality.

Output note: RIFE doubles the frame count. The calling pipeline / VideoWriter
  MUST update the output fps accordingly (2× input fps). This is handled by
  PipelineRunner when it detects scale_factor == 1 AND requires_temporal == True
  on a FRAME_INTERPOLATION restorer — it passes fps_multiplier to VideoWriter.
"""

from __future__ import annotations

import hashlib
import logging
import zipfile
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from restorax.core.exceptions import RestorerLoadError
from restorax.core.restorer import (
    BaseRestorer,
    RestorerCapabilities,
    RestorerCategory,
    RestorerParams,
)
from restorax.utils.weights import download_file, load_state

logger = logging.getLogger(__name__)

# The official v4.22 release archive; the adapter extracts the checkpoint from it.
# The URL lives in the model catalog; this hash is the official Google Drive file.
_ARCHIVE = "RIFE_v4.22.zip"
_ARCHIVE_SHA256 = "466dfd5f310c5c32ed12904d0e22bfc2f793f17e41808353d4378bbe2c60cb9c"
_ARCHIVE_MEMBER = "RIFEv4.22/train_log/flownet.pkl"
_WEIGHT_FILE = "flownet.pkl"


class RIFERestorer(BaseRestorer):
    """
    2× frame rate interpolation using RIFE v4.22.

    process_sequence receives a window of N frames and returns 2N-1 frames
    (one inserted between each consecutive pair). The pipeline runner must
    double the output fps when this restorer is active.
    """

    def __init__(self) -> None:
        self._model: object | None = None
        self._device: torch.device | None = None
        self._loaded = False

    @property
    def name(self) -> str:
        return "rife_v4"

    @property
    def capabilities(self) -> RestorerCapabilities:
        return RestorerCapabilities(
            category=RestorerCategory.FRAME_INTERPOLATION,
            input_color_space="rgb",
            output_color_space="rgb",
            requires_temporal=True,  # needs frame pairs for optical flow
            temporal_scale=2,  # inserts one mid-frame per pair → 2× output fps
            min_vram_gb=2.0,
            scale_factor=1,  # spatial scale is 1×; temporal scale is 2×
            tags=["frame_interpolation", "rife", "fps_boost", "slow_motion"],
        )

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def load(self, device: torch.device) -> None:
        self._model = self._build_model(self._resolve_weight_path, device)
        self._device = device
        self._loaded = True
        logger.info("RIFE v4.22 loaded on %s", device)

    def unload(self) -> None:
        del self._model
        self._model = None
        self._loaded = False
        if self._device and self._device.type == "cuda":
            torch.cuda.empty_cache()

    # ── Inference ─────────────────────────────────────────────────────────────

    def process_frame(self, frame: np.ndarray, params: RestorerParams) -> np.ndarray:
        """Single-frame pass-through (interpolation requires pairs)."""
        return frame.copy()

    def process_sequence(
        self,
        frames: list[np.ndarray],
        params: RestorerParams,
    ) -> list[np.ndarray]:
        """
        Insert one synthesized frame between every consecutive pair.

        Input:  [f0, f1, f2, ..., fN-1]  (N frames)
        Output: [f0, mid01, f1, mid12, f2, ..., fN-2, mid(N-2)(N-1), fN-1]
                = 2N-1 frames
        """
        if len(frames) < 2:
            return frames

        result: list[np.ndarray] = [frames[0]]
        for i in range(len(frames) - 1):
            mid = self._interpolate(frames[i], frames[i + 1], params)
            result.append(mid)
            result.append(frames[i + 1])
        return result

    # ── Internal ──────────────────────────────────────────────────────────────

    def _interpolate(
        self,
        frame0: np.ndarray,
        frame1: np.ndarray,
        params: RestorerParams,
    ) -> np.ndarray:
        """Produce a single midpoint frame between frame0 and frame1."""
        assert self._model is not None and self._device is not None
        t0 = self._frame_to_tensor(frame0)
        t1 = self._frame_to_tensor(frame1)
        t0, t1, (ph, pw) = self._pad_to_multiple(t0, t1, multiple=32)
        with torch.inference_mode():
            mid_t = self._model.inference(t0, t1, timestep=0.5)  # type: ignore[attr-defined]
        if ph or pw:
            mid_t = mid_t[:, :, : mid_t.shape[2] - ph, : mid_t.shape[3] - pw]
        return self._tensor_to_frame(mid_t)

    @staticmethod
    def _pad_to_multiple(
        t0: torch.Tensor,
        t1: torch.Tensor,
        multiple: int = 32,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int]]:
        import torch.nn.functional as F

        _, _, h, w = t0.shape
        ph = (multiple - h % multiple) % multiple
        pw = (multiple - w % multiple) % multiple

        def _pad(t: torch.Tensor) -> torch.Tensor:
            # Reflect padding requires pad < dim; fall back to replicate for tiny frames.
            if pw:
                t = F.pad(t, (0, pw, 0, 0), mode="reflect" if pw < w else "replicate")
            if ph:
                t = F.pad(t, (0, 0, 0, ph), mode="reflect" if ph < h else "replicate")
            return t

        if ph or pw:
            t0, t1 = _pad(t0), _pad(t1)
        return t0, t1, (ph, pw)

    def _frame_to_tensor(self, frame: np.ndarray) -> torch.Tensor:
        assert self._device is not None
        t = torch.from_numpy(frame).float().div(255.0).permute(2, 0, 1).unsqueeze(0)
        return t.to(self._device)

    @staticmethod
    def _tensor_to_frame(tensor: torch.Tensor) -> np.ndarray:
        return (
            tensor.squeeze(0).permute(1, 2, 0).float().clamp(0, 1).mul(255.0).byte().cpu().numpy()
        )

    @staticmethod
    def _build_model(weights: Callable[[], Path], device: torch.device) -> object:
        """Build the vendored IFNet and load the v4.22 checkpoint; never run untrained."""
        try:
            from restorax.restorers.frame_interpolation.rife_arch import IFNet
        except ImportError as exc:
            raise RestorerLoadError(
                f"RIFE arch unavailable: {exc}. Ensure rife_arch is vendored."
            ) from exc

        weight_path = weights()
        model = IFNet().to(device)
        try:
            state = torch.load(weight_path, map_location="cpu", weights_only=True)
        except Exception as exc:
            raise RestorerLoadError(f"Failed to read RIFE weights {weight_path}: {exc}") from exc
        load_state(model, state, name="RIFE")
        model.eval()
        return _RIFEIFNetWrapper(model, device)

    @staticmethod
    def _resolve_weight_path() -> Path:
        """Return flownet.pkl, downloading and unpacking the release archive if needed."""
        from restorax.config import settings
        from restorax.models_catalog import CATALOG_BY_NAME

        model_dir = Path(settings.model_dir) / "rife"
        archive = model_dir / _ARCHIVE
        weight_path = model_dir / _WEIGHT_FILE
        if weight_path.exists() and not archive.exists():
            return weight_path  # placed by hand; load_state still checks it
        if not archive.exists():
            download_file(CATALOG_BY_NAME["rife"].urls[_ARCHIVE], archive, sha256=_ARCHIVE_SHA256)
        if hashlib.sha256(archive.read_bytes()).hexdigest() != _ARCHIVE_SHA256:
            raise RestorerLoadError(f"{archive} does not match the official RIFE release")
        with zipfile.ZipFile(archive) as bundle:
            weight_path.write_bytes(bundle.read(_ARCHIVE_MEMBER))
        return weight_path


class _RIFEIFNetWrapper:
    """Wraps the vendored IFNet for use in _interpolate."""

    def __init__(self, model: torch.nn.Module, device: torch.device) -> None:
        self._net = model
        self._device = device

    def inference(
        self, img0: torch.Tensor, img1: torch.Tensor, timestep: float = 0.5
    ) -> torch.Tensor:
        x = torch.cat((img0, img1), dim=1)  # (1, 6, H, W)
        _, _, merged = self._net(x, timestep, scale_list=[8, 4, 2, 1])
        mid: torch.Tensor = merged[3]
        return mid
