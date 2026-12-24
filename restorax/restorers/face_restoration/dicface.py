"""
DicFace — temporally-coherent video face restoration.

DicFace reformulates CodeFormer's discrete codebook lookup as Dirichlet-
distributed continuous variables and adds a temporal transformer over a
window of frames, giving smoother identity/detail consistency across a
video than single-frame blind face restorers (CodeFormer/GFPGAN).

Model source: https://github.com/fudan-generative-vision/DicFace
Paper: "DicFace: Dirichlet-Constrained Variational Codebook Learning for
        Temporally Coherent Video Face Restoration" (ICCV 2025)

Weight: downloaded from HuggingFace Hub (fudan-generative-ai/DicFace_model)
on first use — the "bfr_100k.pth" blind-face-restoration checkpoint.
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
import torch

from restorax.core.exceptions import RestorerLoadError
from restorax.core.restorer import (
    BaseRestorer,
    ParamSpec,
    RestorerCapabilities,
    RestorerCategory,
    RestorerParams,
)
from restorax.utils.weights import load_state

logger = logging.getLogger(__name__)

_HF_REPO = "fudan-generative-ai/DicFace_model"
_HF_WEIGHT_PATH = "CodeFormer/bfr_100k.pth"
_DEFAULT_FIDELITY = 0.5

# Checkpoint was trained with this fixed temporal window; the arch's
# position_emb_temporal parameter shape must match it exactly.
_FRAME_LENGTH = 5


class DicFaceRestorer(BaseRestorer):
    """
    Temporally-coherent blind face restoration (DicFace, ICCV 2025).

    Processes faces in non-overlapping windows of _FRAME_LENGTH frames so the
    codebook-lookup transformer has temporal context, reducing flicker versus
    CodeFormer/GFPGAN on video. Ideal for portrait videos and close-up
    interview footage.

    extra params:
      fidelity: float 0.0–1.0 (0=max enhancement, 1=max fidelity)
    """

    PARAM_SCHEMA = [
        ParamSpec(
            "fidelity",
            "float",
            _DEFAULT_FIDELITY,
            "Fidelity",
            minimum=0.0,
            maximum=1.0,
            step=0.05,
            help="0 = best quality, 1 = best identity preservation",
        ),
    ]

    def __init__(self) -> None:
        self._net: object | None = None
        self._face_helper: object | None = None
        self._device: torch.device | None = None
        self._loaded = False

    @property
    def name(self) -> str:
        return "dicface"

    @property
    def capabilities(self) -> RestorerCapabilities:
        return RestorerCapabilities(
            category=RestorerCategory.FACE_RESTORATION,
            input_color_space="bgr",
            output_color_space="bgr",
            requires_temporal=True,
            min_vram_gb=4.0,
            scale_factor=1,
            tags=["face_restoration", "dicface", "dictionary", "identity", "temporal", "iccv2025"],
        )

    def load(self, device: torch.device) -> None:
        try:
            from restorax.restorers.face_restoration.dicface_arch import (
                TemporalCodeFormerDirDistMultiScale,
            )
        except ImportError as exc:
            raise RestorerLoadError(
                "DicFace architecture module is required. "
                "Install with: pip install restorax[dicface]"
            ) from exc

        try:
            from facexlib.utils.face_restoration_helper import FaceRestoreHelper
        except ImportError as exc:
            raise RestorerLoadError(
                "facexlib is required for DicFace. Install with: pip install facexlib"
            ) from exc

        from restorax.config import settings

        weight_dir = Path(settings.model_dir) / "dicface"
        weight_path = weight_dir / _HF_WEIGHT_PATH
        if not weight_path.exists():
            try:
                from huggingface_hub import hf_hub_download

                weight_path.parent.mkdir(parents=True, exist_ok=True)
                hf_hub_download(
                    repo_id=_HF_REPO, filename=_HF_WEIGHT_PATH, local_dir=str(weight_dir)
                )
            except Exception as exc:
                raise RestorerLoadError(
                    f"Failed to download DicFace weights from {_HF_REPO}: {exc}"
                ) from exc

        try:
            net = TemporalCodeFormerDirDistMultiScale(
                dim_embed=512,
                n_head=8,
                n_layers=9,
                codebook_size=1024,
                connect_list=["32", "64", "128", "256"],
                frame_length=_FRAME_LENGTH,
            ).to(device)
            ckpt = torch.load(weight_path, map_location="cpu", weights_only=True)
            load_state(net, ckpt.get("params_ema", ckpt), name="DicFace")
            net.eval()
        except Exception as exc:
            raise RestorerLoadError(f"Failed to load DicFace checkpoint: {exc}") from exc

        face_helper = FaceRestoreHelper(
            upscale_factor=1,
            face_size=512,
            crop_ratio=(1, 1),
            det_model="retinaface_resnet50",
            save_ext="png",
            use_parse=True,
            device=device,
        )

        self._net = net
        self._face_helper = face_helper
        self._device = device
        self._loaded = True
        logger.info("DicFace loaded on %s", device)

    def unload(self) -> None:
        del self._net
        self._net = None
        self._face_helper = None
        self._loaded = False
        if self._device and self._device.type == "cuda":
            torch.cuda.empty_cache()

    def process_frame(self, frame: np.ndarray, params: RestorerParams) -> np.ndarray:
        return self.process_sequence([frame], params)[0]

    def process_sequence(
        self, frames: list[np.ndarray], params: RestorerParams
    ) -> list[np.ndarray]:
        """Restore the largest face of each frame using its neighbouring frames.

        ponytail: largest face only; several faces would need tracking across frames.
        """
        assert self._device is not None
        fidelity = float(params.extra.get("fidelity", _DEFAULT_FIDELITY))
        crops = {i: c for i, f in enumerate(frames) if (c := self._align(f)) is not None}
        found = list(crops)
        results = list(frames)
        if not found:
            return results

        faces = torch.stack([self._face_to_tensor(crops[i]) for i in found]).to(self._device)
        half = _FRAME_LENGTH // 2
        for pos, i in enumerate(found):
            # repeat the first/last face at the ends of the window
            window = [min(max(pos + k, 0), len(found) - 1) for k in range(-half, half + 1)]
            with torch.inference_mode():
                assert self._net is not None
                out = self._net(faces[window], w=fidelity)[0]  # type: ignore[operator]
            results[i] = self._paste(frames[i], out[half])
        return results

    def _align(self, frame: np.ndarray) -> np.ndarray | None:
        """512x512 aligned crop of the largest face, leaving the helper ready to paste."""
        helper = self._face_helper
        helper.clean_all()  # type: ignore[union-attr,attr-defined]
        helper.read_image(frame)  # type: ignore[union-attr,attr-defined]
        helper.get_face_landmarks_5(only_keep_largest=True, resize=640, eye_dist_threshold=5)  # type: ignore[union-attr,attr-defined]
        helper.align_warp_face()  # type: ignore[union-attr,attr-defined]
        crop: np.ndarray | None = next(iter(helper.cropped_faces), None)  # type: ignore[union-attr,attr-defined]
        return crop

    @staticmethod
    def _face_to_tensor(face_bgr: np.ndarray) -> torch.Tensor:
        rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        return torch.from_numpy(rgb).float().div(127.5).sub(1.0).permute(2, 0, 1)

    def _paste(self, frame: np.ndarray, face: torch.Tensor) -> np.ndarray:
        rgb = face.permute(1, 2, 0).float().add(1.0).clamp(0, 2).mul(127.5).byte().cpu().numpy()
        helper = self._face_helper
        self._align(frame)  # restores this frame's affine matrices
        helper.add_restored_face(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))  # type: ignore[union-attr,attr-defined]
        helper.get_inverse_affine(None)  # type: ignore[union-attr,attr-defined]
        result: np.ndarray = helper.paste_faces_to_input_image()  # type: ignore[union-attr,attr-defined]
        return result
