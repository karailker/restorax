"""
FlashVSR+ Turbo: one-step diffusion video super-resolution, 4x.

Source: https://github.com/OpenImagingLab/FlashVSR_Plus (Apache-2.0), the successor to
FlashVSR by the same authors. The inference core is vendored in ``flashvsr_arch``.

Needs a CUDA GPU: the sparse attention kernel is written in Triton, which the CUDA builds
of torch already depend on. Nothing has to be compiled.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from restorax.core.exceptions import RestorerLoadError
from restorax.core.restorer import (
    TILE_OVERLAP_SPEC,
    TILE_SIZE_SPEC,
    BaseRestorer,
    RestorerCapabilities,
    RestorerCategory,
    RestorerParams,
)
from restorax.restorers.super_resolution.flashvsr_arch.inference.postprocessing import (
    WaveletColorCorrector,
)
from restorax.video.utils import merge_tiles

logger = logging.getLogger(__name__)

_HF = "https://huggingface.co/ruchangyao/FlashVSR_plus/resolve/1168fe35adad72cd7d4d51a0289591d6b0186f3e"
_GITHUB = "https://raw.githubusercontent.com/OpenImagingLab/FlashVSR_Plus/b515ffc6dba57fdc9ad84c66cadd87d05f27590a"
# file under <model_dir>/flashvsr -> (url, sha256)
_WEIGHTS = {
    "turbo/dit.safetensors": (
        f"{_HF}/turbo/dit.safetensors",
        "7862b92178176fa3aebc34c6c071daca6b56ab1dddb8e7ff9a01c47f5226ec8b",
    ),
    "turbo/lq_proj_in.safetensors": (
        f"{_HF}/turbo/lq_proj_in.safetensors",
        "e77b378ae12342eefbb58f924256f362a151b93ce73dd32808fcdaca9c051496",
    ),
    "TCDecoder.ckpt": (
        f"{_HF}/TCDecoder.ckpt",
        "e224bdcf2f52745cbf4d393ff5374c2ba09e90285d5d19062d2bf63b915b6161",
    ),
    # The text embedding the model was distilled with; it stands in for a prompt.
    "posi_prompt.pth": (
        f"{_GITHUB}/prompt_tensor/posi_prompt.pth",
        "4601107a11e4e11a936a6b79df579e54dbc99872132bf542151f0ffd65b4b1ef",
    ),
}

_SCALE = 4
_ALIGN = 32  # input sides; times 4 gives the multiple of 128 the model accepts
_MAX_WHOLE_PIXELS = 320 * 240
_AUTO_TILE = 256


def _tile_starts(size: int, tile: int, overlap: int) -> list[int]:
    """Tile offsets along one side. The last tile is shifted back instead of cut short."""
    if size <= tile:
        return [0]
    step = tile - overlap
    return [min(i * step, size - tile) for i in range(math.ceil((size - overlap) / step))]


class FlashVSRRestorer(BaseRestorer):
    """
    4x video super-resolution with FlashVSR+ Turbo.

    Frames above 320x240 are tiled even when ``tile_size`` is 0, to fit a 10 GB GPU.
    """

    PARAM_SCHEMA = [TILE_SIZE_SPEC, TILE_OVERLAP_SPEC]

    def __init__(self) -> None:
        self._runner: Any = None
        self._device: torch.device | None = None
        self._loaded = False

    @property
    def name(self) -> str:
        return "flashvsr_x4"

    @property
    def capabilities(self) -> RestorerCapabilities:
        return RestorerCapabilities(
            category=RestorerCategory.SUPER_RESOLUTION,
            input_color_space="rgb",
            output_color_space="rgb",
            requires_temporal=True,
            min_vram_gb=8.0,
            supports_compile=False,  # the runner is stateful and its kernel is already compiled
            scale_factor=_SCALE,
            tags=["super_resolution", "flashvsr", "diffusion", "x4"],
        )

    def load(self, device: torch.device) -> None:
        self._runner = self._build_runner(device)
        self._device = device
        self._loaded = True
        logger.info("FlashVSR+ loaded on %s", device)

    def unload(self) -> None:
        self._runner = None
        self._loaded = False
        if self._device and self._device.type == "cuda":
            torch.cuda.empty_cache()

    def process_frame(self, frame: np.ndarray, params: RestorerParams) -> np.ndarray:
        return self.process_sequence([frame], params)[0]

    def process_sequence(
        self, frames: list[np.ndarray], params: RestorerParams
    ) -> list[np.ndarray]:
        assert self._runner is not None and self._device is not None
        if not frames:
            return []
        height, width = frames[0].shape[:2]
        tile = params.tile_size
        if not tile and height * width > _MAX_WHOLE_PIXELS:
            tile = _AUTO_TILE
        if not tile:
            return self._process_clip(frames)

        patches: list[list[tuple[np.ndarray, tuple[int, int, int, int]]]] = [[] for _ in frames]
        for y in _tile_starts(height, tile, params.tile_overlap):
            for x in _tile_starts(width, tile, params.tile_overlap):
                crops = [f[y : y + tile, x : x + tile] for f in frames]
                box = (y, y + crops[0].shape[0], x, x + crops[0].shape[1])
                for per_frame, out in zip(patches, self._process_clip(crops), strict=True):
                    per_frame.append((out, box))
        return [merge_tiles(p, height * _SCALE, width * _SCALE, scale=_SCALE) for p in patches]

    def _process_clip(self, frames: list[np.ndarray]) -> list[np.ndarray]:
        assert self._runner is not None and self._device is not None
        count = len(frames)
        height, width = frames[0].shape[:2]
        # The model takes 4n+1 frames and sides divisible by 128 after upscaling:
        # repeat the last frame and the edge pixels, then cut both off again.
        padded = list(frames) + [frames[-1]] * ((1 - count) % 4)
        video = torch.from_numpy(np.stack(padded)).to(self._device).permute(0, 3, 1, 2).float()
        video = video / 127.5 - 1.0
        pad = (0, -width % _ALIGN, 0, -height % _ALIGN)
        video = F.pad(video, pad, mode="replicate")
        video = F.interpolate(video, scale_factor=_SCALE, mode="bicubic", align_corners=False)
        video = video.clamp(-1, 1).permute(1, 0, 2, 3).unsqueeze(0)  # 1 C F H W
        out = self._runner.run(video, None).video
        # Upstream's pipeline, not its runner, does this when decoding in one pass: take the
        # low frequencies (colour, brightness) from the input.
        out = WaveletColorCorrector()(out, video[:, :, : out.shape[2]].to(out.device, out.dtype))
        out = out[0, :, :count, : height * _SCALE, : width * _SCALE]
        out = out.float().add(1.0).mul(127.5).round().clamp(0, 255).byte()
        return list(out.permute(1, 2, 3, 0).cpu().numpy())

    @staticmethod
    def _build_runner(device: torch.device) -> Any:
        if device.type != "cuda":
            raise RestorerLoadError("FlashVSR+ needs a CUDA GPU; it has no CPU kernel.")
        try:
            import triton  # noqa: F401
            from safetensors import safe_open
        except ImportError as exc:
            raise RestorerLoadError(f"FlashVSR+ unavailable: {exc}") from exc

        from restorax.config import settings
        from restorax.restorers.super_resolution.flashvsr_arch.inference import config as cfg
        from restorax.restorers.super_resolution.flashvsr_arch.inference.decoders.factory import (
            build_decoder,
        )
        from restorax.restorers.super_resolution.flashvsr_arch.inference.decoders.tiny_model import (
            build_tcdecoder,
        )
        from restorax.restorers.super_resolution.flashvsr_arch.inference.loading import (
            FlowMatchInferenceScheduler,
            ModelBundle,
        )
        from restorax.restorers.super_resolution.flashvsr_arch.inference.runners.stream import (
            StreamRunner,
        )
        from restorax.restorers.super_resolution.flashvsr_arch.network import (
            BlockReplacementConfig,
            FlashVSRModelConfig,
            LQProjectionConfig,
            build_model,
        )
        from restorax.utils.weights import download_file, load_state

        root = Path(settings.model_dir) / "flashvsr"
        for name, (url, sha256) in _WEIGHTS.items():
            if not (root / name).exists():
                download_file(url, root / name, sha256=sha256)

        decoding = cfg.DecoderConfig(tiny_decoder_parallel_mode="serial")
        # Upstream's "turbo" preset. Decoding once at the end (decode_every="auto") leaves
        # the model on the GPU; segmented decoding copies it to host memory between segments.
        config = cfg.InferenceConfig(
            is_causal=True,
            block_size=2,
            is_sparse=True,
            sparse_topk_ratio=2.5,
            sparse_local_range=11,
            sparse_window_size=(2, 8, 8),
            is_hybrid_sliding=True,
            attn_kernel="triton_block_sparse",
            replacement_layers=cfg.HYBRID_B25_REPLACEMENT_LAYERS,
            sliding_local_range=3,
            sliding_spatial_mode="local",
            sliding_temporal_block_size=2,
            sliding_temporal_mode="short_causal",
            sliding_cache_temporal_windows=1,
            stream_cache_offload_mode="never",  # offloading costs host memory we rather keep
            decoder=decoding,
            color_correction=cfg.ColorCorrectionConfig(enabled=True),  # applied in _process_clip
            sigma_shift=5.0,
            seed=1,
            dtype="bf16",
            device=str(device),
        )
        config.validate()
        try:
            # Build without allocating, then take each tensor straight to the GPU: building
            # on the CPU first needs about 10 GB of host memory.
            with torch.device("meta"):
                model = build_model(
                    FlashVSRModelConfig(
                        attention=config.attention_config(),
                        lq_projection=LQProjectionConfig(
                            enabled=True, num_injection_layers=config.lq_projection_layers
                        ),
                        replacement=BlockReplacementConfig(layers=config.replacement_layers),
                    )
                )
            state = {}
            for name, prefix in (
                ("turbo/dit.safetensors", ""),
                ("turbo/lq_proj_in.safetensors", "LQ_proj_in."),
            ):
                with safe_open(root / name, framework="pt") as weights:
                    for key in weights.keys():  # noqa: SIM118 - not iterable
                        state[prefix + key] = weights.get_tensor(key).to(device, torch.bfloat16)
            load_state(model, state, name="FlashVSR+", assign=True)
            model.eval()

            decoder = build_tcdecoder(
                new_channels=list(decoding.tiny_channels),
                device="cpu",
                dtype=torch.bfloat16,
                new_latent_channels=decoding.tiny_latent_channels,
            )
            tiny = torch.load(root / "TCDecoder.ckpt", map_location="cpu", weights_only=True)
            load_state(decoder, tiny, name="FlashVSR+ decoder")
            decoder.to(device).eval()
            context = torch.load(root / "posi_prompt.pth", map_location="cpu", weights_only=True)
        except RestorerLoadError:
            raise
        except Exception as exc:
            raise RestorerLoadError(f"FlashVSR+ failed to load: {exc}") from exc

        if context.ndim == 3 and context.shape[0] == 1:
            context = context[0]
        bundle = ModelBundle(
            model,
            build_decoder(decoding, decoder),
            FlowMatchInferenceScheduler(shift=config.sigma_shift),
            context,
        )
        return StreamRunner(config, bundle)
