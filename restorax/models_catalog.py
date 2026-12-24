# restorax/models_catalog.py
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

Group = Literal["sr", "face", "diffusion", "extras", "audio"]

# How usable a model is today (see ``note`` on each entry for the evidence):
#   ready        produces real output with real weights
#   fallback     runs, but through a classical (non-neural) fallback
#   needs_work   public weights/code exist, but the adapter or architecture is not finished
#   gpu_only     upstream needs CUDA-only kernels or very large VRAM; not implemented here
#   unavailable  no public code or weights could be found
Status = Literal["ready", "fallback", "needs_work", "gpu_only", "unavailable"]


@dataclass
class ModelEntry:
    name: str
    group: Group
    hf_repo: str
    weight_files: list[str]
    size_mb: int
    snapshot: bool = False
    # Direct HTTPS downloads (e.g. GitHub release assets), keyed by weight file name.
    # When set, these are used instead of the Hugging Face repo.
    urls: dict[str, str] = field(default_factory=dict)
    status: Status = "ready"
    note: str = ""

    def weight_dir(self) -> Path:
        from restorax.config import settings

        return Path(settings.model_dir) / self.name

    def is_ready(self) -> bool:
        if self.snapshot:
            return self.weight_dir().exists() and any(self.weight_dir().iterdir())
        return all((self.weight_dir() / f).exists() for f in self.weight_files)


CATALOG: list[ModelEntry] = [
    ModelEntry(
        "real_esrgan",
        "sr",
        "xinntao/Real-ESRGAN",
        ["RealESRGAN_x4plus.pth"],
        64,
        urls={
            "RealESRGAN_x4plus.pth": (
                "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
            ),
        },
    ),
    ModelEntry(
        "basicvsr_pp",
        "sr",
        "openmmlab/mmediting",
        ["BasicVSR_PlusPlus_REDS4.pth"],
        28,
        urls={
            "BasicVSR_PlusPlus_REDS4.pth": (
                "https://download.openmmlab.com/mmediting/restorers/basicvsr_plusplus/"
                "basicvsr_plusplus_c64n7_8x1_600k_reds4_20210217-db622b2f.pth"
            )
        },
    ),
    ModelEntry(
        "vrt",
        "sr",
        "JingyunLiang/VRT",
        ["001_VRT_videosr_bi_REDS_6frames.pth"],
        166,
        urls={
            "001_VRT_videosr_bi_REDS_6frames.pth": (
                "https://github.com/JingyunLiang/VRT/releases/download/v0.0/"
                "001_VRT_videosr_bi_REDS_6frames.pth"
            )
        },
    ),
    ModelEntry(
        "waifu2x",
        "sr",
        "yu45020/Waifu2x",
        ["anime.7z"],
        7,
        urls={
            "anime.7z": (
                "https://raw.githubusercontent.com/yu45020/Waifu2x/master/model_check_points/Upconv_7/anime.7z"
            ),
        },
    ),
    ModelEntry(
        "mamba_ir",
        "sr",
        "cguoh/MambaIR",
        ["MambaIRv1_ckpt/MambaIR_classicSRx4.pth"],
        80,
    ),
    ModelEntry(
        "evtexture",
        "sr",
        "DachunKai/EvTexture",
        ["evtexture_x4.pth"],
        80,
        urls={
            "evtexture_x4.pth": (
                "https://github.com/DachunKai/EvTexture/releases/download/v0.0/EvTexture_REDS_BIx4.pth"
            ),
        },
    ),
    ModelEntry(
        "flashvsr",
        "sr",
        "ruchangyao/FlashVSR_plus",
        [
            "turbo/dit.safetensors",
            "turbo/lq_proj_in.safetensors",
            "TCDecoder.ckpt",
            "posi_prompt.pth",
        ],
        6700,
        urls={
            "turbo/dit.safetensors": (
                "https://huggingface.co/ruchangyao/FlashVSR_plus/resolve/"
                "1168fe35adad72cd7d4d51a0289591d6b0186f3e/turbo/dit.safetensors"
            ),
            "turbo/lq_proj_in.safetensors": (
                "https://huggingface.co/ruchangyao/FlashVSR_plus/resolve/"
                "1168fe35adad72cd7d4d51a0289591d6b0186f3e/turbo/lq_proj_in.safetensors"
            ),
            "TCDecoder.ckpt": (
                "https://huggingface.co/ruchangyao/FlashVSR_plus/resolve/"
                "1168fe35adad72cd7d4d51a0289591d6b0186f3e/TCDecoder.ckpt"
            ),
            "posi_prompt.pth": (
                "https://raw.githubusercontent.com/OpenImagingLab/FlashVSR_Plus/"
                "b515ffc6dba57fdc9ad84c66cadd87d05f27590a/prompt_tensor/posi_prompt.pth"
            ),
        },
    ),
    ModelEntry(
        "codeformer",
        "face",
        "sczhou/CodeFormer",
        ["codeformer.pth"],
        360,
        urls={
            "codeformer.pth": (
                "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth"
            ),
        },
    ),
    ModelEntry(
        "codeformer_pp",
        "face",
        "TencentARC/GFPGAN",
        ["RestoreFormer.pth"],
        277,
        urls={
            "RestoreFormer.pth": (
                "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/RestoreFormer.pth"
            )
        },
    ),
    ModelEntry(
        "gfpgan",
        "face",
        "TencentARC/GFPGAN",
        ["GFPGANv1.4.pth"],
        333,
        urls={
            "GFPGANv1.4.pth": (
                "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/GFPGANv1.4.pth"
            ),
        },
    ),
    ModelEntry(
        "dicface", "face", "fudan-generative-ai/DicFace_model", ["CodeFormer/bfr_100k.pth"], 887
    ),
    ModelEntry("ddcolor", "sr", "piddnad/ddcolor_modelscope", ["pytorch_model.bin"], 870),
    ModelEntry(
        "hdrtvdm",
        "extras",
        "AndreGuo/HDRTVDM",
        ["params.pth"],
        2,
        urls={
            "params.pth": (
                "https://raw.githubusercontent.com/AndreGuo/HDRTVDM/main/method/params.pth"
            ),
        },
    ),
    ModelEntry("gavs", "extras", "Annbless/GAVS", ["gavs.pth"], 120),
    ModelEntry("deinterlace", "extras", "tonycaisy/deinterlace-net", ["deinterlace.pth"], 30),
    ModelEntry(
        "scratch_removal",
        "extras",
        "sczhou/ProPainter",
        ["raft-things.pth", "recurrent_flow_completion.pth", "ProPainter.pth"],
        200,
        urls={
            "raft-things.pth": (
                "https://github.com/sczhou/ProPainter/releases/download/v0.1.0/raft-things.pth"
            ),
            "recurrent_flow_completion.pth": (
                "https://github.com/sczhou/ProPainter/releases/download/v0.1.0/recurrent_flow_completion.pth"
            ),
            "ProPainter.pth": (
                "https://github.com/sczhou/ProPainter/releases/download/v0.1.0/ProPainter.pth"
            ),
        },
    ),
    ModelEntry(
        "rife",
        "sr",
        "anon0077/RIFE-Models",  # byte-identical mirror of the official Google Drive release
        ["RIFE_v4.22.zip"],
        37,
        urls={
            "RIFE_v4.22.zip": (
                "https://huggingface.co/anon0077/RIFE-Models/resolve/main/RIFE_v4.22.zip"
            )
        },
    ),
    ModelEntry("seedvr", "diffusion", "IceClear/SeedVR", [], 7200, snapshot=True),
    ModelEntry("tdm", "diffusion", "ChenyangSi/TDM", [], 5000, snapshot=True),
    ModelEntry("upscale_a_video", "diffusion", "sczhou/Upscale-A-Video", [], 5000, snapshot=True),
    ModelEntry("demucs", "audio", "facebook/demucs", [], 0),
    ModelEntry("voicefixer", "audio", "haoheliu/voicefixer", [], 0),
    ModelEntry("rnnoise", "audio", "restorax/rnnoise", [], 0),
]

# Audit of every model's real status (October 2026). Entries not listed are "ready".
# Evidence is recorded in the note so the table can be re-checked later.
_STATUS: dict[str, tuple[Status, str]] = {
    "vrt": (
        "ready",
        "Official REDS 6-frame weights from the VRT GitHub release; verified on CPU "
        "(+2.8 to +5.8 dB over bicubic). Input is padded to a multiple of 32 (min 64 px).",
    ),
    "rife": (
        "ready",
        "Official Practical-RIFE v4.22 architecture (MIT) and weights; the archive hash "
        "matches the upstream Google Drive release. Covered by the real-inference test.",
    ),
    "gavs": (
        "fallback",
        "Upstream code is github.com/huawei-bayerlab/GaVS; not integrated. OpenCV optical-flow "
        "stabilization is used instead.",
    ),
    "rnnoise": ("fallback", "Classical noise gate; the RNNoise network is not bundled."),
    "basicvsr_pp": (
        "ready",
        "BasicSR architecture with the official OpenMMLab REDS4 checkpoint (28 MB). "
        "Covered by the real-inference test.",
    ),
    "ddcolor": (
        "ready",
        "Verified in CI with the official piddnad/ddcolor_modelscope weights (pytorch_model.bin, "
        "912 MB) on CPU: the result carries real chroma and is closer to the color original "
        "than the gray input. Works frame by frame, so colors can flicker between video frames.",
    ),
    "hdrtvdm": (
        "ready",
        "Arch (TriSegNet) vendored from AndreGuo/HDRTVDM (MPL 2.0) with the official "
        "params.pth. Covered by the real-inference test (output keeps the scene).",
    ),
    "dicface": (
        "ready",
        "Vendored arch with the official DicFace_model checkpoint (887 MB). Restores the "
        "largest face of each frame from a 5-frame clip. Covered by the real-inference test.",
    ),
    "deinterlace": (
        "needs_work",
        "The referenced source (tonycaisy/deinterlace-net) could not be verified. Use YADIF.",
    ),
    "mamba_ir": (
        "gpu_only",
        "Needs the mamba-ssm CUDA kernels (no CPU path). Upstream publishes wheels up to "
        "torch 2.10; newer torch means compiling them. Verified on an RTX 3080 with torch "
        "2.10, not in CI.",
    ),
    "flashvsr": (
        "gpu_only",
        "FlashVSR+ Turbo (Apache-2.0). Needs a CUDA GPU with about 10 GB; its attention "
        "kernel has no CPU path. Verified on an RTX 3080, not in CI.",
    ),
    "seedvr": (
        "gpu_only",
        "Official SeedVR/SeedVR2 weights are on Hugging Face (ByteDance-Seed, Apache-2.0 per "
        "mirrors) but need >= 24 GB VRAM; the adapter is not implemented and the repo id "
        "here is unverified.",
    ),
    "upscale_a_video": (
        "gpu_only",
        "Diffusion model under the NTU S-Lab License 1.0 (non-commercial); only an adapter "
        "shim exists, the real pipeline is not ported.",
    ),
    "codeformer_pp": (
        "ready",
        "CodeFormer++ has no public release: this runs RestoreFormer (Apache-2.0) with "
        "GFPGAN's RestoreFormer.pth. Covered by the real-inference test.",
    ),
    "tdm": (
        "unavailable",
        "No public code or weights were found for a video super-resolution model by this "
        "name; the Hugging Face id here is a placeholder.",
    ),
}

for _entry in CATALOG:
    _entry.status, _entry.note = _STATUS.get(_entry.name, ("ready", ""))

CATALOG_BY_NAME: dict[str, ModelEntry] = {m.name: m for m in CATALOG}
