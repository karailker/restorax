# Sample Restorations

Drag any slider handle to reveal **Before ↔ After**. All samples run on real CC-BY Blender Foundation media.

<style>
.compare-wrap {
  position: relative; overflow: hidden; cursor: ew-resize;
  user-select: none; border-radius: 6px; max-width: 100%; margin: 1rem 0;
}
.compare-wrap img { display: block; width: 100%; height: auto; }
.compare-after { position: absolute; top: 0; left: 0; width: 50%; overflow: hidden; }
.compare-after img { width: 200%; }
.compare-handle {
  position: absolute; top: 0; bottom: 0; left: 50%; width: 3px;
  background: #fff; transform: translateX(-50%); pointer-events: none;
}
.compare-handle::before {
  content: "◀ ▶"; position: absolute; top: 50%; left: 50%;
  transform: translate(-50%,-50%); background: #fff; color: #222;
  font-size: 11px; padding: 4px 6px; border-radius: 4px; white-space: nowrap;
}
.compare-label {
  position: absolute; bottom: 8px; font-size: 11px; font-weight: 600;
  background: rgba(0,0,0,.6); color: #fff; padding: 2px 8px; border-radius: 3px;
}
.label-before { left: 8px; }
.label-after  { right: 8px; }
table.status-table td:nth-child(3) { font-family: monospace; font-size: 0.85em; }
.badge-real   { color: #2da44e; font-weight: 700; }
.badge-failed { color: #cf222e; }
.badge-stub   { color: #9a6700; }
</style>

<script>
document.addEventListener('DOMContentLoaded', () => {
  document.querySelectorAll('.compare-wrap').forEach(wrap => {
    const after = wrap.querySelector('.compare-after');
    const handle = wrap.querySelector('.compare-handle');
    let drag = false;
    const set = x => {
      const r = wrap.getBoundingClientRect();
      const p = Math.min(100, Math.max(0, (x - r.left) / r.width * 100));
      after.style.width = p + '%'; handle.style.left = p + '%';
    };
    wrap.addEventListener('mousedown', e => { drag = true; set(e.clientX); });
    wrap.addEventListener('touchstart', e => { drag = true; set(e.touches[0].clientX); }, {passive:true});
    document.addEventListener('mousemove',  e => drag && set(e.clientX));
    document.addEventListener('touchmove',  e => drag && set(e.touches[0].clientX), {passive:true});
    document.addEventListener('mouseup',   () => drag = false);
    document.addEventListener('touchend',  () => drag = false);
  });
});
</script>

---

## Status Overview — All 25 Models

| # | Model | Status | Notes |
|---|-------|--------|-------|
| 1 | RealESRGAN x4plus | ✅ real | Weights: `models/real_esrgan/` |
| 2 | BasicVSR++ | ✅ real | BasicSR architecture with the official OpenMMLab REDS4 checkpoint (28 MB); beats bicubic in the real-weight test |
| 3 | Upscale-A-Video | ❌ GPU only | Diffusion model (NTU S-Lab License 1.0, non-commercial); only an adapter shim exists, the real pipeline is not ported |
| 4 | VRT | ✅ real | Arch vendored (CC BY-NC 4.0); official `001_VRT_videosr_bi_REDS_6frames.pth` (166 MB) downloads from the project's GitHub release; verified on CPU, +2.8 to +5.8 dB over bicubic |
| 5 | MambaIR | ⚙️ GPU only, extra install | Official classic ×4 checkpoint (83 MB, Apache-2.0); about 8 s per 720×576 frame on an RTX 3080. [Setup](#mambair-setup). Not covered by CI |
| 6 | TDM | ❌ unavailable | No public code or weights found for a video-SR model by this name |
| 7 | SeedVR | ❌ GPU only | Official SeedVR/SeedVR2 weights exist on Hugging Face but need >= 24 GB VRAM; adapter not implemented |
| 8 | Waifu2x | ✅ real | Arch vendored (`UpConv_7`, GPLv3, yu45020/Waifu2x); weights downloaded+extracted from upstream 7z via `py7zr` (`restorax[waifu2x]`) |
| 9 | FlashVSR | ⚙️ GPU only | [FlashVSR+](https://github.com/OpenImagingLab/FlashVSR_Plus) Turbo (Apache-2.0), one-step diffusion, 6.6 GB download. About 5 s per 720×576 frame and 6.4 GB of GPU memory on an RTX 3080. It invents detail, so judge it by eye rather than by PSNR, and do not expect small text to survive. Not covered by CI |
| 10 | EvTexture | ✅ real | Arch vendored (Apache-2.0, DachunKai/EvTexture); weights from GitHub releases (`EvTexture_REDS_BIx4.pth`), HF repo was dead |
| 11 | CodeFormer | ✅ real | Arch vendored from sczhou/CodeFormer; weights auto-downloaded |
| 12 | CodeFormer++ | ✅ real | No official CodeFormer++ release; runs the vendored RestoreFormer arch (Apache-2.0) with GFPGAN's `RestoreFormer.pth` (277 MB) as a substitute |
| 13 | GFPGAN | ✅ real | Official `GFPGANv1.4.pth` from the TencentARC/GFPGAN GitHub release |
| 14 | DicFace | ✅ real | Arch vendored (NTU S-Lab 1.0 NC); official weights at `fudan-generative-ai/DicFace_model` (887 MB); restores the largest face of each frame from a 5-frame clip |
| 15 | DDColor | ✅ real | Architecture vendored (Apache-2.0, piddnad/DDColor); official `piddnad/ddcolor_modelscope` weights (`pytorch_model.bin`, 912 MB) verified in CI on CPU; frame-by-frame, colors can flicker in video |
| 16 | RIFE | ✅ real | Official Practical-RIFE v4.22 architecture and weights (MIT, 37 MB archive, hash-checked); middle frame 48 dB vs 17 dB for a plain blend |
| 17 | Scratch Removal | ✅ real | Arch vendored (S-Lab 1.0 NC, sczhou/ProPainter); weights from GitHub releases v0.1.0 (HF repo_type was wrong — `space`, not `model`) |
| 18 | HDRTVDM | ✅ real | Arch (TriSegNet) vendored (MPL 2.0, AndreGuo/HDRTVDM); official `params.pth` (2 MB) from GitHub |
| 19 | Video Stabilization | ⚠️ fallback | OpenCV optical-flow stabilization (classical) |
| 20 | GaVS | ⚠️ fallback | Upstream: huawei-bayerlab/GaVS, not integrated; OpenCV fallback is used |
| 21 | AI Deinterlace | ❌ needs work | Referenced source could not be verified; use YADIF |
| 22 | YADIF | ✅ real | Classical YADIF — no weights needed |
| 23 | Demucs | ✅ real | htdemucs weights auto-downloaded |
| 24 | VoiceFixer | ✅ real | Weights auto-downloaded |
| 25 | RNNoise | ⚠️ fallback | Classical noise gate; the RNNoise network is not bundled |

✅ real — produces real output with real weights (or is a classical method by design, like YADIF).
⚠️ fallback — runs, but through a classical (non-neural) fallback.
⚙️ GPU only — real output on a CUDA GPU; checked on one card rather than in CI.
❌ needs work — public weights/code exist, but the adapter or architecture is unfinished.
❌ GPU only — upstream needs CUDA-only kernels or very large VRAM; not implemented here.
❌ unavailable — no public code or weights could be found.

**16 of 25 models work today, 2 more on a CUDA GPU (MambaIR, FlashVSR), 3 run through classical
fallbacks, 4 are not usable yet.**
Every neural video model marked real runs a real-weight inference test; Demucs and VoiceFixer do not have one yet.
The machine-readable version of this table, with the evidence for each entry, is `_STATUS` in
[`restorax/models_catalog.py`](https://github.com/karailker/restorax/blob/main/restorax/models_catalog.py);
`restorax download-models` prints it.

---

## 4× Super-Resolution — Real-ESRGAN x4plus

256 px input → 1024 px output in ~7 s on RTX 3080. Weights: `models/real_esrgan/RealESRGAN_x4plus.pth`.

<div class="compare-wrap">
  <img src="assets/restorations/sr_real_esrgan_before.png" alt="Before">
  <div class="compare-after">
    <img src="assets/restorations/sr_real_esrgan_after.png" alt="After">
  </div>
  <div class="compare-handle"></div>
  <span class="compare-label label-before">Before — 256 px</span>
  <span class="compare-label label-after">After — 1024 px (RealESRGAN x4plus)</span>
</div>

Original → Degraded → Restored composite:

![SR composite](assets/restorations/sr_real_esrgan_composite.png)

---

## 4× Video Super-Resolution — VRT

Six frames of a slowly panning real photograph (NASA astronaut portrait, public domain, from `scikit-image`) were downscaled 4× with anti-aliased bicubic, then upscaled again. Real weights, CPU inference.

![VRT composite](assets/restorations/sr_vrt_composite.png)

Measured on three real photographs, mean PSNR against the original: **+5.8 dB**, **+5.6 dB** and **+2.8 dB** over bicubic upscaling. VRT was trained on anti-aliased (MATLAB-style) bicubic degradation, so low-resolution inputs made with a plain `cv2.resize` (which aliases) look worse than bicubic. Input frames must be at least 64×64 px; other sizes are padded to a multiple of 32 internally.

Reproduce: `restorax download-models --model vrt` then `pytest tests/integration/test_real_inference.py -k vrt`.

---

## Deinterlacing — YADIF

Frame from Sintel (CC-BY). YADIF runs in <1 ms per frame (no GPU needed).

<div class="compare-wrap">
  <img src="assets/restorations/deint_yadif_before.png" alt="Before">
  <div class="compare-after">
    <img src="assets/restorations/deint_yadif_after.png" alt="After">
  </div>
  <div class="compare-handle"></div>
  <span class="compare-label label-before">Before</span>
  <span class="compare-label label-after">After — YADIF</span>
</div>

Video clips (3 s @ 24 fps): [before](assets/restorations/deint_yadif_before.mp4) · [after](assets/restorations/deint_yadif_after.mp4)

---

## Video Stabilization — OpenCV optical-flow

Frame from Sintel processed by OpenCV-based stabilization (GaVS arch pending public release).

<div class="compare-wrap">
  <img src="assets/restorations/stab_deepflow_before.png" alt="Before">
  <div class="compare-after">
    <img src="assets/restorations/stab_deepflow_after.png" alt="After">
  </div>
  <div class="compare-handle"></div>
  <span class="compare-label label-before">Before</span>
  <span class="compare-label label-after">After — Deep Flow Stabilization</span>
</div>

---

## Audio Source Separation — Demucs htdemucs

Big Buck Bunny (CC-BY) music: mixed → isolated stem. 10 s excerpt.

![Demucs spectrogram](assets/restorations/audio_demucs_spectrogram.png)

[Download before (mix)](assets/restorations/audio_demucs_before.wav) · [Download after (stem)](assets/restorations/audio_demucs_after.wav)

---

## Speech Enhancement — VoiceFixer

Tears of Steel (CC-BY) speech. 10 s excerpt processed through VoiceFixer neural model.

![VoiceFixer spectrogram](assets/restorations/audio_voicefixer_spectrogram.png)

[Download before](assets/restorations/audio_voicefixer_before.wav) · [Download after](assets/restorations/audio_voicefixer_after.wav)

---

## Noise Reduction — RNNoise

Speech track through RNNoise lightweight noise gate.

![RNNoise spectrogram](assets/restorations/audio_rnnoise_spectrogram.png)

[Download before](assets/restorations/audio_rnnoise_before.wav) · [Download after](assets/restorations/audio_rnnoise_after.wav)

---

> **Regenerate all samples:** `conda run -n restorax python scripts/generate_real_samples.py`
>
> Models marked ❌ can be unblocked by installing the noted dependency group and re-running.
> The slider and audio links require the MkDocs site (`mkdocs serve`); GitHub renders static images only.

---

## MambaIR setup

MambaIR needs the CUDA kernels from `mamba-ssm`. Upstream publishes wheels for torch up to 2.10
([mamba-ssm](https://github.com/state-spaces/mamba/releases),
[causal-conv1d](https://github.com/Dao-AILab/causal-conv1d/releases)). For a newer torch you have
to compile both with the CUDA toolkit (`nvcc`) installed.

The combination tested on an RTX 3080 (Python 3.11, CUDA 13.0), in its own environment:

```bash
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu130
pip install -e ".[dev]" scikit-image
pip install torch==2.10.0 torchvision==0.25.0 timm einops transformers  # keeps torch pinned
# download the two cp311 cu13torch2.10cxx11abiTRUE wheels from the release pages above
pip install --no-deps ./causal_conv1d-*.whl ./mamba_ssm-*.whl
pytest tests/integration/test_gpu_half_precision.py -k mamba
```

The first frame takes about half a minute while `torch.compile` runs. Frames above 512×384 are
tiled automatically.

