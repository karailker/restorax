"""Every vendored architecture must import on the installed torch and basicsr."""

from __future__ import annotations

import subprocess
import sys

import pytest

_MODULES = [
    "basicsr.archs.rrdbnet_arch",
    "basicsr.archs.basicvsrpp_arch",
    "restorax.restorers.artifact_removal.propainter_arch",
    "restorax.restorers.colorization.ddcolor_arch",
    "restorax.restorers.face_restoration.codeformer_arch",
    "restorax.restorers.face_restoration.codeformer_pp_arch",
    "restorax.restorers.face_restoration.dicface_arch",
    "restorax.restorers.frame_interpolation.rife_arch",
    "restorax.restorers.hdr.hdrtvdm_arch",
    "restorax.restorers.super_resolution.evtexture_arch",
    "restorax.restorers.super_resolution.flashvsr_arch.inference.runners.stream",
    "restorax.restorers.super_resolution.flashvsr_arch.network",
    "restorax.restorers.super_resolution.vrt_arch",
    "restorax.restorers.super_resolution.waifu2x_arch",
]


@pytest.mark.parametrize("module", _MODULES)
def test_arch_module_imports(module: str) -> None:
    # A subprocess: another test may already have patched sys.modules in this one.
    code = f"import restorax.restorers; import {module}"

    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
    )

    assert result.returncode == 0, result.stderr[-2000:]
