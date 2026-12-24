"""Bundled presets must only enable restorers that can actually run."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from restorax.models_catalog import CATALOG_BY_NAME

_PRESETS = sorted((Path(__file__).parents[2] / "configs" / "presets").glob("*.yaml"))

# restorer slug in a preset -> catalog entry (None: classical, no weights)
_CATALOG_NAME = {
    "real_esrgan_x4plus": "real_esrgan",
    "ddcolor": "ddcolor",
    "codeformer": "codeformer",
    "rife_v4": "rife",
    "scratch_removal": "scratch_removal",
    "ai_deinterlace": "deinterlace",
    "demucs_htdemucs": "demucs",
    "voicefixer": "voicefixer",
    "yadif_deinterlace": None,
    "video_stabilization": None,
}


@pytest.mark.parametrize("preset", _PRESETS, ids=lambda p: p.stem)
def test_preset_enables_only_runnable_restorers(preset: Path) -> None:
    config = yaml.safe_load(preset.read_text())
    stages = config.get("stages", []) + config.get("audio_stages", [])

    broken = [
        stage["restorer"]
        for stage in stages
        if stage.get("enabled", True)
        and (name := _CATALOG_NAME[stage["restorer"]]) is not None
        and CATALOG_BY_NAME[name].status not in ("ready", "fallback")
    ]

    assert not broken, f"{preset.name} enables restorers that cannot run: {broken}"


@pytest.mark.parametrize("preset", _PRESETS, ids=lambda p: p.stem)
def test_scratch_removal_runs_before_any_upscaling(preset: Path) -> None:
    """ProPainter's memory grows with the frame area: after 4x it cannot fit a GPU."""
    stages = [
        stage
        for stage in yaml.safe_load(preset.read_text()).get("stages", [])
        if stage.get("enabled", True)
    ]
    names = [stage["restorer"] for stage in stages]
    if "scratch_removal" in names:
        before = stages[: names.index("scratch_removal")]

        assert [s["restorer"] for s in before if s.get("scale", 1) > 1] == []
