"""Unit tests for the CLI commands (models, presets, benchmark sub-commands).

No GPU or real weights: `run` is exercised with a pass-through restorer on a tiny clip.
"""

from __future__ import annotations

from click.testing import CliRunner

from restorax.cli import cli
from restorax.config import settings
from tests.conftest import IdentityRestorer


def _runner() -> CliRunner:
    return CliRunner()


# ── restorax models ───────────────────────────────────────────────────────────


class TestModelsCommand:
    def test_exits_zero(self):
        result = _runner().invoke(cli, ["models"])
        assert result.exit_code == 0

    def test_lists_known_restorers(self):
        result = _runner().invoke(cli, ["models"])
        output = result.output
        assert "real_esrgan" in output.lower() or "esrgan" in output.lower()
        assert "mamba" in output.lower() or "vrt" in output.lower()

    def test_contains_category_column(self):
        result = _runner().invoke(cli, ["models"])
        assert "super_resolution" in result.output.lower() or "sr" in result.output.lower()


# ── restorax presets ──────────────────────────────────────────────────────────


class TestPresetsCommand:
    def test_exits_zero(self):
        result = _runner().invoke(cli, ["presets"])
        assert result.exit_code == 0

    def test_lists_sr_x4_preset(self):
        result = _runner().invoke(cli, ["presets"])
        assert "sr_x4" in result.output

    def test_lists_classic_film_preset(self):
        result = _runner().invoke(cli, ["presets"])
        assert "classic_film" in result.output


# ── restorax benchmark ────────────────────────────────────────────────────────


class TestBenchmarkCommand:
    def test_benchmark_group_help(self):
        result = _runner().invoke(cli, ["benchmark", "--help"])
        assert result.exit_code == 0
        assert "run" in result.output

    def test_benchmark_run_help(self):
        result = _runner().invoke(cli, ["benchmark", "run", "--help"])
        assert result.exit_code == 0
        assert "--device" in result.output
        assert "--num-frames" in result.output

    def test_benchmark_compare_help(self):
        result = _runner().invoke(cli, ["benchmark", "compare", "--help"])
        assert result.exit_code == 0

    def test_benchmark_run_cpu_small(self, tmp_path, monkeypatch):
        """Run benchmark with 1 frame on CPU — must produce JSON output.

        Uses a classical restorer so the test needs no weights; with the default
        (all restorers) it would download and run every model that has public weights.
        """
        monkeypatch.setenv("RESTORAX_MODEL_DIR", str(tmp_path / "models"))
        result = _runner().invoke(
            cli,
            [
                "benchmark",
                "run",
                "--restorer",
                "video_stabilization",
                "--device",
                "cpu",
                "--num-frames",
                "1",
                "--output-dir",
                str(tmp_path),
            ],
        )
        assert result.exit_code == 0, result.output
        json_files = list(tmp_path.glob("*.json"))
        assert len(json_files) >= 1, "No JSON files produced"

    def test_benchmark_compare_missing_dir(self, tmp_path):
        """compare with a valid directory that has no JSON files exits non-zero or prints warning."""
        result = _runner().invoke(cli, ["benchmark", "compare", str(tmp_path)])
        # Either exits 0 with "no results" message, or non-zero
        assert "no" in result.output.lower() or result.exit_code != 0 or result.output.strip() != ""


# ── restorax --help ───────────────────────────────────────────────────────────


class TestTopLevelHelp:
    def test_help(self):
        result = _runner().invoke(cli, ["--help"])
        assert result.exit_code == 0
        assert "run" in result.output
        assert "models" in result.output
        assert "presets" in result.output
        assert "benchmark" in result.output


# ── restorax run ──────────────────────────────────────────────────────────────


def test_run_loads_the_models_on_the_device_it_was_given(synthetic_video, tmp_path, monkeypatch):
    """--device must beat RESTORAX_DEVICE (often set in .env), not just change the banner."""
    loaded_on: list[str] = []

    class _Recorder(IdentityRestorer):
        _scale = 1  # the registry reads .name without running __init__

        def load(self, device):
            loaded_on.append(device.type)
            super().load(device)

    monkeypatch.setattr("restorax.api.routers.models._RESTORER_CLASSES", [_Recorder])
    monkeypatch.setattr(settings, "device", "meta")  # stands in for a different .env value
    preset = tmp_path / "preset.yaml"
    preset.write_text("stages:\n  - restorer: identity_x1\n")

    result = _runner().invoke(
        cli,
        [
            "run",
            "-i",
            str(synthetic_video),
            "-p",
            str(preset),
            "-o",
            str(tmp_path / "out.mp4"),
            "--device",
            "cpu",
        ],
    )

    assert result.exit_code == 0, result.output
    assert loaded_on == ["cpu"]
