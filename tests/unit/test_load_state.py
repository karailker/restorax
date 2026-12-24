"""load_state must never leave a model silently on random weights."""

from __future__ import annotations

import pytest
import torch

from restorax.core.exceptions import RestorerLoadError
from restorax.utils.weights import load_state


def _model() -> torch.nn.Module:
    return torch.nn.Sequential(torch.nn.Linear(2, 2))


def test_loads_and_strips_dataparallel_prefix() -> None:
    source, target = _model(), _model()
    state = {f"module.{k}": v for k, v in source.state_dict().items()}

    load_state(target, state, name="demo")

    assert torch.equal(target[0].weight, source[0].weight)


def test_raises_when_a_model_key_is_missing() -> None:
    state = _model().state_dict()
    del state["0.bias"]

    with pytest.raises(RestorerLoadError, match="demo.*1 missing.*0.bias"):
        load_state(_model(), state, name="demo")


def test_raises_on_shape_mismatch() -> None:
    state = torch.nn.Sequential(torch.nn.Linear(3, 3)).state_dict()

    with pytest.raises(RestorerLoadError, match="demo"):
        load_state(_model(), state, name="demo")


def test_raises_when_the_model_has_no_place_for_a_checkpoint_key() -> None:
    """A weight nobody uses means a layer the model did not build."""
    state = _model().state_dict()
    state["extra.weight"] = torch.zeros(1)

    with pytest.raises(RestorerLoadError, match="demo.*1 unexpected.*extra.weight"):
        load_state(_model(), state, name="demo")


def test_honours_ignore_missing() -> None:
    state = _model().state_dict()
    del state["0.bias"]

    load_state(_model(), state, name="demo", ignore_missing=("0.bias",))


def test_installed_torch_reads_pre_zipfile_checkpoints(tmp_path) -> None:
    """GFPGAN, RestoreFormer, ProPainter, BasicVSR++ and facexlib weights are this old
    format, and facexlib/gfpgan call torch.load themselves (weights_only by default).
    torch 2.16 stopped reading it, hence the upper bound in pyproject.toml."""
    path = tmp_path / "legacy.pth"
    torch.save({"state_dict": _model().state_dict()}, path, _use_new_zipfile_serialization=False)

    loaded = torch.load(path, map_location="cpu", weights_only=True)

    assert list(loaded["state_dict"]) == ["0.weight", "0.bias"]
