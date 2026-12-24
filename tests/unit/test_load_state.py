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

    unexpected = load_state(target, state, name="demo")

    assert unexpected == []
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


def test_returns_unexpected_keys_and_honours_ignore_missing() -> None:
    state = _model().state_dict()
    del state["0.bias"]
    state["extra.weight"] = torch.zeros(1)

    unexpected = load_state(_model(), state, name="demo", ignore_missing=("0.bias",))

    assert unexpected == ["extra.weight"]
