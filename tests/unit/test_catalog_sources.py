"""`restorax download-models` must fetch exactly the files the adapters load."""

from __future__ import annotations

import importlib
import re
from pathlib import Path

import pytest

from restorax.models_catalog import CATALOG_BY_NAME

pytest.importorskip("torch")

_SR = "restorax.restorers.super_resolution."
_FACE = "restorax.restorers.face_restoration."

# catalog name -> (adapter module, URL constant, file name constant)
_BY_URL = {
    "real_esrgan": (_SR + "real_esrgan", "_WEIGHT_URL", "_WEIGHT_FILE"),
    "vrt": (_SR + "vrt", "_WEIGHT_URL", "_WEIGHT_FILE"),
    "evtexture": (_SR + "evtexture", "_WEIGHT_URL", "_WEIGHT_FILE"),
    "codeformer": (_FACE + "codeformer", "_WEIGHT_URL", "_WEIGHT_FILE"),
    "codeformer_pp": (_FACE + "codeformer_pp", "_WEIGHT_URL", "_WEIGHT_FILE"),
    "gfpgan": (_FACE + "gfpgan", "_WEIGHT_URL", "_WEIGHT_FILE"),
    "hdrtvdm": ("restorax.restorers.hdr.hdrtvdm", "_WEIGHT_URL", "_WEIGHT_FILE"),
}

# catalog name -> (adapter module, repo constant, path-in-repo constant)
_BY_REPO = {
    "dicface": (_FACE + "dicface", "_HF_REPO", "_HF_WEIGHT_PATH"),
    "ddcolor": ("restorax.restorers.colorization.ddcolor", "_HF_REPO", "_WEIGHT_FILE"),
    "mamba_ir": (_SR + "mamba_ir", "_HF_REPO", "_WEIGHT_SUBPATH"),
}


@pytest.mark.parametrize("name", _BY_URL)
def test_catalog_url_is_the_adapter_url(name: str) -> None:
    module_name, url_attr, file_attr = _BY_URL[name]
    module = importlib.import_module(module_name)
    entry = CATALOG_BY_NAME[name]

    assert entry.weight_files == [getattr(module, file_attr)]
    assert entry.urls == {getattr(module, file_attr): getattr(module, url_attr)}


@pytest.mark.parametrize("name", _BY_REPO)
def test_catalog_repo_is_the_adapter_repo(name: str) -> None:
    module_name, repo_attr, path_attr = _BY_REPO[name]
    module = importlib.import_module(module_name)
    entry = CATALOG_BY_NAME[name]

    assert (entry.hf_repo, entry.weight_files) == (
        getattr(module, repo_attr),
        [getattr(module, path_attr)],
    )
    assert not entry.urls


def test_catalog_scratch_removal_matches_adapter() -> None:
    module = importlib.import_module("restorax.restorers.artifact_removal.scratch_removal")
    expected = {f: f"{module._WEIGHT_BASE_URL}/{f}" for f in module._WEIGHT_FILES}

    assert CATALOG_BY_NAME["scratch_removal"].urls == expected


def test_catalog_waifu2x_matches_adapter() -> None:
    module = importlib.import_module(_SR + "waifu2x")

    assert CATALOG_BY_NAME["waifu2x"].urls == {"anime.7z": module._WEIGHT_ARCHIVE_URL}


def test_adapters_look_for_weights_where_download_models_puts_them() -> None:
    """download-models writes to <model_dir>/<catalog name>/."""
    restorers = Path(__file__).parents[2] / "restorax" / "restorers"
    used = {
        name
        for path in restorers.rglob("*.py")
        for name in re.findall(r'settings\.model_dir\) / "(\w+)"', path.read_text())
    }

    assert used - set(CATALOG_BY_NAME) == set()
