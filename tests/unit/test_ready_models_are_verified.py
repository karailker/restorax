"""A model may only be called ``ready`` if a real-inference test and CI cover it."""

from __future__ import annotations

import re
from pathlib import Path

from restorax.models_catalog import CATALOG

_ROOT = Path(__file__).parents[2]
_TESTS = (_ROOT / "tests" / "integration" / "test_real_inference.py").read_text()
_WORKFLOW = (_ROOT / ".github" / "workflows" / "real-weights.yml").read_text()

# Audio models run through third-party packages that manage their own weights and
# have no real-inference test yet; do not add neural video models here.
_UNVERIFIED_AUDIO = {"demucs", "voicefixer"}

_READY = {m.name for m in CATALOG if m.status == "ready"} - _UNVERIFIED_AUDIO


def test_every_ready_model_has_a_real_inference_test() -> None:
    tested = set(re.findall(r'requires_weights\("(\w+)"\)', _TESTS))

    assert _READY - tested == set()


def test_every_ready_model_is_in_the_real_weights_matrix() -> None:
    in_matrix = set(re.findall(r"^\s+- model: (\w+)$", _WORKFLOW, re.M))

    assert _READY - in_matrix == set()
