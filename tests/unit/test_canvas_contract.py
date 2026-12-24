"""The canvas serializer (frontend/.../serialize.ts) and the backend must agree.

Vitest checks that the canvas produces tests/fixtures/canvas_dag.json; this checks
that the backend loads it.
"""

from __future__ import annotations

import json
from pathlib import Path

import restorax.dag.nodes  # noqa: F401  # registers the node types
from restorax.dag.serializer import DAGSerializer

_PAYLOAD = Path(__file__).parents[1] / "fixtures" / "canvas_dag.json"


def test_backend_loads_what_the_canvas_serializes() -> None:
    dag = DAGSerializer.from_dict(json.loads(_PAYLOAD.read_text()))  # validates ports

    assert set(dag.nodes) == {"in", "sr", "par", "pick", "out"}
    assert dag.nodes["sr"].restorer_name == "real_esrgan"
    assert dag.nodes["sr"].params_dict == {"tile_size": 512}
    assert [b.name for b in dag.nodes["par"].branches] == ["gfpgan", "codeformer"]
    assert dag.nodes["pick"].strategy == "select"
    assert dag.nodes["pick"].select_index == 1
