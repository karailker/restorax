from __future__ import annotations

import os
import subprocess
import sys

import pytest

_PRINT = "import os, restorax; print(os.environ.get('PYTORCH_CUDA_ALLOC_CONF'))"


@pytest.mark.parametrize(
    ("user_value", "expected"),
    [(None, "expandable_segments:True"), ("max_split_size_mb:64", "max_split_size_mb:64")],
)
def test_importing_restorax_reduces_cuda_fragmentation_unless_the_user_chose(
    user_value: str | None, expected: str
) -> None:
    env = {k: v for k, v in os.environ.items() if k != "PYTORCH_CUDA_ALLOC_CONF"}
    if user_value:
        env["PYTORCH_CUDA_ALLOC_CONF"] = user_value

    out = subprocess.run(
        [sys.executable, "-c", _PRINT], env=env, capture_output=True, text=True, check=True
    )

    assert out.stdout.strip() == expected
