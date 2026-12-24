"""basicsr must be importable once restorax.restorers is (fresh interpreter)."""

from __future__ import annotations

import subprocess
import sys


def test_basicsr_imports_after_restorax_restorers() -> None:
    # A subprocess: another test may already have patched sys.modules in this one.
    code = "import restorax.restorers; from basicsr.archs.rrdbnet_arch import RRDBNet"

    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
    )

    assert result.returncode == 0, result.stderr[-2000:]
