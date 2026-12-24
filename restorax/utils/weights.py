"""Download model weights and load them into architectures."""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from restorax.core.exceptions import RestorerLoadError

logger = logging.getLogger(__name__)

_CHUNK = 1 << 20


def download_file(
    url: str,
    dest: Path,
    *,
    sha256: str | None = None,
    min_bytes: int = 1,
    timeout: float = 60.0,
) -> Path:
    """Download ``url`` to ``dest`` atomically and return ``dest``.

    The payload is written to a temporary file next to ``dest`` and moved into
    place only after it is complete (and, when given, matches ``sha256`` and is
    at least ``min_bytes`` long), so a failed or truncated transfer never leaves
    a half-written weight file behind.

    Raises:
        RestorerLoadError: on network errors, truncated or corrupt downloads.
    """
    if not url.startswith("https://"):
        raise RestorerLoadError(f"Refusing to download weights over a non-HTTPS URL: {url}")

    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dest.parent, prefix=dest.name + ".", suffix=".part")
    tmp = Path(tmp_name)
    digest = hashlib.sha256()
    total = 0
    try:
        logger.info("Downloading %s -> %s", url, dest)
        with (
            urllib.request.urlopen(url, timeout=timeout) as response,  # noqa: S310
            os.fdopen(fd, "wb") as out,
        ):
            expected = response.headers.get("Content-Length")
            while chunk := response.read(_CHUNK):
                out.write(chunk)
                digest.update(chunk)
                total += len(chunk)
        if expected is not None and total != int(expected):
            raise RestorerLoadError(
                f"Truncated download from {url}: got {total} of {expected} bytes"
            )
        if total < min_bytes:
            raise RestorerLoadError(f"Download from {url} is too small ({total} bytes)")
        if sha256 is not None and digest.hexdigest() != sha256.lower():
            raise RestorerLoadError(
                f"Checksum mismatch for {url}: expected {sha256}, got {digest.hexdigest()}"
            )
        tmp.replace(dest)
    except (urllib.error.URLError, OSError) as exc:
        raise RestorerLoadError(f"Cannot download {url}: {exc}") from exc
    finally:
        tmp.unlink(missing_ok=True)
    return dest


def load_state(
    model: Any,
    state_dict: dict[str, Any],
    *,
    name: str,
    ignore_missing: tuple[str, ...] = (),
    assign: bool = False,
) -> None:
    """Load ``state_dict`` into ``model``; the two must match exactly.

    A leading ``module.`` (DataParallel) is stripped. A model key without a weight
    would keep its random initialisation, and a weight without a model key means a
    layer was never built. Both produce garbage without saying so.

    Raises:
        RestorerLoadError: on missing keys, unexpected keys or shape mismatches.
    """
    state = {key.removeprefix("module."): value for key, value in state_dict.items()}
    try:
        # assign: take the tensors themselves, for a model built on the meta device
        kwargs = {"assign": True} if assign else {}
        result = model.load_state_dict(state, strict=False, **kwargs)
    except RuntimeError as exc:
        raise RestorerLoadError(f"{name} checkpoint does not fit the model: {exc}") from exc
    missing = [k for k in result.missing_keys if k not in ignore_missing]
    for kind, keys in (("missing", missing), ("unexpected", list(result.unexpected_keys))):
        if keys:
            raise RestorerLoadError(
                f"{name} checkpoint does not match the architecture: "
                f"{len(keys)} {kind} keys, e.g. {keys[:3]}"
            )
