"""Download model weights and load them into architectures."""

from __future__ import annotations

import hashlib
import logging
import os
import pickle  # noqa: S403
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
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
) -> list[str]:
    """Load ``state_dict`` into ``model`` and return the keys the model did not use.

    A leading ``module.`` (DataParallel) is stripped. Any model key left without a
    weight is an error: that layer would keep its random initialisation and the
    restorer would produce garbage without saying so.

    Raises:
        RestorerLoadError: on missing keys or shape mismatches.
    """
    state = {key.removeprefix("module."): value for key, value in state_dict.items()}
    try:
        result = model.load_state_dict(state, strict=False)
    except RuntimeError as exc:
        raise RestorerLoadError(f"{name} checkpoint does not fit the model: {exc}") from exc
    missing = [k for k in result.missing_keys if k not in ignore_missing]
    if missing:
        raise RestorerLoadError(
            f"{name} checkpoint does not match the architecture: "
            f"{len(missing)} missing keys, e.g. {missing[:3]}"
        )
    unexpected = list(result.unexpected_keys)
    if unexpected:
        logger.warning(
            "%s: %d checkpoint keys unused, e.g. %s", name, len(unexpected), unexpected[:3]
        )
    return unexpected


# What a plain tensor checkpoint needs to unpickle; anything else is refused.
_CHECKPOINT_GLOBALS = frozenset(
    {
        ("collections", "OrderedDict"),
        ("torch", "FloatStorage"),
        ("torch._utils", "_rebuild_tensor_v2"),
    }
)


class _CheckpointUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if (module, name) not in _CHECKPOINT_GLOBALS:
            raise pickle.UnpicklingError(f"checkpoint references {module}.{name}")
        return super().find_class(module, name)


def load_legacy_checkpoint(path: Path) -> Any:
    """Read a pre-zipfile torch checkpoint without allowing it to run code.

    ``torch.load(weights_only=True)`` rejects that format, and ``weights_only=False``
    alone would execute whatever the pickle says.
    """
    import torch

    restricted = SimpleNamespace(
        __name__="restricted_pickle",
        Unpickler=_CheckpointUnpickler,
        load=lambda file, **kwargs: _CheckpointUnpickler(file, **kwargs).load(),
    )
    try:
        return torch.load(path, map_location="cpu", weights_only=False, pickle_module=restricted)
    except (pickle.UnpicklingError, RuntimeError, OSError) as exc:
        raise RestorerLoadError(f"Cannot read checkpoint {path}: {exc}") from exc
