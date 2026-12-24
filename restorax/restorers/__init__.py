"""Restorer implementations."""

import sys
import types

# basicsr 1.4.2 imports torchvision.transforms.functional_tensor, which torchvision
# 0.17 removed. Without this alias no basicsr-based restorer can load.
try:
    from torchvision.transforms import functional as _functional
except ImportError:
    pass  # no torchvision (API-only install): those restorers cannot load anyway
else:
    _shim = types.ModuleType("torchvision.transforms.functional_tensor")
    _shim.rgb_to_grayscale = _functional.rgb_to_grayscale  # type: ignore[attr-defined]
    sys.modules.setdefault(_shim.__name__, _shim)
