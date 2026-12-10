"""Platform workarounds, kept in one place.

torchvision has no Windows ARM64 wheel. PLONK imports it at module level, but
the street-view checkpoint (StreetCLIP embeddings) never calls it. We let that
import succeed with an empty stand-in module.

Order matters: transformers checks once, and caches, whether torchvision is
installed. It must see "not installed" before the stand-in exists. Otherwise it
would try to use torchvision for image preprocessing.
"""

from __future__ import annotations

import importlib.util
import sys
import types


def torchvision_installed() -> bool:
    mod = sys.modules.get("torchvision")
    if mod is not None:
        return not getattr(mod, "_astrolabe_stub", False)
    return importlib.util.find_spec("torchvision") is not None


def allow_torchvision_import() -> None:
    """Make `import torchvision` work where it isn't installed. No-op otherwise."""
    if torchvision_installed() or "torchvision" in sys.modules:
        return
    from transformers.utils import import_utils

    import_utils.is_torchvision_available()  # cache "not installed" first

    tv = types.ModuleType("torchvision")
    tv._astrolabe_stub = True
    tv.transforms = types.ModuleType("torchvision.transforms")
    tv.transforms.functional = types.ModuleType("torchvision.transforms.functional")
    sys.modules.update({
        "torchvision": tv,
        "torchvision.transforms": tv.transforms,
        "torchvision.transforms.functional": tv.transforms.functional,
    })
