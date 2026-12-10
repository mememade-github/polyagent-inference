"""One module per vLLM release. Each defines RELEASE and the declarations the adapter reads:
REPORTED_VERSION, FAMILIES, FLAGS, FIXED_KV_CACHE, LAUNCH_ENVIRONMENT, SAMPLING, REASONING, REQUEST_LIMITS,
CAPABILITIES and INCOMPATIBLE.
Adding a release is adding a module here."""
from __future__ import annotations

import importlib
import pkgutil
from types import ModuleType


def declared_releases() -> dict[str, ModuleType]:
    modules = [importlib.import_module(f"{__name__}.{info.name}") for info in pkgutil.iter_modules(__path__)]
    return {module.RELEASE: module for module in modules}
