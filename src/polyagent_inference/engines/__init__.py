"""Engine adapters, one package per engine, and the probes of each."""
from __future__ import annotations

from typing import Callable, Mapping

from ..core.engine import Engine
from .basalt import probes as basalt_probes
from .basalt.adapter import Basalt
from .magnitude import probes as magnitude_probes
from .magnitude.adapter import Magnitude
from .probe import ProbeResult, ProbeTarget
from .vllm import probes as vllm_probes
from .vllm.adapter import VLLM

ADAPTERS: Mapping[str, type[Engine]] = {"basalt": Basalt, "magnitude": Magnitude, "vllm": VLLM}
Probes = Mapping[str, Callable[[ProbeTarget], ProbeResult]]
PROBES: Mapping[str, Probes] = {
    "basalt": basalt_probes.PROBES,
    "magnitude": magnitude_probes.PROBES,
    "vllm": vllm_probes.PROBES}
# The probes of an engine that declares image input, for a launch that opens it and for a text-only launch.
IMAGE_PROBES: Mapping[str, Probes] = {
    "basalt": basalt_probes.IMAGE_PROBES,
    "magnitude": magnitude_probes.IMAGE_PROBES,
    "vllm": vllm_probes.IMAGE_PROBES}
TEXT_ONLY_PROBES: Mapping[str, Probes] = {"vllm": vllm_probes.TEXT_ONLY_PROBES}


def engine(name: str, release: str) -> Engine:
    if name not in ADAPTERS:
        raise ValueError(f"no adapter for engine {name!r}")
    return ADAPTERS[name](release)


def probes(name: str) -> Probes:
    """An engine's probes for a text-only launch."""
    return {**_shared(name), **TEXT_ONLY_PROBES.get(name, {})}


def probes_with_images(name: str) -> Probes:
    """An engine's probes for a launch that opens image input."""
    return {**_shared(name), **IMAGE_PROBES.get(name, {})}


def _shared(name: str) -> Probes:
    if name not in PROBES:
        raise ValueError(f"no probes for engine {name!r}")
    return PROBES[name]
