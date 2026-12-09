"""Engine adapters, one package per engine, and the probes of each."""
from __future__ import annotations

from typing import Callable, Mapping

from ..core.engine import Engine
from .llamacpp import probes as llamacpp_probes
from .llamacpp.adapter import LlamaCpp
from .probe import ProbeResult, ProbeTarget
from .sglang import probes as sglang_probes
from .sglang.adapter import SGLang
from .vllm import probes as vllm_probes
from .vllm.adapter import VLLM

ADAPTERS: Mapping[str, type[Engine]] = {"llamacpp": LlamaCpp, "sglang": SGLang, "vllm": VLLM}
PROBES: Mapping[str, Mapping[str, Callable[[ProbeTarget], ProbeResult]]] = {
    "llamacpp": llamacpp_probes.PROBES, "sglang": sglang_probes.PROBES, "vllm": vllm_probes.PROBES}


def engine(name: str, release: str) -> Engine:
    if name not in ADAPTERS:
        raise ValueError(f"no adapter for engine {name!r}")
    return ADAPTERS[name](release)


def probes(name: str) -> Mapping[str, Callable[[ProbeTarget], ProbeResult]]:
    if name not in PROBES:
        raise ValueError(f"no probes for engine {name!r}")
    return PROBES[name]
