"""Store the attention cache in a narrower data type, so more tokens fit."""
from __future__ import annotations

from dataclasses import dataclass

from ...core.primitives import KVCachePrecision as KVCachePrecisionPrimitive
from ...core.primitives import Scope
from ...core.technique import Domain, Realization, Technique, register


@register
class KVCachePrecision(Technique):
    name = "kv_cache_precision"
    domain = Domain.SPEED
    scope = Scope.PROCESS

    @dataclass(frozen=True)
    class Params:
        dtype: str                 # the data type, by the engine-neutral name the adapters declare

    def requires(self, params) -> frozenset:
        return frozenset()

    def realizations(self, model, params, preparation):
        return [Realization("kv_cache", (KVCachePrecisionPrimitive(params.dtype),), None)]
