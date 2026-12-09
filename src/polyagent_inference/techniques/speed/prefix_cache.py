"""Reuse the cache of a prompt prefix that earlier requests shared."""
from __future__ import annotations

from dataclasses import dataclass

from ...core.primitives import PrefixCache as PrefixCachePrimitive
from ...core.primitives import Scope
from ...core.technique import Domain, Realization, Technique, register


@register
class PrefixCache(Technique):
    name = "prefix_cache"
    domain = Domain.SPEED
    scope = Scope.PROCESS

    @dataclass(frozen=True)
    class Params:
        enabled: bool = True

    def requires(self, params) -> frozenset:
        return frozenset()

    def realizations(self, model, params, prepared):
        return [Realization("prefix_cache", (PrefixCachePrimitive(params.enabled),), None)]
