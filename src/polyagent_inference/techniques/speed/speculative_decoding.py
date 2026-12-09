"""Propose several tokens per step and verify them in one forward pass."""
from __future__ import annotations

from dataclasses import dataclass

from ...core.primitives import Scope, Speculation
from ...core.technique import Domain, Realization, Technique, register
from ...models.spec import Trait

# Method -> what the model must have. Methods that need parameters this technique does not take are absent.
METHOD_TRAITS = {"mtp": frozenset({Trait.MTP_HEAD})}
# The most draft tokens per step; the vLLM plugin scans its token history for this many (plugins/vllm arguments.py).
MAX_DRAFT_TOKENS = 8


@register
class SpeculativeDecoding(Technique):
    name = "speculative_decoding"
    domain = Domain.SPEED
    scope = Scope.PROCESS

    @dataclass(frozen=True)
    class Params:
        method: str
        tokens: int = 1

        def __post_init__(self) -> None:
            if self.method not in METHOD_TRAITS:
                raise ValueError(f"method must be one of {sorted(METHOD_TRAITS)}; got {self.method!r}")
            whole = isinstance(self.tokens, int) and not isinstance(self.tokens, bool)
            if not whole or not 1 <= self.tokens <= MAX_DRAFT_TOKENS:
                raise ValueError(f"tokens must be a whole number from 1 to {MAX_DRAFT_TOKENS}")

    def requires(self, params) -> frozenset:
        return METHOD_TRAITS[params.method]

    def realizations(self, model, params, prepared):
        return [Realization(params.method, (Speculation(params.method, params.tokens),), None)]
