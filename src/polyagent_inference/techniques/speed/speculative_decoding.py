"""Propose several tokens per step and verify them in one forward pass."""
from __future__ import annotations

from dataclasses import dataclass

from ...core.primitives import Scope, Speculation
from ...core.technique import Domain, Realization, Technique, is_whole, register
from ...models.spec import Trait

# Method -> what the model must have. `ngram` drafts from a match in the prompt and output so far.
# An embedded DFlash 2 drafter belongs to a checkpoint variant. The engine checks the selected file at launch.
METHOD_TRAITS = {"mtp": frozenset({Trait.MTP_HEAD}), "ngram": frozenset(), "dflash2": frozenset()}
LOOKUP_METHOD = "ngram"           # the method that takes lookup_min and lookup_max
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
        lookup_min: int | None = None     # ngram only: the shortest and longest match; unset keeps the engine's
        lookup_max: int | None = None

        def __post_init__(self) -> None:
            if self.method not in METHOD_TRAITS:
                raise ValueError(f"method must be one of {sorted(METHOD_TRAITS)}; got {self.method!r}")
            if not is_whole(self.tokens) or not 1 <= self.tokens <= MAX_DRAFT_TOKENS:
                raise ValueError(f"tokens must be a whole number from 1 to {MAX_DRAFT_TOKENS}")
            _check_lookup(self.method, self.lookup_min, self.lookup_max)

    def requires(self, params) -> frozenset:
        return METHOD_TRAITS[params.method]

    def realizations(self, model, params, preparation):
        speculation = Speculation(params.method, params.tokens, params.lookup_min, params.lookup_max)
        return [Realization(params.method, (speculation,), None)]


def _check_lookup(method: str, shortest: int | None, longest: int | None) -> None:
    given = [value for value in (shortest, longest) if value is not None]
    if given and method != LOOKUP_METHOD:
        raise ValueError(f"lookup_min and lookup_max belong to method {LOOKUP_METHOD!r}")
    if not all(is_whole(value) and value >= 1 for value in given):
        raise ValueError("lookup_min and lookup_max must be whole numbers of at least 1")
    if len(given) == 2 and shortest > longest:
        raise ValueError("lookup_min must not exceed lookup_max")
