"""Set how much the model reasons before it answers, unless the caller says otherwise."""
from __future__ import annotations

from dataclasses import dataclass

from ...core.primitives import Reasoning, Scope
from ...core.technique import Domain, Policy, Realization, Technique, register
from ...models.spec import Trait


@register
class ReasoningPolicy(Technique):
    name = "reasoning_policy"
    domain = Domain.QUALITY
    scope = Scope.REQUEST
    policy = Policy.DEFAULT

    @dataclass(frozen=True)
    class Params:
        effort: str                    # "none" turns reasoning off

        def __post_init__(self) -> None:
            if not isinstance(self.effort, str) or not self.effort:
                raise ValueError("effort must be a non-empty string")

    def requires(self, params) -> frozenset:
        return frozenset({Trait.REASONING_MARKERS})

    def realizations(self, model, params, prepared):
        return [Realization("fields", (Reasoning((("effort", params.effort),)),), None)]
