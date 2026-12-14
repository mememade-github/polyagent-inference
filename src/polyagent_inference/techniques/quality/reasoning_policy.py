"""Set how much the model reasons before it answers, unless the caller says otherwise.

A caller's `reasoning_effort` replaces the effort; the budget stays, unless the caller turns reasoning off.
"""
from __future__ import annotations

from dataclasses import dataclass

from ...core.primitives import REASONING_OFF, Reasoning, ReasoningBudget, Scope
from ...core.technique import Domain, Policy, Realization, Technique, is_whole, register
from ...models.spec import Trait


@register
class ReasoningPolicy(Technique):
    name = "reasoning_policy"
    domain = Domain.QUALITY
    scope = Scope.REQUEST
    policy = Policy.DEFAULT

    @dataclass(frozen=True)
    class Params:
        effort: str | None = None      # "none" turns reasoning off
        budget: int | None = None      # the most reasoning tokens

        def __post_init__(self) -> None:
            if self.effort is None and self.budget is None:
                raise ValueError("give effort, budget or both")
            if self.effort is not None and (not isinstance(self.effort, str) or not self.effort):
                raise ValueError("effort must be a non-empty string")
            if self.budget is not None:
                _check_budget(self.budget, self.effort)

    def requires(self, params) -> frozenset:
        return frozenset({Trait.REASONING_MARKERS})

    def realizations(self, model, params, preparation):
        effort = () if params.effort is None else (Reasoning((("effort", params.effort),)),)
        budget = () if params.budget is None else (ReasoningBudget(params.budget),)
        return [Realization("fields", (*effort, *budget), None)]


def _check_budget(budget: object, effort: str | None) -> None:
    if not is_whole(budget) or budget < 1:
        raise ValueError("budget must be a whole number of tokens, at least 1")
    if effort == REASONING_OFF:
        raise ValueError(f"a budget has no use with effort {REASONING_OFF!r}")
