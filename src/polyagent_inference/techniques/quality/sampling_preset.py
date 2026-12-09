"""Apply the sampling values the model's publisher recommends for a task."""
from __future__ import annotations

from dataclasses import dataclass

from ...core.primitives import Sampling, Scope
from ...core.technique import Domain, Policy, Realization, Technique, register


@register
class SamplingPreset(Technique):
    name = "sampling_preset"
    domain = Domain.QUALITY
    scope = Scope.REQUEST
    policy = Policy.DEFAULT

    @dataclass(frozen=True)
    class Params:
        task: str

    def requires(self, params) -> frozenset:
        return frozenset()

    def prepare(self, model, checkpoint, params, store):
        if params.task not in model.sampling:
            raise ValueError(f"model {model.name} has no sampling preset for task {params.task!r}")
        return {}

    def realizations(self, model, params, prepared):
        values = tuple(model.sampling[params.task].items())
        return [Realization("preset", (Sampling(values),), None)]
