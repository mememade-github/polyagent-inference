"""What planning produces and what it can refuse (ARCHITECTURE.md section 4.6)."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Collection, Mapping, Sequence

from ..models.spec import ModelArtifact, ModelSpec, Trait
from .engine import Capability, LaunchSpec, Lowering, Unsupported
from .primitives import ImageInput, Phase, Primitive, has_phase
from .technique import Guarantee, Policy, Realization, Technique


class Rejected(Exception):
    """A profile that cannot be served. Lists every reason."""

    def __init__(self, reasons: Sequence[str]):
        self.reasons = list(reasons)
        super().__init__("; ".join(self.reasons))


class RequestRejected(Exception):
    """A request that cannot be served as asked."""

    def __init__(self, code: str, reasons: Sequence[str], param: str | None = None):
        self.code = code
        self.reasons = list(reasons)
        self.param = param
        super().__init__("; ".join(self.reasons))


@dataclass(frozen=True)
class FieldSpec:
    """What a standard request field becomes."""

    primitive: type
    need: Guarantee | None = None
    phase: Phase | None = None
    kinds: frozenset[str] = frozenset()     # the kinds of the primitive the request schema accepts; empty: any


@dataclass(frozen=True)
class Catalogue:
    """What this service knows besides engines: techniques, standard fields, gateway operations."""

    techniques: Mapping[str, type]
    fields: Mapping[str, FieldSpec] = field(default_factory=dict)
    operations: Collection[str] = ()


@dataclass(frozen=True)
class Use:
    """One technique entry of a profile, validated."""

    technique: Technique
    params: object
    policy: Policy
    prepared: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class Candidate:
    """A realization the engine can carry."""

    technique: str
    realization: Realization
    primitives: tuple[Primitive, ...]      # engine-bound primitives, phases normalized
    lowerings: tuple[Lowering, ...]
    gateway: tuple[Primitive, ...]

    def slots(self) -> frozenset[str]:
        return frozenset(slot for primitive in self.primitives for slot in primitive.slots())

    def settings(self) -> dict[str, object]:
        return {name: value for lowering in self.lowerings for name, value in lowering.launch.settings.items()}


@dataclass(frozen=True)
class Plan:
    profile: object
    model: ModelSpec
    checkpoint: ModelArtifact
    launch: LaunchSpec
    settings: Mapping[str, object]                           # launch settings fixed for the process
    process: tuple[Candidate, ...]                           # process techniques, as chosen
    menu: Mapping[str, tuple[Candidate, ...]]                # request techniques: usable realizations, preferred first
    uses: Mapping[str, Use]
    caller_fields: Mapping[str, tuple[Capability, ...] | Unsupported]
    drops: tuple[str, ...]
    notes: tuple[str, ...]
    image_input: ImageInput | None = None                    # None: the launch takes text only


def reasons_model(model: ModelSpec) -> bool:
    return Trait.REASONING_MARKERS in model.traits


def normalize_phase(primitive: Primitive, model: ModelSpec) -> Primitive:
    """For a model without reasoning markers the answer phase is the whole output."""
    wants_answer = has_phase(primitive) and primitive.phase is Phase.ANSWER
    if wants_answer and not reasons_model(model):
        return replace(primitive, phase=Phase.ALL)
    return primitive
