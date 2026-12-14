"""A small engine and small techniques for planner tests. They exercise rules the llama.cpp adapter cannot."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from polyagent_inference.core.engine import (Capability, ChatRequest, Engine, Evidence, Incompatible, LaunchPatch,
                                             LaunchSpec, Lowering, Wanted)
from polyagent_inference.core.plan import Catalogue
from polyagent_inference.core.primitives import (Capacity, Constraint, Phase, Primitive, Sampling, Scope, TokenBias,
                                                 TokenMask, Weights)
from polyagent_inference.core.technique import Domain, Guarantee, Policy, Realization, Technique
from polyagent_inference.models.spec import ModelArtifact, ModelSpec
from polyagent_inference.profiles.schema import profile_from_dict
from polyagent_inference.api.normalize import FIELDS

ALL_PHASES = {"phases": ("all",)}
FAKE_PORT = 1


def capability(primitive: type, via: str, guarantee: Guarantee | None = None, settings=None) -> Capability:
    return Capability(primitive, via, ALL_PHASES, Evidence.doc(via), guarantee, None, dict(settings or {}))


BASE_CAPABILITIES = (
    capability(Weights, "weights"),
    capability(Capacity, "capacity"),
    capability(Sampling, "sampling"),
    capability(TokenBias, "bias", Guarantee.SOFT),
    capability(TokenMask, "mask", Guarantee.HARD),
)


def kind_of(primitive: Primitive) -> str:
    """The key the fake engine declares a mechanism under: the constraint kind, or the primitive type."""
    return getattr(primitive, "kind", type(primitive).__name__)


class FakeEngine(Engine):
    name = "fake"
    releases = ("1",)

    def __init__(self, capabilities: Sequence[Capability] = (), incompatible: Sequence[Incompatible] = ()):
        super().__init__("1")
        self._capabilities = (*BASE_CAPABILITIES, *capabilities)
        self._incompatible = tuple(incompatible)

    def capabilities(self) -> Sequence[Capability]:
        return self._capabilities

    def incompatible(self) -> Sequence[Incompatible]:
        return self._incompatible

    def limit_problem(self, capability: Capability, wanted: Wanted) -> str | None:
        kinds = capability.limits.get("kinds", (kind_of(wanted.primitive),))
        if kind_of(wanted.primitive) in kinds:
            return None
        return f"no fake mechanism for {kind_of(wanted.primitive)}"

    def lower(self, capability: Capability, wanted: Wanted) -> Lowering:
        return Lowering(capability, LaunchPatch(capability.settings), {capability.via: kind_of(wanted.primitive)},
                        guarantee=capability.guarantee)

    def launch_spec(self, model, container_name, lowerings, hardware) -> LaunchSpec:
        return LaunchSpec("", (), {}, (), FAKE_PORT, "/health")

    def build_request(self, request: ChatRequest, lowerings) -> dict:
        return {}

    def read_response(self, raw) -> dict:
        return dict(raw)

    def identify(self, base_url: str) -> str:
        return "1"


def constraint_capability(kind: str, via: str, settings=None) -> Capability:
    limits = {**ALL_PHASES, "kinds": (kind,)}
    return Capability(Constraint, via, limits, Evidence.doc(via), Guarantee.HARD, None, dict(settings or {}))


@dataclass(frozen=True)
class NoParams:
    pass


def technique(name: str, realizations: Sequence[Realization], policy: Policy = Policy.ENFORCE) -> type[Technique]:
    """A request technique that offers fixed realizations."""
    def requires(self, params):
        return frozenset()

    def offer(self, model, params, preparation):
        return list(realizations)

    members = {"name": name, "domain": Domain.QUALITY, "scope": Scope.REQUEST, "policy": policy, "Params": NoParams,
               "requires": requires, "realizations": offer}
    return type(name, (Technique,), members)


def grammar(text: str = "root ::= x") -> Constraint:
    return Constraint("grammar", text, Phase.ALL, "gbnf")


def regex(text: str = "x") -> Constraint:
    return Constraint("regex", text, Phase.ALL)


def mask() -> TokenMask:
    return TokenMask((), Phase.ALL)


MODEL = ModelSpec(
    name="tiny", family="tiny",
    artifacts=(ModelArtifact("q", "gguf", "owner/tiny", "0" * 40, "tiny.gguf"),),
    traits=frozenset(), reasoning=None, sampling={"chat": {"temperature": 0.5, "top_p": 0.9}},
)


def profile(*entries: dict):
    return profile_from_dict({
        "name": "fake-profile", "model": "tiny", "checkpoint": "q",
        "engine": {"name": "fake", "release": "1", "image": "fake:1"},
        "serving": {"context_tokens": 64, "parallel": 1}, "techniques": list(entries),
    })


def catalogue(*techniques: type[Technique]) -> Catalogue:
    return Catalogue({cls.name: cls for cls in techniques}, FIELDS, ("script_count",))
