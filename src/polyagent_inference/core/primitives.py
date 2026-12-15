"""Engine-neutral effects (ARCHITECTURE.md sections 4.2 and 5).

A primitive is data and carries no callable. This module holds the members of
the catalogue that an implemented technique or request field uses.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from typing import ClassVar, Mapping


class Scope(Enum):
    PROCESS = "process"    # fixed while the engine process lives
    REQUEST = "request"    # may differ between requests
    GATEWAY = "gateway"    # done by this service around the engine call


class Phase(Enum):
    ALL = "all"            # every position of the output
    ANSWER = "answer"      # every position that is not inside an open reasoning block


@lru_cache(maxsize=32)
def _load_ids(path: str) -> tuple[int, ...]:
    with open(path, encoding="utf-8") as file:
        return tuple(json.load(file))


@dataclass(frozen=True)
class ArtifactRef:
    """A derived file in the artifact store, such as a list of token ids."""

    key: str           # the file's name without `.json`
    path: str

    def ids(self) -> tuple[int, ...]:
        return _load_ids(self.path)


@dataclass(frozen=True)
class Primitive:
    scope: ClassVar[Scope]

    def slots(self) -> frozenset[str]:
        """Exclusive resources this instance sets."""
        return frozenset()

    def claims(self) -> frozenset[str]:
        """The slots no later primitive of the request may fill: those it sets, and any it closes."""
        return self.slots()

    def without(self, taken: frozenset[str]) -> "Primitive | None":
        """What is left of this primitive when the slots in `taken` belong to someone else."""
        return None if self.slots() & taken else self

    def acts(self) -> bool:
        """Whether the engine is asked for anything on this primitive's account."""
        return True


@dataclass(frozen=True)
class Weights(Primitive):
    scope = Scope.PROCESS
    format: str            # checkpoint format as declared by ModelArtifact
    folder: str            # the checkpoint's folder in the models directory: the repository name
    file: str = ""         # a file inside that folder; empty when the folder is the checkpoint
    shards: tuple[tuple[str, str], ...] = ()  # paths and SHA-256 digests, primary first, for split weights

    def slots(self) -> frozenset[str]:
        return frozenset({"weights"})


@dataclass(frozen=True)
class Capacity(Primitive):
    scope = Scope.PROCESS
    context_tokens: int    # context length for one sequence
    parallel: int          # number of parallel sequences

    def slots(self) -> frozenset[str]:
        return frozenset({"capacity"})


@dataclass(frozen=True)
class TokenMask(Primitive):
    scope = Scope.REQUEST
    masks: tuple[ArtifactRef, ...]
    phase: Phase = Phase.ALL

    def ids(self) -> frozenset[int]:
        return frozenset().union(*(ref.ids() for ref in self.masks))


@dataclass(frozen=True)
class TokenBias(Primitive):
    scope = Scope.REQUEST
    bias: tuple[tuple[int, float], ...]


@dataclass(frozen=True)
class Constraint(Primitive):
    scope = Scope.REQUEST
    kind: str                     # "json_schema" | "json_object" | "grammar"
    value: object = None          # json_schema: the request's `json_schema` object; grammar: its text
    phase: Phase = Phase.ANSWER
    dialect: str | None = None    # grammar dialect, e.g. "gbnf"

    def slots(self) -> frozenset[str]:
        return frozenset({"format"})


SAMPLING_FIELDS = (
    "temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty",
    "repetition_penalty", "seed", "stop", "max_tokens",
)
REASONING_FIELDS = ("effort",)
REASONING_OFF = "none"              # the effort that turns reasoning off
BUDGET_SLOT = "reasoning.budget"


@dataclass(frozen=True)
class FieldSet(Primitive):
    """Named values that each occupy their own slot, `<prefix>.<name>`."""

    fields: ClassVar[tuple[str, ...]]
    prefix: ClassVar[str]
    values: tuple[tuple[str, object], ...]

    def __post_init__(self) -> None:
        unknown = [name for name, _ in self.values if name not in self.fields]
        if unknown:
            raise ValueError(f"unknown {self.prefix} field(s): {unknown}")

    def slots(self) -> frozenset[str]:
        return frozenset(f"{self.prefix}.{name}" for name, _ in self.values)

    def without(self, taken: frozenset[str]) -> Primitive | None:
        rest = tuple((name, value) for name, value in self.values if f"{self.prefix}.{name}" not in taken)
        return type(self)(rest) if rest else None


@dataclass(frozen=True)
class Sampling(FieldSet):
    scope = Scope.REQUEST
    fields = SAMPLING_FIELDS
    prefix = "sampling"


@dataclass(frozen=True)
class Reasoning(FieldSet):
    """Reasoning effort. `none` turns reasoning off and so also closes the budget's slot: no budget is sent."""

    scope = Scope.REQUEST
    fields = REASONING_FIELDS
    prefix = "reasoning"

    def claims(self) -> frozenset[str]:
        if dict(self.values).get("effort") == REASONING_OFF:
            return self.slots() | {BUDGET_SLOT}
        return self.slots()


@dataclass(frozen=True)
class ReasoningBudget(Primitive):
    """The most tokens the model may reason before it must answer."""

    scope = Scope.REQUEST
    tokens: int

    def slots(self) -> frozenset[str]:
        return frozenset({BUDGET_SLOT})


@dataclass(frozen=True)
class KVCachePrecision(Primitive):
    scope = Scope.PROCESS
    dtype: str             # the cache data type by the name the engines use, e.g. "fp8", "nvfp4"

    def slots(self) -> frozenset[str]:
        return frozenset({"kv_cache"})


@dataclass(frozen=True)
class Speculation(Primitive):
    scope = Scope.PROCESS
    method: str            # mtp, ngram or dflash2
    tokens: int            # maximum draft tokens per step
    lookup_min: int | None = None    # ngram: shortest and longest match; None keeps the engine's default
    lookup_max: int | None = None

    def slots(self) -> frozenset[str]:
        return frozenset({"speculation"})


TOOL_CHOICE_DEFAULT = "auto"        # what the engines do when a request with tools names no tool choice
TOOL_CHOICE_NONE = "none"
TOOL_CHOICE_FUNCTION = "function"   # the kind of a tool choice that names one function


@dataclass(frozen=True)
class ToolCalls(Primitive):
    """Tool definitions, the tool choice and the parallel-call switch, as the caller wrote them (None: not given).

    With the tool choice `none` the gateway sends none of them: the model is not offered the tools at all."""

    scope = Scope.REQUEST
    tools: tuple[Mapping[str, object], ...]
    choice: object = None                   # "auto" | "none" | "required" | {"type": "function", "function": {...}}
    parallel: bool | None = None

    def slots(self) -> frozenset[str]:
        return frozenset({"tools"})

    def choice_kind(self) -> str:
        if self.choice is None:
            return TOOL_CHOICE_DEFAULT
        if isinstance(self.choice, Mapping):
            return TOOL_CHOICE_FUNCTION
        return str(self.choice)

    def strict_names(self) -> tuple[str, ...]:
        if not self.acts():
            return ()
        functions = (tool["function"] for tool in self.tools)
        return tuple(function["name"] for function in functions if function.get("strict"))

    def acts(self) -> bool:
        return self.choice_kind() != TOOL_CHOICE_NONE


@dataclass(frozen=True)
class ImageInput(Primitive):
    """Image parts in the messages: at most `per_prompt` images in one request, each of which the engine scales down
    to at most `max_pixels` pixels; at most `in_flight` requests with images at once, which the gateway enforces.
    Contributed by the profile's `serving.images`; without it a launch is text-only."""

    scope = Scope.PROCESS
    per_prompt: int
    max_pixels: int
    in_flight: int
    details: tuple[str, ...] = ()   # the selected release supplies these at launch

    def slots(self) -> frozenset[str]:
        return frozenset({"inputs.image"})


@dataclass(frozen=True)
class LogProbs(Primitive):
    """The log-probability of each output token, and of the `top` most likely tokens at each position (None: none)."""

    scope = Scope.REQUEST
    top: int | None = None

    def slots(self) -> frozenset[str]:
        return frozenset({"logprobs"})


@dataclass(frozen=True)
class Choices(Primitive):
    """`count` answers to one request, each generated on its own."""

    scope = Scope.REQUEST
    count: int

    def slots(self) -> frozenset[str]:
        return frozenset({"choices"})


@dataclass(frozen=True)
class OutputCheck(Primitive):
    scope = Scope.GATEWAY
    op: str                                   # name of a registered gateway operation
    params: tuple[tuple[str, object], ...] = ()


def has_phase(primitive: Primitive) -> bool:
    return isinstance(primitive, (TokenMask, Constraint))
