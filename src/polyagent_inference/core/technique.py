"""Techniques: one purpose each, expressed in primitives (ARCHITECTURE.md section 4.3)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import ClassVar, Mapping, Sequence

from .primitives import ArtifactRef, Primitive, Scope


class Domain(Enum):
    SPEED = "speed"
    QUALITY = "quality"


class Guarantee(Enum):
    HARD = "hard"          # the engine cannot emit a violating token
    SOFT = "soft"          # probabilities are shifted; violation stays possible


def meets(have: Guarantee | None, need: Guarantee | None) -> bool:
    """HARD meets a need for HARD or SOFT; SOFT meets only SOFT."""
    if need is None:
        return True
    if have is None:
        return False
    return have is need or (have is Guarantee.HARD and need is Guarantee.SOFT)


class Policy(Enum):        # what happens when a caller's field wants the same slot
    ENFORCE = "enforce"
    OPTIONAL = "optional"
    DEFAULT = "default"


@dataclass(frozen=True)
class Realization:
    """One way to achieve a technique's purpose."""

    name: str
    primitives: tuple[Primitive, ...]
    guarantee: Guarantee | None    # what its engine-bound primitives must deliver


class Technique(ABC):
    name: ClassVar[str]
    domain: ClassVar[Domain]
    scope: ClassVar[Scope]                        # PROCESS or REQUEST
    policy: ClassVar[Policy] = Policy.ENFORCE     # the policy an entry gets when the profile writes none
    Params: ClassVar[type]
    prepare_for: ClassVar[type | None] = None     # skip file derivation without this primitive

    @abstractmethod
    def requires(self, params) -> frozenset:
        """Traits the model must have."""

    def prepare(self, model, checkpoint, params, store) -> Mapping[str, ArtifactRef]:
        """Derived files. The checkpoint is already chosen."""
        return {}

    @abstractmethod
    def realizations(self, model, params, prepared) -> Sequence[Realization]:
        """Alternative ways to achieve the purpose, most preferred first."""


_REGISTRY: dict[str, type[Technique]] = {}


def register(cls: type[Technique]) -> type[Technique]:
    if cls.name in _REGISTRY and _REGISTRY[cls.name] is not cls:
        raise ValueError(f"technique name {cls.name!r} is registered twice")
    _REGISTRY[cls.name] = cls
    return cls


def registry() -> Mapping[str, type[Technique]]:
    from .. import techniques  # noqa: F401  (importing the package registers its techniques)

    return dict(_REGISTRY)


def is_whole(value: object) -> bool:
    """A whole number given as a parameter; `True` and `False` are not numbers here."""
    return isinstance(value, int) and not isinstance(value, bool)
