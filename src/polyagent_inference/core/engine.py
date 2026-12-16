"""Engine adapter contract (ARCHITECTURE.md section 4.4)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, ClassVar, Mapping, Sequence

from .primitives import Primitive, has_phase
from .technique import Guarantee, meets


@dataclass(frozen=True)
class Evidence:
    kind: str    # "doc": read at the release tag | "probe": observed against the release
    ref: str     # path at the tag, or probe id

    @staticmethod
    def doc(ref: str) -> "Evidence":
        return Evidence("doc", ref)

    @staticmethod
    def probe(ref: str) -> "Evidence":
        return Evidence("probe", ref)


class OutputCoverage(Enum):
    """Unit constrained throughout the phase, including any generated tool arguments."""

    TOKENS = "emitted tokens"
    CHARACTERS = "emitted characters"


@dataclass(frozen=True)
class Capability:
    """One mechanism by which an engine release carries a primitive.

    Limit keys the base class understands: "phases" (the `Phase` values the
    mechanism delivers). Other keys belong to the adapter.
    """

    primitive: type
    via: str
    limits: Mapping[str, object]
    evidence: Evidence
    guarantee: Guarantee | None = None
    families: frozenset[str] | None = None                 # None: every model family
    settings: Mapping[str, object] = field(default_factory=dict)   # launch settings this declaration needs
    variant: str = ""                  # tells apart declarations of one mechanism, e.g. under another launch setting
    coverage: OutputCoverage | None = None

    def label(self) -> str:
        """The mechanism as reasons and plans name it: `via`, and the variant when there is one."""
        if not self.variant:
            return self.via
        return f"{self.via} [{self.variant}]"


@dataclass(frozen=True)
class Incompatible:
    """Primitives that an engine release cannot carry together in one request, although each works alone."""

    primitives: frozenset[type]
    reason: str
    evidence: Evidence
    condition: Callable[[Sequence[Primitive]], bool] | None = None   # on their values; None: their presence suffices

    def label(self) -> str:
        return " with ".join(sorted(kind.__name__ for kind in self.primitives))

    def present(self, acting: Sequence[Primitive]) -> bool:
        """Whether the combination is among the primitives that act on the engine."""
        if not self.primitives <= {type(primitive) for primitive in acting}:
            return False
        return self.condition is None or self.condition(acting)


@dataclass(frozen=True)
class Mount:
    """A read-only mount. `source` is an absolute host path or a logical name the launcher binds."""

    source: str        # "models", "plugins", or an absolute path
    target: str
    folder: str = ""   # for "models": the checkpoint directory or file inside the models source


# A launch setting whose name starts with this prefix is an environment variable of the engine process.
ENVIRONMENT_PREFIX = "env:"


def environment_setting(name: str) -> str:
    return ENVIRONMENT_PREFIX + name


def split_settings(settings: Mapping[str, object]) -> tuple[dict[str, object], dict[str, str]]:
    """Engine arguments and environment variables, from one mapping of launch settings."""
    arguments = {name: value for name, value in settings.items() if not name.startswith(ENVIRONMENT_PREFIX)}
    environment = {name[len(ENVIRONMENT_PREFIX):]: str(value) for name, value in settings.items()
                   if name.startswith(ENVIRONMENT_PREFIX)}
    return arguments, environment


@dataclass(frozen=True)
class LaunchPatch:
    settings: Mapping[str, object] = field(default_factory=dict)   # one value per process each; see split_settings
    additions: tuple[Mount, ...] = ()                              # these accumulate


@dataclass(frozen=True)
class Lowering:
    capability: Capability
    launch: LaunchPatch = LaunchPatch()
    request: Mapping[str, object] = field(default_factory=dict)    # fields to set in the engine request
    guarantee: Guarantee | None = None


@dataclass(frozen=True)
class Unsupported:
    primitive: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class LaunchSpec:
    image: str
    arguments: tuple[str, ...]
    environment: Mapping[str, str | None]   # None inherits by name at launch
    mounts: tuple[Mount, ...]
    port: int
    health_path: str
    name: str = ""
    start_timeout_seconds: int = 180
    gpus: bool = False                 # access to every GPU of the host
    shm_gb: float | None = None        # shared memory size
    cpus: float | None = None          # CPU limit
    memory_gb: float | None = None     # memory limit
    entrypoint: str | None = None      # override the image's default process
    tmpfs: tuple[str, ...] = ()        # writable state discarded when the container stops
    health_command: str | None = None  # override an image check for a different process


@dataclass(frozen=True)
class ChatRequest:
    """The parts of a caller's request that are not primitives."""

    model: str
    messages: tuple[Mapping[str, object], ...]
    stream: bool = False
    stream_options: Mapping[str, object] | None = None


@dataclass(frozen=True)
class Wanted:
    """What one resolution asks for."""

    primitive: Primitive
    model: object
    need: Guarantee | None
    fixed: Mapping[str, object]          # launch settings already decided


class Engine(ABC):
    """One engine at one release. The base class holds the selection rule of section 4.4; an adapter supplies its
    declarations, its limit checks and its lowerings."""

    name: ClassVar[str]
    releases: ClassVar[tuple[str, ...]]
    bearer_env: ClassVar[str | None] = None     # credential variable for the engine and its direct clients

    def __init__(self, release: str):
        if release not in self.releases:
            raise ValueError(
                f"{self.name} adapter has no declarations for release {release!r}; "
                f"declared: {', '.join(self.releases)}"
            )
        self.release = release

    @abstractmethod
    def capabilities(self) -> Sequence[Capability]:
        """Declarations for this release."""

    @abstractmethod
    def limit_problem(self, capability: Capability, wanted: Wanted) -> str | None:
        """Why a declared mechanism cannot carry this primitive for this model, or None."""

    @abstractmethod
    def lower(self, capability: Capability, wanted: Wanted) -> Lowering:
        """The launch settings and request fields that carry the primitive through `capability`."""

    @abstractmethod
    def launch_spec(self, model, container_name, lowerings: Sequence[Lowering],
                    hardware: Mapping[str, object]) -> LaunchSpec:
        """Arguments, mounts and health check. The planner adds image, name and limits."""

    @abstractmethod
    def build_request(self, request: ChatRequest, lowerings: Sequence[Lowering]) -> dict:
        """The engine's request body. Only fields written here are sent."""

    @abstractmethod
    def read_response(self, raw: Mapping[str, object]) -> dict:
        """The engine's answer in the gateway's shape (reasoning as `reasoning_content`)."""

    @abstractmethod
    def identify(self, base_url: str) -> str:
        """The release the running engine reports."""

    def prepare_launch_files(self, plan, store) -> None:
        """Prepare files consumed by the selected engine launch."""

    def renders_developer(self) -> bool:
        """Whether this release renders a `developer` message for the models it serves. When it does not, the
        gateway sends that message as `system` and reports it (ARCHITECTURE.md section 7)."""
        return True

    def read_chunk(self, raw: Mapping[str, object]) -> dict:
        """One streamed chunk in the gateway's shape. By default the engine's chunk already has it."""
        return dict(raw)

    def incompatible(self) -> Sequence[Incompatible]:
        """The combinations this release declares it cannot carry. None unless the adapter declares one."""
        return ()

    def check(self, primitives: Sequence[Primitive]) -> list[str]:
        """Every declared incompatible combination present among the primitives that act on the engine."""
        acting = [primitive for primitive in primitives if primitive.acts()]
        return [f"{combination.label()}: {combination.reason}" for combination in self.incompatible()
                if combination.present(acting)]

    def declared(self, primitive_type: type, model) -> list[Capability]:
        return [capability for capability in self.capabilities()
                if capability.primitive is primitive_type
                and (capability.families is None or model.family in capability.families)]

    def delivered_phases(self, capability: Capability, model) -> frozenset[str]:
        """The phase values a mechanism delivers for this model."""
        return frozenset(capability.limits.get("phases", ()))

    def resolve(self, primitive: Primitive, model, need: Guarantee | None,
                fixed: Mapping[str, object] | None = None) -> Lowering | Unsupported:
        """The first declared mechanism whose phase, guarantee, launch settings and limits all hold."""
        wanted = Wanted(primitive, model, need, fixed or {})
        verdicts = [(capability, self._problem(capability, wanted))
                    for capability in self.declared(type(primitive), model)]
        usable = [capability for capability, problem in verdicts if problem is None]
        if usable:
            return self.lower(usable[0], wanted)
        reasons = [f"{capability.label()}: {problem}" for capability, problem in verdicts]
        return Unsupported(type(primitive).__name__, tuple(reasons or [self.undeclared(type(primitive), model)]))

    def undeclared(self, primitive_type: type, model) -> str:
        """Why no declaration holds for this primitive and model: the family, or no mechanism at all."""
        if any(capability.primitive is primitive_type for capability in self.capabilities()):
            return f"family {model.family} is not declared for {primitive_type.__name__} in {self.name} {self.release}"
        return f"no mechanism declared for {primitive_type.__name__} in {self.name} {self.release}"

    def _problem(self, capability: Capability, wanted: Wanted) -> str | None:
        """The first reason the mechanism cannot carry what is wanted, or None."""
        for check in (self._phase_problem, _guarantee_problem, _setting_problem, self.limit_problem):
            problem = check(capability, wanted)
            if problem:
                return problem
        return None

    def _phase_problem(self, capability: Capability, wanted: Wanted) -> str | None:
        primitive = wanted.primitive
        if not has_phase(primitive) or primitive.phase.value in self.delivered_phases(capability, wanted.model):
            return None
        return f"phase {primitive.phase.value} not available"


def _guarantee_problem(capability: Capability, wanted: Wanted) -> str | None:
    return None if meets(capability.guarantee, wanted.need) else "guarantee too weak"


def _setting_problem(capability: Capability, wanted: Wanted) -> str | None:
    fixed = wanted.fixed
    contested = [name for name, value in capability.settings.items() if fixed.get(name, value) != value]
    if not contested:
        return None
    return f"launch setting conflict: {contested[0]} is fixed to {fixed[contested[0]]!r}"


def merged_settings(lowerings: Sequence[Lowering]) -> dict[str, object]:
    return {name: value for lowering in lowerings for name, value in lowering.launch.settings.items()}


def merged_mounts(lowerings: Sequence[Lowering]) -> tuple[Mount, ...]:
    by_target = {(mount.target, mount.folder): mount for lowering in lowerings for mount in lowering.launch.additions}
    return tuple(by_target.values())
