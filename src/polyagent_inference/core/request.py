"""Resolution for one request: caller fields first, then the profile's techniques
(ARCHITECTURE.md section 4.6, "Per request")."""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product

from .engine import ChatRequest, Engine, Lowering, Unsupported
from .plan import Candidate, Plan, RequestRejected, normalize_phase
from .primitives import SAMPLING_FIELDS, Primitive, Sampling, TokenMask, ToolCalls
from .technique import Guarantee, Policy, Realization


@dataclass(frozen=True)
class CallerField:
    """One standard field of a request, as the primitive it became."""

    name: str
    primitive: Primitive
    need: Guarantee | None = None


@dataclass(frozen=True)
class Part:
    """A primitive with the lowering that carries it."""

    primitive: Primitive
    lowering: Lowering

    def caller_entry(self, name: str) -> dict:
        """The report of a caller field: the mechanism it went through, or that nothing of it was sent."""
        entry = {"field": name, "primitive": type(self.primitive).__name__}
        if not self.primitive.acts():
            return {**entry, "sent": False}
        if isinstance(self.primitive, ToolCalls) and (names := self.primitive.strict_names()):
            entry["strict"] = list(names)
        return {**entry, "via": self.lowering.capability.via}

    def mask_order(self) -> dict:
        """Where the mechanism reads relative to a token mask (`taken`, as `logprobs` declares it), when it says."""
        limits = self.lowering.capability.limits
        return {"taken": limits["taken"]} if "taken" in limits else {}


@dataclass
class Resolution:
    """What one request sends to the engine and what the response reports."""

    parts: list[Part] = field(default_factory=list)              # engine-bound primitives with their lowerings
    gateway: list[Primitive] = field(default_factory=list)
    applied: list[dict] = field(default_factory=list)
    caller: list[dict] = field(default_factory=list)
    sampling: dict = field(default_factory=dict)

    def lowerings(self) -> list[Lowering]:
        return [part.lowering for part in self.parts]

    def primitives(self) -> list[Primitive]:
        return [part.primitive for part in self.parts]


class RequestState:
    """Slots taken so far in one request, and who set each sampling field."""

    def __init__(self) -> None:
        self.resolution = Resolution()
        self._taken: set[str] = set()
        self._origin: dict[str, tuple[object, str]] = {}
        self._callers: list[tuple[str, Part]] = []

    def taken_slots(self) -> frozenset[str]:
        return frozenset(self._taken)

    def add_caller(self, name: str, part: Part) -> None:
        self._callers.append((name, part))
        self._own(part, "caller")

    def report_callers(self) -> None:
        """One entry per caller field; with a token mask in the request, each also says where its mechanism reads
        relative to the mask, when the mechanism declares it."""
        masked = any(isinstance(part.primitive, TokenMask) for part in self.resolution.parts)
        self.resolution.caller = [{**part.caller_entry(name), **(part.mask_order() if masked else {})}
                                  for name, part in self._callers]

    def add_technique(self, entry: dict, parts: list[Part], gateway) -> None:
        self.resolution.gateway.extend(gateway)
        self.resolution.applied.append(entry)
        for part in parts:
            self._own(part, entry["technique"])

    def _own(self, part: Part, owner: str) -> None:
        self.resolution.parts.append(part)
        primitive = part.primitive
        self._taken.update(primitive.claims())
        if isinstance(primitive, Sampling):
            self._origin.update({name: (value, owner) for name, value in primitive.values})

    def report_sampling(self) -> None:
        """A sampling field nobody set is left to the engine."""
        for name in SAMPLING_FIELDS:
            self.resolution.sampling[name] = self._sampling_entry(name)

    def _sampling_entry(self, name: str) -> dict:
        if name not in self._origin:
            return {"from": "engine_default"}
        value, owner = self._origin[name]
        return {"value": value, "from": owner}


def report_entry(name: str, realization: Realization, parts: list[Part], overridden=()) -> dict:
    lowerings = [part.lowering for part in parts]
    entry: dict[str, object] = {"technique": name, "realization": realization.name}
    if lowerings:
        entry["via"] = ", ".join(dict.fromkeys(lowering.capability.via for lowering in lowerings))
        kinds = {lowering.capability.evidence.kind for lowering in lowerings}
        entry["evidence"] = "doc" if "doc" in kinds else "probe"
    if realization.guarantee is not None:
        entry["guarantee"] = realization.guarantee.value
    if overridden:
        entry["overridden"] = sorted(overridden)
    return entry


def _record_conflict(failure: RequestRejected, reasons: dict[str, None], params: set[str | None]) -> None:
    """Only combination failures allow selection to continue."""
    if failure.code != "unrealizable":
        raise failure
    reasons.update(dict.fromkeys(failure.reasons))
    params.add(failure.param)


class RequestResolver:
    def __init__(self, plan: Plan, engine: Engine):
        self.plan = plan
        self.engine = engine
        self._apply = {Policy.ENFORCE: self._enforce, Policy.OPTIONAL: self._optional, Policy.DEFAULT: self._default}

    def resolve(self, caller: list[CallerField], switched_off: list[str],
                request: ChatRequest) -> tuple[Resolution, dict]:
        """Try complete combinations in preference order. Building a body never sends it."""
        fixed = [(item.name, self._caller_part(item)) for item in caller]
        self._check_switches(switched_off)
        menus = [choices[:1] if name in switched_off else choices for name, choices in self.plan.menu.items()]
        reasons = {}
        params = set()
        for candidates in product(*menus):
            try:
                result = self._combine(fixed, candidates, switched_off)
                body = self.engine.build_request(request, result.lowerings())
                return result, body
            except RequestRejected as failure:
                _record_conflict(failure, reasons, params)
        raise RequestRejected("unrealizable", list(reasons), params.pop() if len(params) == 1 else None)

    def _combine(self, fixed: list[tuple[str, Part]], candidates: tuple[Candidate, ...],
                 switched_off: list[str]) -> Resolution:
        state = RequestState()
        for name, part in fixed:
            state.add_caller(name, part)
        # Preference follows profile order. Slot ownership goes to required settings before defaults.
        for candidate in sorted(candidates, key=self._is_default):
            policy = self.plan.uses[candidate.technique].policy
            self._apply[policy](state, candidate, switched_off)
        self._check_combinations(state)
        state.report_sampling()
        state.report_callers()
        return state.resolution

    def _is_default(self, candidate: Candidate) -> bool:
        return self.plan.uses[candidate.technique].policy is Policy.DEFAULT

    def _caller_part(self, caller_field: CallerField) -> Part:
        name = caller_field.name
        accepted = self.plan.caller_fields.get(name)
        if accepted is None:
            raise RequestRejected("unsupported_field", [f"{name} is not accepted by this profile"], name)
        if isinstance(accepted, Unsupported):
            raise RequestRejected("unsupported_field", accepted.reasons, name)
        primitive = normalize_phase(caller_field.primitive, self.plan.model)
        lowering = self.engine.resolve(primitive, self.plan.model, caller_field.need, self.plan.settings)
        if isinstance(lowering, Unsupported):
            raise RequestRejected("unsupported_field", lowering.reasons, name)
        return Part(primitive, lowering)

    def _check_switches(self, switched_off: list[str]) -> None:
        optional = {name for name, use in self.plan.uses.items() if use.policy is Policy.OPTIONAL}
        fixed = [name for name in switched_off if name not in optional]
        if fixed:
            raise RequestRejected("unsupported_field", [f"technique {fixed[0]!r} cannot be switched off"],
                                  f"polyagent.techniques.{fixed[0]}")

    def _optional(self, state: RequestState, candidate: Candidate, switched_off: list[str]) -> None:
        if candidate.technique in switched_off:
            state.resolution.applied.append({"technique": candidate.technique, "switched_off": True})
            state.resolution.gateway.extend(candidate.gateway)
            return
        self._enforce(state, candidate, switched_off)

    def _enforce(self, state: RequestState, candidate: Candidate, switched_off: list[str]) -> None:
        clash = sorted(candidate.slots() & state.taken_slots())
        if clash:
            reason = f"{candidate.technique}: {candidate.realization.name}: slot conflict on {', '.join(clash)}"
            raise RequestRejected("unrealizable", [reason])
        parts = [Part(primitive, lowering) for primitive, lowering in zip(candidate.primitives, candidate.lowerings)]
        entry = report_entry(candidate.technique, candidate.realization, parts)
        state.add_technique(entry, parts, candidate.gateway)

    def _check_combinations(self, state: RequestState) -> None:
        """A combination the engine declares it cannot carry is refused, never sent (section 4.4)."""
        problems = self.engine.check(state.resolution.primitives())
        if problems:
            raise RequestRejected("unrealizable", problems)

    def _default(self, state: RequestState, candidate: Candidate, switched_off: list[str]) -> None:
        pairs = zip(candidate.primitives, candidate.lowerings)
        remaining = [self._remaining(state, Part(primitive, lowering), candidate) for primitive, lowering in pairs]
        parts = [part for part in remaining if part is not None]
        overridden = candidate.slots() & state.taken_slots()
        gateway = candidate.gateway if parts else ()
        state.add_technique(report_entry(candidate.technique, candidate.realization, parts, overridden), parts, gateway)

    def _remaining(self, state: RequestState, part: Part, candidate: Candidate) -> Part | None:
        rest = part.primitive.without(state.taken_slots())
        if rest is None or rest == part.primitive:
            return part if rest else None
        lowering = self.engine.resolve(rest, self.plan.model, candidate.realization.guarantee, self.plan.settings)
        if isinstance(lowering, Unsupported):
            return None
        return Part(rest, lowering)
