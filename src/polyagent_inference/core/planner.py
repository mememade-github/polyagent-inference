"""Resolution at launch: a profile becomes a plan or a rejection (ARCHITECTURE.md section 4.6).

Each function below is one step of that section, or a part of one.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

from ..models.spec import IMAGE, ModelArtifact, ModelSpec
from .engine import Capability, Engine, LaunchPatch, Lowering, Unsupported
from .plan import Candidate, Catalogue, FieldSpec, Plan, Rejected, Use, normalize_phase, reasons_model
from .primitives import Capacity, ImageInput, Phase, Primitive, Scope, Weights
from .settings import LaunchSettings
from .technique import Guarantee, Policy, Preparation, Realization, meets


class Unusable(Exception):
    """A realization the engine cannot carry in this plan."""


@dataclass
class RequestOptions:
    """The ordered candidates of one technique and the outcome of their launch claims."""

    candidates: list[Candidate]
    failures: list[str]
    kept: list[Candidate] = field(default_factory=list)

    def claim(self, ranks: slice, settings: LaunchSettings, use: Use) -> None:
        for candidate in self.candidates[ranks]:
            self._claim(candidate, settings, use)

    def _claim(self, candidate: Candidate, settings: LaunchSettings, use: Use) -> None:
        clash = settings.conflict(candidate.settings())
        if clash:
            self.failures.append(f"{candidate.realization.name}: {clash}")
            return
        if self.kept and not candidate.can_replace(self.kept[0], use):
            self.failures.append(f"{candidate.realization.name}: equivalent effects not established "
                                 f"for {self.kept[0].realization.name}")
            return
        settings.claim(candidate.settings())
        self.kept.append(candidate)


@dataclass
class Run:
    """The working state of one planning run."""

    profile: object
    model: ModelSpec
    engine: Engine
    store: object
    catalogue: Catalogue
    checkpoint: ModelArtifact | None = None
    reasons: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    drops: list[str] = field(default_factory=list)
    settings: LaunchSettings = field(default_factory=LaunchSettings)
    taken: dict[str, str] = field(default_factory=dict)
    process_lowerings: list[Lowering] = field(default_factory=list)
    process: list[Candidate] = field(default_factory=list)
    uses: dict[str, Use] = field(default_factory=dict)
    requests: dict[str, RequestOptions] = field(default_factory=dict)
    fields: dict[str, object] = field(default_factory=dict)
    image_input: ImageInput | None = None

    def stop_if_rejected(self) -> None:
        if self.reasons:
            raise Rejected(self.reasons)

    def reject_technique(self, name: str, tried: list[str]) -> None:
        self.reasons.append(f"{name}: no usable realization ({' | '.join(tried) or 'none offered'})")

    def record_request_failures(self, name: str, options: RequestOptions) -> None:
        self.drops.extend(f"{name} {reason}" for reason in options.failures)
        if not options.kept:
            self.reject_technique(name, options.failures)

    def uses_of(self, scope: Scope) -> list[tuple[str, Use]]:
        return [(name, use) for name, use in self.uses.items() if use.technique.scope is scope]

    def usable_fields(self) -> list[str]:
        return [name for name, accepted in self.fields.items() if isinstance(accepted, list)]


class Planner:
    def __init__(self, engine: Engine, store, catalogue: Catalogue):
        self.engine = engine
        self.store = store
        self.catalogue = catalogue

    def plan(self, profile, model: ModelSpec) -> Plan:
        """Needs no GPU and no running engine."""
        run = Run(profile, model, self.engine, self.store, self.catalogue)
        validate_techniques(run)
        choose_checkpoint(run)
        run.stop_if_rejected()
        lower_profile_primitives(run)
        run.stop_if_rejected()
        prepare_realizations(run)
        run.stop_if_rejected()
        choose_process_techniques(run)
        collect_request_candidates(run)
        collect_caller_fields(run)
        claim_launch_settings(run)
        reject_empty_menus(run)
        run.stop_if_rejected()
        plan = finish(run)
        try:
            run.engine.prepare_launch_files(plan, run.store)
        except (FileNotFoundError, ValueError) as problem:
            raise Rejected([f"launch files: {problem}"]) from problem
        return plan


# Step 1. Validate.

def validate_techniques(run: Run) -> None:
    for entry in run.profile.techniques:
        _validate_entry(run, entry)


def _validate_entry(run: Run, entry) -> None:
    try:
        run.uses[entry.use] = _use_of(run, entry)
    except ValueError as problem:
        run.reasons.append(f"{entry.use}: {problem}")


def _use_of(run: Run, entry) -> Use:
    technique_class = run.catalogue.techniques.get(entry.use)
    if technique_class is None:
        raise ValueError("unknown technique")
    if entry.use in run.uses:
        raise ValueError("named twice")
    params = _params_of(technique_class, entry.params)
    policy = Policy(entry.policy) if entry.policy else technique_class.policy
    if technique_class.scope is Scope.PROCESS and policy is not Policy.ENFORCE:
        raise ValueError("a process-scope technique is always enforce")
    technique = technique_class()
    missing = technique.requires(params) - run.model.traits
    if missing:
        raise ValueError("missing trait: " + ", ".join(sorted(trait.value for trait in missing)))
    return Use(technique, params, policy)


def _params_of(technique_class: type, raw: dict):
    try:
        return technique_class.Params(**raw)
    except (TypeError, ValueError) as problem:
        raise ValueError(f"invalid parameters: {problem}") from None


# Step 2. Checkpoint.

def choose_checkpoint(run: Run) -> None:
    run.checkpoint = run.model.artifact(run.profile.checkpoint, images=run.profile.image_input() is not None)
    if run.checkpoint is None:
        run.reasons.append(f"checkpoint {run.profile.checkpoint!r} is not a variant of {run.model.name}")
        return
    _check_fit(run)


def _check_fit(run: Run) -> None:
    """Weights load into GPU memory when the profile has GPUs, into host memory otherwise."""
    hardware = run.profile.hardware
    memory = hardware.get("gpu_memory_gb") if hardware.get("gpus") else hardware.get("memory_gb")
    footprint = run.checkpoint.footprint_gb
    if memory is None or footprint is None:
        run.notes.append("checkpoint fit is unverified: the footprint or the hardware memory is not declared")
        return
    if footprint > memory:
        run.reasons.append(f"checkpoint does not fit: needs {footprint} GB, hardware has {memory} GB")


# Step 3. Profile primitives.

def lower_profile_primitives(run: Run) -> None:
    serving = run.profile.serving
    checkpoint = run.checkpoint
    shards = tuple(checkpoint.named_files().items()) if checkpoint.companions else ()
    weights = Weights(checkpoint.format, checkpoint.folder(), checkpoint.file, shards)
    capacity = Capacity(serving["context_tokens"], serving["parallel"])
    run.image_input = _image_input(run)
    inputs = (run.image_input,) if run.image_input else ()
    for primitive in (weights, capacity, *inputs):
        _lower_profile_primitive(run, primitive)


def _image_input(run: Run) -> ImageInput | None:
    """The profile's image input, when it asks for one and the model declares that its checkpoint takes images."""
    images = run.profile.image_input()
    if images is not None and IMAGE not in run.model.inputs:
        run.reasons.append(f"profile: model {run.model.name} does not declare image input")
        return None
    return images


def _lower_profile_primitive(run: Run, primitive: Primitive) -> None:
    result = run.engine.resolve(primitive, run.model, None, run.settings.as_dict())
    if isinstance(result, Unsupported):
        run.reasons.extend(f"profile: {reason}" for reason in result.reasons)
        return
    if isinstance(primitive, ImageInput):
        run.image_input = replace(primitive, details=result.capability.limits.get("detail", ()))
    run.process_lowerings.append(result)
    run.settings.claim(result.launch.settings)
    run.taken.update(dict.fromkeys(primitive.slots(), "profile"))


# Step 4. Technique alternatives and the files they use.

def prepare_realizations(run: Run) -> None:
    def declares(primitive: type[Primitive]) -> bool:
        return bool(run.engine.declared(primitive, run.model))

    preparation = Preparation(run.checkpoint, run.store, declares)
    for name in run.uses:
        _prepare(run, name, preparation)


def _prepare(run: Run, name: str, preparation: Preparation) -> None:
    use = run.uses[name]
    try:
        options = use.technique.realizations(run.model, use.params, preparation)
        run.uses[name] = replace(use, realizations=tuple(options))
    except (FileNotFoundError, ValueError) as problem:
        run.reasons.append(f"{name}: {problem}")


# Resolving one realization.

def candidate_of(run: Run, name: str, realization: Realization) -> Candidate:
    gateway = [primitive for primitive in realization.primitives if primitive.scope is Scope.GATEWAY]
    bound = [normalize_phase(primitive, run.model) for primitive in realization.primitives
             if primitive.scope is not Scope.GATEWAY]
    unknown = [check.op for check in gateway if check.op not in run.catalogue.operations]
    if unknown:
        raise Unusable(f"gateway operation {unknown[0]!r} is not registered")
    lowerings = tuple(_lowering_of(run, primitive, realization.guarantee) for primitive in bound)
    return Candidate(name, realization, tuple(bound), lowerings, tuple(gateway))


def _lowering_of(run: Run, primitive: Primitive, need: Guarantee | None) -> Lowering:
    result = run.engine.resolve(primitive, run.model, need, run.settings.as_dict())
    if isinstance(result, Unsupported):
        raise Unusable("; ".join(result.reasons))
    return result


def _require_free_slots(run: Run, candidate: Candidate) -> None:
    clash = sorted(candidate.slots() & set(run.taken))
    if clash:
        raise Unusable(f"slot conflict on {', '.join(clash)}")


def _outcomes(run: Run, name: str, use: Use, make) -> list[tuple[str, object]]:
    """Every realization of a technique, as a candidate or as the reason it is unusable."""
    return [(option.name, _attempt(make, run, name, option)) for option in use.realizations]


def _attempt(make, run: Run, name: str, realization: Realization):
    try:
        return make(run, name, realization)
    except Unusable as problem:
        return problem


def _usable(outcomes) -> list[Candidate]:
    return [outcome for _, outcome in outcomes if isinstance(outcome, Candidate)]


def _failures(outcomes) -> list[str]:
    return [f"{name}: {outcome}" for name, outcome in outcomes if isinstance(outcome, Unusable)]


# Step 5. Process techniques, in profile order.

def choose_process_techniques(run: Run) -> None:
    for name, use in run.uses_of(Scope.PROCESS):
        _choose_process(run, name, use)


def _choose_process(run: Run, name: str, use: Use) -> None:
    outcomes = _outcomes(run, name, use, _process_candidate)
    usable = _usable(outcomes)
    if not usable:
        run.reject_technique(name, _failures(outcomes))
        return
    _adopt_process(run, name, usable[0])


def _process_candidate(run: Run, name: str, realization: Realization) -> Candidate:
    candidate = candidate_of(run, name, realization)
    _require_free_slots(run, candidate)
    clash = run.settings.conflict(candidate.settings())
    if clash:
        raise Unusable(clash)
    return candidate


def _adopt_process(run: Run, name: str, candidate: Candidate) -> None:
    run.process.append(candidate)
    run.process_lowerings.extend(candidate.lowerings)
    run.settings.claim(candidate.settings())
    run.taken.update(dict.fromkeys(candidate.slots(), name))


# Step 6. Request techniques: candidates for the menu.

def collect_request_candidates(run: Run) -> None:
    for name, use in run.uses_of(Scope.REQUEST):
        outcomes = _outcomes(run, name, use, _request_candidate)
        run.requests[name] = RequestOptions(_usable(outcomes), _failures(outcomes))


def _request_candidate(run: Run, name: str, realization: Realization) -> Candidate:
    candidate = candidate_of(run, name, realization)
    _require_free_slots(run, candidate)
    return candidate


# Step 7. Caller fields: the declarations for the primitive each field becomes.

def collect_caller_fields(run: Run) -> None:
    for name, spec in run.catalogue.fields.items():
        run.fields[name] = _field_capabilities(run, name, spec)


def _field_capabilities(run: Run, name: str, spec: FieldSpec):
    declared = run.engine.declared(spec.primitive, run.model)
    verdicts = [(capability, _field_problem(run, capability, spec)) for capability in declared]
    usable = [capability for capability, problem in verdicts if problem is None]
    if usable:
        return usable
    problems = [problem for _, problem in verdicts]
    return Unsupported(name, (problems[-1] if problems else run.engine.undeclared(spec.primitive, run.model),))


def _field_problem(run: Run, capability: Capability, spec: FieldSpec) -> str | None:
    phase = _field_phase(run, spec)
    if phase is not None and phase.value not in run.engine.delivered_phases(capability, run.model):
        return f"{capability.label()}: phase {phase.value} not available"
    if not meets(capability.guarantee, spec.need):
        return f"{capability.label()}: guarantee too weak"
    if spec.kinds and not spec.kinds & set(capability.limits.get("kinds", ())):
        return f"{capability.label()}: carries no kind the request schema accepts ({', '.join(sorted(spec.kinds))})"
    return None


def _field_phase(run: Run, spec: FieldSpec) -> Phase | None:
    if spec.phase is None or reasons_model(run.model):
        return spec.phase
    return Phase.ALL


# Steps 8 (combinations) and 10 (process slots) are designed but not implemented: no adapter declares a case.

def _as_lowering(capability: Capability) -> Lowering:
    return Lowering(capability, LaunchPatch(settings=capability.settings))


# Step 9. Launch settings: first candidates, then caller fields, then the other candidates.

def claim_launch_settings(run: Run) -> None:
    for name, options in run.requests.items():
        options.claim(slice(1), run.settings, run.uses[name])
    for name in run.usable_fields():
        _claim_field(run, name)
    for name, options in run.requests.items():
        options.claim(slice(1, None), run.settings, run.uses[name])


def _claim_field(run: Run, name: str) -> None:
    claims = [(capability, run.settings.claim(capability.settings)) for capability in run.fields[name]]
    kept = [capability for capability, clash in claims if clash is None]
    conflicts = [f"field {name} via {capability.label()}: {clash}" for capability, clash in claims if clash]
    run.drops.extend(conflicts)
    run.fields[name] = kept or Unsupported(name, (conflicts[-1],))


def reject_empty_menus(run: Run) -> None:
    for name, options in run.requests.items():
        run.record_request_failures(name, options)


# Step 11. Launch spec.

def finish(run: Run) -> Plan:
    usable_fields = {name: tuple(run.fields[name]) for name in run.usable_fields()}
    menu = {name: tuple(options.kept) for name, options in run.requests.items()}
    lowerings = [*run.process_lowerings]
    for choices in menu.values():
        lowerings.extend(lowering for candidate in choices for lowering in candidate.lowerings)
    lowerings += [_as_lowering(capability) for accepted in usable_fields.values() for capability in accepted]
    return Plan(
        profile=run.profile, model=run.model, checkpoint=run.checkpoint, launch=_launch_spec(run, lowerings),
        settings=run.settings.as_dict(),
        process=tuple(run.process), menu=menu,
        uses=run.uses, caller_fields={**run.fields, **usable_fields},
        drops=tuple(run.drops), notes=tuple(run.notes), image_input=run.image_input,
    )


def _launch_spec(run: Run, lowerings):
    try:
        spec = run.engine.launch_spec(run.model, run.profile.container_name(), lowerings, run.profile.hardware)
    except ValueError as problem:
        raise Rejected([f"launch: {problem}"]) from problem
    hardware = run.profile.hardware
    return replace(spec, image=run.profile.image, name=run.profile.container_name(),
                   cpus=hardware.get("cpus"), memory_gb=hardware.get("memory_gb"))
