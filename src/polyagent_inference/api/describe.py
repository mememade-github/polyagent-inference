"""A plan as data: what a profile serves and what it dropped. Used by `plan` and by `GET /polyagent/plan`."""
from __future__ import annotations

from typing import Callable

from ..core.engine import Capability, Engine, Incompatible, Mount, Unsupported
from ..core.plan import Candidate, Plan

# Limit keys that describe the adapter's internals, not what a caller may send.
INTERNAL_LIMITS = ("fields",)


def symbolic_source(mount: Mount) -> str:
    """A mount as the plan states it, before a launch binds its source."""
    folder = f"/{mount.folder}" if mount.folder else ""
    return f"{mount.source}{folder}:{mount.target}{folder}:ro"


def describe(plan: Plan, engine: Engine, mount_source: Callable[[Mount], str] = symbolic_source) -> dict:
    """`mount_source` turns a mount into the Docker volume argument the launch will use."""
    return {
        "profile": plan.profile.name,
        "model": plan.model.name,
        "checkpoint": plan.checkpoint.id,
        "engine": {"name": engine.name, "release": engine.release},
        "launch": _launch(plan, mount_source),
        "image_input": _image_input(plan),
        "process": [_process(plan, candidate) for candidate in plan.process],
        "techniques": {name: _technique(plan, name) for name in plan.menu},
        "caller_fields": {name: _field(accepted) for name, accepted in plan.caller_fields.items()},
        "incompatible": [_combination(combination) for combination in engine.incompatible()],
        "dropped": list(plan.drops),
        "notes": list(plan.notes),
    }


def _launch(plan: Plan, mount_source: Callable[[Mount], str]) -> dict:
    spec = plan.launch
    mounts = [mount_source(mount) for mount in spec.mounts]
    resources = {"gpus": spec.gpus, "shm_gb": spec.shm_gb, "cpus": spec.cpus, "memory_gb": spec.memory_gb}
    overrides = {"entrypoint": spec.entrypoint, "tmpfs": spec.tmpfs, "health_command": spec.health_command}
    return {**{name: value for name, value in overrides.items() if value}, "image": spec.image, "name": spec.name, "arguments": list(spec.arguments),
            "environment": dict(spec.environment), "port": spec.port,
            "mounts": mounts, "resources": resources}


def _image_input(plan: Plan) -> dict | None:
    """Profile limits and the engine's detail modes. None for a text-only launch."""
    images = plan.image_input
    if images is None:
        return None
    return {"per_prompt": images.per_prompt, "max_pixels": images.max_pixels, "in_flight": images.in_flight,
            "detail": list(images.details)}


def _technique(plan: Plan, name: str) -> dict:
    use = plan.uses[name]
    return {"domain": use.technique.domain.value, "policy": use.policy.value,
            "menu": [_realization(candidate) for candidate in plan.menu[name]]}


def _process(plan: Plan, candidate: Candidate) -> dict:
    return {**_realization(candidate), "domain": plan.uses[candidate.technique].technique.domain.value}


def _realization(candidate: Candidate) -> dict:
    guarantee = candidate.realization.guarantee
    capabilities = [lowering.capability for lowering in candidate.lowerings]
    return {
        "technique": candidate.technique,
        "realization": candidate.realization.name,
        "guarantee": guarantee.value if guarantee else None,
        "via": ", ".join(dict.fromkeys(capability.label() for capability in capabilities)),
        "evidence": sorted({capability.evidence.kind for capability in capabilities}),
    }


def _field(accepted) -> object:
    if isinstance(accepted, Unsupported):
        return {"unsupported": list(accepted.reasons)}
    return [_capability(capability) for capability in accepted]


def _combination(combination: Incompatible) -> dict:
    """A combination of primitives the release refuses per request (ARCHITECTURE.md section 4.4)."""
    return {"primitives": combination.label(), "reason": combination.reason, "evidence": combination.evidence.kind}


def _capability(capability: Capability) -> dict:
    limits = {key: list(value) if isinstance(value, tuple) else value for key, value in capability.limits.items()
              if key not in INTERNAL_LIMITS}
    return {"via": capability.label(), "evidence": capability.evidence.kind, "limits": limits}
