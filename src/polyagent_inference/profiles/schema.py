"""A profile: one served configuration, as data (ARCHITECTURE.md section 4.5)."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

from ..core.primitives import ImageInput

EXAMPLES_DIR = Path(__file__).parent / "examples"

_TOP = {"name", "model", "checkpoint", "engine", "hardware", "serving", "techniques"}
_ENGINE = {"name", "release", "image"}
_HARDWARE = {"gpus", "cpus", "memory_gb", "gpu_memory_gb", "gpu_total_gb", "shm_gb"}
_SERVING = {"context_tokens", "parallel"}
_IMAGES = {"per_prompt", "max_pixels", "in_flight"}
_TECHNIQUE = {"use", "params", "policy"}
_POLICIES = {"enforce", "optional", "default"}


@dataclass(frozen=True)
class TechniqueEntry:
    use: str
    params: Mapping[str, object] = field(default_factory=dict)
    policy: str | None = None       # None: the technique class's own policy


@dataclass(frozen=True)
class Profile:
    name: str
    model: str
    checkpoint: str
    engine: str
    release: str
    image: str
    hardware: Mapping[str, object]
    serving: Mapping[str, object]
    techniques: tuple[TechniqueEntry, ...]

    def container_name(self) -> str:
        return f"{CONTAINER_PREFIX}{self.name}"

    def image_input(self) -> ImageInput | None:
        """The image input `serving.images` opens; None: the launch is text-only."""
        images = self.serving.get("images")
        return ImageInput(images["per_prompt"], images["max_pixels"], images["in_flight"]) if images else None


CONTAINER_PREFIX = "polyagent-inference-"
HOST_NAME_LIMIT = 63      # characters of one DNS label: the container name is the engine's host name on its network


def _closed(where: str, data: Mapping[str, object], allowed: set[str], required: set[str]) -> None:
    if not isinstance(data, dict):
        raise ValueError(f"{where}: must be an object")
    unknown = set(data) - allowed
    missing = required - set(data)
    if unknown:
        raise ValueError(f"{where}: unknown key(s) {sorted(unknown)}")
    if missing:
        raise ValueError(f"{where}: missing key(s) {sorted(missing)}")


def _is_positive_integer(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def _serving(data: Mapping[str, object]) -> dict:
    """`images`, when given, opens image input: images per prompt, the most pixels the engine keeps of each, and the
    requests with images the gateway admits at once."""
    serving = data["serving"]
    _closed("serving", serving, _SERVING | {"images"}, _SERVING)
    _require_positive_integers("serving", serving, _SERVING)
    if "images" in serving:
        _closed("serving.images", serving["images"], _IMAGES, _IMAGES)
        _require_positive_integers("serving.images", serving["images"], _IMAGES)
    return dict(serving)


def _require_positive_integers(where: str, data: Mapping[str, object], keys: set[str]) -> None:
    invalid = sorted(key for key in keys if not _is_positive_integer(data[key]))
    if invalid:
        raise ValueError(f"{where}.{invalid[0]} must be a positive integer")


def _technique_entry(index: int, entry: Mapping[str, object]) -> TechniqueEntry:
    _closed(f"techniques[{index}]", entry, _TECHNIQUE, {"use"})
    policy = entry.get("policy")
    if policy is not None and policy not in _POLICIES:
        raise ValueError(f"techniques[{index}].policy must be one of {sorted(_POLICIES)}")
    return TechniqueEntry(entry["use"], dict(entry.get("params", {})), policy)


def _is_number(value: object) -> bool:
    """A whole number, or a finite float: `inf` and `nan` are not amounts."""
    if isinstance(value, float):
        return math.isfinite(value)
    return isinstance(value, int) and not isinstance(value, bool)


def _hardware(hardware: Mapping[str, object]) -> dict:
    """`gpus` is a whole number: any positive count gives the engine container all GPUs of the host, 0 none.
    Every other value is a positive number of CPUs or GB; a GPU budget names both its share and the card's total."""
    _closed("hardware", hardware, _HARDWARE, set())
    gpus = hardware.get("gpus", 0)
    if not isinstance(gpus, int) or isinstance(gpus, bool) or gpus < 0:
        raise ValueError("hardware.gpus must be a whole number, 0 or more")
    invalid = sorted(key for key, value in hardware.items() if key != "gpus" and not (_is_number(value) and value > 0))
    if invalid:
        raise ValueError(f"hardware.{invalid[0]} must be a positive number")
    _check_gpu_budget(hardware)
    return dict(hardware)


def _check_gpu_budget(hardware: Mapping[str, object]) -> None:
    budget, total = hardware.get("gpu_memory_gb"), hardware.get("gpu_total_gb")
    if (budget is None) != (total is None):
        raise ValueError("hardware.gpu_memory_gb and hardware.gpu_total_gb go together")
    if budget is not None and budget > total:
        raise ValueError("hardware.gpu_memory_gb must be at most hardware.gpu_total_gb")


def _check_container_name(name: str) -> None:
    container = CONTAINER_PREFIX + name
    if len(container) > HOST_NAME_LIMIT:
        raise ValueError(f"profile name {name!r}: the container name {container!r} has {len(container)} characters; "
                         f"a host name label takes at most {HOST_NAME_LIMIT}")


def profile_from_dict(data: Mapping[str, object]) -> Profile:
    _closed("profile", data, _TOP, {"name", "model", "checkpoint", "engine", "serving"})
    _check_container_name(str(data["name"]))
    engine = data["engine"]
    _closed("engine", engine, _ENGINE, _ENGINE)
    hardware = _hardware(data.get("hardware", {}))
    entries = tuple(_technique_entry(index, entry) for index, entry in enumerate(data.get("techniques", ())))
    return Profile(
        name=data["name"], model=data["model"], checkpoint=data["checkpoint"],
        engine=engine["name"], release=engine["release"], image=engine["image"],
        hardware=dict(hardware), serving=_serving(data), techniques=entries,
    )


def load_profile(path_or_name: str) -> Profile:
    """Load a profile from a JSON file, or a bundled example by name."""
    path = Path(path_or_name)
    if not path.is_file():
        path = EXAMPLES_DIR / f"{path_or_name}.json"
    if not path.is_file():
        raise FileNotFoundError(f"no profile file {path_or_name!r} and no bundled example of that name")
    return profile_from_dict(json.loads(path.read_text(encoding="utf-8")))
