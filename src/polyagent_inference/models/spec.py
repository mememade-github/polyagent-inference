"""Model data: what a model is and which loadable variants it has (ARCHITECTURE.md section 4.1)."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from enum import Enum
from pathlib import Path, PurePosixPath
from typing import Mapping

DATA_DIR = Path(__file__).parent / "data"
REPOSITORY_PART = re.compile(r"[A-Za-z0-9._-]+")   # the characters the hub allows in an owner or a repository name
TEXT_ONLY: frozenset[str] = frozenset()
IMAGE = "image"                  # the input a model declares when its checkpoint takes images


class Trait(str, Enum):
    REASONING_MARKERS = "reasoning_markers"  # emits reasoning between known markers
    MTP_HEAD = "mtp_head"                    # ships a multi-token-prediction head


@dataclass(frozen=True)
class ModelArtifact:
    """One loadable variant of the weights."""

    id: str
    format: str                    # "gguf" | "safetensors" | "basalt"
    repo: str                      # hub repository
    revision: str                  # commit of that repository
    file: str                      # a file in the repository; empty when the whole folder is the checkpoint
    sha256: str | None = None
    footprint_gb: float | None = None   # memory the weights need; None until measured

    def folder(self) -> str:
        """The checkpoint's folder in a models directory: the repository name without its organisation."""
        return self.repo.rsplit("/", 1)[-1]


@dataclass(frozen=True)
class ReasoningSpec:
    open: str
    close: str


@dataclass(frozen=True)
class ModelSpec:
    name: str
    family: str
    artifacts: tuple[ModelArtifact, ...]
    traits: frozenset[Trait]
    reasoning: ReasoningSpec | None
    sampling: Mapping[str, Mapping[str, object]]   # presets the publisher recommends, by task
    inputs: frozenset[str] = TEXT_ONLY             # what the checkpoint takes besides text: "image"

    def artifact(self, artifact_id: str) -> ModelArtifact | None:
        return next((artifact for artifact in self.artifacts if artifact.id == artifact_id), None)


def model_from_dict(data: Mapping[str, object]) -> ModelSpec:
    reasoning = data.get("reasoning")
    return ModelSpec(
        name=data["name"],
        family=data["family"],
        artifacts=tuple(_checked(ModelArtifact(**artifact)) for artifact in data["artifacts"]),
        traits=frozenset(Trait(trait) for trait in data.get("traits", ())),
        reasoning=ReasoningSpec(**reasoning) if reasoning else None,
        sampling=data.get("sampling", {}),
        inputs=frozenset(data.get("inputs", ())),
    )


def _checked(artifact: ModelArtifact) -> ModelArtifact:
    """The artifact, when its repository is `owner/name` and its file a path inside that repository: the folder
    name a models directory or volume uses is then one plain name."""
    parts = artifact.repo.split("/")
    if len(parts) != 2 or not all(REPOSITORY_PART.fullmatch(part) and part not in (".", "..") for part in parts):
        raise ValueError(f"repository {artifact.repo!r} is not of the form owner/name")
    if artifact.file and not is_inside_repository(artifact.file):
        raise ValueError(f"file {artifact.file!r} is not a path inside repository {artifact.repo}")
    return artifact


def is_inside_repository(path: object) -> bool:
    """Whether the path is a relative path that names something inside a repository (and holds no NUL byte, which
    no file name can)."""
    if not isinstance(path, str) or "\0" in path:
        return False
    parts = PurePosixPath(path).parts
    return bool(parts) and not PurePosixPath(path).is_absolute() and ".." not in parts


def load_model(name: str, extra_dirs: tuple[Path, ...] = ()) -> ModelSpec:
    """The model data file `<name>.json` of the bundled folder or one of `extra_dirs`; a name in two is an error."""
    candidates = (Path(folder) / f"{name}.json" for folder in (*extra_dirs, DATA_DIR))
    paths = [candidate for candidate in candidates if candidate.is_file()]
    if not paths:
        raise FileNotFoundError(f"no model data file for {name!r}")
    if len(paths) > 1:
        raise ValueError(f"model {name!r} is defined twice: {' and '.join(str(path) for path in paths)}")
    try:
        return model_from_dict(json.loads(paths[0].read_text(encoding="utf-8")))
    except ValueError as problem:
        raise ValueError(f"{paths[0]}: {problem}") from problem
