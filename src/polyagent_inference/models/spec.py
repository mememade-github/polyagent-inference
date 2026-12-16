"""Model data: what a model is and which loadable variants it has (ARCHITECTURE.md section 4.1)."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, replace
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
    companions: Mapping[str, str] = field(default_factory=dict)  # other shards beside file, by repository path
    projector: Mapping[str, str] = field(default_factory=dict)  # optional vision file at the repository root

    def named_files(self) -> dict[str, str | None]:
        """Local paths. A split model discovers its projector beside its primary shard."""
        if not self.file:
            return {}
        parent = PurePosixPath(self.file).parent
        vision = {str(parent / name): digest for name, digest in self.projector.items()}
        return {self.file: self.sha256, **self.companions, **vision}

    def repository_path(self, name: str) -> str:
        filename = PurePosixPath(name).name
        if filename in self.projector:
            return filename
        return name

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

    def artifact(self, artifact_id: str, *, images: bool = False) -> ModelArtifact | None:
        selected = next((artifact for artifact in self.artifacts if artifact.id == artifact_id), None)
        if selected and selected.projector and not images:
            return replace(selected, projector={})
        return selected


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
    if artifact.file != "" and not is_inside_repository(artifact.file):
        raise ValueError(f"file {artifact.file!r} is not a path inside repository {artifact.repo}")
    if not isinstance(artifact.companions, dict):
        raise ValueError("companions must map shard paths to SHA-256 digests")
    if not isinstance(artifact.projector, dict):
        raise ValueError("projector must map a filename to its SHA-256 digest")
    if artifact.projector:
        _check_projector(artifact)
    if artifact.companions:
        _check_shards(artifact)
    return artifact


def _check_projector(artifact: ModelArtifact) -> None:
    if not artifact.companions or len(artifact.projector) != 1:
        raise ValueError("a split checkpoint takes one projector")
    name, digest = next(iter(artifact.projector.items()))
    _check_shard(PurePosixPath("."), name, digest)
    if name in {PurePosixPath(path).name for path in (artifact.file, *artifact.companions)}:
        raise ValueError("the projector must differ from every shard")


def _check_shards(artifact: ModelArtifact) -> None:
    if not artifact.file or artifact.file in artifact.companions:
        raise ValueError("a split checkpoint needs a distinct primary file")
    parent = PurePosixPath(artifact.file).parent
    for name, digest in artifact.named_files().items():
        _check_shard(parent, name, digest)


def _check_shard(parent: PurePosixPath, name: str, digest: str | None) -> None:
    path = PurePosixPath(name)
    if not is_inside_repository(name) or path.parent != parent or str(path) != name:
        raise ValueError(f"shard {name!r} must be a canonical path beside the primary file")
    if not all(REPOSITORY_PART.fullmatch(part) for part in path.parts):
        raise ValueError(f"unsafe shard name in the mount or digest manifest: {name!r}")
    if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError(f"shard {name!r} needs its SHA-256 digest")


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
