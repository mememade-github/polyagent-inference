"""Model data: what a model is and which loadable variants it has (ARCHITECTURE.md section 4.1)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Mapping

DATA_DIR = Path(__file__).parent / "data"


class Trait(str, Enum):
    REASONING_MARKERS = "reasoning_markers"  # emits reasoning between known markers
    MTP_HEAD = "mtp_head"                    # ships a multi-token-prediction head


@dataclass(frozen=True)
class ModelArtifact:
    """One loadable variant of the weights."""

    id: str
    format: str                    # "gguf" | "safetensors"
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

    def artifact(self, artifact_id: str) -> ModelArtifact | None:
        return next((artifact for artifact in self.artifacts if artifact.id == artifact_id), None)


def model_from_dict(data: Mapping[str, object]) -> ModelSpec:
    reasoning = data.get("reasoning")
    return ModelSpec(
        name=data["name"],
        family=data["family"],
        artifacts=tuple(ModelArtifact(**artifact) for artifact in data["artifacts"]),
        traits=frozenset(Trait(trait) for trait in data.get("traits", ())),
        reasoning=ReasoningSpec(**reasoning) if reasoning else None,
        sampling=data.get("sampling", {}),
    )


def load_model(name: str, extra_dirs: tuple[Path, ...] = ()) -> ModelSpec:
    candidates = (Path(folder) / f"{name}.json" for folder in (*extra_dirs, DATA_DIR))
    path = next((candidate for candidate in candidates if candidate.is_file()), None)
    if path is None:
        raise FileNotFoundError(f"no model data file for {name!r}")
    return model_from_dict(json.loads(path.read_text(encoding="utf-8")))
