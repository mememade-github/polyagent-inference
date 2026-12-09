"""Local store: fetched checkpoints and files derived from them."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import urllib.request
from pathlib import Path
from typing import Callable, Iterable

from ..core.primitives import ArtifactRef
from ..models.spec import ModelArtifact
from ..models.vocabulary import read_vocabulary

HUB = "https://huggingface.co"
HOME_VARIABLE = "POLYAGENT_INFERENCE_HOME"
BLOCK_BYTES = 1 << 20
KEY_LENGTH = 24
DOWNLOAD_TIMEOUT_SECONDS = 60


def default_root() -> Path:
    configured = os.environ.get(HOME_VARIABLE)
    return Path(configured) if configured else Path.home() / ".local" / "share" / "polyagent-inference"


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        _digest_blocks(digest, file)
    return digest.hexdigest()


def _digest_blocks(digest, file) -> None:
    for block in iter(lambda: file.read(BLOCK_BYTES), b""):
        digest.update(block)


def download(url: str, path: Path, sha256: str | None) -> None:
    """The file takes its final name only when its digest matches; a mismatch leaves no file behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response, open(partial, "wb") as out:
        shutil.copyfileobj(response, out, BLOCK_BYTES)
    if sha256 and file_digest(partial) != sha256:
        partial.unlink()
        raise ValueError(f"{url} does not match the declared sha256")
    partial.rename(path)


MARKERS_FILE = "markers.json"


class Store:
    """Checkpoints at `<models directory>/<repository name>/`, and files derived from each checkpoint."""

    def __init__(self, root: Path | str | None = None, models_dir: Path | str | None = None):
        self.root = Path(root) if root else default_root()
        self.models_dir = Path(models_dir) if models_dir else self.root / "models"
        self._vocabularies: dict[Path, list[bytes]] = {}

    def checkpoint_folder(self, artifact: ModelArtifact) -> Path:
        return self.models_dir / artifact.folder()

    def checkpoint_path(self, artifact: ModelArtifact) -> Path:
        """The GGUF file inside the checkpoint's folder, or the folder itself for a safetensors checkpoint."""
        return self.checkpoint_folder(artifact) / artifact.file

    def derived_folder(self, artifact: ModelArtifact) -> Path:
        """Files derived from one checkpoint; an engine plugin reads them from a read-only mount of this folder."""
        return self.root / "derived" / artifact.folder()

    def fetch(self, artifact: ModelArtifact) -> Path:
        """Download a GGUF checkpoint at its pinned revision and check its digest when one is declared."""
        path = self.checkpoint_path(artifact)
        if not artifact.file:
            return self._present_folder(path)
        if not path.is_file():
            download(f"{HUB}/{artifact.repo}/resolve/{artifact.revision}/{artifact.file}", path, artifact.sha256)
            return path
        if artifact.sha256 and file_digest(path) != artifact.sha256:
            raise ValueError(f"{path} does not match the declared sha256")
        return path

    @staticmethod
    def _present_folder(path: Path) -> Path:
        if not path.is_dir():
            raise FileNotFoundError(f"fetching a checkpoint folder is not implemented; place it at {path}")
        return path

    def vocabulary(self, artifact: ModelArtifact) -> list[bytes]:
        path = self.checkpoint_path(artifact)
        if not path.exists():
            raise FileNotFoundError(f"checkpoint {artifact.repo} is not at {path}; {_how_to_place(artifact)}")
        if path not in self._vocabularies:
            self._vocabularies[path] = read_vocabulary(path)
        return self._vocabularies[path]

    def derived(self, technique: str, params: object, artifact: ModelArtifact,
                build: Callable[[], Iterable[int]]) -> ArtifactRef:
        """A list of token ids keyed on the technique, its parameters and the checkpoint revision."""
        identity = json.dumps([technique, params, artifact.repo, artifact.revision, artifact.file], default=str)
        key = f"{technique}-{hashlib.sha256(identity.encode('utf-8')).hexdigest()[:KEY_LENGTH]}"
        path = self.derived_folder(artifact) / f"{key}.json"
        if not path.is_file():
            _write_json(path, sorted(set(build())))
        return ArtifactRef(key=key, path=str(path))

    def markers(self, artifact: ModelArtifact, open_marker: str, close_marker: str) -> ArtifactRef:
        """The token ids of the reasoning markers, written next to the checkpoint's other derived files."""
        vocabulary = self.vocabulary(artifact)
        ids = {"open": _single_token(vocabulary, open_marker), "close": _single_token(vocabulary, close_marker)}
        path = self.derived_folder(artifact) / MARKERS_FILE
        _write_json(path, ids)
        return ArtifactRef(key=path.stem, path=str(path))


def _how_to_place(artifact: ModelArtifact) -> str:
    if artifact.file:
        return "run `fetch` first"
    return "place the checkpoint folder there (fetching a folder is not implemented)"


def _single_token(vocabulary: list[bytes], marker: str) -> int:
    matches = [token_id for token_id, token in enumerate(vocabulary) if token == marker.encode("utf-8")]
    if len(matches) != 1:
        raise ValueError(f"reasoning marker {marker!r} is not exactly one token of the vocabulary")
    return matches[0]


def _write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
