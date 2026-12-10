"""Local store: fetched checkpoints and files derived from them."""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Callable, Iterable

from ..core.primitives import ArtifactRef
from ..models.spec import ModelArtifact
from ..models.vocabulary import read_vocabulary
from .hub import PARTIAL_SUFFIX, Digest, Hub, Listing, Report, read_json, silent

HOME_VARIABLE = "POLYAGENT_INFERENCE_HOME"
KEY_LENGTH = 24
COMMIT = re.compile(r"[0-9a-f]{40}")


def default_root() -> Path:
    configured = os.environ.get(HOME_VARIABLE)
    return Path(configured) if configured else Path.home() / ".local" / "share" / "polyagent-inference"


MARKERS_FILE = "markers.json"
TAILS_FOLDER = "tails"          # the vLLM plugin reads a mask's tail rule from `tails/<mask key>.json`


class Store:
    """Checkpoints at `<models directory>/<repository name>/`, and files derived from each checkpoint."""

    def __init__(self, root: Path | str | None = None, models_dir: Path | str | None = None, hub: Hub | None = None):
        self.root = Path(root) if root else default_root()
        self.models_dir = Path(models_dir) if models_dir else self.root / "models"
        self.hub = hub or Hub()
        self._vocabularies: dict[Path, list[bytes]] = {}

    def checkpoint_folder(self, artifact: ModelArtifact) -> Path:
        return self.models_dir / artifact.folder()

    def checkpoint_path(self, artifact: ModelArtifact) -> Path:
        """The GGUF file inside the checkpoint's folder, or the folder itself for a safetensors checkpoint."""
        return self.checkpoint_folder(artifact) / artifact.file

    def derived_folder(self, artifact: ModelArtifact) -> Path:
        """Files derived from one checkpoint; an engine plugin reads them from a read-only mount of this folder."""
        return self.root / "derived" / artifact.folder()

    def fetch(self, artifact: ModelArtifact, report: Report = silent) -> Path:
        """The checkpoint at its pinned revision: a GGUF file checked against its declared sha256, or every file of
        a safetensors repository checked against the hub's listing. Files already present and matching are kept.
        Every file the path holds when this returns was checked; a listing that names no file is never used."""
        if artifact.file:
            path = self.checkpoint_path(artifact)
            digest = Digest.sha256(artifact.sha256) if artifact.sha256 else None
            self.hub.fetch(self.hub.file_url(artifact.repo, artifact.revision, artifact.file), path, digest, report)
            return path
        folder = self.checkpoint_folder(artifact)
        for remote in self.listing(artifact, report).files:
            url = self.hub.file_url(artifact.repo, artifact.revision, remote.path)
            self.hub.fetch(url, folder / remote.path, remote.digest, report)
        return folder

    def listing(self, artifact: ModelArtifact, report: Report = silent) -> Listing:
        """The hub's listing of the pinned commit, read from the hub once and then from the derived files: a commit
        does not change, so a later fetch contacts the hub only to download a file. A kept listing that is not
        a usable listing (it does not parse, names no file, or an entry lacks its path, size or digest) is read from
        the hub again."""
        if not COMMIT.fullmatch(artifact.revision):
            raise ValueError(f"{artifact.repo}: revision {artifact.revision!r} is not a full commit id; a folder "
                             "checkpoint must pin one, because its listing is kept")
        path = self.derived_folder(artifact) / f"listing-{artifact.revision}.json"
        listing = _kept_listing(path, report)
        if listing is None:
            listing = self.hub.listing(artifact.repo, artifact.revision)
            _write_json(path, listing.entries())
        return listing

    def vocabulary(self, artifact: ModelArtifact) -> list[bytes]:
        path = self.checkpoint_path(artifact)
        if not path.exists():
            raise FileNotFoundError(f"checkpoint {artifact.repo} is not at {path}; run `fetch` first")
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

    @staticmethod
    def companion(reference: ArtifactRef, folder: str, build: Callable[[], object]) -> Path:
        """A file that belongs to a derived file: `<folder>/<its key>.json` beside it, written once."""
        path = Path(reference.path).parent / folder / f"{reference.key}.json"
        if not path.is_file():
            _write_json(path, build())
        return path

    def markers(self, artifact: ModelArtifact, open_marker: str, close_marker: str) -> ArtifactRef:
        """The token ids of the reasoning markers, written next to the checkpoint's other derived files."""
        vocabulary = self.vocabulary(artifact)
        ids = {"open": _single_token(vocabulary, open_marker), "close": _single_token(vocabulary, close_marker)}
        path = self.derived_folder(artifact) / MARKERS_FILE
        _write_json(path, ids)
        return ArtifactRef(key=path.stem, path=str(path))


def _single_token(vocabulary: list[bytes], marker: str) -> int:
    matches = [token_id for token_id, token in enumerate(vocabulary) if token == marker.encode("utf-8")]
    if len(matches) != 1:
        raise ValueError(f"reasoning marker {marker!r} is not exactly one token of the vocabulary")
    return matches[0]


def _kept_listing(path: Path, report: Report) -> Listing | None:
    if not path.is_file():
        return None
    try:
        return Listing.from_entries(read_json(path.read_text(encoding="utf-8")))
    except ValueError as problem:
        report(f"the kept listing {path} is not usable ({problem}); reading it from the hub again")
        return None


def _write_json(path: Path, data: object) -> None:
    """Written beside the file, then put in its place: a write cut short never leaves a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    written = path.with_name(path.name + PARTIAL_SUFFIX)
    written.write_text(json.dumps(data), encoding="utf-8")
    written.replace(path)
