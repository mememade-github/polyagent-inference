"""The store's layout: `<models directory>/<repository name>/`, and derived files per checkpoint."""
import json

import pytest

from polyagent_inference.launch.store import Store, download
from polyagent_inference.models.spec import ModelArtifact
from tiny_tokenizer import CLOSE, OPEN, write_tokenizer_json

GGUF = ModelArtifact("q", "gguf", "owner/Tiny-GGUF", "0" * 40, "tiny.gguf")
FOLDER = ModelArtifact("w", "safetensors", "owner/Tiny-Thinker", "1" * 40, "")


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "home", tmp_path / "models")


def test_gguf_file_lives_in_its_repository_folder(store, tmp_path):
    assert store.checkpoint_path(GGUF) == tmp_path / "models" / "Tiny-GGUF" / "tiny.gguf"


def test_folder_checkpoint_is_the_repository_folder(store, tmp_path):
    assert store.checkpoint_path(FOLDER) == tmp_path / "models" / "Tiny-Thinker"


def test_models_directory_defaults_to_the_store_root(tmp_path):
    assert Store(tmp_path).checkpoint_path(GGUF) == tmp_path / "models" / "Tiny-GGUF" / "tiny.gguf"


def test_derived_files_are_kept_per_checkpoint(store, tmp_path):
    reference = store.derived("guard", ["Han"], FOLDER, lambda: [3, 1, 3])
    assert reference.path == str(tmp_path / "home" / "derived" / "Tiny-Thinker" / f"{reference.key}.json")


def test_derived_ids_are_sorted_and_unique(store):
    reference = store.derived("guard", ["Han"], FOLDER, lambda: [3, 1, 3])
    assert json.loads(open(reference.path).read()) == [1, 3]


def test_markers_are_written_as_token_ids(store):
    write_tokenizer_json(store.checkpoint_path(FOLDER), ["a", "b"], [OPEN, CLOSE])
    reference = store.markers(FOLDER, OPEN, CLOSE)
    assert json.loads(open(reference.path).read()) == {"open": 2, "close": 3}


def test_marker_that_is_not_one_token_is_refused(store):
    write_tokenizer_json(store.checkpoint_path(FOLDER), ["a"], [CLOSE])
    with pytest.raises(ValueError, match="not exactly one token"):
        store.markers(FOLDER, OPEN, CLOSE)


def test_fetching_a_folder_checkpoint_needs_it_in_place(store):
    with pytest.raises(FileNotFoundError, match="place it at"):
        store.fetch(FOLDER)


@pytest.fixture
def mismatched_download(tmp_path):
    source = tmp_path / "source.gguf"
    source.write_bytes(b"not the declared file")
    target = tmp_path / "store" / "file.gguf"
    with pytest.raises(ValueError, match="does not match the declared sha256"):
        download(source.as_uri(), target, "0" * 64)
    return target


def test_mismatched_download_leaves_no_file(mismatched_download):
    assert not mismatched_download.exists()


def test_mismatched_download_leaves_no_partial_file(mismatched_download):
    assert not mismatched_download.with_name(mismatched_download.name + ".part").exists()
