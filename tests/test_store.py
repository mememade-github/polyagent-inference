"""The store's layout: `<models directory>/<repository name>/`, derived files per checkpoint, and `fetch` against a
hub served from this process."""
import hashlib
import json
import re
import socket
import threading
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from polyagent_inference.launch import hub as hub_module
from polyagent_inference.launch.hub import Digest, Hub, Listing
from polyagent_inference.launch.store import Store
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


def test_a_companion_file_lies_in_its_folder_beside_the_derived_file(store, tmp_path):
    reference = store.derived("guard", ["Han"], FOLDER, lambda: [1])
    path = store.companion(reference, "tails", lambda: {"tails": {}})
    assert path == tmp_path / "home" / "derived" / "Tiny-Thinker" / "tails" / f"{reference.key}.json"


def test_a_companion_file_is_written_once(store):
    reference = store.derived("guard", ["Han"], FOLDER, lambda: [1])
    store.companion(reference, "tails", lambda: {"first": 1})
    assert json.loads(store.companion(reference, "tails", lambda: {"second": 2}).read_text()) == {"first": 1}


def test_markers_are_written_as_token_ids(store):
    write_tokenizer_json(store.checkpoint_path(FOLDER), ["a", "b"], [OPEN, CLOSE])
    reference = store.markers(FOLDER, OPEN, CLOSE)
    assert json.loads(open(reference.path).read()) == {"open": 2, "close": 3}


def test_marker_that_is_not_one_token_is_refused(store):
    write_tokenizer_json(store.checkpoint_path(FOLDER), ["a"], [CLOSE])
    with pytest.raises(ValueError, match="not exactly one token"):
        store.markers(FOLDER, OPEN, CLOSE)


# Fetching, against a hub in this process: a listing in two pages, files served with or without byte ranges.

WEIGHTS = b"weights " * 1000
CONFIG = b'{"tiny": true}'
NOTES = b"notes"
LISTED = {"model.safetensors": WEIGHTS, "config.json": CONFIG, "docs/notes.md": NOTES}


def lfs_entry(path: str, content: bytes) -> dict:
    return {"type": "file", "path": path, "size": len(content), "oid": "0" * 40,
            "lfs": {"oid": hashlib.sha256(content).hexdigest(), "size": len(content)}}


def blob_entry(path: str, content: bytes) -> dict:
    blob_id = hashlib.sha1(b"blob %d\0" % len(content) + content).hexdigest()
    return {"type": "file", "path": path, "size": len(content), "oid": blob_id}


class FakeHub(BaseHTTPRequestHandler):
    """Serves FOLDER's listing and files; the class attributes are set per test by the fixture."""

    pages: list = []
    files: dict = {}
    ranges = True
    seen: list = []
    redirect_to = None             # a base URL: a file is then answered with a redirect to `<base>/cdn/<file>`

    def do_GET(self):
        self.seen.append((self.path, self.headers.get("Range"), self.headers.get("Authorization")))
        if "/tree/" in self.path:
            self._listing()
            return
        name = re.split(f"/resolve/{FOLDER.revision}/|/cdn/", self.path)[-1]
        if self.redirect_to and "/resolve/" in self.path:
            self._send(307, b"", {"Location": f"{self.redirect_to}/cdn/{name}"})
            return
        if name not in self.files:
            self._send(404, b"")
            return
        content = self.files[name]
        start = int(self.headers["Range"].removeprefix("bytes=").rstrip("-")) if self.headers["Range"] else 0
        if not self.ranges or start == 0:
            self._send(200, content)
            return
        status = 206 if start < len(content) else 416
        self._send(status, content[start:])

    def _listing(self):
        page = 1 if "cursor=2" in self.path else 0
        following = f"{self._base()}/api/models/{FOLDER.repo}/tree/{FOLDER.revision}?recursive=true&cursor=2"
        follow = {"Link": f'<{following}>; rel="next"'} if page == 0 else {}
        self._send(200, json.dumps(self.pages[page]).encode(), follow)

    def _base(self):
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def _send(self, status, body, headers=None):
        self.send_response(status)
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *arguments):
        pass


def serve():
    running = ThreadingHTTPServer(("127.0.0.1", 0), FakeHub)
    threading.Thread(target=running.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{running.server_address[1]}"
    running.shutdown()
    running.server_close()


@pytest.fixture
def hub(monkeypatch):
    FakeHub.pages = [[lfs_entry("model.safetensors", WEIGHTS), {"type": "directory", "path": "docs"}],
                     [blob_entry("config.json", CONFIG), blob_entry("docs/notes.md", NOTES)]]
    FakeHub.files, FakeHub.ranges, FakeHub.seen, FakeHub.redirect_to = dict(LISTED), True, [], None
    monkeypatch.delenv(hub_module.TOKEN_VARIABLE, raising=False)
    yield from serve()


@pytest.fixture
def other_host(hub):
    """A second server: another host and port to the client."""
    yield from serve()


@pytest.fixture
def closed_port():
    """A hub address that refuses every connection."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    return f"http://127.0.0.1:{port}"


@pytest.fixture
def fetching(hub, tmp_path):
    return Store(tmp_path / "home", tmp_path / "models", Hub(hub))


def fetched_files(folder) -> dict:
    return {str(path.relative_to(folder)): path.read_bytes() for path in folder.rglob("*") if path.is_file()}


def file_requests() -> list:
    return [seen for seen in FakeHub.seen if "/resolve/" in seen[0]]


def test_fetch_downloads_every_file_the_listing_pages_name(fetching):
    assert fetched_files(fetching.fetch(FOLDER)) == LISTED


def test_fetch_again_downloads_nothing(fetching):
    fetching.fetch(FOLDER)
    FakeHub.seen.clear()
    fetching.fetch(FOLDER)
    assert file_requests() == []


@pytest.fixture
def interrupted(fetching):
    """A download of the weights cut after 100 bytes."""
    partial = fetching.checkpoint_folder(FOLDER) / "model.safetensors.part"
    partial.parent.mkdir(parents=True)
    partial.write_bytes(WEIGHTS[:100])
    return fetching


def test_an_interrupted_file_is_asked_for_from_its_size(interrupted):
    interrupted.fetch(FOLDER)
    assert [ranged for path, ranged, _ in file_requests() if path.endswith("/model.safetensors")] == ["bytes=100-"]


def test_an_interrupted_file_is_completed(interrupted):
    assert fetched_files(interrupted.fetch(FOLDER)) == LISTED


def test_a_server_that_ignores_the_range_restarts_the_file(interrupted):
    FakeHub.ranges = False
    assert fetched_files(interrupted.fetch(FOLDER)) == LISTED


def test_a_partial_file_with_every_byte_is_checked_and_kept(fetching):
    partial = fetching.checkpoint_folder(FOLDER) / "model.safetensors.part"
    partial.parent.mkdir(parents=True)
    partial.write_bytes(WEIGHTS)
    assert fetched_files(fetching.fetch(FOLDER)) == LISTED


@pytest.fixture
def mismatched_weights(fetching):
    FakeHub.files["model.safetensors"] = b"other weights"
    with pytest.raises(ValueError, match="does not match its sha256"):
        fetching.fetch(FOLDER)
    return fetching.checkpoint_folder(FOLDER)


def test_weights_that_do_not_match_their_sha256_leave_no_file(mismatched_weights):
    assert [path.name for path in mismatched_weights.iterdir() if path.name.startswith("model")] == []


def test_a_small_file_is_checked_against_its_git_blob_id(fetching):
    FakeHub.files["config.json"] = b'{"tiny": false}'
    with pytest.raises(ValueError, match="does not match its git blob id"):
        fetching.fetch(FOLDER)


@pytest.fixture
def corrupted(fetching):
    """A complete folder in which two files were changed afterwards."""
    folder = fetching.fetch(FOLDER)
    (folder / "config.json").write_bytes(b'{"tiny": 0}')
    (folder / "model.safetensors").write_bytes(b"changed weights")
    return folder


def test_one_fetch_replaces_every_present_file_that_does_not_match(corrupted, fetching):
    assert fetched_files(fetching.fetch(FOLDER)) == LISTED


def test_each_replaced_file_is_reported(corrupted, fetching):
    lines = []
    fetching.fetch(FOLDER, lines.append)
    assert len([line for line in lines if line.startswith("replaced: ")]) == 2


@pytest.fixture
def failed_replacement(corrupted, fetching):
    del FakeHub.files["config.json"]
    with pytest.raises(RuntimeError) as failure:
        fetching.fetch(FOLDER)
    return str(failure.value)


def test_a_file_whose_replacement_fails_keeps_its_old_content(failed_replacement, corrupted):
    assert (corrupted / "config.json").read_bytes() == b'{"tiny": 0}'


def test_an_http_error_names_the_file_and_its_url(failed_replacement, corrupted, hub):
    assert f"{corrupted / 'config.json'}: {hub}/{FOLDER.repo}/resolve/{FOLDER.revision}/config.json: HTTP Error 404" \
        in failed_replacement


def test_a_refused_connection_names_the_file_and_its_url(corrupted, tmp_path, closed_port):
    offline = Store(tmp_path / "home", tmp_path / "models", Hub(closed_port))
    with pytest.raises(RuntimeError, match=re.escape(
            f"{corrupted / 'model.safetensors'}: {closed_port}/{FOLDER.repo}/resolve/{FOLDER.revision}/model.safetensors: "
            "<urlopen error [Errno 111] Connection refused>")):
        offline.fetch(FOLDER)


def test_a_refused_listing_names_the_listing_and_its_url(tmp_path, closed_port):
    offline = Store(tmp_path / "home", tmp_path / "models", Hub(closed_port))
    with pytest.raises(RuntimeError, match=re.escape(f"listing: {closed_port}/api/models/{FOLDER.repo}/tree/")):
        offline.fetch(FOLDER)


def test_a_complete_folder_is_verified_again_without_the_hub(fetching, tmp_path, closed_port):
    fetching.fetch(FOLDER)
    offline = Store(tmp_path / "home", tmp_path / "models", Hub(closed_port))
    assert fetched_files(offline.fetch(FOLDER)) == LISTED


def kept_listing(store):
    return store.derived_folder(FOLDER) / f"listing-{FOLDER.revision}.json"


@pytest.fixture
def truncated_listing(fetching):
    fetching.fetch(FOLDER)
    listing = kept_listing(fetching)
    listing.write_bytes(listing.read_bytes()[:20])
    return fetching


def test_a_kept_listing_that_does_not_parse_is_read_again(truncated_listing):
    assert fetched_files(truncated_listing.fetch(FOLDER)) == LISTED


def test_a_kept_listing_that_does_not_parse_is_reported(truncated_listing):
    lines = []
    truncated_listing.fetch(FOLDER, lines.append)
    assert lines[0].startswith(f"the kept listing {kept_listing(truncated_listing)} is not usable (")


def keep_listing(store, content) -> None:
    """A listing kept before any fetch, as the auditor placed one, with no checkpoint folder."""
    kept_listing(store).parent.mkdir(parents=True)
    kept_listing(store).write_text(json.dumps(content), encoding="utf-8")


UNUSABLE_LISTINGS = {
    "empty": [],
    "only a directory": [{"type": "directory", "path": "docs"}],
    "not a list": {"model.safetensors": 1},
    "an entry without its digest": [{"type": "file", "path": "config.json", "size": len(CONFIG)}],
    "an entry without its size": [{**blob_entry("config.json", CONFIG), "size": None}],
    "a path with a NUL byte": [{**blob_entry("config.json", CONFIG), "path": "config\0.json"}],
}
DEEPLY_NESTED = "[" * 100_000 + "]" * 100_000


@pytest.mark.parametrize("content", UNUSABLE_LISTINGS.values(), ids=UNUSABLE_LISTINGS.keys())
def test_an_unusable_kept_listing_is_read_from_the_hub_again(fetching, content):
    keep_listing(fetching, content)
    assert fetched_files(fetching.fetch(FOLDER)) == LISTED


def test_a_deeply_nested_kept_listing_is_reported_then_read_from_the_hub_again(fetching):
    keep_listing(fetching, [])
    kept_listing(fetching).write_text(DEEPLY_NESTED, encoding="utf-8")
    lines = []
    folder = fetching.fetch(FOLDER, lines.append)
    assert (lines[0].startswith(f"the kept listing {kept_listing(fetching)} is not usable ("),
            fetched_files(folder)) == (True, LISTED)


def test_a_negative_size_in_a_listing_entry_is_refused():
    with pytest.raises(ValueError, match="model.safetensors: the listing gives no size"):
        Listing.from_entries([{**lfs_entry("model.safetensors", WEIGHTS), "size": -1}])


def test_an_unusable_kept_listing_is_rewritten_from_the_hub(fetching):
    keep_listing(fetching, [])
    fetching.fetch(FOLDER)
    assert len(json.loads(kept_listing(fetching).read_text())) == len(LISTED)


def test_an_empty_kept_listing_without_the_hub_fails_instead_of_returning_the_folder(tmp_path, closed_port):
    offline = Store(tmp_path / "home", tmp_path / "models", Hub(closed_port))
    keep_listing(offline, [])
    with pytest.raises(RuntimeError, match="listing: "):
        offline.fetch(FOLDER)


def test_a_hub_listing_that_names_no_file_fails_naming_its_url(fetching, hub):
    FakeHub.pages = [[{"type": "directory", "path": "docs"}], []]
    with pytest.raises(ValueError, match=re.escape(f"listing: {hub}/api/models/{FOLDER.repo}/tree/{FOLDER.revision}")
                       + ".*names no file"):
        fetching.fetch(FOLDER)


def test_a_hub_listing_entry_without_a_digest_fails_naming_the_listing_url(fetching, hub):
    FakeHub.pages[0][0]["lfs"]["oid"] = "not a sha256"
    with pytest.raises(ValueError, match=re.escape(f"listing: {hub}/api/models/") + ".*model.safetensors: the listing "
                       "gives no digest"):
        fetching.fetch(FOLDER)


def test_a_hub_page_that_is_not_a_list_fails_naming_the_listing_url(fetching, hub):
    FakeHub.pages = [5, []]
    with pytest.raises(ValueError, match=re.escape(f"listing: {hub}/api/models/{FOLDER.repo}/tree/{FOLDER.revision}")
                       + ".*not a list"):
        fetching.fetch(FOLDER)


def test_a_hub_listing_path_with_a_nul_byte_fails_naming_the_listing_url(fetching, hub):
    FakeHub.pages[1][0]["path"] = "config\0.json"
    with pytest.raises(ValueError, match=re.escape(f"listing: {hub}/api/models/") + ".*outside the repository"):
        fetching.fetch(FOLDER)


def test_a_deeply_nested_hub_listing_fails_naming_its_url(fetching, hub, monkeypatch):
    monkeypatch.setattr(FakeHub, "_listing", lambda self: self._send(200, DEEPLY_NESTED.encode()))
    with pytest.raises(ValueError, match=re.escape(f"listing: {hub}/api/models/") + ".*nested too deeply"):
        fetching.fetch(FOLDER)


def test_a_hub_listing_that_does_not_parse_fails_naming_its_url(fetching, hub, monkeypatch):
    monkeypatch.setattr(FakeHub, "_listing", lambda self: self._send(200, b"<html>"))
    with pytest.raises(ValueError, match=re.escape(f"listing: {hub}/api/models/")):
        fetching.fetch(FOLDER)


def test_a_listing_write_cut_short_leaves_no_listing(fetching, monkeypatch):
    def cut_short(path, text, encoding=None):
        with open(path, "w", encoding=encoding) as file:
            file.write(text[:20])
        raise OSError("disk full")

    monkeypatch.setattr(Path, "write_text", cut_short)
    with pytest.raises(OSError):
        fetching.fetch(FOLDER)
    assert not kept_listing(fetching).exists()


def test_a_folder_revision_that_is_not_a_commit_id_is_refused(fetching):
    with pytest.raises(ValueError, match="not a full commit id"):
        fetching.fetch(ModelArtifact("w", "safetensors", FOLDER.repo, "main", ""))


def test_a_listed_path_outside_the_repository_is_refused(fetching):
    FakeHub.pages[1].append(blob_entry("../escape.txt", NOTES))
    with pytest.raises(ValueError, match="outside the repository"):
        fetching.fetch(FOLDER)


def test_no_token_is_sent_without_hf_token(fetching):
    fetching.fetch(FOLDER)
    assert {authorization for _, _, authorization in FakeHub.seen} == {None}


@pytest.fixture
def with_token(hub, tmp_path, monkeypatch):
    monkeypatch.setenv(hub_module.TOKEN_VARIABLE, "secret")
    return Store(tmp_path / "home", tmp_path / "models", Hub(hub))


def test_the_token_comes_from_hf_token(with_token):
    with_token.fetch(FOLDER)
    assert {authorization for _, _, authorization in FakeHub.seen} == {"Bearer secret"}


def redirected_authorizations() -> set:
    return {authorization for path, _, authorization in FakeHub.seen if path.startswith("/cdn/")}


def test_the_token_follows_a_redirect_on_the_same_host(with_token, hub):
    FakeHub.redirect_to = hub
    with_token.fetch(FOLDER)
    assert redirected_authorizations() == {"Bearer secret"}


def test_the_token_is_dropped_on_a_redirect_to_another_host(with_token, other_host):
    FakeHub.redirect_to = other_host
    with_token.fetch(FOLDER)
    assert redirected_authorizations() == {None}


def test_a_gguf_checkpoint_is_one_file_checked_against_its_declared_sha256(hub, tmp_path):
    FakeHub.files["tiny.gguf"] = b"gguf"
    declared = ModelArtifact("q", "gguf", "owner/Tiny-Thinker", FOLDER.revision, "tiny.gguf",
                             hashlib.sha256(b"gguf").hexdigest())
    assert Store(tmp_path, hub=Hub(hub)).fetch(declared).read_bytes() == b"gguf"


def test_fetch_without_a_gguf_digest_reports_the_download_and_reuse(hub, tmp_path):
    FakeHub.files["tiny.gguf"] = b"gguf"
    artifact = ModelArtifact("q", "gguf", "owner/Tiny-Thinker", FOLDER.revision, "tiny.gguf")
    store = Store(tmp_path, hub=Hub(hub))
    messages = []
    target = store.fetch(artifact, messages.append)
    store.fetch(artifact, messages.append)
    assert messages[-2:] == [f"downloaded (no digest declared): {target}", f"present (no digest declared): {target}"]


@pytest.fixture
def mismatched_download(tmp_path):
    source = tmp_path / "source.gguf"
    source.write_bytes(b"not the declared file")
    target = tmp_path / "store" / "file.gguf"
    with pytest.raises(ValueError, match="does not match its sha256"):
        Hub().download(source.as_uri(), target, Digest.sha256("0" * 64))
    return target


def test_mismatched_download_leaves_no_file(mismatched_download):
    assert not mismatched_download.exists()


def test_mismatched_download_leaves_no_partial_file(mismatched_download):
    assert not mismatched_download.with_name(mismatched_download.name + ".part").exists()


def test_split_fetch_checks_both_shards_and_repairs_only_the_corrupt_one(fetching):
    first, second = "quant/first.gguf", "quant/second.gguf"
    FakeHub.files.update({first: WEIGHTS, second: CONFIG})
    split = ModelArtifact("split", "gguf", FOLDER.repo, FOLDER.revision, first, hashlib.sha256(WEIGHTS).hexdigest(),
                          companions={second: hashlib.sha256(CONFIG).hexdigest()})
    root = fetching.checkpoint_folder(split)
    assert fetching.fetch(split) == root / first
    assert fetched_files(root) == {first: WEIGHTS, second: CONFIG}
    (root / second).write_bytes(NOTES)
    FakeHub.seen.clear()
    fetching.fetch(split)
    assert [path for path, _, _ in file_requests()] == [f"/{FOLDER.repo}/resolve/{FOLDER.revision}/{second}"]
    assert (root / second).read_bytes() == CONFIG


@pytest.mark.parametrize("other", ["../other", "quant/../other", "quant/first", "quant//first", "/quant/other"])
def test_a_shard_cannot_escape_or_repeat_the_primary_file(other):
    from polyagent_inference.models.spec import model_from_dict

    split = dict(id="split", format="gguf", repo=GGUF.repo, revision=GGUF.revision, file="quant/first",
                 sha256="1" * 64, companions={other: "2" * 64})
    with pytest.raises(ValueError, match="primary file"):
        model_from_dict(dict(name="x", family="x", artifacts=[split]))


def test_root_projector_is_fetched_beside_the_split_weights(fetching):
    from polyagent_inference.models.spec import model_from_dict

    files = {"quant/first": WEIGHTS, "quant/second": CONFIG, "projector": NOTES}
    FakeHub.files.update(files)
    digests = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    split = dict(id="split", format="gguf", repo=FOLDER.repo, revision=FOLDER.revision, file="quant/first",
                 sha256=digests["quant/first"], companions={"quant/second": digests["quant/second"]},
                 projector={"projector": digests["projector"]})
    model = model_from_dict(dict(name="x", family="x", artifacts=[split]))
    fetching.fetch(model.artifact("split"))
    primary = fetching.fetch(model.artifact("split", images=True))
    assert fetched_files(primary.parent) == {"first": WEIGHTS, "second": CONFIG, "projector": NOTES}


@pytest.mark.parametrize("name", ["../projector", "first", "second", "tmp/part", "."])
def test_projector_cannot_escape_or_overwrite_a_shard(name):
    from polyagent_inference.models.spec import model_from_dict

    split = dict(id="split", format="gguf", repo=FOLDER.repo, revision=FOLDER.revision, file="quant/first",
                 sha256="1" * 64, companions={"quant/second": "2" * 64}, projector={name: "3" * 64})
    with pytest.raises(ValueError):
        model_from_dict(dict(name="x", family="x", artifacts=[split]))


def test_split_projector_needs_a_primary_path():
    from polyagent_inference.models.spec import model_from_dict

    split = dict(id="split", format="gguf", repo=FOLDER.repo, revision=FOLDER.revision, file=None,
                 companions={"quant/second": "2" * 64}, projector={"projector": "3" * 64})
    with pytest.raises(ValueError, match="file"):
        model_from_dict(dict(name="x", family="x", artifacts=[split]))
