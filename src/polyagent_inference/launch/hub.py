"""The model hub: a repository's files at a pinned revision, downloaded with resumption and checked one by one."""
from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import shutil
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Callable

from ..models.spec import is_inside_repository

HUB = "https://huggingface.co"
TOKEN_VARIABLE = "HF_TOKEN"          # the only place a token is read from; it is never printed or written
BLOCK_BYTES = 1 << 20
TIMEOUT_SECONDS = 60
PARTIAL_SUFFIX = ".part"
PARTIAL_CONTENT = 206
RANGE_NOT_SATISFIABLE = 416
NEXT_PAGE = re.compile(r'<([^>]+)>;\s*rel="next"')
SHA256 = re.compile(r"[0-9a-f]{64}")
GIT_OBJECT = re.compile(r"[0-9a-f]{40}")
TRANSFER_ERRORS = (OSError, http.client.HTTPException)   # a refused connection, an HTTP error, a cut response

Report = Callable[[str], None]


def silent(line: str) -> None:
    """A report that says nothing."""


@dataclass(frozen=True)
class Digest:
    """What a file's bytes must hash to: the sha256 of an LFS file, or the git blob id of any other file."""

    kind: str
    value: str
    algorithm: str
    header: bytes                    # hashed before the bytes: nothing for sha256, `blob <size>\0` for a blob id

    @classmethod
    def sha256(cls, value: str) -> Digest:
        return cls("sha256", value, "sha256", b"")

    @classmethod
    def git_blob(cls, value: str, size: int) -> Digest:
        return cls("git blob id", value, "sha1", f"blob {size}\0".encode("ascii"))

    def matches(self, path: Path) -> bool:
        digest = hashlib.new(self.algorithm, self.header)
        with open(path, "rb") as file:
            for block in iter(lambda: file.read(BLOCK_BYTES), b""):
                digest.update(block)
        return digest.hexdigest() == self.value


@dataclass(frozen=True)
class RemoteFile:
    """One file of a repository listing, with its size and the digest the listing gives for it."""

    path: str
    size: int
    digest: Digest

    @classmethod
    def from_entry(cls, entry: object) -> RemoteFile:
        """An entry in the hub's form; one without a path inside the repository, a size or a digest is refused."""
        if not isinstance(entry, dict):
            raise ValueError(f"a listed entry is not an object: {entry!r}")
        path, size, lfs = entry.get("path"), entry.get("size"), entry.get("lfs")
        if not is_inside_repository(path):
            raise ValueError(f"the hub lists a path outside the repository: {path!r}")
        if type(size) is not int or size < 0:
            raise ValueError(f"{path}: the listing gives no size")
        name = str(PurePosixPath(path))
        if lfs is not None:
            return cls(name, size, Digest.sha256(_listed_hash(lfs, SHA256, name)))
        return cls(name, size, Digest.git_blob(_listed_hash(entry, GIT_OBJECT, name), size))

    def entry(self) -> dict:
        """The file in the hub's form, as `from_entry` reads it back."""
        digest = {"lfs": {"oid": self.digest.value}} if self.digest.kind == "sha256" else {"oid": self.digest.value}
        return {"type": "file", "path": self.path, "size": self.size, **digest}


def _listed_hash(holder: object, pattern: re.Pattern, path: str) -> str:
    value = holder.get("oid") if isinstance(holder, dict) else None
    if not isinstance(value, str) or not pattern.fullmatch(value):
        raise ValueError(f"{path}: the listing gives no digest")
    return value


@dataclass(frozen=True)
class Listing:
    """The files of a repository at one revision: never empty, each with what `fetch` needs to check it."""

    files: tuple[RemoteFile, ...]

    @classmethod
    def from_entries(cls, entries: object) -> Listing:
        """Entries in the hub's form; directories are skipped, any other entry must be a usable file."""
        if not isinstance(entries, list):
            raise ValueError("the listing is not a list")
        files = tuple(RemoteFile.from_entry(entry) for entry in entries if not _is_directory(entry))
        if not files:
            raise ValueError("the listing names no file")
        return cls(files)

    def entries(self) -> list[dict]:
        return [remote.entry() for remote in self.files]


def read_json(text: str | bytes) -> object:
    """A JSON document; one nested too deeply to read fails like any other that does not parse."""
    try:
        return json.loads(text)
    except RecursionError as error:
        raise ValueError("the JSON is nested too deeply to read") from error


def _is_directory(entry: object) -> bool:
    return isinstance(entry, dict) and entry.get("type") == "directory"


class Hub:
    """Hugging Face Hub over the standard library's HTTP; the token comes from `HF_TOKEN` only."""

    def __init__(self, base_url: str = HUB):
        self.base_url = base_url
        self._token = os.environ.get(TOKEN_VARIABLE)

    def listing(self, repo: str, revision: str) -> Listing:
        """Every file of the repository at the revision, following the listing's pages. An answer that is not
        a usable listing fails, naming the listing's URL."""
        url = f"{self.base_url}/api/models/{repo}/tree/{revision}?recursive=true"
        try:
            return Listing.from_entries(self._entries(url))
        except ValueError as error:
            raise ValueError(f"listing: {url}: {error}") from error

    def _entries(self, url: str | None) -> list:
        entries = []
        while url:
            page, url = self._page(url)
            entries.extend(page)
        return entries

    def _page(self, url: str) -> tuple[list, str | None]:
        try:
            with self._open(url) as response:
                page, following = read_json(response.read()), _next_page(response.headers.get("Link", ""))
        except TRANSFER_ERRORS as error:
            raise RuntimeError(f"listing: {url}: {error}") from error
        if not isinstance(page, list):
            raise ValueError("a page of the listing is not a list")
        return page, following

    def file_url(self, repo: str, revision: str, path: str) -> str:
        return f"{self.base_url}/{repo}/resolve/{revision}/{urllib.parse.quote(path)}"

    def fetch(self, url: str, path: Path, digest: Digest | None, report: Report = silent) -> None:
        """Reuse a present file when its digest matches or none was declared.
        Replace a mismatched file only after the replacement passes verification."""
        present = path.is_file()
        if present and (digest is None or digest.matches(path)):
            report(_file_status("present", path, digest))
            return
        self.download(url, path, digest, report)
        if present:
            report(f"replaced: {path} did not match its {digest.kind} at the pinned revision")

    def download(self, url: str, path: Path, digest: Digest | None, report: Report = silent) -> None:
        """Install the downloaded file after checking any declared digest. Discard a mismatched partial file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + PARTIAL_SUFFIX)
        try:
            self._transfer(url, partial, report)
        except TRANSFER_ERRORS as error:
            raise RuntimeError(f"{path}: {url}: {error}") from error
        if digest and not digest.matches(partial):
            partial.unlink()
            raise ValueError(f"{path}: {url} does not match its {digest.kind}; the partial file was removed")
        partial.replace(path)
        report(_file_status("downloaded", path, digest))

    def _transfer(self, url: str, partial: Path, report: Report) -> None:
        """Continue a partial file from its size when the server answers the range; otherwise start again."""
        offset = partial.stat().st_size if partial.is_file() else 0
        try:
            response = self._open(url, offset)
        except urllib.error.HTTPError as error:
            if offset and error.code == RANGE_NOT_SATISFIABLE:
                return                               # every byte is already there; the digest decides
            raise
        resumed = response.status == PARTIAL_CONTENT
        report(_transfer_line(partial, offset, resumed))
        with response, open(partial, "ab" if resumed else "wb") as out:
            shutil.copyfileobj(response, out, BLOCK_BYTES)

    def _open(self, url: str, offset: int = 0):
        request = urllib.request.Request(url)
        if offset:
            request.add_header("Range", f"bytes={offset}-")
        if self._token:
            request.add_header("Authorization", f"Bearer {self._token}")
        return OPENER.open(request, timeout=TIMEOUT_SECONDS)


class SameHostRedirect(urllib.request.HTTPRedirectHandler):
    """Follows a redirect with the request's headers, but drops the token when the redirect leaves the host
    (and port) the request went to: the hub answers small files on its own host and large ones from another."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected and urllib.parse.urlsplit(newurl).netloc != urllib.parse.urlsplit(req.full_url).netloc:
            redirected.remove_header("Authorization")
        return redirected


OPENER = urllib.request.build_opener(SameHostRedirect)


def _next_page(link: str) -> str | None:
    found = NEXT_PAGE.search(link)
    return found.group(1) if found else None


def _file_status(action: str, path: Path, digest: Digest | None) -> str:
    verification = "and verified" if digest is not None else "(no digest declared)"
    return f"{action} {verification}: {path}"


def _transfer_line(partial: Path, offset: int, resumed: bool) -> str:
    if resumed:
        return f"resuming at byte {offset}: {partial}"
    if offset:
        return f"the server did not resume; starting again: {partial}"
    return f"downloading: {partial}"
