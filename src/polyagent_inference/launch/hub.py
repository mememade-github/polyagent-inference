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

HUB = "https://huggingface.co"
TOKEN_VARIABLE = "HF_TOKEN"          # the only place a token is read from; it is never printed or written
BLOCK_BYTES = 1 << 20
TIMEOUT_SECONDS = 60
PARTIAL_SUFFIX = ".part"
PARTIAL_CONTENT = 206
RANGE_NOT_SATISFIABLE = 416
NEXT_PAGE = re.compile(r'<([^>]+)>;\s*rel="next"')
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
    """One file of a repository listing, with the digest the listing gives for it."""

    path: str
    digest: Digest

    @classmethod
    def from_entry(cls, entry: dict) -> RemoteFile:
        path = PurePosixPath(entry["path"])
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"the hub lists a path outside the repository: {entry['path']!r}")
        lfs = entry.get("lfs")
        digest = Digest.sha256(lfs["oid"]) if lfs else Digest.git_blob(entry["oid"], entry["size"])
        return cls(str(path), digest)


class Hub:
    """Hugging Face Hub over the standard library's HTTP; the token comes from `HF_TOKEN` only."""

    def __init__(self, base_url: str = HUB):
        self.base_url = base_url
        self._token = os.environ.get(TOKEN_VARIABLE)

    def listing(self, repo: str, revision: str) -> list[dict]:
        """The entry of every file of the repository at the revision, following the listing's pages."""
        url, entries = f"{self.base_url}/api/models/{repo}/tree/{revision}?recursive=true", []
        while url:
            page, url = self._page(url)
            entries.extend(page)
        return [entry for entry in entries if entry["type"] == "file"]

    def _page(self, url: str) -> tuple[list, str | None]:
        try:
            with self._open(url) as response:
                return json.load(response), _next_page(response.headers.get("Link", ""))
        except TRANSFER_ERRORS as error:
            raise RuntimeError(f"listing: {url}: {error}") from error

    def file_url(self, repo: str, revision: str, path: str) -> str:
        return f"{self.base_url}/{repo}/resolve/{revision}/{urllib.parse.quote(path)}"

    def fetch(self, url: str, path: Path, digest: Digest | None, report: Report = silent) -> None:
        """A present file that matches is kept. Any other is downloaded beside it and replaces it only once the
        download matches, so a file that does not match stays as it was when the download fails."""
        present = path.is_file()
        if present and (digest is None or digest.matches(path)):
            report(f"present and verified: {path}")
            return
        self.download(url, path, digest, report)
        if present:
            report(f"replaced: {path} did not match its {digest.kind} at the pinned revision")

    def download(self, url: str, path: Path, digest: Digest | None, report: Report = silent) -> None:
        """The file takes its final name only when it matches; a mismatch leaves no partial file behind."""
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
        report(f"downloaded and verified: {path}")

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


def _transfer_line(partial: Path, offset: int, resumed: bool) -> str:
    if resumed:
        return f"resuming at byte {offset}: {partial}"
    if offset:
        return f"the server did not resume; starting again: {partial}"
    return f"downloading: {partial}"
