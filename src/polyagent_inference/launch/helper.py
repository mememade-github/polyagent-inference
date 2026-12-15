"""Run this command line in a container on the engine's network.

An engine on an internal network publishes no port, so `probe` and `serve` reach
it from a helper container on that network. The helper runs this package from
the source it was loaded from, sees the store and the models at the same paths
as the host, and publishes only the gateway's port, on loopback.
"""
from __future__ import annotations

import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import polyagent_inference

LOOPBACK = "127.0.0.1"
NAME_PREFIX = "polyagent-inference-helper-"
POLL_SECONDS = 2                 # how often `run_while` looks at the helper and the engine
REMOVE_POLL_SECONDS = 0.5        # how often a stopping helper's removal is repeated
PACKAGE_SOURCE = Path(polyagent_inference.__file__).resolve().parent.parent


@dataclass(frozen=True)
class Publication:
    """A port to publish on the host's loopback address, through a network that is not internal.

    Docker publishes no port for a container that is only on an internal network.
    """

    network: str
    port: int


@dataclass(frozen=True)
class Helper:
    network: str                        # the engine's network
    image: str
    writable: tuple[str, ...]           # host paths mounted read-write at the same path
    readable: tuple[str, ...]           # host paths mounted read-only at the same path
    bearer_env: str | None = None        # inherited by name, only for a direct engine client

    def arguments(self, role: str, command: Sequence[str]) -> list[str]:
        """`docker run` on the engine's network only; nothing is published."""
        return self._container("run", role, command, ["--network", self.network])

    def published_arguments(self, role: str, command: Sequence[str], publication: Publication) -> list[str]:
        """`docker create` on the publishing network, with the port on loopback; the engine's network is added later."""
        port = f"{LOOPBACK}:{publication.port}:{publication.port}"
        return self._container("create", role, command, ["--network", publication.network, "-p", port])

    def _container(self, verb: str, role: str, command: Sequence[str], reach: list[str]) -> list[str]:
        """`role` names the container, `polyagent-inference-helper-<role>`, so that it can be found and stopped."""
        mounts = [*(f"{path}:{path}" for path in self.writable),
                  *(f"{path}:{path}:ro" for path in (str(PACKAGE_SOURCE), *self.readable))]
        volumes = [text for mount in mounts for text in ("-v", mount)]
        user = ["--user", f"{os.getuid()}:{os.getgid()}"]      # files it writes into the store stay the caller's
        credential = ["-e", self.bearer_env] if self.bearer_env else []
        return [verb, "--rm", "-i", "--name", NAME_PREFIX + role, *reach, *user, *volumes, *credential,
                "-e", f"PYTHONPATH={PACKAGE_SOURCE}", "--entrypoint", "python3", self.image,
                "-m", "polyagent_inference.cli", *command]

    def run(self, role: str, command: Sequence[str]) -> int:
        """Run in the foreground on the engine's network; the helper's output is this command's output."""
        return subprocess.run(["docker", *self.arguments(role, command)]).returncode

    def run_while(self, role: str, command: Sequence[str], alive: Callable[[], bool]) -> int | None:
        """Run on the engine's network while `alive()` holds. The helper's exit status; None when `alive()` failed
        first, after the helper container has been removed."""
        process = subprocess.Popen(["docker", *self.arguments(role, command)])
        while process.poll() is None:
            if not alive():
                _remove_until_ended(NAME_PREFIX + role, process)
                return None
            time.sleep(POLL_SECONDS)
        return process.returncode

    def run_published(self, role: str, command: Sequence[str], publication: Publication) -> int:
        """Run in the foreground on both networks, with the port published on the host's loopback address."""
        name = NAME_PREFIX + role
        steps = [self.published_arguments(role, command, publication), ["network", "connect", self.network, name]]
        failed = [step for step in steps if subprocess.run(["docker", *step]).returncode != 0]
        if failed:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True)
            return 1
        return subprocess.run(["docker", "start", "-a", "-i", name]).returncode


def _remove_until_ended(name: str, process: subprocess.Popen) -> None:
    """Right after start the container may not exist yet, so the removal is repeated until its client has ended."""
    while process.poll() is None:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)
        time.sleep(REMOVE_POLL_SECONDS)
