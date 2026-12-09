"""Turn a LaunchSpec into a running container, or into a Compose file (ARCHITECTURE.md section 6).

The engine's port is never published on a routable address: the container
joins a named network, or publishes on the host's loopback address.
"""
from __future__ import annotations

import json
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from ..core.engine import LaunchSpec, Mount
from ..http import OK_STATUS, request_json

MODELS_SOURCE = "models"
PLUGINS_SOURCE = "plugins"
LOOPBACK = "127.0.0.1"
ERROR_TAIL_CHARACTERS = 800
HEALTH_POLL_SECONDS = 1
HEALTH_REQUEST_SECONDS = 5
LOG_TIME_FORMAT = "%Y%m%dT%H%M%SZ"


def docker(*arguments: str) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", *arguments], capture_output=True, text=True)


def docker_checked(*arguments: str) -> str:
    result = docker(*arguments)
    if result.returncode != 0:
        raise RuntimeError(f"docker {' '.join(arguments[:2])} failed: {result.stderr.strip()[-ERROR_TAIL_CHARACTERS:]}")
    return result.stdout.strip()


def is_volume(models: str) -> bool:
    """A models source that is not an absolute host path names a Docker volume."""
    return not Path(models).is_absolute()


# The models volume.

def volume_holds(volume: str, image: str, checkpoint: Path, folder: str) -> bool:
    """Whether the volume holds the checkpoint: a file of the same size, or a folder of that name."""
    target = f"/{MODELS_SOURCE}/{folder}" + (f"/{checkpoint.name}" if checkpoint.is_file() else "")
    result = docker("run", "--rm", "--entrypoint", "stat", "-v", f"{volume}:/{MODELS_SOURCE}:ro", image,
                    "-c", "%F %s", target)
    expected = f"regular file {checkpoint.stat().st_size}" if checkpoint.is_file() else "directory"
    return result.returncode == 0 and result.stdout.strip().startswith(expected)


def put_in_volume(volume: str, image: str, checkpoint: Path, folder: str) -> bool:
    """Copy the checkpoint's folder into the volume unless the volume holds it. Returns whether it copied."""
    docker_checked("volume", "create", volume)
    if volume_holds(volume, image, checkpoint, folder):
        return False
    helper = docker_checked("create", "-v", f"{volume}:/{MODELS_SOURCE}", image)
    try:
        source = checkpoint.parent if checkpoint.is_file() else checkpoint
        docker_checked("cp", str(source), f"{helper}:/{MODELS_SOURCE}/")
    finally:
        docker("rm", "-f", helper)
    return True


@dataclass(frozen=True)
class Placement:
    """Where a launch runs: what the logical mount sources are bound to and how the engine is reached."""

    models: str                    # a volume name or an absolute host directory
    network: str | None = None     # a container network; None publishes on the host's loopback address
    plugins: str | None = None     # host directory that holds this repository's engine plugins

    def volume_argument(self, mount: Mount) -> str:
        binders = {MODELS_SOURCE: self._models_argument, PLUGINS_SOURCE: self._plugins_argument}
        return binders.get(mount.source, _path_argument)(mount)

    def _models_argument(self, mount: Mount) -> str:
        """A volume is mounted whole; of a host directory only the checkpoint's folder is mounted."""
        if is_volume(self.models):
            return f"{self.models}:{mount.target}:ro"
        return f"{self.models}/{mount.folder}:{mount.target}/{mount.folder}:ro"

    def _plugins_argument(self, mount: Mount) -> str:
        if not self.plugins:
            raise ValueError("this launch loads an engine plugin; give the plugins directory")
        return f"{self.plugins}:{mount.target}:ro"

    def reach_arguments(self, spec: LaunchSpec) -> list[str]:
        if self.network:
            return ["--network", self.network]
        return ["-p", f"{LOOPBACK}:{spec.port}:{spec.port}"]

    def base_url(self, spec: LaunchSpec) -> str:
        host = spec.name if self.network else LOOPBACK
        return f"http://{host}:{spec.port}"


def _path_argument(mount: Mount) -> str:
    return f"{mount.source}:{mount.target}:ro"


def resource_arguments(spec: LaunchSpec) -> list[str]:
    """GPU access, shared memory and limits; each only when the spec asks for it."""
    wanted = [("--gpus", "all" if spec.gpus else None), ("--shm-size", _gigabytes(spec.shm_gb)),
              ("--cpus", None if spec.cpus is None else f"{spec.cpus:g}"), ("--memory", _gigabytes(spec.memory_gb))]
    return [text for flag, value in wanted if value is not None for text in (flag, value)]


def _gigabytes(amount: float | None) -> str | None:
    """`16g` for 16 GB; None when no amount is given."""
    if amount is None:
        return None
    return f"{amount:g}g"


def run_arguments(spec: LaunchSpec, placement: Placement) -> list[str]:
    environment = [text for name, value in spec.environment.items() for text in ("-e", f"{name}={value}")]
    volumes = [text for mount in spec.mounts for text in ("-v", placement.volume_argument(mount))]
    reach = placement.reach_arguments(spec)
    return ["run", "-d", "--name", spec.name, *reach, *resource_arguments(spec), *environment, *volumes,
            spec.image, *spec.arguments]


def start(spec: LaunchSpec, placement: Placement) -> None:
    docker_checked(*run_arguments(spec, placement))


def wait_until_healthy(spec: LaunchSpec, placement: Placement) -> str:
    """Wait until the started container's health check answers. Returns its base URL."""
    url = placement.base_url(spec)
    deadline = time.time() + spec.start_timeout_seconds
    while not _healthy(url + spec.health_path):
        _require_running(spec.name)
        _require_time(deadline, spec.start_timeout_seconds)
        time.sleep(HEALTH_POLL_SECONDS)
    return url


def _healthy(url: str) -> bool:
    try:
        status, _ = request_json("GET", url, timeout=HEALTH_REQUEST_SECONDS)
    except OSError:
        return False
    return status == OK_STATUS


def is_running(name: str) -> bool:
    return docker("inspect", "-f", "{{.State.Running}}", name).stdout.strip() == "true"


def _require_running(name: str) -> None:
    if is_running(name):
        return
    logs = docker("logs", "--tail", "20", name)
    raise RuntimeError(f"the engine container stopped: {(logs.stderr or logs.stdout).strip()[-ERROR_TAIL_CHARACTERS:]}")


def save_log(name: str, folder: Path) -> Path:
    """The container's whole log, its output and error streams as Docker interleaves them, in a new file."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}-{time.strftime(LOG_TIME_FORMAT, time.gmtime())}.log"
    logs = subprocess.run(["docker", "logs", name], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    path.write_bytes(logs.stdout)
    return path


def _require_time(deadline: float, timeout: int) -> None:
    if time.time() > deadline:
        raise RuntimeError(f"the engine did not become healthy within {timeout} s")


def down(name: str) -> None:
    """Remove the container. `docker rm -f` succeeds for a missing name, so its absence is checked first."""
    docker_checked("inspect", "--type", "container", "--format", "{{.Name}}", name)
    docker_checked("rm", "-f", name)


def _compose_resources(spec: LaunchSpec) -> dict[str, object]:
    gpu = {"deploy": {"resources": {"reservations": {"devices": [
        {"driver": "nvidia", "count": "all", "capabilities": ["gpu"]}]}}}}
    wanted = [(spec.gpus, gpu), (spec.shm_gb, {"shm_size": _gigabytes(spec.shm_gb)}),
              (spec.cpus, {"cpus": spec.cpus}), (spec.memory_gb, {"mem_limit": _gigabytes(spec.memory_gb)})]
    return {key: value for present, part in wanted if present for key, value in part.items()}


def _add_reach(document: dict, service: dict, spec: LaunchSpec, placement: Placement) -> None:
    """A named network, or else the port published on the host's loopback address."""
    if placement.network:
        service["networks"] = [placement.network]
        document["networks"] = {placement.network: {"external": True}}
        return
    service["ports"] = [f"{LOOPBACK}:{spec.port}:{spec.port}"]


def render_compose(spec: LaunchSpec, placement: Placement) -> str:
    """The launch as a Compose file, for sites that run containers under their own tooling."""
    service: dict[str, object] = {
        "image": spec.image, "container_name": spec.name, "command": list(spec.arguments),
        "environment": dict(spec.environment),
        "volumes": [placement.volume_argument(mount) for mount in spec.mounts],
        **_compose_resources(spec),
    }
    document: dict[str, object] = {"services": {"engine": service}}
    _add_reach(document, service, spec, placement)
    if is_volume(placement.models):
        document["volumes"] = {placement.models: {"external": True}}
    return json.dumps(document, indent=2) + "\n"      # JSON is valid YAML
