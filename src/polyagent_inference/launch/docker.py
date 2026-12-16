"""Turn a LaunchSpec into a running container, or into a Compose file (ARCHITECTURE.md section 6).

The engine's port is never published on a routable address: the container
joins a named network, or publishes on the host's loopback address.
"""
from __future__ import annotations

import json
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from ..core.engine import LaunchSpec, Mount
from ..http import OK_STATUS, bearer_token, request_json
from ..models.spec import ModelArtifact

MODELS_SOURCE = "models"
PLUGINS_SOURCE = "plugins"
LOOPBACK = "127.0.0.1"
ERROR_TAIL_CHARACTERS = 800
HEALTH_POLL_SECONDS = 1
HEALTH_REQUEST_SECONDS = 5
LOG_TIME_FORMAT = "%Y%m%dT%H%M%SZ"
FOLDER_MODE = 0o755                  # a GGUF file's folder in a volume, readable by an engine of any user
MARKER_SUFFIX = ".checkpoint.json"   # `/models/<folder>.checkpoint.json`, beside the checkpoint's folder in a volume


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

def checkpoint_marker(artifact: ModelArtifact) -> str:
    """The pinned identity a volume's marker must state: repository and revision, and each named file with its declared digest."""
    identity = {"repo": artifact.repo, "revision": artifact.revision}
    if artifact.file:
        identity.update(file=artifact.file, sha256=artifact.sha256)
    if artifact.companions:
        identity["companions"] = artifact.companions
    if artifact.projector:
        identity["projector"] = artifact.projector
    return json.dumps(identity, sort_keys=True)


@dataclass(frozen=True)
class ModelsVolume:
    """A Docker volume of checkpoints, read and written through containers of the engine image (its `cat` and
    `rm`). The marker of a checkpoint is written only after its folder was copied whole."""

    name: str
    image: str

    def holds(self, artifact: ModelArtifact) -> bool:
        """Whether the checkpoint's marker states exactly the pinned identity. Files changed in the volume by
        hand after the copy are not detected."""
        result = docker("run", "--rm", "--entrypoint", "cat", "-v", f"{self.name}:/{MODELS_SOURCE}:ro", self.image,
                        _marker_target(artifact))
        return result.stdout == checkpoint_marker(artifact)

    def put(self, artifact: ModelArtifact, checkpoint: Path) -> None:
        """Remove the checkpoint's marker and folder from the volume, copy the local checkpoint in as real files, then
        write the marker."""
        if artifact.companions:
            self._put_shards(artifact, checkpoint)
            return
        _refuse_file_in_subfolder(artifact)
        folder, real = f"/{MODELS_SOURCE}/{_volume_folder(artifact)}", _real_checkpoint(checkpoint)
        docker_checked("volume", "create", self.name)
        docker_checked("run", "--rm", "--entrypoint", "rm", "-v", f"{self.name}:/{MODELS_SOURCE}", self.image,
                       "-rf", _marker_target(artifact), folder)
        helper = docker_checked("create", "-v", f"{self.name}:/{MODELS_SOURCE}", self.image)
        try:
            _copy_checkpoint(helper, real, f"{folder}/{checkpoint.name}" if real.is_file() else folder)
            _copy_marker(helper, artifact)
        finally:
            docker("rm", "-f", "-v", helper)

    def _put_shards(self, artifact: ModelArtifact, checkpoint: Path) -> None:
        """Only the selected files. Never clear the repository folder, which can hold other quantizations."""
        folder = PurePosixPath("/", MODELS_SOURCE, _volume_folder(artifact))
        parent = (folder / artifact.file).parent
        mount = f"{self.name}:/{MODELS_SOURCE}"
        docker_checked("volume", "create", self.name)
        docker_checked("run", "--rm", "--entrypoint", "rm", "--user", "0", "-v", mount, self.image,
                       "-f", _marker_target(artifact))
        docker_checked("run", "--rm", "--entrypoint", "mkdir", "--user", "0", "-v", mount, self.image,
                       "-p", str(parent))
        helper = docker_checked("create", "-v", mount, self.image)
        try:
            _copy_shards(helper, checkpoint.parent, folder, artifact)
            self._verify_shards(folder, artifact)
            _copy_marker(helper, artifact)
        finally:
            docker_checked("rm", "-f", "-v", helper)

    def _verify_shards(self, folder: PurePosixPath, artifact: ModelArtifact) -> None:
        files = {str(folder / path): digest for path, digest in artifact.named_files().items()}
        result = docker_checked("run", "--rm", "--entrypoint", "sha256sum", "--network", "none", "-v",
                                f"{self.name}:/{MODELS_SOURCE}:ro", self.image, *files)
        if result.splitlines() != [f"{digest}  {path}" for path, digest in files.items()]:
            raise RuntimeError(f"SHA-256 mismatch after copying {artifact.repo} into volume {self.name}")


def _copy_shards(helper: str, source: Path, folder: PurePosixPath, artifact: ModelArtifact) -> None:
    for path in artifact.named_files():
        local = (source / PurePosixPath(path).name).resolve(strict=True)
        docker_checked("cp", str(local), f"{helper}:{folder / path}")


def _volume_folder(artifact: ModelArtifact) -> str:
    """The checkpoint's folder name in the volume. A name that is empty, `.`, `..` or holds a slash is refused, so a
    removal names only one folder under the models root and the marker beside it."""
    name = artifact.folder()
    if name in ("", ".", "..") or "/" in name:
        raise ValueError(f"repository {artifact.repo!r} gives no folder name for the models volume: {name!r}")
    return name


def _refuse_file_in_subfolder(artifact: ModelArtifact) -> None:
    """The volume copy places a GGUF file directly in the checkpoint's folder, where the engine would not find a
    file the repository keeps in a subfolder."""
    if "/" in artifact.file:
        raise ValueError(f"{artifact.repo}: {artifact.file} is in a repository subfolder, which cannot be placed in a "
                         "models volume; a models directory (--models-dir) serves it")


def _real_checkpoint(checkpoint: Path) -> Path:
    """The checkpoint with links to it followed. A folder with a link inside is refused: `docker cp` would copy the
    link, which leads nowhere in the volume."""
    real = checkpoint.resolve()
    inner = sorted(real.rglob("*")) if real.is_dir() else []
    link = next((path for path in inner if path.is_symlink()), None)
    if link is not None:
        raise ValueError(f"{link} is a symbolic link; the copy into a models volume needs real files")
    return real


def _copy_checkpoint(helper: str, real: Path, target: str) -> None:
    """A folder is copied whole; a GGUF file alone, into an empty folder of the checkpoint's name."""
    if real.is_file():
        with tempfile.TemporaryDirectory() as empty:
            Path(empty).chmod(FOLDER_MODE)
            docker_checked("cp", empty, f"{helper}:{PurePosixPath(target).parent}")
    docker_checked("cp", str(real), f"{helper}:{target}")


def _marker_target(artifact: ModelArtifact) -> str:
    return f"/{MODELS_SOURCE}/{_volume_folder(artifact)}{MARKER_SUFFIX}"


def _copy_marker(helper: str, artifact: ModelArtifact) -> None:
    with tempfile.TemporaryDirectory() as scratch:
        marker = Path(scratch) / f"{_volume_folder(artifact)}{MARKER_SUFFIX}"
        marker.write_text(checkpoint_marker(artifact), encoding="utf-8")
        docker_checked("cp", str(marker), f"{helper}:{_marker_target(artifact)}")


@dataclass(frozen=True)
class Placement:
    """Where a launch runs: what the logical mount sources are bound to and how the engine is reached."""

    models: str                    # a volume name or an absolute host directory
    network: str | None = None     # a container network; None publishes on the host's loopback address
    plugins: str | None = None     # host directory that holds this repository's engine plugins

    def volume_argument(self, mount: Mount) -> str:
        binders = {MODELS_SOURCE: self._models_argument, PLUGINS_SOURCE: self._plugins_argument}
        return binders.get(mount.source, _path_argument)(mount)

    def _subpath(self, mount: Mount) -> bool:
        """Mount selected files individually. Short bind syntax creates a directory for a missing shard."""
        return mount.source == MODELS_SOURCE and "/" in mount.folder

    def mount_options(self, mount: Mount) -> tuple[str, str]:
        flag = "--mount" if self._subpath(mount) else "-v"
        return flag, self.volume_argument(mount)

    def compose_mount(self, mount: Mount) -> str | dict:
        if self._subpath(mount) and not is_volume(self.models):
            return {"type": "bind", "source": f"{self.models}/{mount.folder}", "target": f"{mount.target}/{mount.folder}",
                    "read_only": True, "bind": {"create_host_path": False}}
        if self._subpath(mount):
            return {"type": "volume", "source": self.models, "target": f"{mount.target}/{mount.folder}",
                    "read_only": True, "volume": {"subpath": mount.folder}}
        return self.volume_argument(mount)

    def _models_argument(self, mount: Mount) -> str:
        if self._subpath(mount) and not is_volume(self.models):
            return f"type=bind,source={self.models}/{mount.folder},target={mount.target}/{mount.folder},readonly"
        if self._subpath(mount):
            return (f"type=volume,source={self.models},target={mount.target}/{mount.folder},"
                    f"volume-subpath={mount.folder},readonly")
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


def create_arguments(spec: LaunchSpec, placement: Placement) -> list[str]:
    variables = [name if value is None else f"{name}={value}" for name, value in spec.environment.items()]
    environment = [text for variable in variables for text in ("-e", variable)]
    tmpfs = [text for mount in spec.tmpfs for text in ("--tmpfs", mount)]
    override = ["--entrypoint", spec.entrypoint] if spec.entrypoint else []
    health = ["--health-cmd", spec.health_command] if spec.health_command else []
    volumes = [text for mount in spec.mounts for text in placement.mount_options(mount)]
    reach = placement.reach_arguments(spec)
    return ["create", "--name", spec.name, *reach, *resource_arguments(spec), *environment, *volumes,
            *tmpfs, *override, *health, spec.image, *spec.arguments]


def create(spec: LaunchSpec, placement: Placement) -> None:
    """The engine container, not started. A failure here leaves no container of this launch."""
    for name, value in spec.environment.items():
        if value is None:
            bearer_token(name)
    docker_checked(*create_arguments(spec, placement))


def start(name: str) -> None:
    docker_checked("start", name)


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
        "volumes": [placement.compose_mount(mount) for mount in spec.mounts],
        **_compose_resources(spec),
    }
    if spec.entrypoint:
        service["entrypoint"] = [spec.entrypoint]
        service["command"] = [part.replace("$", "$$") for part in spec.arguments]
    if spec.tmpfs:
        service["tmpfs"] = list(spec.tmpfs)
    if spec.health_command:
        service["healthcheck"] = {"test": ["CMD-SHELL", spec.health_command]}
    document: dict[str, object] = {"services": {"engine": service}}
    _add_reach(document, service, spec, placement)
    if is_volume(placement.models):
        document["volumes"] = {placement.models: {"external": True}}
    return json.dumps(document, indent=2) + "\n"      # JSON is valid YAML
