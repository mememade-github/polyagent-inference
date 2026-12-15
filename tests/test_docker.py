"""Docker arguments for a launch: mounts, GPU access, limits; and the helper container on the engine's network."""
import os
import re
import subprocess

import pytest

from polyagent_inference.core.engine import LaunchSpec, Mount
from polyagent_inference.launch.docker import Placement, render_compose, resource_arguments, create_arguments
from polyagent_inference.launch import docker as docker_module
from polyagent_inference.launch import helper as helper_module
from polyagent_inference.launch.helper import PACKAGE_SOURCE, Helper, Publication
from polyagent_inference.models.spec import ModelArtifact

MODELS = Mount("models", "/models", "Tiny-Thinker")
SPEC = LaunchSpec("example/vllm", ("/models/Tiny-Thinker",), {"A": "1"}, (MODELS, Mount("/srv/masks", "/masks")),
                  8000, "/health", "engine", gpus=True, shm_gb=16, cpus=8, memory_gb=48)


def test_host_directory_mounts_only_the_checkpoint_folder():
    assert Placement("/srv/models").volume_argument(MODELS) == "/srv/models/Tiny-Thinker:/models/Tiny-Thinker:ro"


def test_volume_is_mounted_whole():
    assert Placement("models-volume").volume_argument(MODELS) == "models-volume:/models:ro"


def test_absolute_source_is_mounted_read_only():
    assert Placement("/srv/models").volume_argument(Mount("/srv/masks", "/masks")) == "/srv/masks:/masks:ro"


def test_plugin_mount_needs_a_plugins_directory():
    with pytest.raises(ValueError, match="plugins directory"):
        Placement("/srv/models").volume_argument(Mount("plugins", "/polyagent/plugins"))


def test_resources_become_docker_options():
    assert resource_arguments(SPEC) == ["--gpus", "all", "--shm-size", "16g", "--cpus", "8", "--memory", "48g"]


def test_engine_on_a_network_publishes_no_port():
    assert "-p" not in create_arguments(SPEC, Placement("/srv/models", "internal"))


def test_engine_without_a_network_publishes_on_loopback():
    arguments = create_arguments(SPEC, Placement("/srv/models"))
    assert arguments[arguments.index("-p") + 1] == "127.0.0.1:8000:8000"


def test_compose_reserves_the_gpus():
    assert '"capabilities": [\n                  "gpu"' in render_compose(SPEC, Placement("/srv/models", "internal"))


HELPER = Helper("internal", "example/vllm", ("/srv/store",), ("/srv/models",))


def test_helper_joins_the_engine_network():
    arguments = HELPER.arguments("probe", ["probe", "x"])
    assert arguments[arguments.index("--network") + 1] == "internal"


def test_helper_sees_paths_where_the_host_has_them():
    arguments = HELPER.arguments("probe", ["probe", "x"])
    wanted = {"/srv/store:/srv/store", "/srv/models:/srv/models:ro", f"{PACKAGE_SOURCE}:{PACKAGE_SOURCE}:ro"}
    assert wanted <= set(arguments)


def test_helper_publishes_nothing_by_default():
    assert "-p" not in HELPER.arguments("serve", ["serve", "x"])


PUBLISHED = HELPER.published_arguments("serve", ["serve", "x"], Publication("outside", 8100))


def test_published_helper_binds_the_gateway_to_loopback_only():
    assert PUBLISHED[PUBLISHED.index("-p") + 1] == "127.0.0.1:8100:8100"


def test_published_helper_is_created_on_the_publishing_network():
    assert (PUBLISHED[0], PUBLISHED[PUBLISHED.index("--network") + 1]) == ("create", "outside")


def test_helper_runs_this_command_line():
    assert HELPER.arguments("probe", ["probe", "x"])[-4:] == ["-m", "polyagent_inference.cli", "probe", "x"]


def test_helper_runs_as_the_calling_user():
    arguments = HELPER.arguments("probe", ["probe", "x"])
    assert arguments[arguments.index("--user") + 1] == f"{os.getuid()}:{os.getgid()}"


def test_helper_is_named_by_its_role():
    arguments = HELPER.arguments("serve", ["serve", "x"])
    assert arguments[arguments.index("--name") + 1] == "polyagent-inference-helper-serve"


class FakeHelper:
    """A helper whose client ends once its container is removed; the container exists only from the `appears`-th
    removal attempt on, as when the engine stops right after the helper was started."""

    def __init__(self, appears: int):
        self.appears = appears
        self.commands = []

    def poll(self):
        removals = [command for command in self.commands if command[:2] == ["docker", "rm"]]
        return 0 if len(removals) >= self.appears else None

    def run(self, arguments, **options):
        self.commands.append(arguments)


def helper_with(monkeypatch, appears: int) -> FakeHelper:
    fake = FakeHelper(appears)
    monkeypatch.setattr(helper_module.subprocess, "Popen", lambda arguments: fake)
    monkeypatch.setattr(helper_module.subprocess, "run", fake.run)
    monkeypatch.setattr(helper_module.time, "sleep", lambda seconds: fake.commands.append(["slept"]))
    return fake


REMOVE = ["docker", "rm", "-f", "polyagent-inference-helper-identify"]


def test_helper_ends_as_soon_as_the_engine_stops(monkeypatch):
    helper_with(monkeypatch, appears=1)
    assert HELPER.run_while("identify", ["identify", "x"], lambda: False) is None


def test_helper_container_is_removed_when_the_engine_stops(monkeypatch):
    fake = helper_with(monkeypatch, appears=1)
    HELPER.run_while("identify", ["identify", "x"], lambda: False)
    assert fake.commands == [REMOVE, ["slept"]]


def test_removal_is_repeated_until_a_late_helper_container_is_gone(monkeypatch):
    fake = helper_with(monkeypatch, appears=2)
    HELPER.run_while("identify", ["identify", "x"], lambda: False)
    assert fake.commands == [REMOVE, ["slept"], REMOVE, ["slept"]]


def test_container_log_is_saved_whole(tmp_path, monkeypatch):
    logs = subprocess.CompletedProcess(["docker", "logs", "engine"], 0, stdout=b"starting\nerror: out of memory\n")
    monkeypatch.setattr(docker_module.subprocess, "run", lambda arguments, **options: logs)
    path = docker_module.save_log("engine", tmp_path / "logs")
    assert path.read_bytes() == b"starting\nerror: out of memory\n"


def test_container_log_is_named_by_container_and_utc_time(tmp_path, monkeypatch):
    logs = subprocess.CompletedProcess(["docker", "logs", "engine"], 0, stdout=b"")
    monkeypatch.setattr(docker_module.subprocess, "run", lambda arguments, **options: logs)
    assert re.fullmatch(r"engine-\d{8}T\d{6}Z\.log", docker_module.save_log("engine", tmp_path).name)


# The models volume: a checkpoint counts as held only when its marker, written after a complete copy, names it.

GGUF = ModelArtifact("q", "gguf", "owner/Tiny-GGUF", "0" * 40, "tiny.gguf", "a" * 64)


@pytest.fixture
def volume_commands(monkeypatch):
    """Docker commands of the volume, recorded; `cat` answers with the marker set in `answers`."""
    commands, answers = [], {"cat": subprocess.CompletedProcess([], 1, "", "No such file")}

    def run(*arguments):
        commands.append(arguments)
        verb = arguments[3] if arguments[:3] == ("run", "--rm", "--entrypoint") else arguments[0]
        return answers.get(verb, subprocess.CompletedProcess([], 0, "helper-id\n", ""))

    monkeypatch.setattr(docker_module, "docker", run)
    return commands, answers


def test_a_marker_naming_the_pinned_checkpoint_is_held(volume_commands):
    volume_commands[1]["cat"] = subprocess.CompletedProcess([], 0, docker_module.checkpoint_marker(GGUF), "")
    assert docker_module.ModelsVolume("v", "image").holds(GGUF)


def test_a_marker_for_another_sha256_is_not_held(volume_commands):
    other = ModelArtifact("q", "gguf", "owner/Tiny-GGUF", "0" * 40, "tiny.gguf", "b" * 64)
    volume_commands[1]["cat"] = subprocess.CompletedProcess([], 0, docker_module.checkpoint_marker(other), "")
    assert not docker_module.ModelsVolume("v", "image").holds(GGUF)


def test_a_volume_without_the_marker_is_not_held(volume_commands):
    assert not docker_module.ModelsVolume("v", "image").holds(GGUF)


def test_put_removes_the_old_folder_and_marker_copies_then_writes_the_marker_last(volume_commands, tmp_path):
    checkpoint = tmp_path / "Tiny-GGUF" / "tiny.gguf"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"gguf")
    docker_module.ModelsVolume("v", "image").put(GGUF, checkpoint)
    steps = [(command[0], command[-1]) for command in volume_commands[0]]
    assert steps == [("volume", "v"), ("run", "/models/Tiny-GGUF"), ("create", "image"),
                     ("cp", "helper-id:/models/Tiny-GGUF"), ("cp", "helper-id:/models/Tiny-GGUF/tiny.gguf"),
                     ("cp", "helper-id:/models/Tiny-GGUF.checkpoint.json"), ("rm", "helper-id")]


THINKER = ModelArtifact("w", "safetensors", "owner/Tiny-Thinker", "1" * 40, "")


def copied_sources(commands) -> list:
    return [(command[1], command[2]) for command in commands if command[0] == "cp"][:-1]


def test_put_copies_the_real_folder_behind_a_linked_checkpoint_folder(volume_commands, tmp_path):
    real = tmp_path / "real" / "Tiny-Thinker"
    real.mkdir(parents=True)
    (real / "config.json").write_text("{}")
    (tmp_path / "Tiny-Thinker").symlink_to(real)
    docker_module.ModelsVolume("v", "image").put(THINKER, tmp_path / "Tiny-Thinker")
    assert copied_sources(volume_commands[0]) == [(str(real), "helper-id:/models/Tiny-Thinker")]


def test_put_copies_the_real_file_behind_a_linked_gguf_file_under_the_file_name(volume_commands, tmp_path):
    blob = tmp_path / "blobs" / "0123abcd"
    blob.parent.mkdir()
    blob.write_bytes(b"gguf")
    (tmp_path / "Tiny-GGUF").mkdir()
    (tmp_path / "Tiny-GGUF" / "tiny.gguf").symlink_to(blob)
    docker_module.ModelsVolume("v", "image").put(GGUF, tmp_path / "Tiny-GGUF" / "tiny.gguf")
    assert copied_sources(volume_commands[0])[-1] == (str(blob), "helper-id:/models/Tiny-GGUF/tiny.gguf")


def test_put_refuses_a_folder_with_a_link_inside_before_any_docker_command(volume_commands, tmp_path):
    (tmp_path / "blob").write_text("{}")
    folder = tmp_path / "Tiny-Thinker" / "nested"
    folder.mkdir(parents=True)
    (folder / "config.json").symlink_to(tmp_path / "blob")
    with pytest.raises(ValueError, match=f"{folder / 'config.json'} is a symbolic link"):
        docker_module.ModelsVolume("v", "image").put(THINKER, tmp_path / "Tiny-Thinker")
    assert volume_commands[0] == []


@pytest.mark.parametrize("repo", ["owner/Tiny-GGUF/", "owner/.", "owner/.."])
def test_put_refuses_a_folder_name_beyond_one_folder_before_any_docker_command(volume_commands, tmp_path, repo):
    unsafe = ModelArtifact("q", "gguf", repo, "0" * 40, "tiny.gguf", "a" * 64)
    with pytest.raises(ValueError, match="no folder name for the models volume"):
        docker_module.ModelsVolume("v", "image").put(unsafe, tmp_path / "tiny.gguf")
    assert volume_commands[0] == []


def test_put_refuses_a_gguf_file_in_a_repository_subfolder_before_any_docker_command(volume_commands, tmp_path):
    nested = ModelArtifact("q", "gguf", "owner/Tiny-GGUF", "0" * 40, "sub/tiny.gguf", "a" * 64)
    (tmp_path / "Tiny-GGUF" / "sub").mkdir(parents=True)
    (tmp_path / "Tiny-GGUF" / "sub" / "tiny.gguf").write_bytes(b"gguf")
    with pytest.raises(ValueError, match="sub/tiny.gguf is in a repository subfolder"):
        docker_module.ModelsVolume("v", "image").put(nested, tmp_path / "Tiny-GGUF" / "sub" / "tiny.gguf")
    assert volume_commands[0] == []


def test_a_split_checkpoint_copies_only_its_shards_before_the_marker(volume_commands, tmp_path):
    split = ModelArtifact("tiny", "gguf", GGUF.repo, GGUF.revision, "q/part1", "1" * 64,
                          companions={"q/part2": "2" * 64})
    folder = tmp_path / "q"
    folder.mkdir()
    for name in ("part1", "part2", "other"):
        (folder / name).write_bytes(name.encode())
    sums = f'{"1" * 64}  /models/Tiny-GGUF/q/part1\n{"2" * 64}  /models/Tiny-GGUF/q/part2\n'
    volume_commands[1]["sha256sum"] = subprocess.CompletedProcess([], 0, sums, "")
    docker_module.ModelsVolume("v", "image").put(split, folder / "part1")
    targets = [command[-1] for command in volume_commands[0] if command[0] == "cp"]
    assert targets == ["helper-id:/models/Tiny-GGUF/q/part1", "helper-id:/models/Tiny-GGUF/q/part2",
                       "helper-id:/models/Tiny-GGUF.checkpoint.json"]
    assert "q/part2" in docker_module.checkpoint_marker(split)


def test_a_corrupt_copy_cannot_publish_the_marker(volume_commands, tmp_path):
    split = ModelArtifact("tiny", "gguf", GGUF.repo, GGUF.revision, "part1", "1" * 64, companions={"part2": "2" * 64})
    for name in split.named_files():
        (tmp_path / name).touch()
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        docker_module.ModelsVolume("v", "image").put(split, tmp_path / "part1")
    markers = [command for command in volume_commands[0] if command[-1].endswith(".checkpoint.json")]
    assert len(markers) == 1 and markers[0][1:4] == ("--rm", "--entrypoint", "rm")
    assert volume_commands[0].index(markers[0]) < next(i for i, cmd in enumerate(volume_commands[0]) if cmd[0] == "cp")
