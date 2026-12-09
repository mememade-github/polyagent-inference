"""Docker arguments for a launch: mounts, GPU access, limits; and the helper container on the engine's network."""
import os
import re
import subprocess

import pytest

from polyagent_inference.core.engine import LaunchSpec, Mount
from polyagent_inference.launch.docker import Placement, render_compose, resource_arguments, run_arguments
from polyagent_inference.launch import docker as docker_module
from polyagent_inference.launch import helper as helper_module
from polyagent_inference.launch.helper import PACKAGE_SOURCE, Helper, Publication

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
    assert "-p" not in run_arguments(SPEC, Placement("/srv/models", "internal"))


def test_engine_without_a_network_publishes_on_loopback():
    arguments = run_arguments(SPEC, Placement("/srv/models"))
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
