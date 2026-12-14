"""The `up` command refuses an engine that reports another release than the profile declares (Docker stubbed)."""
import json
import subprocess

import pytest

from polyagent_inference import cli
from polyagent_inference.engines.llamacpp.adapter import LlamaCpp
from polyagent_inference.launch.store import Store
from polyagent_inference.models.spec import DATA_DIR, load_model
from polyagent_inference.profiles.schema import EXAMPLES_DIR, load_profile
from tiny_gguf import HAN_MIDDLE, write_gguf

PROFILE = "example-chat"
CONTAINER = "polyagent-inference-example-chat"


@pytest.fixture
def docker_calls(tmp_path, monkeypatch):
    """Record Docker actions instead of running them; the store holds a tiny checkpoint."""
    model = load_model(load_profile(PROFILE).model)
    write_gguf(Store(tmp_path).checkpoint_path(model.artifacts[0]), ["a", HAN_MIDDLE])
    calls = []
    monkeypatch.setattr(cli.docker, "create", lambda spec, placement: None)
    monkeypatch.setattr(cli.docker, "start", lambda name: calls.append(("start", name)))
    monkeypatch.setattr(cli.docker, "wait_until_healthy", lambda spec, placement: "http://engine.invalid:8080")
    monkeypatch.setattr(cli.docker, "down", lambda name: calls.append(("down", name)))
    monkeypatch.setattr(cli.docker, "save_log", lambda name, folder: save_log(calls, name, folder))
    monkeypatch.setattr(cli.docker, "is_running", lambda name: True)
    return calls


def save_log(calls: list, name: str, folder):
    calls.append(("log", name))
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}-20261209T000000Z.log"
    path.write_text("engine output", encoding="utf-8")
    return path


def up(tmp_path, running: str, monkeypatch) -> int:
    monkeypatch.setattr(LlamaCpp, "identify", lambda self, base_url: running)
    return cli.main(["--home", str(tmp_path), "up", PROFILE, "--models", str(tmp_path)])


def test_release_mismatch_exits_non_zero(tmp_path, docker_calls, monkeypatch):
    assert up(tmp_path, "b99999", monkeypatch) == cli.FAILURE


def test_release_mismatch_keeps_the_log_then_removes_the_container(tmp_path, docker_calls, monkeypatch):
    up(tmp_path, "b99999", monkeypatch)
    assert docker_calls == [("start", CONTAINER), ("log", CONTAINER), ("down", CONTAINER)]


def test_container_is_removed_even_when_its_log_cannot_be_saved(tmp_path, docker_calls, monkeypatch):
    (tmp_path / cli.LOGS_FOLDER).write_text("a file where the logs folder belongs", encoding="utf-8")
    up(tmp_path, "b99999", monkeypatch)
    assert docker_calls == [("start", CONTAINER), ("log", CONTAINER), ("down", CONTAINER)]


def test_mismatch_message_survives_a_log_that_cannot_be_saved(tmp_path, docker_calls, monkeypatch, capsys):
    (tmp_path / cli.LOGS_FOLDER).write_text("a file where the logs folder belongs", encoding="utf-8")
    up(tmp_path, "b99999", monkeypatch)
    assert capsys.readouterr().err == (
        "error: the engine reports release b99999, the profile declares b13043; "
        f"container {CONTAINER} removed; its log could not be saved: [Errno 17] File exists: '{tmp_path / 'logs'}'\n")


def test_release_mismatch_message_names_both_releases(tmp_path, docker_calls, monkeypatch, capsys):
    up(tmp_path, "b99999", monkeypatch)
    assert "reports release b99999, the profile declares b13043" in capsys.readouterr().err


def test_matching_release_keeps_the_container(tmp_path, docker_calls, monkeypatch):
    up(tmp_path, "b13043", monkeypatch)
    assert docker_calls == [("start", CONTAINER)]


@pytest.fixture
def volume(docker_calls, monkeypatch):
    """A models volume; `fetch` and the copy are recorded with the other Docker actions."""
    monkeypatch.setattr(cli.docker.ModelsVolume, "put",
                        lambda self, artifact, checkpoint: docker_calls.append(("copy",)))
    monkeypatch.setattr(Store, "fetch", lambda self, artifact, report: docker_calls.append(("fetch",)))
    return docker_calls


def pinned_marker() -> dict:
    artifact = load_model(load_profile(PROFILE).model).artifact(load_profile(PROFILE).checkpoint)
    return json.loads(cli.docker.checkpoint_marker(artifact))


def up_with_volume(tmp_path, marker: subprocess.CompletedProcess, monkeypatch) -> None:
    """`up` with a volume whose `cat` of the checkpoint's marker gives this result."""
    monkeypatch.setattr(cli.docker, "docker", lambda *arguments: marker)
    monkeypatch.setattr(LlamaCpp, "identify", lambda self, base_url: "b13043")
    cli.main(["--home", str(tmp_path), "up", PROFILE, "--models", "models-volume"])


def marker_reading(identity: dict) -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess([], 0, json.dumps(identity, sort_keys=True), "")


def test_a_volume_whose_marker_names_the_pinned_checkpoint_is_used_without_fetching(tmp_path, volume, monkeypatch):
    up_with_volume(tmp_path, marker_reading(pinned_marker()), monkeypatch)
    assert volume == [("start", CONTAINER)]


def test_a_volume_whose_marker_names_another_revision_gets_the_checkpoint_fetched_and_copied(tmp_path, volume,
                                                                                            monkeypatch):
    up_with_volume(tmp_path, marker_reading({**pinned_marker(), "revision": "f" * 40}), monkeypatch)
    assert volume == [("fetch",), ("copy",), ("start", CONTAINER)]


def test_a_marker_that_only_begins_with_the_pinned_one_does_not_count(tmp_path, volume, monkeypatch):
    longer = marker_reading(pinned_marker())
    up_with_volume(tmp_path, subprocess.CompletedProcess([], 0, longer.stdout + "0", ""), monkeypatch)
    assert volume == [("fetch",), ("copy",), ("start", CONTAINER)]


def test_a_volume_without_a_marker_gets_the_checkpoint_fetched_and_copied(tmp_path, volume, monkeypatch):
    up_with_volume(tmp_path, subprocess.CompletedProcess([], 1, "", "cat: No such file or directory"), monkeypatch)
    assert volume == [("fetch",), ("copy",), ("start", CONTAINER)]


@pytest.fixture
def port_taken(docker_calls, monkeypatch):
    """`docker start` fails after `docker create` made the container, as when the host port is already allocated."""
    def refused(name):
        raise RuntimeError("docker start failed: Bind for 127.0.0.1:8080 failed: port is already allocated")

    monkeypatch.setattr(cli.docker, "start", refused)
    return docker_calls


def test_a_failed_docker_start_keeps_the_log_then_removes_the_container(tmp_path, port_taken, monkeypatch):
    up(tmp_path, "b13043", monkeypatch)
    assert port_taken == [("log", CONTAINER), ("down", CONTAINER)]


def test_a_failed_docker_start_exits_non_zero_naming_the_cause(tmp_path, port_taken, monkeypatch, capsys):
    status = up(tmp_path, "b13043", monkeypatch)
    assert (status, "port is already allocated; container " + CONTAINER + " removed" in capsys.readouterr().err) \
        == (cli.FAILURE, True)


def test_a_failed_docker_create_removes_no_container(tmp_path, docker_calls, monkeypatch):
    def name_in_use(spec, placement):
        raise RuntimeError("docker create failed: the container name is already in use")

    monkeypatch.setattr(cli.docker, "create", name_in_use)
    up(tmp_path, "b13043", monkeypatch)
    assert docker_calls == []


def test_undeclared_release_in_the_profile_is_refused(tmp_path, capsys):
    profile = tmp_path / "other-release.json"
    profile.write_text(load_profile_text().replace('"b13043"', '"b99999"'), encoding="utf-8")
    cli.main(["--home", str(tmp_path), "plan", str(profile)])
    assert "no declarations for release 'b99999'" in capsys.readouterr().err


def load_profile_text() -> str:
    return (EXAMPLES_DIR / f"{PROFILE}.json").read_text(encoding="utf-8")


# `identify` and `up --check-in-network`: the host cannot reach an engine on an internal network.

def test_identify_compares_the_reported_release(monkeypatch, capsys):
    monkeypatch.setattr(LlamaCpp, "identify", lambda self, base_url: "b13043")
    cli.main(["identify", PROFILE, "--engine-url", "http://engine.invalid:8080"])
    assert "engine reports release b13043; the profile declares b13043" in capsys.readouterr().out


def test_identify_fails_on_another_release(monkeypatch):
    monkeypatch.setattr(LlamaCpp, "identify", lambda self, base_url: "b1")
    assert cli.main(["identify", PROFILE, "--engine-url", "http://engine.invalid:8080"]) == cli.FAILURE


def test_identify_gives_up_after_its_timeout(monkeypatch, capsys):
    def unreachable(self, base_url):
        raise OSError("refused")

    monkeypatch.setattr(LlamaCpp, "identify", unreachable)
    cli.main(["identify", PROFILE, "--engine-url", "http://engine.invalid:8080", "--timeout", "0"])
    assert "did not report its release in time" in capsys.readouterr().err


@pytest.fixture
def helper_runs(monkeypatch):
    """The identify helper: it ends early (None) when the engine stops, else it fails as a timed-out wait does."""
    runs = []

    def run_while(self, role, command, alive):
        runs.append((self.network, command))
        return 1 if alive() else None

    monkeypatch.setattr(cli.Helper, "run_while", run_while)
    return runs


def check_in_network(tmp_path):
    return cli.main(["--home", str(tmp_path), "up", PROFILE, "--models", str(tmp_path), "--network", "internal",
                     "--check-in-network", "--helper-image", "example/python"])


def test_check_in_network_runs_identify_on_that_network(tmp_path, docker_calls, helper_runs):
    check_in_network(tmp_path)
    assert (helper_runs[0][0], helper_runs[0][1][4]) == ("internal", "identify")


def test_failed_check_in_network_keeps_the_log_then_removes_the_container(tmp_path, docker_calls, helper_runs):
    check_in_network(tmp_path)
    assert docker_calls == [("start", CONTAINER), ("log", CONTAINER), ("down", CONTAINER)]


@pytest.fixture
def engine_stopped(monkeypatch):
    monkeypatch.setattr(cli.docker, "is_running", lambda name: False)


def test_engine_stopping_during_the_in_network_wait_fails_up(tmp_path, docker_calls, helper_runs, engine_stopped):
    assert check_in_network(tmp_path) == cli.FAILURE


def test_engine_stopping_during_the_in_network_wait_keeps_its_log(tmp_path, docker_calls, helper_runs, engine_stopped):
    check_in_network(tmp_path)
    assert [path.name for path in (tmp_path / "logs").iterdir()] == [f"{CONTAINER}-20261209T000000Z.log"]


def test_engine_stopping_during_the_in_network_wait_names_the_log(tmp_path, docker_calls, helper_runs,
                                                                 engine_stopped, capsys):
    check_in_network(tmp_path)
    expected = f"the engine stopped; container {CONTAINER} removed; its log is at {tmp_path}/logs/"
    assert expected in capsys.readouterr().err


def test_failed_host_start_keeps_the_log_before_removing_the_container(tmp_path, docker_calls, monkeypatch):
    def stopped(spec, placement):
        raise RuntimeError("the engine container stopped")

    monkeypatch.setattr(cli.docker, "wait_until_healthy", stopped)
    cli.main(["--home", str(tmp_path), "up", PROFILE, "--models", str(tmp_path)])
    assert docker_calls == [("start", CONTAINER), ("log", CONTAINER), ("down", CONTAINER)]


@pytest.fixture
def helper_calls(monkeypatch):
    calls = []
    monkeypatch.setattr(cli.Helper, "run", lambda self, role, command: calls.append(("run", self.network)) or 0)
    monkeypatch.setattr(cli.Helper, "run_published",
                        lambda self, role, command, publication: calls.append(("published", publication.network)) or 0)
    return calls


def serve_in_network(tmp_path, *extra):
    return cli.main(["--home", str(tmp_path), "serve", PROFILE, "--engine-url", "http://engine:8080",
                     "--via-network", "internal", "--helper-image", "example/python", *extra])


@pytest.mark.parametrize("folder", [None, "separate-models"])
def test_helper_paths_exist_before_docker_can_create_them_as_root(tmp_path, monkeypatch, folder):
    home = tmp_path / "new-store"
    models = home / "models"
    options = []
    if folder:
        models = tmp_path / folder
        options = ["--models-dir", str(models)]
    observed = []

    def run(helper, role, command):
        observed.append((home.is_dir(), models.is_dir(), str(models) in helper.readable))
        return 0

    monkeypatch.setattr(cli.Helper, "run", run)
    cli.main(["--home", str(home), *options, "serve", "qwen4-rtx5090-basalt-chat",
              "--engine-url", "http://engine:8080", "--via-network", "internal"])
    assert observed == [(True, True, True)]


def test_an_invalid_store_path_prevents_engine_start(tmp_path, docker_calls, helper_runs):
    home = tmp_path / "file"
    home.touch()
    status = cli.main(["--home", str(home), "--models-dir", str(tmp_path), "up", "qwen4-rtx5090-basalt-chat",
                       "--network", "internal", "--check-in-network"])
    assert (status, docker_calls, helper_runs) == (cli.FAILURE, [], [])


def test_gateway_on_an_internal_network_is_not_published_by_default(tmp_path, helper_calls):
    serve_in_network(tmp_path)
    assert helper_calls == [("run", "internal")]


def test_gateway_is_published_only_through_the_named_network(tmp_path, helper_calls):
    serve_in_network(tmp_path, "--publish-network", "outside")
    assert helper_calls == [("published", "outside")]


def test_check_in_network_without_a_network_starts_nothing(tmp_path, docker_calls):
    cli.main(["--home", str(tmp_path), "up", PROFILE, "--models", str(tmp_path), "--check-in-network"])
    assert docker_calls == []


def test_serve_refuses_an_engine_of_another_release(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(LlamaCpp, "identify", lambda self, base_url: "b1")
    model = load_model(load_profile(PROFILE).model)
    write_gguf(Store(tmp_path).checkpoint_path(model.artifacts[0]), ["a", HAN_MIDDLE])
    status = cli.main(["--home", str(tmp_path), "serve", PROFILE, "--engine-url", "http://engine.invalid:8080"])
    assert (status, "not serving" in capsys.readouterr().err) == (cli.FAILURE, True)


# `--model-data-dir`: the operator's model data files, read with the bundled ones.

@pytest.fixture
def own_model(tmp_path):
    """A model data file of the operator's: the bundled Qwen2.5 data under another name, and a profile naming it."""
    folder = tmp_path / "model-data"
    folder.mkdir()
    data = json.loads((DATA_DIR / "qwen2.5-0.5b-instruct.json").read_text())
    (folder / "my-qwen.json").write_text(json.dumps({**data, "name": "my-qwen"}), encoding="utf-8")
    profile = json.loads(load_profile_text())
    (tmp_path / "mine.json").write_text(json.dumps({**profile, "name": "mine", "model": "my-qwen"}), encoding="utf-8")
    model = load_model(load_profile(PROFILE).model)
    write_gguf(Store(tmp_path).checkpoint_path(model.artifacts[0]), ["a", HAN_MIDDLE])
    return folder


def test_a_model_in_the_model_data_dir_is_planned(tmp_path, own_model, capsys):
    cli.main(["--home", str(tmp_path), "--model-data-dir", str(own_model), "plan", str(tmp_path / "mine.json")])
    assert json.loads(capsys.readouterr().out)["model"] == "my-qwen"


def test_a_model_name_defined_twice_names_both_files(tmp_path, own_model, capsys):
    (own_model / "qwen2.5-0.5b-instruct.json").write_text("{}", encoding="utf-8")
    cli.main(["--home", str(tmp_path), "--model-data-dir", str(own_model), "plan", PROFILE])
    error = capsys.readouterr().err
    assert (str(own_model / "qwen2.5-0.5b-instruct.json") in error,
            str(DATA_DIR / "qwen2.5-0.5b-instruct.json") in error) == (True, True)


def test_the_model_data_dir_is_passed_to_the_helper(tmp_path, own_model, docker_calls, helper_runs):
    cli.main(["--home", str(tmp_path), "--model-data-dir", str(own_model), "up", str(tmp_path / "mine.json"),
              "--models", str(tmp_path), "--network", "internal", "--check-in-network", "--helper-image", "x/py"])
    assert ["--model-data-dir", str(own_model)] == helper_runs[0][1][4:6]


@pytest.fixture
def helper_arguments(monkeypatch):
    """The `docker run` arguments of each foreground helper, which is not run."""
    seen = []
    monkeypatch.setattr(cli.Helper, "run", lambda self, role, command: seen.append(self.arguments(role, command)) or 0)
    return seen


@pytest.mark.parametrize("command", ["probe", "serve"])
def test_a_helper_mounts_the_model_data_dir_read_only_and_receives_it(tmp_path, own_model, helper_arguments, command):
    cli.main(["--home", str(tmp_path), "--model-data-dir", str(own_model), command, str(tmp_path / "mine.json"),
              "--engine-url", "http://engine.invalid:8080", "--via-network", "internal", "--helper-image", "x/py"])
    arguments, folder = helper_arguments[0], str(own_model.resolve())
    assert (f"{folder}:{folder}:ro" in arguments, arguments[arguments.index("--model-data-dir") + 1]) == (True, folder)


UNSAFE_ARTIFACT_FIELDS = [("repo", value) for value in (
    "Qwen/Qwen2.5-0.5B-Instruct-GGUF/", "Qwen", "Qwen/a/b", "/Qwen/a", "Qwen/", "Qwen/.", "Qwen/..", "./a",
    "Qwen/a b", "Qwen/a\n", "Qwen/a\0", "Qwen/a:b")] + [("file", value) for value in (
    "../x.gguf", "a/../../x.gguf", "/etc/x.gguf", ".", "x\0.gguf")]


@pytest.mark.parametrize("field, value", UNSAFE_ARTIFACT_FIELDS)
def test_a_model_file_with_an_unsafe_repository_or_file_is_refused_naming_both(tmp_path, own_model, capsys, field,
                                                                                value):
    path = own_model / "my-qwen.json"
    data = json.loads(path.read_text())
    data["artifacts"][0][field] = value
    path.write_text(json.dumps(data), encoding="utf-8")
    status = cli.main(["--home", str(tmp_path), "--model-data-dir", str(own_model), "plan",
                       str(tmp_path / "mine.json")])
    error = capsys.readouterr().err
    assert (status, f"{path}: " in error, repr(value) in error) == (cli.FAILURE, True, True)
