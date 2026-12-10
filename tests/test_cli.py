"""The `up` command refuses an engine that reports another release than the profile declares (Docker stubbed)."""
import subprocess

import pytest

from polyagent_inference import cli
from polyagent_inference.engines.llamacpp.adapter import LlamaCpp
from polyagent_inference.launch.store import Store
from polyagent_inference.models.spec import load_model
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
    monkeypatch.setattr(cli.docker, "start", lambda spec, placement: calls.append(("start", spec.name)))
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
    monkeypatch.setattr(cli.docker, "put_in_volume", lambda volume, image, checkpoint: docker_calls.append(("copy",)))
    monkeypatch.setattr(Store, "fetch", lambda self, artifact, report: docker_calls.append(("fetch",)))
    return docker_calls


def up_with_volume(tmp_path, size_in_volume: int, monkeypatch) -> None:
    """`up` with a volume whose `stat` of the GGUF file reports the given size."""
    stat = subprocess.CompletedProcess([], 0, f"regular file {size_in_volume}\n", "")
    monkeypatch.setattr(cli.docker, "docker", lambda *arguments: stat)
    monkeypatch.setattr(LlamaCpp, "identify", lambda self, base_url: "b13043")
    cli.main(["--home", str(tmp_path), "up", PROFILE, "--models", "models-volume"])


def local_size(tmp_path) -> int:
    return Store(tmp_path).checkpoint_path(load_model(load_profile(PROFILE).model).artifacts[0]).stat().st_size


def test_a_volume_that_holds_the_local_checkpoint_is_used_without_fetching(tmp_path, volume, monkeypatch):
    up_with_volume(tmp_path, local_size(tmp_path), monkeypatch)
    assert volume == [("start", CONTAINER)]


def test_a_volume_file_of_another_size_gets_the_checkpoint_fetched_and_copied(tmp_path, volume, monkeypatch):
    up_with_volume(tmp_path, local_size(tmp_path) - 1, monkeypatch)
    assert volume == [("fetch",), ("copy",), ("start", CONTAINER)]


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
