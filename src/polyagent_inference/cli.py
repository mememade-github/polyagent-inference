"""Command line: fetch, plan, render, up, down, identify, serve, probe, measure, evaluate
(ARCHITECTURE.md section 9)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from .api.chat import ChatService
from .api.describe import describe
from .api.normalize import FIELDS
from .api.ops import OUTPUT_CHECKS
from .api.server import make_server
from .core.engine import Engine
from .core.plan import Catalogue, Plan, Rejected
from .core.planner import Planner
from .core.technique import registry
from .engines import engine as engine_for
from .engines import probes_with_images
from .engines import probes as probes_for
from .engines.probe import ProbeTarget
from .launch import docker
from .launch.helper import NAME_PREFIX, Helper, Publication
from .launch.store import Store, default_root
from .measure.choice import Asking, load_questions, load_records, summary
from .measure.load import GeneratedImages, Load, Objective, Sweep, load_prompts
from .measure.options import EVALUATE, MEASURE, Option, add_options, forwarded
from .measure.target import first_model, request_extra
from .models.spec import ModelArtifact, ModelSpec, load_model
from .profiles.schema import Profile, load_profile

FAILURE = 1
SUCCESS = 0
DEFAULT_HOST = "127.0.0.1"
ALL_INTERFACES = "0.0.0.0"
DEFAULT_PORT = 8000
DEFAULT_IDENTIFY_SECONDS = 1800
IDENTIFY_POLL_SECONDS = 5
LOGS_FOLDER = "logs"             # under the store root: logs of engines whose start failed
CHECKOUT_PLUGINS = Path(__file__).resolve().parents[2] / "plugins"


@dataclass(frozen=True)
class Setup:
    """A profile with what it names, loaded."""

    profile: Profile
    model: ModelSpec
    engine: Engine
    store: Store

    def checkpoint(self) -> ModelArtifact:
        artifact = self.model.artifact(self.profile.checkpoint, images=self.profile.image_input() is not None)
        if artifact is None:
            raise ValueError(f"checkpoint {self.profile.checkpoint!r} is not a variant of {self.model.name}")
        return artifact

    def probe_target(self, base_url: str) -> ProbeTarget:
        artifact = self.checkpoint()
        serving = self.profile.serving
        return ProbeTarget(
            base_url=base_url.rstrip("/"), release=self.profile.release, bearer_env=self.engine.bearer_env,
            context_tokens=serving["context_tokens"], parallel=serving["parallel"],
            checkpoint="/".join(part for part in (artifact.folder(), artifact.file) if part),
            mask_folder=str(self.store.derived_folder(artifact)),
            vocabulary=str(self.store.checkpoint_path(artifact)),
            images=self.profile.image_input(),
            techniques=frozenset(entry.use for entry in self.profile.techniques),
        )

    def plan(self) -> Plan:
        catalogue = Catalogue(registry(), FIELDS, tuple(OUTPUT_CHECKS))
        return Planner(self.engine, self.store, catalogue).plan(self.profile, self.model)


def load_setup(arguments: argparse.Namespace) -> Setup:
    profile = load_profile(arguments.profile)
    model = load_model(profile.model, _model_data_dirs(arguments))
    store = Store(arguments.home, arguments.models_dir)
    return Setup(profile, model, engine_for(profile.engine, profile.release), store)


def _model_data_dirs(arguments: argparse.Namespace) -> tuple[Path, ...]:
    return (arguments.model_data_dir,) if arguments.model_data_dir else ()


def placement_of(arguments: argparse.Namespace) -> docker.Placement:
    """The models source is the models directory unless a volume or another directory is named."""
    models = arguments.models or str(Store(arguments.home, arguments.models_dir).models_dir)
    plugins = str(arguments.plugins_dir) if arguments.plugins_dir else None
    return docker.Placement(models, arguments.network, plugins)


# Commands. Each returns the exit status.

def fetch(arguments: argparse.Namespace) -> int:
    setup = load_setup(arguments)
    print(setup.store.fetch(setup.checkpoint(), _progress))
    return SUCCESS


def _progress(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


def plan(arguments: argparse.Namespace) -> int:
    setup = load_setup(arguments)
    resolved = describe(setup.plan(), setup.engine, placement_of(arguments).volume_argument)
    print(json.dumps(resolved, indent=2, ensure_ascii=False))
    return SUCCESS


def render(arguments: argparse.Namespace) -> int:
    print(docker.render_compose(load_setup(arguments).plan().launch, placement_of(arguments)), end="")
    return SUCCESS


def up(arguments: argparse.Namespace) -> int:
    setup = load_setup(arguments)
    launch = setup.plan().launch
    placement = placement_of(arguments)
    if arguments.check_in_network and not placement.network:
        raise ValueError("--check-in-network needs --network")
    helper = _prepare_store_helper(arguments, placement.network) if arguments.check_in_network else None
    _place_checkpoint(setup, placement)
    docker.create(launch, placement)
    try:
        docker.start(launch.name)
    except RuntimeError as problem:
        raise RuntimeError(f"{problem}; {_remove_failed(arguments, launch.name)}") from problem
    if helper is not None:
        return _confirm_in_network(arguments, launch, helper, placement.base_url(launch))
    return _confirm_on_host(arguments, setup, launch, placement)


def _confirm_on_host(arguments: argparse.Namespace, setup: Setup, launch, placement: docker.Placement) -> int:
    """Health and release, checked from this host."""
    try:
        base_url = docker.wait_until_healthy(launch, placement)
        running = setup.engine.identify(base_url)
    except (OSError, RuntimeError) as problem:
        removal = _remove_failed(arguments, launch.name)
        raise RuntimeError(f"{problem}; {removal}") from problem
    if running == setup.profile.release:
        print(base_url)
        return SUCCESS
    removal = _remove_failed(arguments, launch.name)
    print(f"error: the engine reports release {running}, the profile declares {setup.profile.release}; {removal}",
          file=sys.stderr)
    return FAILURE


def _remove_failed(arguments: argparse.Namespace, name: str) -> str:
    """Keep the log of an engine whose start failed, then remove its container, even when the log cannot be saved."""
    try:
        kept = f"its log is at {docker.save_log(name, Path(arguments.home) / LOGS_FOLDER)}"
    except OSError as problem:
        kept = f"its log could not be saved: {problem}"
    docker.down(name)
    return f"container {name} removed; {kept}"


def _confirm_in_network(arguments: argparse.Namespace, launch, helper: Helper, base_url: str) -> int:
    """Health and release, checked by a helper on the engine's network; the host cannot reach the engine."""
    command = [*_store_options(arguments), "identify", _profile_reference(arguments), "--engine-url", base_url,
               "--timeout", str(launch.start_timeout_seconds)]
    status = helper.run_while("identify", command, lambda: docker.is_running(launch.name))
    if status == SUCCESS:
        print(base_url)
        return SUCCESS
    cause = "the engine stopped" if status is None else "the engine did not confirm its release"
    removal = _remove_failed(arguments, launch.name)
    print(f"error: {cause}; {removal}", file=sys.stderr)
    return FAILURE


def identify(arguments: argparse.Namespace) -> int:
    """Wait until the engine reports its release, then compare it with the profile's."""
    profile = load_profile(arguments.profile)
    engine = engine_for(profile.engine, profile.release)
    running = _reported_release(engine, arguments.engine_url, time.time() + arguments.timeout)
    print(f"engine reports release {running}; the profile declares {profile.release}")
    return SUCCESS if running == profile.release else FAILURE


def _reported_release(engine: Engine, base_url: str, deadline: float) -> str:
    reported = _try_identify(engine, base_url, deadline)
    while reported is None:
        time.sleep(IDENTIFY_POLL_SECONDS)
        reported = _try_identify(engine, base_url, deadline)
    return reported


def _try_identify(engine: Engine, base_url: str, deadline: float) -> str | None:
    """The reported release; None while the engine does not answer yet and time remains."""
    try:
        return engine.identify(base_url)
    except (OSError, RuntimeError) as problem:
        if time.time() > deadline:
            raise RuntimeError(f"the engine did not report its release in time: {problem}") from problem
        return None


def _place_checkpoint(setup: Setup, placement: docker.Placement) -> None:
    """Fetch and copy the checkpoint only when the volume's marker does not name the pinned one, so a start needs no
    network and hashes nothing then."""
    if not docker.is_volume(placement.models):
        return
    artifact, volume = setup.checkpoint(), docker.ModelsVolume(placement.models, setup.profile.image)
    if volume.holds(artifact):
        print(f"checkpoint already in volume {placement.models}", file=sys.stderr)
        return
    volume.put(artifact, setup.store.fetch(artifact, _progress))
    print(f"checkpoint copied into volume {placement.models}", file=sys.stderr)


def down(arguments: argparse.Namespace) -> int:
    name = load_profile(arguments.profile).container_name()
    docker.down(name)
    print(f"removed {name}")
    return SUCCESS


def serve(arguments: argparse.Namespace) -> int:
    if arguments.via_network:
        return _serve_in_network(arguments)
    setup = load_setup(arguments)
    running = setup.engine.identify(arguments.engine_url)
    if running != setup.profile.release:
        print(f"error: the engine reports release {running}, the profile declares {setup.profile.release}; "
              "not serving", file=sys.stderr)
        return FAILURE
    service = ChatService(setup.plan(), setup.engine, arguments.engine_url)
    server = make_server({setup.profile.name: service}, arguments.host, arguments.port)
    print(f"serving {setup.profile.name} on http://{arguments.host}:{server.server_address[1]}", flush=True)
    server.serve_forever()
    return SUCCESS


def _serve_in_network(arguments: argparse.Namespace) -> int:
    """The gateway in a helper on the engine's network. Without --publish-network it is reachable only there."""
    command = [*_store_options(arguments), "serve", _profile_reference(arguments), "--engine-url", arguments.engine_url,
               "--host", ALL_INTERFACES, "--port", str(arguments.port)]
    helper = _prepare_store_helper(arguments, arguments.via_network)
    if arguments.publish_network:
        print(f"gateway: http://{DEFAULT_HOST}:{arguments.port} on this host", file=sys.stderr, flush=True)
        return helper.run_published("serve", command, Publication(arguments.publish_network, arguments.port))
    print(f"gateway: http://{NAME_PREFIX}serve:{arguments.port} from containers on {arguments.via_network} only",
          file=sys.stderr, flush=True)
    return helper.run("serve", command)


def probe(arguments: argparse.Namespace) -> int:
    if arguments.via_network:
        command = [*_store_options(arguments), "probe", _profile_reference(arguments), "--engine-url",
                   arguments.engine_url]
        return _prepare_store_helper(arguments, arguments.via_network).run("probe", command)
    setup = load_setup(arguments)
    target = setup.probe_target(arguments.engine_url)
    chosen = probes_with_images if target.images else probes_for
    results = [check(target) for check in chosen(setup.profile.engine).values()]
    print("\n".join(result.line() for result in results))
    return SUCCESS if all(result.passed for result in results) else FAILURE


def measure(arguments: argparse.Namespace) -> int:
    """Streaming load, one concurrency level after another; one JSON document. Unless switched off, one wave of
    requests at the highest level runs first and is reported on its own: an engine's first requests after its
    launch pay for kernels it compiles then (ARCHITECTURE.md section 12)."""
    profile = load_profile(arguments.profile)
    _check_image_levels(profile, arguments)
    if arguments.via_network:
        return _in_network(arguments, MEASURE, (arguments.prompts,))
    highest = max(arguments.concurrency)
    if arguments.requests < highest:
        raise ValueError(f"--requests {arguments.requests} is fewer than concurrency {highest}")
    load = _load(arguments)
    warmup = None if arguments.no_warmup else load.level(highest, highest)
    sweep = Sweep(warmup, [load.level(level, arguments.requests) for level in arguments.concurrency])
    objective = Objective(arguments.slo_ttft_p99, arguments.slo_tpot_p99)
    document = {"profile": profile.name, "url": load.base_url, "model": load.model, "max_tokens": load.max_tokens,
                "without": arguments.without, "extra": arguments.extra,
                "image": arguments.image and str(arguments.image), **sweep.report(objective)}
    _show(document, arguments.out)
    return FAILURE if sweep.failed() else SUCCESS


def _credential(profile: Profile) -> str | None:
    return engine_for(profile.engine, profile.release).bearer_env


def _measurement_credential(arguments: argparse.Namespace) -> str | None:
    return _credential(load_profile(arguments.profile)) if arguments.direct_engine else None


def _load(arguments: argparse.Namespace) -> Load:
    base_url = arguments.url.rstrip("/")
    credential = _measurement_credential(arguments)
    images = GeneratedImages(arguments.image) if arguments.image else None
    return Load(base_url, arguments.model or first_model(base_url, credential), load_prompts(arguments.prompts),
                arguments.max_tokens, request_extra(arguments.extra, arguments.without), images, credential)


def _check_image_levels(profile: Profile, arguments: argparse.Namespace) -> None:
    """Every request of `measure --image` carries an image; the gateway refuses those beyond the profile's limit."""
    images = profile.image_input()
    limit = images.in_flight if images else 0
    highest = max(arguments.concurrency)
    if arguments.image and highest > limit:
        raise ValueError(f"--image: concurrency {highest} exceeds {limit}, the limit of requests with images in flight "
                         f"of profile {profile.name} (serving.images.in_flight)")


def evaluate(arguments: argparse.Namespace) -> int:
    """Multiple-choice accuracy; with --against, the paired comparison with an earlier run."""
    profile = load_profile(arguments.profile)
    if arguments.via_network:
        return _in_network(arguments, EVALUATE, (arguments.questions, arguments.against))
    questions = load_questions(arguments.questions)          # both files are checked before anything is sent
    previous = load_records(arguments.against) if arguments.against else None
    asking = _asking(arguments)
    started = time.perf_counter()
    graded = asking.all(questions, arguments.concurrency)
    document = {"profile": profile.name, "url": asking.base_url, "model": asking.model, "without": arguments.without,
                "wall_seconds": time.perf_counter() - started, **summary(graded, previous)}
    if arguments.out:
        arguments.out.write_text("".join(json.dumps(entry.record()) + "\n" for entry in graded), encoding="utf-8")
    _show(document, None)
    return FAILURE if document["errors"] else SUCCESS


def _asking(arguments: argparse.Namespace) -> Asking:
    base_url = arguments.url.rstrip("/")
    credential = _measurement_credential(arguments)
    temperature = None if arguments.no_temperature else arguments.temperature
    return Asking(base_url, arguments.model or first_model(base_url, credential), temperature, arguments.max_tokens,
                  request_extra(arguments.extra, arguments.without), credential)


def _show(document: dict, out: Path | None) -> None:
    text = json.dumps(document, indent=2, ensure_ascii=False)
    print(text)
    if out:
        out.write_text(text + "\n", encoding="utf-8")


def _in_network(arguments: argparse.Namespace, options: Sequence[Option], inputs: Sequence[Path | None]) -> int:
    helper = _file_helper(arguments, inputs)
    name = arguments.command
    command = [name, _profile_reference(arguments), *forwarded(arguments, options)]
    return helper.run(name, command)


def _file_helper(arguments: argparse.Namespace, inputs: Sequence[Path | None]) -> Helper:
    """Check paths before Docker can create them. Only the output folder is writable."""
    folder = arguments.out and arguments.out.parent
    missing = [path for path in (*inputs, folder) if path and not path.exists()]
    if missing:
        raise FileNotFoundError(f"not found: {', '.join(str(path) for path in missing)}")
    profile = Path(arguments.profile)
    readable = [str(path.resolve()) for path in (*inputs, profile if profile.is_file() else None) if path]
    writable = (str(arguments.out.resolve().parent),) if arguments.out else ()
    image = arguments.helper_image or load_profile(arguments.profile).image
    return Helper(arguments.via_network, image, writable, tuple(dict.fromkeys(readable)),
                  _measurement_credential(arguments))


def _prepare_store_helper(arguments: argparse.Namespace, network: str) -> Helper:
    """Create the store directories as the caller before Docker binds them into the helper."""
    store = Store(arguments.home, arguments.models_dir)
    profile = Path(arguments.profile).resolve()
    readable = (str(store.models_dir), *([str(profile.parent)] if profile.is_file() else []),
                *(str(folder.resolve()) for folder in _model_data_dirs(arguments)))
    selected = load_profile(arguments.profile)
    image = arguments.helper_image or selected.image
    # Even a read-only bind can leave a missing host directory owned by root and block a later fetch.
    store.root.mkdir(parents=True, exist_ok=True)
    store.models_dir.mkdir(parents=True, exist_ok=True)
    return Helper(network, image, (str(store.root.resolve()),), readable, _credential(selected))


def _store_options(arguments: argparse.Namespace) -> list[str]:
    store = Store(arguments.home, arguments.models_dir)
    model_data = [text for folder in _model_data_dirs(arguments)
                  for text in ("--model-data-dir", str(folder.resolve()))]
    return ["--home", str(Path(arguments.home).resolve()), "--models-dir", str(store.models_dir.resolve()), *model_data]


def _profile_reference(arguments: argparse.Namespace) -> str:
    profile = Path(arguments.profile)
    return str(profile.resolve()) if profile.is_file() else arguments.profile


COMMANDS = {"fetch": fetch, "plan": plan, "render": render, "up": up, "down": down, "serve": serve, "probe": probe,
            "identify": identify, "measure": measure, "evaluate": evaluate}


def parser() -> argparse.ArgumentParser:
    # Without abbreviations, `--model` of `measure` and `evaluate` is not read as a prefix of the global options.
    top = argparse.ArgumentParser(prog="polyagent-inference", allow_abbrev=False)
    top.add_argument("--home", type=Path, default=default_root(), help="store root (default: %(default)s)")
    top.add_argument("--models-dir", type=Path, help="models directory (default: <store root>/models)")
    top.add_argument("--model-data-dir", type=Path,
                     help="folder of the operator's own model data files, read with the bundled ones")
    top.add_argument("--plugins-dir", type=Path, default=CHECKOUT_PLUGINS if CHECKOUT_PLUGINS.is_dir() else None,
                     help="this repository's engine plugins (default: %(default)s)")
    commands = top.add_subparsers(dest="command", required=True)
    for name in ("fetch", "down"):
        _profile_command(commands, name)
    _placement_options(_profile_command(commands, "plan"))
    _placement_options(_profile_command(commands, "render"))
    _up_options(_placement_options(_profile_command(commands, "up")))
    _identify_options(_engine_url(_profile_command(commands, "identify")))
    _network_options(_engine_url(_profile_command(commands, "probe")))
    serve_command = _serve_options(_engine_url(_profile_command(commands, "serve")))
    _network_options(serve_command)
    serve_command.add_argument("--publish-network", metavar="NETWORK",
                               help="with --via-network: also join this non-internal network and publish --port on "
                                    "the host's loopback address (never done by default)")
    _network_options(add_options(_profile_command(commands, "measure"), MEASURE))
    _network_options(add_options(_profile_command(commands, "evaluate"), EVALUATE))
    return top


def _profile_command(commands, name: str) -> argparse.ArgumentParser:
    command = commands.add_parser(name)
    command.add_argument("profile", help="a profile JSON file or the name of a bundled example")
    return command


def _up_options(command: argparse.ArgumentParser) -> None:
    command.add_argument("--check-in-network", action="store_true",
                         help="check health and release from a helper container on --network")
    command.add_argument("--helper-image", help="image with python3 for the helper (default: the engine image)")


def _identify_options(command: argparse.ArgumentParser) -> None:
    command.add_argument("--timeout", type=int, default=DEFAULT_IDENTIFY_SECONDS,
                         help="seconds to wait for the engine (default: %(default)s)")


def _placement_options(command: argparse.ArgumentParser) -> argparse.ArgumentParser:
    command.add_argument("--network", help="container network to join; without it the port is published on loopback")
    command.add_argument("--models", help="models volume, or absolute host directory (default: the models directory)")
    return command


def _engine_url(command: argparse.ArgumentParser) -> argparse.ArgumentParser:
    command.add_argument("--engine-url", required=True, help="base URL of the running engine")
    return command


def _serve_options(command: argparse.ArgumentParser) -> argparse.ArgumentParser:
    command.add_argument("--host", default=DEFAULT_HOST)
    command.add_argument("--port", type=int, default=DEFAULT_PORT)
    return command


def _network_options(command: argparse.ArgumentParser) -> None:
    command.add_argument("--via-network", metavar="NETWORK",
                         help="run in a helper container on this network (for an engine that publishes no port)")
    command.add_argument("--helper-image", help="image with python3 for the helper (default: the engine image)")


def main(argv: Sequence[str] | None = None) -> int:
    arguments = parser().parse_args(argv)
    try:
        return COMMANDS[arguments.command](arguments)
    except Rejected as rejected:
        print("plan rejected:\n" + "\n".join(f"  - {reason}" for reason in rejected.reasons), file=sys.stderr)
    except (ValueError, OSError, RuntimeError) as problem:
        print(f"error: {problem}", file=sys.stderr)
    return FAILURE


if __name__ == "__main__":
    sys.exit(main())
