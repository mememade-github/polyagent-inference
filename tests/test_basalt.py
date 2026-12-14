"""Basalt pack and adapter at the plan and request boundaries, without an engine process."""
import io
import json
from dataclasses import replace

import pytest

from polyagent_inference import cli
from polyagent_inference.api.chat import ChatService
from polyagent_inference.core.engine import Unsupported
from polyagent_inference.core.plan import Rejected
from polyagent_inference.core.primitives import Capacity, KVCachePrecision, Speculation, Weights
from polyagent_inference.engines import engine, probes
from polyagent_inference.engines.basalt import adapter
from polyagent_inference.engines.probe import ProbeTarget, SCHEMA_FORMAT
from polyagent_inference.engines.tool_probes import TOOLS
from polyagent_inference.launch.store import Store
from polyagent_inference.models.spec import load_model
from polyagent_inference.profiles.schema import TechniqueEntry, load_profile
from polyagent_inference.techniques.quality.script_guard import gbnf_outside, guarded_letters

PROFILE = load_profile("qwen4-rtx5090-basalt-chat")
MODEL = load_model(PROFILE.model)
PACK = MODEL.artifact(PROFILE.checkpoint)
REQUEST = {"model": PROFILE.name, "messages": [{"role": "user", "content": "hi"}]}


@pytest.fixture
def setup(tmp_path):
    return cli.Setup(PROFILE, MODEL, engine(PROFILE.engine, PROFILE.release), Store(tmp_path))


def test_named_model_and_read_only_mount(setup, capsys):
    cli.main(["--home", str(setup.store.root), "render", PROFILE.name, "--network", "isolated"])
    service = json.loads(capsys.readouterr().out)["services"]["engine"]
    assert service["volumes"] == [f"{setup.store.checkpoint_folder(PACK)}:/models/{PACK.folder()}:ro"]


def test_allowed_host_follows_the_selected_profile_name(setup):
    profile = replace(PROFILE, name="another-deployment")
    plan = replace(setup, profile=profile).plan()
    assert flags(plan)["--allowed-host"] == plan.launch.name == profile.container_name()


def test_no_masks_or_markers_derived_from_the_pack(guarded_plan, setup):
    assert not setup.store.derived_folder(PACK).exists()


def flags(plan):
    arguments = plan.launch.arguments
    return dict(zip(arguments[::2], arguments[1::2], strict=True))


@pytest.mark.parametrize("name, value", [
    ("--model", f"/models/{PACK.folder()}/{PACK.file}"), ("--kv", "nvfp4"), ("--max-context", "32768"),
    ("--max-running", "48"), ("--health-loading", "503"), ("--spec", "0")])
def test_profile_launch(setup, name, value):
    assert flags(setup.plan())[name] == value


@pytest.mark.parametrize("method, tokens", [("mtp", 1), ("dflash2", 7)])
def test_drafter_and_verification_window(setup, method, tokens):
    entry = TechniqueEntry("speculative_decoding", {"method": method, "tokens": tokens})
    profile = replace(PROFILE, techniques=(*PROFILE.techniques, entry))
    settings = flags(replace(setup, profile=profile).plan())
    assert (settings["--drafter"], settings["--spec"], settings["--suffix-draft"]) == (method, str(tokens + 1), "0")


@pytest.mark.parametrize("primitive", [
    Weights("safetensors", "folder"), Weights("basalt", "folder"), Capacity(32768, 65), Capacity(1048577, 1),
    KVCachePrecision("fp8"), Speculation("ngram", 2), Speculation("mtp", 8)])
def test_unsupported_primitives(setup, primitive):
    assert isinstance(setup.engine.resolve(primitive, MODEL, None), Unsupported)


@pytest.mark.parametrize("hardware", [{"gpus": 0}, {"gpus": 2}, {"gpus": 1, "gpu_memory_gb": 10}])
def test_unavailable_placement_rejected(setup, hardware):
    with pytest.raises(Rejected, match="launch: Basalt"):
        replace(setup, profile=replace(PROFILE, hardware=hardware)).plan()


def test_dflash2_not_enabled_on_vllm():
    profile = load_profile("qwen4-rtx5090-dedicated-chat")
    other = engine(profile.engine, profile.release)
    assert isinstance(other.resolve(Speculation("dflash2", 7), MODEL, None), Unsupported)


def test_unknown_release_refused():
    with pytest.raises(ValueError, match="no declarations"):
        engine("basalt", "0.7.2")


@pytest.mark.parametrize("loaded, version", [(False, "0.7.3"), (True, None)])
def test_identify_needs_loaded_model_and_release(setup, monkeypatch, loaded, version):
    replies = {"/health": {"service": "basalt", "loaded": loaded}, "/props": {"basalt": {"version": version}}}
    monkeypatch.setattr(adapter, "get_object", lambda path, timeout: replies[path])
    with pytest.raises(RuntimeError, match="did not report"):
        setup.engine.identify("")


def test_identify_returns_running_version_even_when_it_differs(setup, monkeypatch):
    replies = {"/health": {"service": "basalt", "loaded": True}, "/props": {"basalt": {"version": "0.7.2"}}}
    monkeypatch.setattr(adapter, "get_object", lambda path, timeout: replies[path])
    assert setup.engine.identify("") == "0.7.2"


def test_identify_probe_checks_checkpoint_in_addition_to_release(monkeypatch):
    target = ProbeTarget("", PROFILE.release, 32768, 48, f"{PACK.folder()}/{PACK.file}", "")
    props = {"basalt": {"version": PROFILE.release}, "model_alias": adapter.SERVED_MODEL_NAME,
             "model_path": "/models/wrong.basalt"}
    replies = {"/health": {"loaded": True}, "/props": props}
    monkeypatch.setattr("polyagent_inference.engines.basalt.probes.get_json", lambda target, path: replies[path])
    assert not probes("basalt")["identify"](target).passed


def test_capacity_probe_detects_silent_slot_reduction(monkeypatch):
    target = ProbeTarget("", PROFILE.release, 32768, 48, "", "")
    properties = {"default_generation_settings": {"n_ctx": 32768}, "total_slots": 32}
    monkeypatch.setattr("polyagent_inference.engines.basalt.probes.get_json", lambda *args: properties)
    assert not probes("basalt")["capacity"](target).passed


@pytest.mark.parametrize("limited, control, passes", [(32, 50, True), (33, 50, False), (1, 1, False)])
def test_budget_probe_counts_only_sampled_tokens(monkeypatch, limited, control, passes):
    target = ProbeTarget("", PROFILE.release, 32768, 48, "", "")

    def answer(target, path, body):
        assert body["logprobs"]
        count = limited if "reasoning_budget_tokens" in body else control
        return {"choices": [{"message": {"reasoning_content": "test", "content": "answer"},
                             "logprobs": {"reasoning_content": [{}] * count}}],
                "usage": {"completion_tokens_details": {"reasoning_tokens": count + 16}}}

    monkeypatch.setattr("polyagent_inference.engines.basalt.probes.post_json", answer)
    assert probes("basalt")["reasoning_budget"](target).passed is passes


def test_schema_probe_detects_unconstrained_answer_with_thinking_off(monkeypatch):
    target = ProbeTarget("", PROFILE.release, 32768, 48, "", "")

    def answer(target, path, body):
        message = {"reasoning_content": "test", "content": '{"name":"cat","count":4}'}
        if body.get("reasoning_effort") == "none":
            message = {"content": "cat"}
        return {"choices": [{"message": message}]}

    monkeypatch.setattr("polyagent_inference.engines.basalt.probes.post_json", answer)
    assert not probes("basalt")["constraint_json_schema"](target).passed


@pytest.fixture
def gateway(setup):
    return ChatService(setup.plan(), setup.engine, "http://unused.invalid")


def sent(gateway, monkeypatch, **fields):
    body = {}
    answer = {"choices": [{"index": 0, "finish_reason": "stop", "message": {"content": "hi"}}]}

    def record(prepared):
        body.update(prepared.engine_body)
        return 200, answer

    monkeypatch.setattr(gateway, "_send", record)
    assert gateway.complete({**REQUEST, **fields}).status == 200
    return body


def test_chat_caller_overrides_preset_and_keeps_budget(gateway, monkeypatch):
    body = sent(gateway, monkeypatch, temperature=0, max_completion_tokens=512)
    assert (body["temperature"], body["top_k"], body["max_tokens"], body["reasoning_budget_tokens"]) == (0, 20, 512, 256)


def test_direct_request_drops_budget(gateway, monkeypatch):
    body = sent(gateway, monkeypatch, reasoning_effort="none")
    assert body["reasoning_effort"] == "none" and "reasoning_budget_tokens" not in body


def test_schema_passes_through(gateway, monkeypatch):
    assert sent(gateway, monkeypatch, response_format=SCHEMA_FORMAT)["response_format"] == SCHEMA_FORMAT


ALLOWED = ("hangul", "latin", "greek")


@pytest.fixture
def guarded_plan(setup):
    guard = TechniqueEntry("script_guard", {"allow": ALLOWED, "phase": "answer"}, "optional")
    profile = replace(PROFILE, techniques=(*PROFILE.techniques, guard))
    return replace(setup, profile=profile).plan()


@pytest.fixture
def guarded_gateway(guarded_plan, setup):
    return ChatService(guarded_plan, setup.engine, "")


def test_grammar_guard_enabled_at_launch(guarded_plan):
    assert flags(guarded_plan)["--gbnf-grammar"] == "on"


def test_grammar_guard_sends_the_banned_ranges(guarded_gateway, monkeypatch):
    body = sent(guarded_gateway, monkeypatch)
    assert body["grammar"] == gbnf_outside(guarded_letters(allow=ALLOWED).banned)


@pytest.mark.parametrize("field", [{"tools": TOOLS}, {"response_format": SCHEMA_FORMAT}])
def test_grammar_guard_excludes_tools_and_json(guarded_gateway, field, monkeypatch):
    monkeypatch.setattr(guarded_gateway, "_send", lambda prepared: pytest.fail("sent conflicting fields"))
    assert guarded_gateway.complete({**REQUEST, **field}).status == 400


@pytest.mark.parametrize("field", [{"tools": TOOLS}, {"response_format": SCHEMA_FORMAT}])
def test_disabling_the_guard_releases_the_format_slot(guarded_gateway, field, monkeypatch):
    body = sent(guarded_gateway, monkeypatch, polyagent={"techniques": {"script_guard": False}}, **field)
    assert "grammar" not in body and field.items() <= body.items()


@pytest.mark.parametrize("control, text, passes", [
    ("ヅㄱ丂", "ㄱ", True), ("ㄱ", "ㄱ", False), ("ヅㄱ丂", "ヅㄱ", False), ("ヅㄱ丂", "", False)])
def test_grammar_probe_needs_a_control_and_permitted_output(monkeypatch, control, text, passes):
    target = ProbeTarget("", PROFILE.release, 32768, 48, "", "")

    def answer(target, path, body):
        return {"choices": [{"message": {"content": text if "grammar" in body else control}}]}

    monkeypatch.setattr("polyagent_inference.engines.basalt.probes.post_json", answer)
    assert probes("basalt")["constraint_script_grammar"](target).passed is passes


def test_single_slot_still_refuses_bias(setup, monkeypatch):
    profile = replace(PROFILE, serving={**PROFILE.serving, "parallel": 1})
    gateway = ChatService(replace(setup, profile=profile).plan(), setup.engine, "")
    monkeypatch.setattr(gateway, "_send", lambda prepared: pytest.fail("sent unsupported logit_bias"))
    assert gateway.complete({**REQUEST, "logit_bias": {"1": -100}}).status == 400


@pytest.mark.parametrize("fields", [
    {"n": 2}, {"logit_bias": {"1": -100}}, {"reasoning_effort": "invalid"},
    {"tools": TOOLS, "parallel_tool_calls": False}, {"tools": TOOLS, "response_format": SCHEMA_FORMAT}])
def test_request_refused_before_send(gateway, fields, monkeypatch):
    monkeypatch.setattr(gateway, "_send", lambda prepared: pytest.fail("sent an unsupported request"))
    assert gateway.complete({**REQUEST, **fields}).status == 400


def test_basalt_error_followed_by_done_is_relayed_as_error_only(gateway, monkeypatch):
    error = b'data: {"error": {"type": "server_error", "message": "stopped"}}\n\n'
    wire = io.BytesIO(b": keep-alive\n\n" + error + b"data: [DONE]\n\n")
    monkeypatch.setattr("polyagent_inference.api.chat.open_stream", lambda *args: wire)
    assert b"".join(gateway.stream({**REQUEST, "stream": True}).body) == error
