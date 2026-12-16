"""Basalt pack and adapter at the plan and request boundaries, without an engine process."""
import io
import json
import re
from dataclasses import replace

import pytest

from polyagent_inference import cli
from polyagent_inference.api.chat import ChatService
from polyagent_inference.core.engine import ChatRequest, Lowering, Unsupported
from polyagent_inference.core.plan import Rejected, RequestRejected
from polyagent_inference.core.primitives import Capacity, KVCachePrecision, Speculation, Weights
from polyagent_inference.engines import engine, probes
from polyagent_inference.engines.basalt import adapter
from polyagent_inference.engines.probe import ProbeTarget, SCHEMA_FORMAT
from polyagent_inference.engines.tool_probes import NAMED_CHOICE, TOOLS
from polyagent_inference.launch.store import Store
from polyagent_inference.models.spec import load_model
from polyagent_inference.profiles.schema import TechniqueEntry, load_profile

PROFILE = load_profile("qwen4-rtx5090-basalt-chat")
VISION = load_profile("qwen4-rtx5090-basalt-vision-chat")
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
    assert flags(plan)["--allowed-host"] == plan.launch.name


def test_no_masks_or_markers_derived_from_the_pack(setup):
    setup.plan()
    assert not setup.store.derived_folder(PACK).exists()


def flags(plan):
    arguments = plan.launch.arguments
    return dict(zip(arguments[::2], arguments[1::2], strict=True))


def image_plan(setup, **overrides):
    images = {**VISION.serving["images"], **overrides}
    profile = replace(VISION, serving={**VISION.serving, "images": images})
    return replace(setup, profile=profile).plan()


def test_bundled_text_launch_keeps_vision_off(setup):
    assert "--vision" not in flags(setup.plan())


def test_image_launch_enables_the_dynamic_encoder(setup):
    assert flags(image_plan(setup))["--vision"] == "dynamic"


@pytest.fixture
def image_service(setup):
    return ChatService(image_plan(setup), setup.engine, "http://engine.invalid")


def image_message():
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}
    return {"role": "user", "content": [image]}


def test_image_part_reaches_the_engine_unchanged(image_service):
    request = {"model": VISION.name, "messages": [image_message()]}
    assert image_service._prepare(request).engine_body["messages"] == [image_message()]


def test_gateway_checks_image_count_across_messages(image_service):
    with pytest.raises(RequestRejected, match="at most 1"):
        image_service._prepare({"model": VISION.name, "messages": [image_message(), image_message()]})


def test_image_launch_refuses_a_different_processor_cap(setup):
    with pytest.raises(Rejected, match="max_pixels"):
        image_plan(setup, max_pixels=4194304)


def test_other_qwen4_models_cannot_inherit_the_a3b_pixel_bound(setup):
    other = replace(setup, model=replace(MODEL, name="different-qwen4"))
    with pytest.raises(Rejected, match="dynamic vision requires"):
        image_plan(other)


@pytest.mark.parametrize("name, value", [
    ("--model", f"/models/{PACK.folder()}/{PACK.file}"), ("--kv", "nvfp4"), ("--max-context", "32768"),
    ("--max-running", "28"), ("--health-loading", "503"), ("--spec", "8"), ("--drafter", "dflash2"),
    ("--vram-reserve-mib", "3072"), ("--gbnf-grammar", "on")])
def test_profile_launch(setup, name, value):
    assert flags(setup.plan())[name] == value


@pytest.mark.parametrize("name, value", [("--drafter", "mtp"), ("--spec", "2"), ("--suffix-draft", "0")])
def test_mtp_window_and_lookup(setup, name, value):
    entry = TechniqueEntry("speculative_decoding", {"method": "mtp", "tokens": 1})
    profile = replace(PROFILE, techniques=(entry,))
    assert flags(replace(setup, profile=profile).plan())[name] == value


def test_no_drafter_without_speculation(setup):
    assert flags(replace(setup, profile=replace(PROFILE, techniques=())).plan())["--spec"] == "0"


@pytest.mark.parametrize("primitive", [
    Weights("safetensors", "folder"), Weights("basalt", "folder"), Capacity(32768, 65), Capacity(1048577, 1),
    KVCachePrecision("fp8"), Speculation("ngram", 2), Speculation("mtp", 8)])
def test_unsupported_primitives(setup, primitive):
    assert isinstance(setup.engine.resolve(primitive, MODEL, None), Unsupported)


@pytest.mark.parametrize("hardware", [{"gpus": 0}, {"gpus": 2}])
def test_unavailable_placement_rejected(setup, hardware):
    with pytest.raises(Rejected, match="launch: Basalt"):
        replace(setup, profile=replace(PROFILE, hardware=hardware)).plan()


@pytest.mark.parametrize("budget, reserve", [(30.5, "1536"), (30.4, "1639")])
def test_reserve_tracks_the_budget(setup, budget, reserve):
    hardware = {**PROFILE.hardware, "gpu_total_gb": 32, "gpu_memory_gb": budget}
    profile = replace(PROFILE, hardware=hardware)
    assert flags(replace(setup, profile=profile).plan())["--vram-reserve-mib"] == reserve


def test_budget_below_observed_weight_placement_is_rejected(setup):
    profile = replace(PROFILE, hardware={**PROFILE.hardware, "gpu_memory_gb": 18})
    with pytest.raises(Rejected, match="checkpoint does not fit"):
        replace(setup, profile=profile).plan()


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


OFF = {"polyagent": {"techniques": {"script_guard": False}}}


@pytest.mark.parametrize("field, expected", [
    ("temperature", 0), ("top_k", 20), ("max_tokens", 512), ("reasoning_budget_tokens", 256)])
def test_caller_overrides_preset_and_keeps_budget(gateway, field, expected):
    body = gateway._prepare({**REQUEST, "temperature": 0, "max_completion_tokens": 512}).engine_body
    assert body[field] == expected


@pytest.mark.parametrize("effort", ["none", "low", "medium", "high", "xhigh", "max"])
def test_effort_reaches_the_engine(gateway, effort):
    body = gateway._prepare({**REQUEST, "reasoning_effort": effort}).engine_body
    assert body["reasoning_effort"] == effort


def test_direct_request_drops_budget(gateway):
    body = gateway._prepare({**REQUEST, "reasoning_effort": "none"}).engine_body
    assert "reasoning_budget_tokens" not in body


def test_removing_guard_from_profile_closes_raw_grammar(setup):
    techniques = tuple(entry for entry in PROFILE.techniques if entry.use != "script_guard")
    plan = replace(setup, profile=replace(PROFILE, techniques=techniques)).plan()
    assert "--gbnf-grammar" not in flags(plan)


@pytest.mark.parametrize("answer, allowed", [("한글 ㄱabc Ω", True), ("ヅ", False), ("丂", False), ("가Я", False)])
def test_bundled_grammar_character_class(gateway, answer, allowed):
    grammar = gateway._prepare(REQUEST).engine_body["grammar"]
    expression = grammar.removeprefix("root ::= ")
    assert bool(re.fullmatch(expression, answer)) is allowed


@pytest.mark.parametrize("field", [{"tools": TOOLS}, {"response_format": SCHEMA_FORMAT}])
def test_grammar_guard_excludes_tools_and_json(gateway, field, monkeypatch):
    monkeypatch.setattr(gateway, "_send", lambda prepared: pytest.fail("sent conflicting fields"))
    assert gateway.complete({**REQUEST, **field}).status == 400


@pytest.mark.parametrize("choice", ["auto", "required", NAMED_CHOICE])
def test_disabling_guard_for_tools_with_json(gateway, choice):
    fields = {"response_format": SCHEMA_FORMAT, "tools": TOOLS, "tool_choice": choice}
    body = gateway._prepare({**REQUEST, **OFF, **fields}).engine_body
    assert {key: body[key] for key in (*fields, "grammar") if key in body} == fields


@pytest.mark.parametrize("control, text, passes", [
    ("ヅㄱ丂", "ㄱ", True), ("ㄱ", "ㄱ", False), ("ヅㄱ丂", "ヅㄱ", False), ("ヅㄱ丂", "", False)])
def test_grammar_probe_needs_a_control_and_permitted_output(setup, monkeypatch, control, text, passes):
    name = "constraint_script_grammar"
    monkeypatch.setattr(cli, "probes_for", lambda engine: {name: probes(engine)[name]})

    def answer(target, path, body):
        return {"choices": [{"message": {"content": text if "grammar" in body else control}}]}

    monkeypatch.setattr("polyagent_inference.engines.basalt.probes.post_json", answer)
    monkeypatch.setattr("polyagent_inference.engines.basalt.probes.request_json",
                        lambda *args, **kwargs: pytest.fail("the bundled guard needs an active grammar probe"))
    result = cli.main(["--home", str(setup.store.root), "probe", PROFILE.name, "--engine-url", "http://engine"])
    assert result == (cli.SUCCESS if passes else cli.FAILURE)


@pytest.mark.parametrize("message, expected", [
    ("start the server with --gbnf-grammar on", cli.SUCCESS), ("bad model", cli.FAILURE)])
def test_disabled_guard_probe_checks_the_refusal_reason(setup, monkeypatch, message, expected):
    name = "constraint_script_grammar"
    profile = replace(PROFILE, techniques=tuple(entry for entry in PROFILE.techniques if entry.use != "script_guard"))
    monkeypatch.setattr(cli, "load_setup", lambda args: replace(setup, profile=profile))
    monkeypatch.setattr(cli, "probes_for", lambda engine: {name: probes(engine)[name]})
    monkeypatch.setattr("polyagent_inference.engines.basalt.probes.request_json",
                        lambda *args, **kwargs: (400, {"error": {"message": message}}))
    monkeypatch.setattr("polyagent_inference.engines.basalt.probes.post_json",
                        lambda *args, **kwargs: pytest.fail("no active grammar in this profile"))
    assert cli.main(["probe", PROFILE.name, "--engine-url", "http://engine"]) == expected


@pytest.mark.parametrize("calls", [True, False])
def test_combination_probe_fails_when_the_engine_always_chooses_one_branch(monkeypatch, calls):
    target = ProbeTarget("", PROFILE.release, 32768, 40, "", "")
    choice = {"message": {"content": '{"name":"cat","count":4}'}, "finish_reason": "stop"}
    if calls:
        function = {"name": "get_weather", "arguments": '{"city":"Seoul"}'}
        choice = {"message": {"tool_calls": [{"function": function}]}, "finish_reason": "tool_calls"}
    monkeypatch.setattr("polyagent_inference.engines.basalt.probes.post_json", lambda *args: {"choices": [choice]})
    assert not probes("basalt")["tools_with_response_format"](target).passed


def test_single_slot_still_refuses_bias(setup, monkeypatch):
    profile = replace(PROFILE, serving={**PROFILE.serving, "parallel": 1})
    gateway = ChatService(replace(setup, profile=profile).plan(), setup.engine, "")
    monkeypatch.setattr(gateway, "_send", lambda prepared: pytest.fail("sent unsupported logit_bias"))
    assert gateway.complete({**REQUEST, "logit_bias": {"1": -100}}).status == 400


@pytest.mark.parametrize("fields", [
    {"n": 2}, {"logit_bias": {"1": -100}}, {"reasoning_effort": "invalid"},
    {"tools": TOOLS, "parallel_tool_calls": False}])
def test_request_refused_before_send(gateway, fields, monkeypatch):
    monkeypatch.setattr(gateway, "_send", lambda prepared: pytest.fail("sent an unsupported request"))
    assert gateway.complete({**REQUEST, **OFF, **fields}).status == 400


def test_basalt_error_followed_by_done_is_relayed_as_error_only(gateway, monkeypatch):
    error = b'data: {"error": {"type": "server_error", "message": "stopped"}}\n\n'
    wire = io.BytesIO(b": keep-alive\n\n" + error + b"data: [DONE]\n\n")
    monkeypatch.setattr("polyagent_inference.api.chat.open_stream", lambda *args: wire)
    assert b"".join(gateway.stream({**REQUEST, "stream": True}).body) == error


def weather_call(arguments):
    return {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": arguments}}


TOOL_MESSAGE = {"tool_calls": [weather_call('{"city":"Seoul"}')]}
TOOL_DELTA = {"tool_calls": [{"index": 0, **weather_call('{"city":"Seoul"}')}]}
COMBINED = {**REQUEST, **OFF, "tools": TOOLS, "response_format": SCHEMA_FORMAT}


def json_results(body):
    return [check["passed"] for check in body["polyagent"]["checks"] if check["check"] == "json_parse"]


@pytest.mark.parametrize("message, expected", [
    (TOOL_MESSAGE, []), ({"content": '{"name":"cat","count":4}'}, [True]), ({"content": ""}, [False])])
def test_json_check_only_for_the_answer_branch(gateway, message, expected, monkeypatch):
    choice = {"index": 0, "message": message, "finish_reason": "tool_calls" if "tool_calls" in message else "stop"}
    monkeypatch.setattr(gateway, "_send", lambda prepared: (200, {"choices": [choice]}))
    assert json_results(gateway.complete(COMBINED).body) == expected


def event(delta, finish=None):
    choice = {"index": 0, "delta": delta, "finish_reason": finish}
    return b"data: " + json.dumps({"choices": [choice]}).encode() + b"\n\n"


@pytest.mark.parametrize("parts, finish, expected", [
    ([{"content": "\n"}, TOOL_DELTA, {"content": ""}], "tool_calls", []),
    ([{"content": '{"name":"cat",'}, {"content": '"count":4}'}], "stop", [True]),
    ([{"content": '{"name":'}], "length", [False]),
])
def test_stream_reports_json_for_fragmented_answers_only(gateway, parts, finish, expected, monkeypatch):
    wire = io.BytesIO(b"".join(map(event, parts)) + event({}, finish) + b"data: [DONE]\n\n")
    monkeypatch.setattr("polyagent_inference.api.chat.open_stream", lambda *args: wire)
    chunks = list(gateway.stream({**COMBINED, "stream": True}).body)
    assert json_results(json.loads(chunks[-2].removeprefix(b"data: "))) == expected


def test_tool_branch_checks_all_text_without_parsing_it_as_json(gateway, monkeypatch):
    call = {"index": 0, **weather_call('{"city":"丂"}')}
    parts = [{"content": "中"}, {"tool_calls": [call]}, {"content": "ヅ"}]
    wire = io.BytesIO(b"".join(map(event, parts)) + event({}, "tool_calls") + b"data: [DONE]\n\n")
    monkeypatch.setattr("polyagent_inference.api.chat.open_stream", lambda *args: wire)
    chunks = list(gateway.stream({**COMBINED, "stream": True}).body)
    report = json.loads(chunks[-2].removeprefix(b"data: "))["polyagent"]
    assert report["checks"] == [{"check": "script_count", "count": 3}]


def test_without_a_gpu_budget_the_engine_chooses_its_reserve(setup):
    profile = replace(PROFILE, hardware={"gpus": 1})
    assert "--vram-reserve-mib" not in flags(replace(setup, profile=profile).plan())


def test_duplicate_request_fields_cannot_silently_replace_the_model(setup):
    request = ChatRequest(PROFILE.name, tuple(REQUEST["messages"]))
    invalid = Lowering(setup.engine.capabilities()[0], request={"model": "other"})
    with pytest.raises(ValueError, match="repeated Basalt request fields.*model"):
        setup.engine.build_request(request, [invalid])


def test_basalt_accepts_bounded_integers_but_refuses_nested_patterns(gateway):
    item = {"type": "integer", "minimum": -4, "maximum": -2}
    schema = {"type": "object", "properties": {"values": {"type": "array", "items": item}},
              "required": ["values"], "additionalProperties": False}
    tool = {"type": "function", "function": {"name": "submit", "parameters": schema, "strict": True}}
    body = {**REQUEST, **OFF, "tools": [tool]}
    assert gateway._prepare(body).engine_body["tools"] == [tool]
    schema["properties"]["values"]["items"] = {"type": "string", "pattern": "^[A-Z]{2,4}$"}
    reply = gateway.complete(body)
    assert reply.status == 400 and "pattern" in reply.body["error"]["message"]
