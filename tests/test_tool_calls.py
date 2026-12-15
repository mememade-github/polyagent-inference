"""Tool calling: the request schema, the plan per engine and model family, per-request resolution, the declared
incompatible combination, and the gateway passing calls through (ARCHITECTURE.md sections 4.4, 4.6, 5 and 7)."""
import dataclasses
import io
import json

import pytest

from fake_engine import MODEL, FakeEngine, capability, catalogue, constraint_capability, profile
from polyagent_inference import cli
from polyagent_inference.api import chat
from polyagent_inference.api.chat import COMPLETIONS_PATH, ChatService
from polyagent_inference.api.normalize import FIELDS, normalize
from polyagent_inference.api.ops import OUTPUT_CHECKS
from polyagent_inference.api.server import Gateway
from polyagent_inference.core.engine import Evidence, Incompatible, Unsupported
from polyagent_inference.core.plan import Catalogue, RequestRejected
from polyagent_inference.core.planner import Planner
from polyagent_inference.core.primitives import Constraint, ToolCalls
from polyagent_inference.core.request import RequestResolver
from polyagent_inference.core.technique import registry
from polyagent_inference.engines.common import tool_calls_lowering
from polyagent_inference.engines.llamacpp.adapter import LlamaCpp
from polyagent_inference.engines.sglang.adapter import SGLang
from polyagent_inference.engines.vllm.adapter import VLLM
from polyagent_inference.launch.store import Store
from polyagent_inference.profiles.schema import profile_from_dict
from thinker import THINKER, thinker_profile, thinker_store
from tiny_gguf import HAN_MIDDLE, SPACE_HELLO, write_gguf
from tiny_tokenizer import write_tokenizer_json

WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "Weather of a city.",
                                            "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                                                           "required": ["city"]}}}
NAMED = {"type": "function", "function": {"name": "get_weather"}}
CALL = {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Seoul\"}"}}
HISTORY = [{"role": "user", "content": "Weather in Seoul?"},
           {"role": "assistant", "content": None, "tool_calls": [CALL]},
           {"role": "tool", "tool_call_id": "call_1", "content": "{\"temp_c\": -3}"}]
JSON_FORMAT = {"type": "json_object"}
BUILD = "0.35.0rc1.dev499+gf07ca0633"
QWEN2 = dataclasses.replace(MODEL, family="qwen2")


def body(**fields) -> dict:
    return {"model": "m", "messages": [{"role": "user", "content": "hi"}], **fields}


def tool_field(**fields) -> ToolCalls:
    return next(caller.primitive for caller in normalize(body(**fields)).caller if caller.name == "tools")


def refusal(**fields) -> RequestRejected:
    with pytest.raises(RequestRejected) as caught:
        normalize(body(**fields))
    return caught.value


# Request validation: accepted shapes.

def test_tools_become_one_tool_calls_primitive():
    assert tool_field(tools=[WEATHER], tool_choice="auto", parallel_tool_calls=True) == ToolCalls(
        (WEATHER,), "auto", True)


def test_absent_tool_choice_is_the_auto_kind():
    assert tool_field(tools=[WEATHER]).choice_kind() == "auto"


def test_named_function_is_the_function_kind():
    assert tool_field(tools=[WEATHER], tool_choice=NAMED).choice_kind() == "function"


def test_tool_choice_none_does_not_act_on_the_engine():
    assert not tool_field(tools=[WEATHER], tool_choice="none").acts()


def test_history_with_calls_and_results_passes_unchanged():
    assert list(normalize({**body(), "messages": HISTORY}).request.messages) == HISTORY


def test_assistant_call_content_may_be_text():
    message = {"role": "assistant", "content": "Checking.", "tool_calls": [CALL]}
    assert normalize({**body(), "messages": [message]}).request.messages[0]["content"] == "Checking."


# Request validation: refused shapes.

@pytest.mark.parametrize("fields, param", [
    ({"tools": []}, "tools"),
    ({"tools": [{"type": "code", "function": WEATHER["function"]}]}, "tools[0]"),
    ({"tools": [{"type": "function", "function": {**WEATHER["function"], "strict": 1}}]},
     "tools[0].function.strict"),
    ({"tools": [{"type": "function", "function": {"description": "no name"}}]}, "tools[0].function"),
    ({"tools": [{"type": "function", "function": {"name": "f", "parameters": "{}"}}]}, "tools[0].function.parameters"),
    ({"tools": [WEATHER], "tool_choice": "any"}, "tool_choice"),
    ({"tools": [WEATHER], "tool_choice": {"type": "function", "function": {"name": "other"}}}, "tool_choice"),
    ({"tool_choice": "auto"}, "tool_choice"),
    ({"parallel_tool_calls": False}, "parallel_tool_calls"),
    ({"tools": [WEATHER], "parallel_tool_calls": "no"}, "parallel_tool_calls"),
    ({"functions": [WEATHER["function"]]}, "functions"),
    ({"function_call": "auto"}, "function_call"),
])
def test_refused_tool_field(fields, param):
    assert refusal(**fields).param == param


@pytest.mark.parametrize("message, param", [
    ({"role": "tool", "content": "x"}, "messages[0].tool_call_id"),
    ({"role": "tool", "tool_call_id": "c", "content": "x", "name": "f"}, "messages[0]"),
    ({"role": "assistant", "content": None}, "messages[0].content"),
    ({"role": "assistant", "content": None, "tool_calls": [{**CALL, "function": {"name": "f", "arguments": {}}}]},
     "messages[0].tool_calls[0]"),
    ({"role": "assistant", "content": None, "tool_calls": []}, "messages[0].tool_calls"),
    ({"role": "user", "content": "x", "tool_calls": [CALL]}, "messages[0]"),
])
def test_refused_message(message, param):
    with pytest.raises(RequestRejected) as caught:
        normalize({**body(), "messages": [message]})
    assert caught.value.param == param


# The plan: launch settings per engine and family, and the refusal for a family without a declaration.

def test_vllm_qwen4_plan_launches_the_tool_parser(tmp_path):
    catalogue_ = Catalogue(registry(), FIELDS, tuple(OUTPUT_CHECKS))
    plan = Planner(VLLM(BUILD), thinker_store(tmp_path), catalogue_).plan(thinker_profile(), THINKER)
    arguments = list(plan.launch.arguments)
    assert ("--enable-auto-tool-choice" in arguments, arguments[arguments.index("--tool-call-parser") + 1]) == (
        True, "qwen4")


def example_plan(capsys, profile, *options):
    status = cli.main([*options, "plan", profile])
    output = capsys.readouterr()
    assert status == cli.SUCCESS, output.err
    return json.loads(output.out)


@pytest.fixture
def sglang_plan(tmp_path, capsys):
    write_tokenizer_json(tmp_path / "models" / "Qwen2.5-0.5B-Instruct", ["a", "中"], [], decoder={})
    return example_plan(capsys, "example-sglang-chat", "--home", str(tmp_path))


def test_sglang_example_launches_the_qwen_tool_parser(sglang_plan):
    arguments = sglang_plan["launch"]["arguments"]
    assert arguments[arguments.index("--tool-call-parser") + 1] == "qwen"


def test_llamacpp_example_accepts_tools_through_the_chat_template(tmp_path, capsys):
    store = Store(tmp_path / "home", tmp_path / "models")
    checkpoint = cli.load_model("qwen2.5-0.5b-instruct").artifact("q4_k_m")
    write_gguf(store.checkpoint_path(checkpoint), ["a", HAN_MIDDLE])
    plan = example_plan(capsys, "example-chat", "--home", str(store.root), "--models-dir", str(store.models_dir))
    assert plan["caller_fields"]["tools"] == [{
        "via": "chat template", "evidence": "probe",
        "limits": {"tool_choice": ["auto", "none"], "parallel_tool_calls": [True], "strict_tool_choice": []}}]


def test_family_without_a_declaration_refuses_tools_with_the_reason():
    declared = dataclasses.replace(capability(ToolCalls, "parser"), families=frozenset({"qwen2"}))
    plan = Planner(FakeEngine([declared]), None, catalogue()).plan(profile(), MODEL)
    assert plan.caller_fields["tools"] == Unsupported("tools", ("family tiny is not declared for ToolCalls in fake 1",))


# Limits per engine release.

@pytest.mark.parametrize("engine, model, primitive", [
    (LlamaCpp("b13043"), QWEN2, ToolCalls((WEATHER,), "required")),
    (LlamaCpp("b13043"), QWEN2, ToolCalls((WEATHER,), NAMED)),
    (LlamaCpp("b13043"), QWEN2, ToolCalls((WEATHER,), None, False)),
    (SGLang("1.0.0"), QWEN2, ToolCalls((WEATHER,), "auto", False)),
])
def test_tool_use_the_release_does_not_honour_is_unsupported(engine, model, primitive):
    assert isinstance(engine.resolve(primitive, model, None), Unsupported)


@pytest.mark.parametrize("engine, model, primitive", [
    (LlamaCpp("b13043"), QWEN2, ToolCalls((WEATHER,), "auto", True)),
    (LlamaCpp("b13043"), QWEN2, ToolCalls((WEATHER,), "none", False)),
    (SGLang("1.0.0"), QWEN2, ToolCalls((WEATHER,), NAMED)),
    (VLLM(BUILD), THINKER, ToolCalls((WEATHER,), "required", False)),
])
def test_tool_use_the_release_honours_resolves(engine, model, primitive):
    assert not isinstance(engine.resolve(primitive, model, None), Unsupported)


def test_tool_choice_none_sends_no_tool_field():
    assert tool_calls_lowering(capability(ToolCalls, "parser"), ToolCalls((WEATHER,), "none", False)).request == {}


def test_tool_fields_are_sent_as_given():
    lowering = tool_calls_lowering(capability(ToolCalls, "parser"), ToolCalls((WEATHER,), NAMED))
    assert lowering.request == {"tools": [WEATHER], "tool_choice": NAMED}


# Per-request resolution and the declared incompatible combination.

TOOLS_WITH_CONSTRAINT = Incompatible(frozenset({ToolCalls, Constraint}), "not together", Evidence.doc("test"))


def resolve(**fields):
    engine = FakeEngine([capability(ToolCalls, "parser"), constraint_capability("json_object", "json")],
                        [TOOLS_WITH_CONSTRAINT])
    plan = Planner(engine, None, catalogue()).plan(profile(), MODEL)
    normalized = normalize(body(**fields))
    return RequestResolver(plan, engine).resolve(normalized.caller, normalized.switched_off, normalized.request)[0]


def test_tools_are_reported_as_a_caller_field():
    assert resolve(tools=[WEATHER]).caller == [{"field": "tools", "primitive": "ToolCalls", "via": "parser"}]


def test_tools_with_a_constraint_are_refused_with_the_declared_reason():
    with pytest.raises(RequestRejected) as caught:
        resolve(tools=[WEATHER], response_format=JSON_FORMAT)
    assert (caught.value.code, caught.value.reasons) == ("unrealizable", ["Constraint with ToolCalls: not together"])


def test_tool_choice_none_with_a_constraint_is_served():
    assert len(resolve(tools=[WEATHER], tool_choice="none", response_format=JSON_FORMAT).lowerings()) == 2


# The gateway over the llama.cpp adapter, with the engine's transport stubbed.

PROFILE = {
    "name": "tiny-chat", "model": "tiny", "checkpoint": "q",
    "engine": {"name": "llamacpp", "release": "b13043", "image": "example/llama:b13043"},
    "hardware": {"gpus": 0, "cpus": 2}, "serving": {"context_tokens": 64, "parallel": 1},
    "techniques": [{"use": "script_guard", "params": {"forbid": ["Han"]}, "policy": "optional"}],
}
HAN_CALL = {"type": "function", "id": "abc", "function": {"name": "get_weather", "arguments": "{\"city\": \"中\"}"}}
CALL_ANSWER = {"id": "c1", "object": "chat.completion", "created": 1,
               "choices": [{"index": 0, "finish_reason": "tool_calls",
                            "message": {"role": "assistant", "content": "", "tool_calls": [HAN_CALL]}}]}
CALL_STREAM = (b'data: {"id": "c1", "object": "chat.completion.chunk", "created": 1, "choices": [{"index": 0, '
               b'"delta": {"tool_calls": [{"index": 0, "id": "abc", "type": "function", '
               b'"function": {"name": "get_weather", "arguments": "{\\"city\\": \\"\\u4e2d"}}]}}]}\n\n'
               b'data: {"id": "c1", "object": "chat.completion.chunk", "created": 1, "choices": [{"index": 0, '
               b'"delta": {"tool_calls": [{"index": 0, "function": {"arguments": "\\"}"}}]}, '
               b'"finish_reason": "tool_calls"}]}\n\n'
               b"data: [DONE]\n\n")


@pytest.fixture
def gateway(tmp_path):
    store = Store(tmp_path)
    write_gguf(store.checkpoint_path(QWEN2.artifacts[0]), ["a", HAN_MIDDLE, SPACE_HELLO])
    engine = LlamaCpp("b13043")
    plan = Planner(engine, store, Catalogue(registry(), FIELDS, tuple(OUTPUT_CHECKS))).plan(
        profile_from_dict(PROFILE), QWEN2)
    return Gateway({"tiny-chat": ChatService(plan, engine, "http://engine.invalid:8080")})


@pytest.fixture
def sent(monkeypatch):
    bodies = []

    def answer(method, url, request=None, timeout=600):
        bodies.append(request)
        return 200, CALL_ANSWER

    monkeypatch.setattr(chat, "request_json", answer)
    return bodies


def post(gateway, **fields):
    request = {"model": "tiny-chat", "messages": [{"role": "user", "content": "hi"}], **fields}
    return gateway.post(COMPLETIONS_PATH, json.dumps(request).encode("utf-8"))


def test_calls_pass_through_unchanged(gateway, sent):
    assert post(gateway, tools=[WEATHER]).body["choices"] == CALL_ANSWER["choices"]


def test_output_check_counts_the_letters_of_the_arguments(gateway, sent):
    assert post(gateway, tools=[WEATHER]).body["polyagent"]["checks"] == [{"check": "script_count", "count": 1}]


def test_tools_and_choice_reach_the_engine(gateway, sent):
    post(gateway, tools=[WEATHER], tool_choice="auto")
    assert (sent[0]["tools"], sent[0]["tool_choice"]) == ([WEATHER], "auto")


def test_tool_choice_none_keeps_the_tool_fields_from_the_engine(gateway, sent):
    post(gateway, messages=HISTORY, tools=[WEATHER], tool_choice="none")
    assert {"tools", "tool_choice", "parallel_tool_calls"} & set(sent[0]) == set()


def test_history_reaches_the_engine_unchanged(gateway, sent):
    post(gateway, messages=HISTORY, tools=[WEATHER])
    assert sent[0]["messages"] == HISTORY


def test_tools_with_response_format_are_refused(gateway, sent):
    reply = post(gateway, tools=[WEATHER], response_format=JSON_FORMAT)
    assert (reply.status, reply.body["error"]["code"], sent) == (400, "unrealizable", [])


def test_required_tool_choice_is_refused_on_this_release(gateway, sent):
    reply = post(gateway, tools=[WEATHER], tool_choice="required")
    assert (reply.status, reply.body["error"]["code"]) == (400, "unsupported_field")


@pytest.fixture
def events(gateway, monkeypatch):
    monkeypatch.setattr(chat, "open_stream", lambda url, request, timeout=600: io.BytesIO(CALL_STREAM))
    reply = post(gateway, tools=[WEATHER], stream=True)
    return [json.loads(event.decode("utf-8")[len("data:"):]) for event in reply.body if b"[DONE]" not in event]


def test_streamed_call_deltas_pass_through_unchanged(events):
    assert events[0]["choices"][0]["delta"]["tool_calls"][0]["function"] == {
        "name": "get_weather", "arguments": "{\"city\": \"中"}


def test_stream_report_counts_the_letters_of_the_arguments(events):
    assert events[-1]["polyagent"]["checks"] == [{"check": "script_count", "count": 1}]


# A reply sent back as history: the keys only a reply carries are accepted and not sent on (captured round-8 replies).

VLLM_CALL = {"name": "get_weather", "arguments": "{\"city\": \"Seoul\", \"unit\": \"celsius\"}"}
SEOUL_CALL = {"name": "get_weather", "arguments": "{\"city\": \"Seoul\"}"}
VLLM_REPLY = {"role": "assistant", "content": None, "refusal": None, "audio": None, "function_call": None,
              "tool_calls": [{"id": "chatcmpl-tool-b0617fa42df9af48", "type": "function", "function": VLLM_CALL}],
              "reasoning_content": "The user is asking me to use the get_weather tool."}
VLLM_ENGINE_REPLY = {**{key: value for key, value in VLLM_REPLY.items() if key != "reasoning_content"},
                     "reasoning": "The user is asking me to use the get_weather tool."}
VLLM_TEXT_REPLY = {"role": "assistant", "content": "Hello! 👋", "refusal": None, "audio": None, "function_call": None,
                   "reasoning_content": "The user is saying hello."}
SGLANG_REPLY = {"role": "assistant", "content": "", "reasoning_content": None,
                "tool_calls": [{"id": "call_adcaa5efa8f440dc8e483dcb", "index": 0, "type": "function",
                                "function": SEOUL_CALL}]}
SGLANG_TEXT_REPLY = {"role": "assistant", "content": "서울의 현재 날씨는 -3도입니다.", "reasoning_content": None}
LLAMACPP_REPLY = {"role": "assistant", "content": "",
                  "tool_calls": [{"type": "function", "function": SEOUL_CALL,
                                  "id": "eWgYCqA67qxXkPCaLeZBrdKs9T6tlbU2"}]}
SENT_KEYS = {"role", "content", "tool_calls"}


def echoed(reply: dict) -> dict:
    """The reply as the engine receives it when a client sends it back with a tool result."""
    calls = reply.get("tool_calls") or [{"id": "none"}]
    result = {"role": "tool", "tool_call_id": calls[0]["id"], "content": "{\"temp_c\": -3}"}
    messages = [{"role": "user", "content": "Weather?"}, reply, result]
    return normalize({**body(), "messages": messages}).request.messages[1]


@pytest.mark.parametrize("reply", [VLLM_REPLY, VLLM_ENGINE_REPLY, VLLM_TEXT_REPLY, SGLANG_REPLY, SGLANG_TEXT_REPLY,
                                   LLAMACPP_REPLY])
def test_echoed_reply_keeps_only_the_keys_the_engines_take(reply):
    assert set(echoed(reply)) <= SENT_KEYS


@pytest.mark.parametrize("reply", [VLLM_REPLY, SGLANG_REPLY, LLAMACPP_REPLY])
def test_echoed_calls_are_sent_without_their_index(reply):
    assert [set(call) for call in echoed(reply)["tool_calls"]] == [{"id", "type", "function"}]


@pytest.mark.parametrize("key, value", [("function_call", {"name": "f", "arguments": "{}"}), ("audio", {"id": "a"}),
                                        ("refusal", "no"), ("reasoning_content", 5)])
def test_reply_key_with_an_unexpected_value_is_refused(key, value):
    with pytest.raises(RequestRejected) as caught:
        echoed({**VLLM_REPLY, key: value})
    assert caught.value.param == f"messages[1].{key}"


def test_reply_key_error_speaks_json():
    with pytest.raises(RequestRejected) as caught:
        echoed({**VLLM_REPLY, "audio": {"id": "a"}})
    assert caught.value.reasons == ["messages[1].audio: must be null"]


# A false or null strict flag requests no enforcement.

@pytest.mark.parametrize("strict", [False, None])
def test_strict_false_or_null_is_not_sent(strict):
    tool = {"type": "function", "function": {**WEATHER["function"], "strict": strict}}
    assert tool_field(tools=[tool]).tools == (WEATHER,)


def test_parameters_of_the_wrong_type_are_named_in_json_terms():
    tool = {"type": "function", "function": {"name": "f", "parameters": "{}"}}
    assert refusal(tools=[tool]).reasons == ["tools[0].function.parameters: must be an object"]


# The report of a tool field that sent nothing.

def test_tool_choice_none_is_reported_as_not_sent():
    assert resolve(tools=[WEATHER], tool_choice="none").caller == [
        {"field": "tools", "primitive": "ToolCalls", "sent": False}]


# The plan shows the declared incompatible combinations with their evidence.

def test_plan_lists_the_incompatible_combination(sglang_plan):
    combination = sglang_plan["incompatible"][0]
    assert (combination["primitives"], combination["evidence"]) == ("Constraint with ToolCalls", "probe")


def test_strict_requires_a_release_declaration(gateway, sent):
    closed = {**WEATHER["function"]["parameters"], "additionalProperties": False}
    tool = {"type": "function", "function": {**WEATHER["function"], "parameters": closed, "strict": True}}
    reply = post(gateway, tools=[tool])
    assert (reply.status, reply.body["error"]["code"], sent) == (400, "unsupported_field", [])


def test_inactive_strict_is_not_offered_to_the_llama_template(gateway, sent):
    tool = {"type": "function", "function": {**WEATHER["function"], "strict": True}}
    post(gateway, tools=[tool], tool_choice="none", parallel_tool_calls=False)
    assert not set(sent[0]).intersection({"tools", "tool_choice", "parallel_tool_calls"})
