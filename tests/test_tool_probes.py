"""The shared tool-calling probes on a stubbed engine transport: what each one passes and fails on."""
import json

import pytest

from polyagent_inference.engines import tool_probes
from polyagent_inference.engines.probe import ProbeTarget, guarded
from polyagent_inference.engines.tool_probes import ToolProbes

TARGET = ProbeTarget("http://engine.invalid:1", "1", 64, 1, "", "")
SEOUL = {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Seoul\"}"}}
BUSAN = {"id": "c2", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Busan\"}"}}
NO_CITY = {"id": "c3", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}
SEARCH = {"id": "c4", "type": "function", "function": {"name": "search_web", "arguments": "{\"query\": \"hi\"}"}}


def answer(calls=(), content="", finish="tool_calls") -> dict:
    return {"choices": [{"finish_reason": finish, "message": {"content": content, "tool_calls": list(calls)}}]}


@pytest.fixture
def engine(monkeypatch):
    """Answers each request with the next queued (status, body); records the request bodies."""
    queue, sent = [], []

    def respond(method, url, body=None, timeout=0):
        sent.append(body)
        return queue.pop(0)

    monkeypatch.setattr(tool_probes, "request_json", respond)
    return queue, sent


def run(engine, name: str, *answers) -> bool:
    engine[0].extend(answers)
    return guarded(name, getattr(ToolProbes("m"), name))(TARGET).passed


def test_tool_calls_passes_on_a_well_formed_call(engine):
    assert run(engine, "tool_calls", (200, answer([SEOUL])))


def test_tool_calls_fails_on_call_markup_left_in_content(engine):
    assert not run(engine, "tool_calls", (200, answer([SEOUL], content="<tool_call>")))


def test_tool_calls_fails_without_the_required_argument(engine):
    assert not run(engine, "tool_calls", (200, answer([NO_CITY])))


def test_tool_calls_fails_when_the_answer_is_text(engine):
    assert not run(engine, "tool_calls", (200, answer(content="Seoul is cold.", finish="stop")))


def test_required_fails_without_a_call(engine):
    assert not run(engine, "tool_choice_required", (200, answer(finish="length")))


def test_named_function_passes_on_a_stop_finish(engine):
    assert run(engine, "tool_choice_function", (200, answer([SEOUL], finish="stop")))


def test_named_function_fails_on_another_function(engine):
    assert not run(engine, "tool_choice_function", (200, answer([SEARCH])))


def test_parallel_false_passes_on_one_call_against_two(engine):
    assert run(engine, "parallel_tool_calls_false", (200, answer([SEOUL])), (200, answer([SEOUL, BUSAN])))


def test_parallel_false_fails_when_two_calls_come_back(engine):
    assert not run(engine, "parallel_tool_calls_false", (200, answer([SEOUL, BUSAN])), (200, answer([SEOUL, BUSAN])))


def test_parallel_false_sends_the_switch(engine):
    run(engine, "parallel_tool_calls_false", (200, answer([SEOUL])), (200, answer([SEOUL, BUSAN])))
    assert [body["parallel_tool_calls"] for body in engine[1]] == [False, True]


LLAMA_REFUSAL = "Cannot use response_format or json_schema with tools."
SCHEMA_BOUND = json.dumps({"name": "dog", "count": 4})


def run_refusing(engine, *answers) -> bool:
    """The combination probe of a release that refuses the pair with `LLAMA_REFUSAL`."""
    engine[0].extend(answers)
    return guarded("tools_with_response_format", ToolProbes(None, LLAMA_REFUSAL).tools_with_response_format)(
        TARGET).passed


def test_combination_passes_on_the_releases_own_refusal(engine):
    assert run_refusing(engine, (400, {"error": {"code": 400, "message": LLAMA_REFUSAL}}))


def test_combination_fails_on_an_unrelated_refusal(engine):
    assert not run_refusing(engine, (400, {"error": {"message": "max_tokens is too large"}}))


def test_combination_fails_when_the_expected_refusal_is_only_echoed(engine):
    body = {"error": {"message": "max_tokens is too large"}, "request_echo": LLAMA_REFUSAL}
    assert not run_refusing(engine, (400, body))


def test_combination_fails_when_a_refusing_release_answers(engine):
    assert not run_refusing(engine, (200, answer(content=SCHEMA_BOUND, finish="stop")))


def test_combination_passes_when_only_the_constraint_holds(engine):
    assert run(engine, "tools_with_response_format", (200, answer(content=SCHEMA_BOUND, finish="stop")))


def test_combination_fails_on_unrelated_prose(engine):
    assert not run(engine, "tools_with_response_format", (200, answer(content="Dogs have four legs.", finish="stop")))


@pytest.mark.parametrize("invalid", [{"name": 42, "count": 4}, {"name": "Dog", "count": True},
                                     {"name": "Dog", "count": "4"}, {"name": "Dog", "count": 4.5}])
def test_combination_fails_when_the_schema_property_types_do_not_match(engine, invalid):
    assert not run(engine, "tools_with_response_format", (200, answer(content=json.dumps(invalid), finish="stop")))


@pytest.mark.parametrize("count", ["4.0000000000000001", "1e-400"])
def test_combination_rejects_nonintegers_that_float_parsing_rounds(engine, count):
    content = f'{{"name": "Dog", "count": {count}}}'
    assert not run(engine, "tools_with_response_format", (200, answer(content=content, finish="stop")))


def test_combination_fails_on_a_call_alone(engine):
    assert not run(engine, "tools_with_response_format", (200, answer([SEOUL])))


def test_combination_fails_when_both_hold(engine):
    assert not run(engine, "tools_with_response_format", (200, answer([SEOUL], content=SCHEMA_BOUND)))


def test_combination_fails_on_a_refusal_where_none_is_declared(engine):
    assert not run(engine, "tools_with_response_format", (400, {"error": {"message": "no"}}))


def test_engine_failure_is_a_failed_probe(engine):
    assert not run(engine, "tool_calls", (500, {"error": "boom"}))
