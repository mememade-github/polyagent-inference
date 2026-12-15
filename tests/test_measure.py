"""The `measure` and `evaluate` commands, against the gateway in process with the engine's stream scripted."""
import argparse
import io
import json
import threading
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from polyagent_inference import cli
from polyagent_inference.api import chat
from polyagent_inference.http import EventStream
from polyagent_inference.measure import choice, load
from polyagent_inference.measure.choice import Graded, compare, read_letter
from polyagent_inference.measure.figures import percentile
from polyagent_inference.measure.load import Answer, Load, Objective, level_report, read_answer
from polyagent_inference.measure.options import EVALUATE, MEASURE, add_options, forwarded
from test_gateway import server, services  # noqa: F401  (fixtures)

ENGINE_STREAM = (b'data: {"id": "c1", "object": "chat.completion.chunk", "created": 1, '
                 b'"choices": [{"index": 0, "delta": {"content": "\\u4e2d"}}]}\n\n'
                 b'data: {"id": "c1", "object": "chat.completion.chunk", "created": 1, '
                 b'"choices": [{"index": 0, "delta": {"content": "a"}, "finish_reason": "length"}]}\n\n'
                 b'data: {"id": "c1", "object": "chat.completion.chunk", "created": 1, "choices": [], '
                 b'"usage": {"completion_tokens": 2}}\n\n'
                 b"data: [DONE]\n\n")
LEVEL_FIELDS = {"concurrency", "requests", "errors", "output_tokens_per_second", "ttft_seconds", "tpot_seconds",
                "chunk_gap_p99_seconds", "finished_at_length", "checks"}
SWITCH = {"polyagent": {"techniques": {"script_guard": False}}}


@pytest.fixture
def engine_streams(monkeypatch):
    """Engine bodies the gateway sent; each is answered with ENGINE_STREAM."""
    bodies = []

    def stream(url, body, timeout=600):
        bodies.append(body)
        return io.BytesIO(ENGINE_STREAM)

    monkeypatch.setattr(chat, "open_stream", stream)
    return bodies


def measured(port: int, capsys, *options: str) -> dict:
    cli.main(["measure", "qwen4-rtx5090-basalt-chat", "--url", f"http://127.0.0.1:{port}", "--requests", "2", *options])
    return json.loads(capsys.readouterr().out)


def test_a_sweep_gives_one_result_per_level(server, engine_streams, capsys):
    levels = measured(server, capsys, "--concurrency", "1,2")["levels"]
    assert [level["concurrency"] for level in levels] == [1, 2]


def test_each_level_has_every_field(server, engine_streams, capsys):
    levels = measured(server, capsys, "--concurrency", "1,2")["levels"]
    assert all(set(level) == LEVEL_FIELDS for level in levels)


def test_the_warmup_is_one_wave_at_the_highest_level(server, engine_streams, capsys):
    warmup = measured(server, capsys, "--concurrency", "1,2")["warmup"]
    assert (warmup["concurrency"], warmup["requests"]) == (2, 2)


def test_the_warmup_adds_its_requests_to_the_levels(server, engine_streams, capsys):
    measured(server, capsys, "--concurrency", "1,2")
    assert len(engine_streams) == 2 + 2 + 2


def test_warmup_failure_fails_the_command_but_leaves_the_measured_level_eligible(monkeypatch, tmp_path):
    streams = iter((b"", ENGINE_STREAM))
    monkeypatch.setattr(load, "open_stream", lambda url, body: io.BytesIO(next(streams)))
    out = tmp_path / "result.json"
    status = cli.main(["measure", "qwen4-rtx5090-basalt-chat", "--url", "http://gateway.invalid", "--model", "m",
                       "--requests", "1", "--slo-ttft-p99", "60", "--out", str(out)])
    report = json.loads(out.read_text(encoding="utf-8"))
    assert (status, report["warmup"]["errors"], report["slo"]["best_concurrency"]) == (cli.FAILURE, 1, 1)


def test_no_warmup_sends_only_the_levels(server, engine_streams, capsys):
    assert (measured(server, capsys, "--no-warmup")["warmup"], len(engine_streams)) == (None, 2)


def test_model_defaults_to_the_first_the_gateway_lists(server, engine_streams, capsys):
    assert measured(server, capsys)["model"] == "thinker-chat"


def test_check_counts_come_from_the_gateway_report(server, engine_streams, capsys):
    level = measured(server, capsys)["levels"][0]
    assert level["checks"] == {"script_count": {"count": 2, "answers_above_zero": 2}}


def test_answers_at_the_length_limit_are_counted(server, engine_streams, capsys):
    assert measured(server, capsys)["levels"][0]["finished_at_length"] == 2


def test_without_sends_the_switch(monkeypatch, capsys):
    bodies = []

    def stream(url, body, timeout=600):
        bodies.append(body)
        return io.BytesIO(ENGINE_STREAM)

    monkeypatch.setattr(load, "open_stream", stream)
    cli.main(["measure", "qwen4-rtx5090-basalt-chat", "--url", "http://gateway.invalid", "--model", "m", "--requests", "1",
              "--without", "script_guard"])
    assert bodies[0]["polyagent"] == SWITCH["polyagent"]


def test_switched_off_guard_still_reports_its_count(server, engine_streams, capsys):
    level = measured(server, capsys, "--without", "script_guard")["levels"][0]
    assert level["checks"]["script_count"]["count"] == 2


def events(*chunks: dict, done: bool = True) -> EventStream:
    """A scripted stream of `chunks`, ended with `[DONE]` unless `done` is false."""
    text = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + ("data: [DONE]\n\n" if done else "")
    return EventStream(io.BytesIO(text.encode("utf-8")))


def test_an_answer_without_a_report_has_no_check_fields():
    answer = read_answer(events({"choices": [{"delta": {"content": "a"}, "finish_reason": "stop"}],
                                 "usage": {"completion_tokens": 1}}), 0, lambda: 1)
    assert "checks" not in level_report(1, [answer], 1.0)


# Timing arithmetic on a scripted stream: text chunks arrive at 0.5, 0.6 and 0.9 s, then the usage record.

SCRIPTED = [{"choices": [{"delta": {"content": "a"}}]}, {"choices": [{"delta": {"reasoning_content": "b"}}]},
            {"choices": [{"delta": {"content": "c"}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"completion_tokens": 3}}]


@pytest.fixture
def scripted() -> Answer:
    times = iter([10.5, 10.6, 10.9, 11.0])
    return read_answer(events(*SCRIPTED), 10.0, lambda: next(times))


def test_time_to_first_token_is_the_first_text_chunk(scripted):
    assert scripted.arrivals[0] == pytest.approx(0.5)


def test_gaps_are_between_consecutive_text_chunks(scripted):
    assert scripted.gaps() == pytest.approx([0.1, 0.3])


def test_time_per_output_token_spans_first_to_last_over_tokens_less_one(scripted):
    assert scripted.per_output_token() == pytest.approx(0.2)


def test_level_takes_the_p99_of_all_gaps(scripted):
    assert level_report(1, [scripted], 1.0)["chunk_gap_p99_seconds"] == pytest.approx(0.3)


def test_a_stream_without_usage_is_an_error():
    assert read_answer(events({"choices": [{"delta": {"content": "a"}, "finish_reason": "stop"}]}), 0,
                       lambda: 1).error == "the stream carried no usage record"


# A stream that did not complete is a failed request, usage record or not.

TEXT_CHUNK = {"choices": [{"index": 0, "delta": {"content": "a"}, "finish_reason": None}]}
FINISHED_CHUNK = {"choices": [{"index": 0, "delta": {"content": "b"}, "finish_reason": "stop"}]}
USAGE_CHUNK = {"choices": [], "usage": {"completion_tokens": 2}}


def test_a_stream_that_ends_after_a_delta_is_an_error():
    assert "without its [DONE] mark" in read_answer(events(TEXT_CHUNK, done=False), 0, lambda: 1).error


def test_a_stream_that_ends_after_its_usage_but_before_done_is_an_error():
    answer = read_answer(events(TEXT_CHUNK, FINISHED_CHUNK, USAGE_CHUNK, done=False), 0, lambda: 1)
    assert "without its [DONE] mark" in answer.error


def test_done_without_a_finish_reason_is_an_error():
    assert "ended without a finish_reason" in read_answer(events(TEXT_CHUNK, USAGE_CHUNK), 0, lambda: 1).error


def test_an_error_event_is_an_error():
    error = {"error": {"message": "engine core died", "code": 500}}
    assert "engine core died" in read_answer(events(TEXT_CHUNK, error), 0, lambda: 1).error


def test_a_level_counts_an_incomplete_stream_as_failed():
    answer = read_answer(events(TEXT_CHUNK, FINISHED_CHUNK, USAGE_CHUNK, done=False), 0, lambda: 1)
    assert level_report(1, [answer], 1.0)["errors"] == 1


def test_percentile_is_the_nearest_rank():
    assert (percentile(list(range(1, 101)), 0.99), percentile([1, 2, 3, 4], 0.95)) == (99, 4)


# Service-level objectives.

def level(concurrency: int, throughput: float, ttft_p99: float, errors: int = 0) -> dict:
    return {"concurrency": concurrency, "output_tokens_per_second": throughput, "ttft_seconds": {"p99": ttft_p99},
            "tpot_seconds": {"p99": 0.05}, "errors": errors}


LEVELS = [level(1, 10, 0.5), level(2, 20, 0.8), level(4, 30, 2.0)]


def test_each_level_is_marked_against_the_objectives():
    levels = [dict(level) for level in LEVELS]
    Objective(1.0, 0.1).judge(levels)
    assert [level["meets_slo"] for level in levels] == [True, True, False]


def test_the_best_level_has_the_highest_throughput_that_meets_both():
    assert Objective(1.0, 0.1).judge([dict(level) for level in LEVELS])["best_concurrency"] == 2


def test_a_level_with_a_failed_request_meets_no_objective():
    assert not Objective(1.0, 0.1).met_by(level(1, 10, 0.5, errors=1))


def test_fewer_requests_than_a_concurrency_level_is_refused(capsys):
    status = cli.main(["measure", "qwen4-rtx5090-basalt-chat", "--url", "http://gateway.invalid", "--model", "m",
                       "--concurrency", "1,8", "--requests", "4"])
    assert (status, "fewer than concurrency 8" in capsys.readouterr().err) == (cli.FAILURE, True)


def test_an_unknown_profile_is_refused_before_anything_is_sent(capsys):
    assert cli.main(["measure", "no-such-profile", "--url", "http://gateway.invalid", "--model", "m"]) == cli.FAILURE


# An engine that closes the stream in the middle of a chunk.

class CutStream(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        self.wfile.write(b"40\r\ndata: {\"choices\": [{\"delta\": {\"content\": \"a\"}}]}")
        self.wfile.flush()
        self.close_connection = True

    def log_message(self, *arguments):
        pass


@pytest.fixture
def cut_stream():
    running = ThreadingHTTPServer(("127.0.0.1", 0), CutStream)
    threading.Thread(target=running.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{running.server_address[1]}"
    running.shutdown()
    running.server_close()


def test_a_stream_cut_mid_chunk_is_one_failed_request(cut_stream, capsys):
    report = Load(cut_stream, "m", ("hi",), 8, {}).level(1, 1)
    assert (report["errors"], "request failed" in capsys.readouterr().err) == (1, True)


def test_no_level_meets_an_objective_on_time_per_token_it_misses():
    assert Objective(None, 0.01).judge([dict(level) for level in LEVELS])["best_concurrency"] is None


# Evaluation.

@pytest.mark.parametrize("text, letter", [
    ("B", "B"),
    ("정답은 (C)입니다.", "C"),
    ("Ｄ", "D"),
    ("```\nA\n```", "A"),
    ("```text\nB\n```", "B"),
    ("```python\nprint('A')\n```", None),
    ("정답: B\n```python\nchoice = 'C'\n```", "B"),
    ("A 또는 B", None),
    ("3번", "C"),
])
def test_letter_reading(text, letter):
    assert read_letter(text) == letter


QUESTIONS = [{"id": f"q{index}", "question": f"secret question {index}", "options": ["1", "2", "3", "4"],
              "answer": "B"} for index in range(3)]


@pytest.fixture
def questions(tmp_path):
    path = tmp_path / "questions.jsonl"
    path.write_text("".join(json.dumps(item) + "\n" for item in QUESTIONS), encoding="utf-8")
    return path


@pytest.fixture
def answering_b(monkeypatch):
    reply = {"choices": [{"message": {"content": "B"}, "finish_reason": "stop"}]}
    monkeypatch.setattr(choice, "request_json", lambda method, url, body=None, timeout=600: (200, reply))


def evaluated(questions, capsys, *options: str) -> dict:
    cli.main(["evaluate", "qwen4-rtx5090-basalt-chat", "--url", "http://gateway.invalid", "--model", "m",
              "--questions", str(questions), *options])
    return json.loads(capsys.readouterr().out)


def test_evaluation_counts_a_cut_response_body_per_question(cut_stream, questions, capsys):
    cli.main(["evaluate", "qwen4-rtx5090-basalt-chat", "--url", cut_stream, "--model", "m", "--questions", str(questions)])
    assert json.loads(capsys.readouterr().out)["errors"] == len(QUESTIONS)


def test_evaluation_reports_accuracy(questions, answering_b, capsys):
    assert evaluated(questions, capsys)["accuracy"] == 1.0


@pytest.fixture
def sent_bodies(monkeypatch):
    bodies = []
    reply = {"choices": [{"message": {"content": "B"}, "finish_reason": "stop"}], "usage": {"completion_tokens": 3}}
    monkeypatch.setattr(choice, "request_json",
                        lambda method, url, body=None, timeout=600: bodies.append(body) or (200, reply))
    return bodies


def test_evaluation_reports_its_wall_time(questions, sent_bodies, capsys):
    assert evaluated(questions, capsys)["wall_seconds"] >= 0


def test_evaluation_reports_mean_output_tokens(questions, sent_bodies, capsys):
    assert evaluated(questions, capsys)["mean_output_tokens"] == 3


def test_evaluate_without_sends_the_switch(questions, sent_bodies, capsys):
    evaluated(questions, capsys, "--without", "script_guard")
    assert sent_bodies[0]["polyagent"] == SWITCH["polyagent"]


def test_no_temperature_leaves_the_profile_sampling(questions, sent_bodies, capsys):
    evaluated(questions, capsys, "--no-temperature")
    assert "temperature" not in sent_bodies[0]


def test_failed_question_names_its_id_and_reason_but_not_its_text(questions, monkeypatch, capsys):
    refusal = {"error": {"message": "too long"}}
    monkeypatch.setattr(choice, "request_json", lambda method, url, body=None, timeout=600: (400, refusal))
    cli.main(["evaluate", "qwen4-rtx5090-basalt-chat", "--url", "http://gateway.invalid", "--model", "m",
              "--questions", str(questions)])
    err = capsys.readouterr().err
    assert ("question q0 failed: HTTP 400: too long" in err, "secret" in err) == (True, False)


def write_questions(tmp_path, *items) -> Path:
    path = tmp_path / "questions.jsonl"
    path.write_text("".join(json.dumps(item) + "\n" for item in items), encoding="utf-8")
    return path


def evaluation_error(path, capsys, *options: str) -> str:
    cli.main(["evaluate", "qwen4-rtx5090-basalt-chat", "--url", "http://gateway.invalid", "--model", "m", "--questions", str(path),
              *options])
    return capsys.readouterr().err


@pytest.mark.parametrize("answer", ["AB", "", 1])
def test_an_answer_that_is_not_one_letter_is_an_error(answer, tmp_path, capsys):
    path = write_questions(tmp_path, {**QUESTIONS[0], "answer": answer})
    assert f"{path}:1: needs four options and an answer from A, B, C, D" in evaluation_error(path, capsys)


def test_an_empty_question_file_is_an_error(tmp_path, capsys):
    path = write_questions(tmp_path)
    assert "holds no question" in evaluation_error(path, capsys)


def test_a_question_id_used_twice_is_an_error(tmp_path, capsys):
    path = write_questions(tmp_path, QUESTIONS[0], QUESTIONS[0])
    assert "used more than once: ['q0']" in evaluation_error(path, capsys)


def test_a_bad_against_file_stops_before_anything_is_sent(questions, sent_bodies, tmp_path, capsys):
    earlier = tmp_path / "earlier.jsonl"
    earlier.write_text('{"id": "q0"}\n', encoding="utf-8")
    evaluation_error(questions, capsys, "--against", str(earlier))
    assert sent_bodies == []


def test_a_long_failure_message_is_cut_to_200_characters(questions, monkeypatch, capsys):
    refusal = {"error": {"message": "x" * 500}}
    monkeypatch.setattr(choice, "request_json", lambda method, url, body=None, timeout=600: (400, refusal))
    line = evaluation_error(questions, capsys).splitlines()[0]
    assert line == "question q0 failed: HTTP 400: " + "x" * 200


def test_question_without_an_answer_is_an_error_naming_its_line(tmp_path, capsys):
    path = tmp_path / "questions.jsonl"
    path.write_text(json.dumps(QUESTIONS[0]) + "\n" + json.dumps({"id": "x", "question": "q", "options": []}) + "\n",
                    encoding="utf-8")
    cli.main(["evaluate", "qwen4-rtx5090-basalt-chat", "--url", "http://gateway.invalid", "--model", "m", "--questions", str(path)])
    assert f"{path}:2: missing ['answer']" in capsys.readouterr().err


def test_evaluation_writes_no_question_text(questions, answering_b, capsys, tmp_path):
    out = tmp_path / "run.jsonl"
    evaluated(questions, capsys, "--out", str(out))
    assert "secret" not in out.read_text(encoding="utf-8")


def test_against_compares_with_an_earlier_run(questions, answering_b, capsys, tmp_path):
    earlier = tmp_path / "earlier.jsonl"
    earlier.write_text('{"id": "q0", "chosen": "B", "correct": true}\n'
                       '{"id": "q1", "chosen": "A", "correct": false}\n', encoding="utf-8")
    against = evaluated(questions, capsys, "--against", str(earlier))["against"]
    assert (against["questions_in_both"], against["right_only_before"], against["right_only_now"]) == (2, 0, 1)


def test_mcnemar_p_matches_the_hand_computed_value():
    previous = {"q0": True, **{f"q{index}": False for index in range(1, 6)}}
    graded = [Graded("q0", "A", False), *(Graded(f"q{index}", "B", True) for index in range(1, 6))]
    assert compare(previous, graded) == {"questions_in_both": 6, "right_only_before": 1, "right_only_now": 5,
                                         "mcnemar_p": pytest.approx(0.21875)}


def test_mcnemar_p_without_discordant_answers_is_one():
    assert compare({"q0": True}, [Graded("q0", "B", True)])["mcnemar_p"] == 1.0


# In a helper on the engine's network.

@pytest.fixture
def helper_runs(monkeypatch):
    runs = []
    monkeypatch.setattr(cli.Helper, "run", lambda helper, role, command: runs.append((helper, command)) or 0)
    return runs


def test_measure_in_network_forwards_the_sweep(helper_runs, tmp_path):
    cli.main(["--home", str(tmp_path), "measure", "qwen4-rtx5090-basalt-chat", "--url", "http://engine:8080",
              "--concurrency", "1,4", "--via-network", "net", "--helper-image", "python:3"])
    command = helper_runs[0][1]
    assert command[command.index("--concurrency") + 1] == "1,4"


def test_evaluate_in_network_mounts_only_the_files_it_names(helper_runs, questions, tmp_path):
    out = tmp_path / "results" / "run.jsonl"
    out.parent.mkdir()
    cli.main(["--home", str(tmp_path / "store"), "evaluate", "qwen4-rtx5090-basalt-chat", "--url", "http://engine:8080",
              "--questions", str(questions), "--out", str(out), "--via-network", "net", "--helper-image", "python:3"])
    helper = helper_runs[0][0]
    assert (helper.readable, helper.writable) == ((str(questions.resolve()),), (str(out.parent.resolve()),))


def test_a_missing_input_file_is_an_error_before_the_helper_runs(helper_runs, tmp_path, capsys):
    cli.main(["evaluate", "qwen4-rtx5090-basalt-chat", "--url", "http://engine:8080", "--questions", str(tmp_path / "none.jsonl"),
              "--via-network", "net", "--helper-image", "python:3"])
    assert (helper_runs, "not found" in capsys.readouterr().err) == ([], True)


def test_a_missing_out_folder_is_an_error_before_the_helper_runs(helper_runs, questions, tmp_path, capsys):
    cli.main(["evaluate", "qwen4-rtx5090-basalt-chat", "--url", "http://engine:8080", "--questions", str(questions),
              "--out", str(tmp_path / "absent" / "run.jsonl"), "--via-network", "net", "--helper-image", "python:3"])
    assert helper_runs == []


GIVEN = {
    "measure": (MEASURE, ["--url", "http://g:1", "--direct-engine", "--model", "m", "--extra", '{"a": {"b": 1}}', "--without", "x",
                          "--out", "/r/o.json", "--concurrency", "1,4", "--requests", "8", "--max-tokens", "9",
                          "--prompts", "/r/p.json", "--slo-ttft-p99", "0.5", "--slo-tpot-p99", "0.05",
                          "--no-warmup", "--image", "64x32"]),
    "evaluate": (EVALUATE, ["--url", "http://g:1", "--direct-engine", "--model", "m", "--extra", "{}", "--without", "x",
                            "--out", "/r/o.jsonl", "--questions", "/r/q.jsonl", "--concurrency", "3",
                            "--temperature", "0.5", "--no-temperature", "--max-tokens", "9",
                            "--against", "/r/a.jsonl"]),
}


@pytest.mark.parametrize("command", sorted(GIVEN))
def test_every_option_survives_the_way_to_the_helper(command):
    options, argv = GIVEN[command]
    parser = add_options(argparse.ArgumentParser(), options)
    first = parser.parse_args(argv)
    assert parser.parse_args(forwarded(first, options)) == first


@pytest.mark.parametrize("command", sorted(GIVEN))
def test_the_round_trip_covers_every_option(command):
    options, argv = GIVEN[command]
    assert {option.flag for option in options} <= set(argv)


@pytest.fixture
def sent_requests(monkeypatch):
    bodies = []
    monkeypatch.setattr(load, "streamed_answer", lambda url, body: bodies.append(body))
    return bodies


@pytest.mark.parametrize("command, more", [("measure", []), ("evaluate", ["--questions", "/absent.jsonl"])])
@pytest.mark.parametrize("extra", ['{"n": 2}', '{"n": 0}', '{"n": true}', '{"n": 1.0}'])
def test_more_than_one_choice_is_refused_before_any_request(command, more, extra, sent_requests, capsys):
    with pytest.raises(SystemExit) as caught:
        cli.main([command, "qwen4-rtx5090-basalt-chat", "--url", "http://gateway.invalid", "--model", "m", "--extra", extra, *more])
    assert (caught.value.code != 0, "n must be 1" in capsys.readouterr().err, sent_requests) == (True, True, [])


def test_one_choice_given_explicitly_is_kept():
    parser = add_options(argparse.ArgumentParser(), MEASURE)
    assert parser.parse_args(["--url", "http://g:1", "--extra", '{"n": 1}']).extra == {"n": 1}


@pytest.mark.parametrize("command, more", [("measure", []), ("evaluate", ["--questions", "/absent.jsonl"])])
@pytest.mark.parametrize("extra", ['{"tools": []}', '{"tool_choice": "auto"}'])
def test_tools_are_refused_before_any_request(command, more, extra, sent_requests, capsys):
    with pytest.raises(SystemExit) as caught:
        cli.main([command, "qwen4-rtx5090-basalt-chat", "--url", "http://gateway.invalid", "--model", "m", "--extra", extra, *more])
    assert (caught.value.code != 0, "is refused" in capsys.readouterr().err, sent_requests) == (True, True, [])


# Through the gateway: an engine stream that ends early makes a failed request.

def test_a_stream_the_engine_cut_short_is_a_failed_request(server, monkeypatch, capsys):
    cut = ENGINE_STREAM[:-len(b"data: [DONE]\n\n")]
    monkeypatch.setattr(chat, "open_stream", lambda url, body, timeout=600: io.BytesIO(cut))
    assert measured(server, capsys, "--no-warmup")["levels"][0]["errors"] == 2


@pytest.mark.parametrize("reply", [{"choices": [{"message": {"content": "B"}, "finish_reason": None}]},
                                   {"choices": [{"finish_reason": "stop"}]}, {"choices": []}])
def test_an_answer_that_is_not_a_complete_completion_is_a_failed_question(questions, monkeypatch, capsys, reply):
    monkeypatch.setattr(choice, "request_json", lambda method, url, body=None, timeout=600: (200, reply))
    assert evaluated(questions, capsys)["errors"] == len(QUESTIONS)
