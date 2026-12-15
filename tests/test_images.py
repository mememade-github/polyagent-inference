"""Image input: the part schema, the profile field, the plan per model and engine, the vLLM launch, the gateway's
bounds and pass-through, the PNG writer and the image probes (ARCHITECTURE.md sections 4.5, 4.6, 5, 7 and 12)."""
import dataclasses
import json
import struct
import zlib

import pytest

from fake_engine import MODEL, FakeEngine, capability, catalogue, profile
from polyagent_inference import cli
from polyagent_inference.api import chat
from polyagent_inference.api.chat import COMPLETIONS_PATH, ChatService
from polyagent_inference.api.describe import describe
from polyagent_inference.api.normalize import FIELDS, normalize
from polyagent_inference.api.ops import OUTPUT_CHECKS
from polyagent_inference.api.server import Gateway
from polyagent_inference.core.plan import Catalogue, Rejected, RequestRejected
from polyagent_inference.core.planner import Planner
from polyagent_inference.core.primitives import ImageInput
from polyagent_inference.core.technique import registry
from polyagent_inference.engines import image_probes
from polyagent_inference.engines import probes_with_images
from polyagent_inference.engines import probes as probes_for
from polyagent_inference.engines.image_probes import ImageProbes, capped_tokens, row_tokens
from polyagent_inference.engines.llamacpp.adapter import LlamaCpp
from polyagent_inference.engines.probe import ProbeTarget, guarded
from polyagent_inference.engines.vllm.adapter import VLLM
from polyagent_inference.measure.load import GeneratedImages, Load
from polyagent_inference.measure.options import ImageSize
from polyagent_inference.png import png_data_url, solid_png
from polyagent_inference.profiles.schema import profile_from_dict
from thinker import THINKER, thinker_profile, thinker_store
from tiny_tokenizer import CLOSE, OPEN, write_tiktoken

BUILD = "0.35.0rc1.dev499+gf07ca0633"
PNG_URL = "data:image/png;base64,iVBORw0KGgo="
IMAGE = {"type": "image_url", "image_url": {"url": PNG_URL}}
TEXT = {"type": "text", "text": "What colour?"}
SEEING = dataclasses.replace(THINKER, inputs=frozenset({"image"}))
IMAGES = {"per_prompt": 2, "max_pixels": 4194304, "in_flight": 1}


def user(*parts) -> dict:
    return {"model": "m", "messages": [{"role": "user", "content": list(parts)}]}


def refusal(body: dict) -> RequestRejected:
    with pytest.raises(RequestRejected) as caught:
        normalize(body)
    return caught.value


# The part schema.

def test_image_and_text_parts_pass_unchanged():
    assert normalize(user(IMAGE, TEXT)).request.messages[0]["content"] == [IMAGE, TEXT]


def test_text_parts_without_an_image_are_still_joined():
    assert normalize(user(TEXT, TEXT)).request.messages[0]["content"] == "What colour?\nWhat colour?"


@pytest.mark.parametrize("url", ["data:image/jpeg;base64,/9j/", "data:image/webp;base64,UklGRg=="])
def test_jpeg_and_webp_data_urls_are_accepted(url):
    part = {"type": "image_url", "image_url": {"url": url, "detail": "auto"}}
    assert normalize(user(part)).request.messages[0]["content"] == [part]


@pytest.mark.parametrize("image_url, param", [
    ({"url": "https://example.com/a.png"}, "messages[0].content[0].image_url.url"),
    ({"url": "data:image/gif;base64,R0lG"}, "messages[0].content[0].image_url.url"),
    ({"url": "data:image/png;base64,"}, "messages[0].content[0].image_url.url"),
    ({"url": "data:image/png;base64,http://169.254.169.254/a"}, "messages[0].content[0].image_url.url"),
    ({"url": "data:image/png;base64,iVBORw0KGgo"}, "messages[0].content[0].image_url.url"),
    ({"url": "data:image/png;base64,<<<>>>=="}, "messages[0].content[0].image_url.url"),
    ({"url": PNG_URL, "detail": 1}, "messages[0].content[0].image_url.detail"),
    ({"url": PNG_URL, "size": 1}, "messages[0].content[0]"),
])
def test_refused_image_part(image_url, param):
    assert refusal(user({"type": "image_url", "image_url": image_url}, TEXT)).param == param


def test_remote_address_is_refused_with_the_reason():
    reason = refusal(user({"type": "image_url", "image_url": {"url": "http://host/a.png"}})).reasons[0]
    assert "not fetched" in reason


def test_image_in_a_system_message_is_refused():
    body = {"model": "m", "messages": [{"role": "system", "content": [IMAGE]}]}
    assert refusal(body).param == "messages[0].content[0]"


# The profile field.

def serving(**images) -> dict:
    return {"name": "p", "model": "m", "checkpoint": "c", "engine": {"name": "e", "release": "1", "image": "i"},
            "serving": {"context_tokens": 64, "parallel": 1, "images": images}}


def test_profile_images_are_read():
    assert profile_from_dict(serving(**IMAGES)).serving["images"] == IMAGES


@pytest.mark.parametrize("images", [{"per_prompt": 0, "max_pixels": 1, "in_flight": 1}, {"per_prompt": 1},
                                    {"per_prompt": 1, "max_pixels": 1}, {"per_prompt": 1, "max_pixels": 1, "in_flight": 0},
                                    {"per_prompt": 1, "max_pixels": 1, "detail": "auto"}])
def test_invalid_profile_images_are_refused(images):
    with pytest.raises(ValueError):
        profile_from_dict(serving(**images))


# The plan: the model must declare image input, and the engine release and family must carry it.

def image_profile():
    return dataclasses.replace(profile(), serving={"context_tokens": 64, "parallel": 1, "images": IMAGES})


def test_model_without_image_input_rejects_the_profile():
    engine = FakeEngine([capability(ImageInput, "images")])
    with pytest.raises(Rejected) as caught:
        Planner(engine, None, catalogue()).plan(image_profile(), MODEL)
    assert caught.value.reasons == ["profile: model tiny does not declare image input"]


def test_engine_without_a_declaration_rejects_the_profile():
    with pytest.raises(Rejected) as caught:
        Planner(FakeEngine(), None, catalogue()).plan(image_profile(), dataclasses.replace(MODEL, inputs={"image"}))
    assert caught.value.reasons == ["profile: no mechanism declared for ImageInput in fake 1"]


def test_llamacpp_release_declares_no_image_input():
    assert LlamaCpp("b13043").undeclared(ImageInput, MODEL) == "no mechanism declared for ImageInput in llamacpp b13043"


# The vLLM launch.

def vllm_plan(tmp_path, images=None):
    base = thinker_profile()
    if images:
        base = dataclasses.replace(base, serving={**base.serving, "images": images})
    catalogue_ = Catalogue(registry(), FIELDS, tuple(OUTPUT_CHECKS))
    return Planner(VLLM(BUILD), thinker_store(tmp_path), catalogue_).plan(base, SEEING)


def setting(arguments, flag: str) -> str:
    return arguments[arguments.index(flag) + 1]


def test_image_input_sets_the_per_prompt_limit_and_closes_video(tmp_path):
    arguments = vllm_plan(tmp_path, IMAGES).launch.arguments
    assert json.loads(setting(arguments, "--limit-mm-per-prompt")) == {"image": 2, "video": 0}


def test_image_input_sets_the_pixel_cap(tmp_path):
    arguments = vllm_plan(tmp_path, IMAGES).launch.arguments
    assert json.loads(setting(arguments, "--mm-processor-kwargs")) == {"max_pixels": 4194304}


def test_image_input_drops_the_text_only_flag(tmp_path):
    assert "--language-model-only" not in vllm_plan(tmp_path, IMAGES).launch.arguments


def test_launch_without_image_input_stays_text_only(tmp_path):
    arguments = vllm_plan(tmp_path).launch.arguments
    assert ("--language-model-only" in arguments, "--limit-mm-per-prompt" in arguments) == (True, False)


def test_plan_shows_the_image_input(tmp_path):
    plan = vllm_plan(tmp_path, IMAGES)
    assert describe(plan, VLLM(BUILD))["image_input"] == {**IMAGES, "detail": ["auto"]}


def test_text_only_plan_shows_no_image_input(tmp_path):
    assert describe(vllm_plan(tmp_path), VLLM(BUILD))["image_input"] is None


# The bundled vision profile.

VISION = "qwen4-rtx5090-dedicated-vision-chat"


def bundled_plan(tmp_path, capsys, name: str) -> dict:
    write_tiktoken(tmp_path / "models" / "Qwen4-35B-A3B-NVFP4-W4A16-vllm", [b"a", "中".encode()], {2: OPEN, 3: CLOSE})
    assert cli.main(["--home", str(tmp_path), "plan", name]) == cli.SUCCESS
    return json.loads(capsys.readouterr().out)


def test_vision_profile_launches_with_image_input(tmp_path, capsys):
    arguments = bundled_plan(tmp_path, capsys, VISION)["launch"]["arguments"]
    assert ("--language-model-only" in arguments, setting(arguments, "--limit-mm-per-prompt")) == (
        False, '{"image": 2, "video": 0}')


@pytest.mark.parametrize("name", ["qwen4-rtx5090-chat", "qwen4-rtx5090-dedicated-chat",
                                  "qwen4-rtx5090-dedicated-mtp-chat"])
def test_other_qwen4_profiles_stay_text_only(tmp_path, capsys, name):
    assert bundled_plan(tmp_path, capsys, name)["image_input"] is None


# The gateway: bounds before the engine, parts passed through.

ENGINE_ANSWER = {"id": "c1", "object": "chat.completion", "created": 1,
                 "choices": [{"index": 0, "message": {"role": "assistant", "content": "red"}, "finish_reason": "stop"}]}


@pytest.fixture
def sent(monkeypatch):
    bodies = []

    def answer(method, url, request=None, timeout=600):
        bodies.append(request)
        return 200, ENGINE_ANSWER

    monkeypatch.setattr(chat, "request_json", answer)
    return bodies


def gateway_of(plan) -> Gateway:
    return Gateway({"thinker-chat": ChatService(plan, VLLM(BUILD), "http://engine.invalid:8000")})


def post(gateway, *parts):
    request = {"model": "thinker-chat", "messages": [{"role": "user", "content": list(parts)}]}
    return gateway.post(COMPLETIONS_PATH, json.dumps(request).encode("utf-8"))


def test_image_parts_reach_the_engine_unchanged(tmp_path, sent):
    post(gateway_of(vllm_plan(tmp_path, IMAGES)), IMAGE, TEXT)
    assert sent[0]["messages"][0]["content"] == [IMAGE, TEXT]


@pytest.mark.parametrize("detail", ["low", "high"])
def test_release_refuses_detail_modes_it_ignores(tmp_path, sent, detail):
    part = {"type": "image_url", "image_url": {"url": PNG_URL, "detail": detail}}
    reply = post(gateway_of(vllm_plan(tmp_path, IMAGES)), TEXT, part)
    assert (reply.status, reply.body["error"]["param"], sent) == (400, "messages[0].content[1].image_url.detail", [])


def test_auto_detail_reaches_the_engine(tmp_path, sent):
    part = {"type": "image_url", "image_url": {"url": PNG_URL, "detail": "auto"}}
    post(gateway_of(vllm_plan(tmp_path, IMAGES)), part)
    assert sent[0]["messages"][0]["content"] == [part]


def test_more_images_than_the_profile_allows_are_refused_before_the_engine(tmp_path, sent):
    reply = post(gateway_of(vllm_plan(tmp_path, IMAGES)), IMAGE, IMAGE, IMAGE, TEXT)
    assert (reply.status, reply.body["error"]["param"], sent) == (400, "messages", [])


def test_a_data_url_whose_payload_is_not_base64_is_refused_before_the_engine(tmp_path, sent):
    address = {"type": "image_url", "image_url": {"url": "data:image/png;base64,http://169.254.169.254/latest"}}
    reply = post(gateway_of(vllm_plan(tmp_path, IMAGES)), address, TEXT)
    assert (reply.status, reply.body["error"]["param"], sent) == (400, "messages[0].content[0].image_url.url", [])


def test_text_only_profile_refuses_an_image_with_the_reason(tmp_path, sent):
    reply = post(gateway_of(vllm_plan(tmp_path)), IMAGE, TEXT)
    assert (reply.status, reply.body["error"]["message"], sent) == (
        400, "image parts are not accepted: this profile is text-only", [])


# The PNG writer and `measure`.

def test_solid_png_holds_the_size_and_one_colour():
    png = solid_png(3, 2, (1, 2, 3))
    width, height = struct.unpack(">II", png[16:24])
    pixels = zlib.decompress(png[41:-12])           # IDAT data: after the 8-byte signature, IHDR (25) and its header
    assert (width, height, pixels) == (3, 2, (b"\x00" + bytes((1, 2, 3)) * 3) * 2)


def test_measure_attaches_the_image_before_the_prompt():
    load = Load("http://g", "m", ("hi",), 8, {}, GeneratedImages(ImageSize(4, 4)))
    content = load.body(0)["messages"][0]["content"]
    assert (content[0]["image_url"]["url"].startswith("data:image/png;base64,"), content[1]) == (
        True, {"type": "text", "text": "hi"})


def test_measure_sends_each_request_an_image_not_sent_before():
    load = Load("http://g", "m", ("hi",), 8, {}, GeneratedImages(ImageSize(4, 4)))
    urls = {load.body(index % 2)["messages"][0]["content"][0]["image_url"]["url"] for index in range(4)}
    assert len(urls) == 4


def test_measure_without_an_image_sends_text():
    assert Load("http://g", "m", ("hi",), 8, {}).body(0)["messages"][0]["content"] == "hi"


# The image probes, on a stubbed engine transport.

TARGET = ProbeTarget("http://engine.invalid:1", BUILD, 64, 1, "", "", images=ImageInput(2, 4096, 1))


@pytest.fixture
def engine(monkeypatch):
    queue, sent_bodies = [], []

    def respond(method, url, body=None, timeout=0):
        sent_bodies.append(body)
        return queue.pop(0)

    monkeypatch.setattr(image_probes, "request_json", respond)
    return queue, sent_bodies


def said(text: str, prompt_tokens: int = 10) -> tuple[int, dict]:
    return 200, {"choices": [{"message": {"content": text}}], "usage": {"prompt_tokens": prompt_tokens}}


def run(engine, name: str, *answers) -> bool:
    engine[0].extend(answers)
    return guarded(name, getattr(ImageProbes("m"), name))(TARGET).passed


def test_capped_tokens_follow_the_observed_relation():
    assert capped_tokens(4194304) == 4098


def test_colours_pass_when_each_answer_names_its_colour(engine):
    assert run(engine, "image_colours", said(" Red"), said("blue."))


def test_colours_fail_when_an_answer_misses_its_colour(engine):
    assert not run(engine, "image_colours", said("red"), said("red"))


def test_colours_fail_on_unrelated_prose(engine):
    assert not run(engine, "image_colours", said("I cannot see images."), said("I cannot see images."))


def test_colours_fail_when_the_colour_is_only_inside_another_word(engine):
    assert not run(engine, "image_colours", said("covered"), said("blueberry"))


def test_colours_fail_when_an_answer_names_both_colours(engine):
    assert not run(engine, "image_colours", said("red or blue"), said("blue"))


def test_count_limit_sends_one_image_more_than_the_profile(engine):
    run(engine, "image_count_limit", (400, {"error": "too many"}))
    assert sum(part["type"] == "image_url" for part in engine[1][0]["messages"][0]["content"]) == 3


COUNT_REFUSED = (400, {"error": {"message": "At most 2 image(s) may be provided in one prompt. (parameter=image)"}})
NONE_REFUSED = (400, {"error": {"message": "At most 0 image(s) may be provided in one prompt. (parameter=image)"}})
UNRELATED_REFUSAL = (400, {"error": {"message": "1 validation error: messages: field required"}})


def test_count_limit_passes_on_the_engine_count_refusal(engine):
    assert run(engine, "image_count_limit", COUNT_REFUSED)


def test_count_limit_fails_when_the_engine_serves_the_images(engine):
    assert not run(engine, "image_count_limit", said("They are red."))


def test_count_limit_fails_on_an_unrelated_refusal(engine):
    assert not run(engine, "image_count_limit", UNRELATED_REFUSAL)


def test_pixel_cap_passes_within_the_bound(engine):
    assert run(engine, "image_pixel_cap", said("", 10), said("", 10 + capped_tokens(4096)))


def test_pixel_cap_passes_one_row_short_of_the_bound(engine):
    assert run(engine, "image_pixel_cap", said("", 10), said("", 10 + capped_tokens(4096) - row_tokens(4096)))


def test_pixel_cap_fails_over_the_bound(engine):
    assert not run(engine, "image_pixel_cap", said("", 10), said("", 11 + capped_tokens(4096)))


def test_pixel_cap_fails_on_an_engine_that_ignores_the_image(engine):
    assert not run(engine, "image_pixel_cap", said("", 10), said("", 10))


def test_pixel_cap_fails_under_the_tokens_the_cap_implies(engine):
    assert not run(engine, "image_pixel_cap", said("", 10), said("", 9 + capped_tokens(4096) - row_tokens(4096)))


def test_text_only_launch_passes_when_the_engine_refuses_an_image(engine):
    assert run(engine, "image_refused", NONE_REFUSED)


def test_text_only_launch_fails_when_the_engine_serves_the_image(engine):
    assert not run(engine, "image_refused", said("It is red."))


def test_text_only_launch_fails_on_an_unrelated_refusal(engine):
    assert not run(engine, "image_refused", UNRELATED_REFUSAL)


def test_probe_set_follows_the_profile_input():
    assert ({"image_colours", "image_refused"} & set(probes_with_images("vllm")),
            {"image_colours", "image_refused"} & set(probes_for("vllm"))) == ({"image_colours"}, {"image_refused"})


def test_png_data_url_is_base64_png():
    assert png_data_url(1, 1, (0, 0, 0)).startswith("data:image/png;base64,iVBORw0KGgo")
