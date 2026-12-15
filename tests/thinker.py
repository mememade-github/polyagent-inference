"""A small reasoning model in a declared vLLM family, with its tokenizer in a temporary models directory."""
from __future__ import annotations

from pathlib import Path

from polyagent_inference.api.chat import ChatService
from polyagent_inference.api.normalize import FIELDS
from polyagent_inference.api.ops import OUTPUT_CHECKS
from polyagent_inference.core.plan import Catalogue
from polyagent_inference.core.planner import Planner
from polyagent_inference.core.technique import registry
from polyagent_inference.engines.vllm.adapter import VLLM
from polyagent_inference.launch.store import Store
from polyagent_inference.models.spec import ModelArtifact, ModelSpec, ReasoningSpec, Trait
from polyagent_inference.profiles.schema import profile_from_dict
from tiny_gguf import HAN_MIDDLE
from tiny_tokenizer import CLOSE, OPEN, write_tokenizer_json

ARTIFACT = ModelArtifact("w", "safetensors", "owner/Tiny-Thinker", "1" * 40, "")
THINKER = ModelSpec(
    name="thinker", family="qwen4", artifacts=(ARTIFACT,),
    traits=frozenset({Trait.REASONING_MARKERS, Trait.MTP_HEAD}), reasoning=ReasoningSpec(OPEN, CLOSE),
    sampling={"chat": {"temperature": 0.6, "top_p": 0.95}},
)
HAN_TOKEN = 1
CLOSE_TOKEN = 4
HARDWARE = {"gpus": 1, "gpu_total_gb": 32, "gpu_memory_gb": 28, "shm_gb": 16}


def thinker_store(root: Path) -> Store:
    store = Store(root / "home", root / "models")
    write_tokenizer_json(store.checkpoint_path(ARTIFACT), ["a", HAN_MIDDLE, "b"], [OPEN, CLOSE])
    return store


def thinker_profile(*entries: dict, hardware: dict | None = None):
    return profile_from_dict({
        "name": "thinker-chat", "model": "thinker", "checkpoint": "w",
        "engine": {"name": "vllm", "release": "0.35.0rc1.dev499+gf07ca0633", "image": "example/vllm:build"},
        "hardware": HARDWARE if hardware is None else hardware,
        "serving": {"context_tokens": 4096, "parallel": 4}, "techniques": list(entries),
    })


def guarded_chat(root: Path, *entries: dict) -> ChatService:
    profile = thinker_profile({"use": "script_guard", "params": {"forbid": ["Han"]}, "policy": "optional"}, *entries)
    engine = VLLM(profile.release)
    catalogue = Catalogue(registry(), FIELDS, tuple(OUTPUT_CHECKS))
    plan = Planner(engine, thinker_store(root), catalogue).plan(profile, THINKER)
    return ChatService(plan, engine, "http://engine.invalid:8080")
