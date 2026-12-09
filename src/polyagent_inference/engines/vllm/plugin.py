"""Where the gateway's vLLM plugin lives in the engine container, and how a request addresses it (section 6)."""
from __future__ import annotations

from ...core.engine import Mount, environment_setting

PLUGINS_TARGET = "/polyagent/plugins"
MASKS_TARGET = "/polyagent/masks"
PLUGIN_PATH = f"{PLUGINS_TARGET}/vllm/src"
PROCESSOR = "polyagent_vllm.token_mask:TokenMask"
MASK_DIRECTORY_VARIABLE = "POLYAGENT_MASK_DIR"
PHASE_KEYS = {"all": "polyagent_mask_all", "answer": "polyagent_mask_answer"}


def plugin_settings(logits_processors_flag: str) -> dict[str, object]:
    """Launch settings that load the processor; the flag name is the release's."""
    return {logits_processors_flag: PROCESSOR, environment_setting("PYTHONPATH"): PLUGIN_PATH,
            environment_setting(MASK_DIRECTORY_VARIABLE): MASKS_TARGET}


def plugin_mounts(mask_folder: str) -> tuple[Mount, ...]:
    return (Mount("plugins", PLUGINS_TARGET), Mount(mask_folder, MASKS_TARGET))
