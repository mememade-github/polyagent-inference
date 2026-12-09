"""Techniques, one module each. Importing this package registers them."""
from .quality import reasoning_policy, sampling_preset, script_guard  # noqa: F401
from .speed import kv_cache_precision, prefix_cache, speculative_decoding  # noqa: F401
