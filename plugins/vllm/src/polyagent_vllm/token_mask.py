"""`TokenMask` for the vLLM model runner V2 logits processor interface.

Per request, `vllm_xargs` names mask files to apply in the whole output
(`polyagent_mask_all`) or in the answer phase (`polyagent_mask_answer`). The
masks of one phase apply as their union. A request with neither key leaves the
processor off. A position is in the answer phase unless the request's token
history holds a reasoning-open marker with no close marker after it. A mask
file may have a tail rule in `tails/<mask id>.json`; while a row's last tokens
leave a tail the rule names pending, the tokens it lists for that tail are
masked too, in the same phase (`tails.py`).

Launch: put `src/` on PYTHONPATH, set POLYAGENT_MASK_DIR to the folder with the
mask files, their tail rules and `markers.json`, and pass
`--logits-processors polyagent_vllm.token_mask:TokenMask`.

What it relies on from the interface (the same files in vLLM 0.1.dev26393+gf247de72b and 0.35.0rc1.dev499+gf07ca0633):
- request state: `device`, `max_num_reqs`, `vocab_size`; `all_token_ids.gpu` ([slots, max_model_len] int32,
  UVA by default), `prefill_len.np` (host array, read per admission), `total_len.gpu` ([slots] int32).
  `.gpu` of a UVA-backed buffer is replaced on each copy, so it is read through the request state every time.
- logits context: `idx_mapping`, `idx_mapping_np`, `expanded_idx_mapping`, `expanded_local_pos`, `input_ids`, and
  `pos` (the sequence position of each row's input token, so the committed tokens before it are at `pos - k`).
- `sampling_params.extra_args` (the request's `vllm_xargs`), in `validate_params` and `add_request`.
"""
from __future__ import annotations

from vllm.v1.worker.gpu.sample.logits_processor import LogitsContext, LogitsProcessor, LogitsProcRequestState

from .arguments import MAX_DRAFT_TOKENS, draft_tokens, mask_directory, requested, validated


class TokenMask(LogitsProcessor):

    def __init__(self, vllm_config, req_states: LogitsProcRequestState):
        if draft_tokens(vllm_config) > MAX_DRAFT_TOKENS:
            raise ValueError(f"TokenMask follows at most {MAX_DRAFT_TOKENS} draft tokens per step; "
                             f"the engine was started with {draft_tokens(vllm_config)}")
        from .state import MaskState      # torch is needed from here on, not to validate a request

        self._state = MaskState(req_states, mask_directory())

    @classmethod
    def validate_params(cls, sampling_params) -> None:
        """Runs at admission: malformed ids, a missing mask file or missing markers fail the request."""
        if requested(sampling_params.extra_args).is_empty():
            return
        validated(sampling_params.extra_args, mask_directory())

    def add_request(self, req_idx: int, sampling_params) -> bool:
        return self._state.admit(req_idx, requested(sampling_params.extra_args))

    def apply_staged_writes(self) -> None:
        self._state.flush()

    def apply(self, logits, ctx: LogitsContext):
        return self._state.mask(logits, ctx)
