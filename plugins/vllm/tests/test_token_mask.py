"""The processor on CPU tensors, against the real interface. Skipped without torch."""
import importlib.util
import json
import types
import unittest

from support import MaskDirectoryCase, interface, needs_interface

HAS_TORCH = importlib.util.find_spec("torch") is not None
VOCAB = 16
SLOTS = 4
LENGTH = 32
OPEN, CLOSE = 1, 2
HAN, KANA, WORD = 5, 6, 9


class Buffer:
    """The model runner's buffers expose `.gpu` (and `.np` on the host); CPU tensors stand in for both."""

    def __init__(self, tensor):
        self.gpu = tensor
        self.np = tensor


@needs_interface
@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class TokenMaskOnCpu(MaskDirectoryCase):

    def setUp(self) -> None:
        super().setUp()
        import torch
        from polyagent_vllm.token_mask import TokenMask

        self.torch = torch
        for name, ids in (("han", [HAN]), ("kana", [KANA])):
            (self.mask_dir / f"{name}.json").write_text(json.dumps(ids), encoding="utf-8")
        (self.mask_dir / "markers.json").write_text(json.dumps({"open": OPEN, "close": CLOSE}), encoding="utf-8")
        self.tokens = torch.zeros((SLOTS, LENGTH), dtype=torch.int32)
        self.prefill = torch.zeros(SLOTS, dtype=torch.int32)
        self.total = torch.zeros(SLOTS, dtype=torch.int32)
        states = interface.LogitsProcRequestState(
            device=torch.device("cpu"), max_num_reqs=SLOTS, vocab_size=VOCAB, all_token_ids=Buffer(self.tokens),
            prompt_len=Buffer(self.prefill.clone()), prefill_len=Buffer(self.prefill), total_len=Buffer(self.total))
        self.processor = TokenMask(None, states)

    def admit(self, slot, prompt, **extra):
        self.tokens[slot].zero_()
        self.tokens[slot, :len(prompt)] = self.torch.tensor(prompt)
        self.prefill[slot] = self.total[slot] = len(prompt)
        accepted = self.processor.add_request(slot, types.SimpleNamespace(extra_args=extra or None))
        self.processor.apply_staged_writes()
        return accepted

    def commit(self, slot, tokens):
        end = int(self.total[slot])
        self.tokens[slot, end:end + len(tokens)] = self.torch.tensor(tokens)
        self.total[slot] = end + len(tokens)

    def step(self, requests):
        """requests: (slot, input ids of its rows); row 0 holds the last committed token, later rows draft tokens."""
        torch = self.torch
        rows = [(slot, local, token) for slot, inputs in requests for local, token in enumerate(inputs)]
        slots = torch.tensor([slot for slot, _ in requests])
        ctx = interface.LogitsContext(
            expanded_idx_mapping=torch.tensor([slot for slot, _, _ in rows]), idx_mapping=slots,
            idx_mapping_np=slots, expanded_local_pos=torch.tensor([local for _, local, _ in rows]),
            input_ids=torch.tensor([token for _, _, token in rows]), pos=torch.zeros(len(rows), dtype=torch.long),
            seq_lens_upper_bound_np=slots)
        return self.processor.apply(torch.zeros((len(rows), VOCAB)), ctx)

    def masked(self, logits, token):
        return [bool(self.torch.isinf(row[token])) for row in logits]

    def test_request_without_keys_is_declined(self):
        self.assertFalse(self.admit(0, [WORD]))

    def test_whole_output_mask_applies_inside_reasoning(self):
        self.admit(0, [WORD, OPEN], polyagent_mask_all=["han"])
        self.assertEqual(self.masked(self.step([(0, [OPEN])]), HAN), [True])

    def test_masks_of_one_phase_are_united(self):
        self.admit(0, [WORD], polyagent_mask_all=["han", "kana"])
        logits = self.step([(0, [WORD])])
        self.assertEqual(self.masked(logits, HAN) + self.masked(logits, KANA) + self.masked(logits, WORD),
                         [True, True, False])

    def test_output_without_reasoning_is_masked_from_its_first_token(self):
        self.admit(0, [WORD], polyagent_mask_answer=["han"])
        self.assertEqual(self.masked(self.step([(0, [WORD])]), HAN), [True])

    def test_block_opened_by_the_template_is_free(self):
        self.admit(0, [WORD, OPEN], polyagent_mask_answer=["han"])
        self.assertEqual(self.masked(self.step([(0, [OPEN])]), HAN), [False])

    def test_block_opened_and_closed_by_the_template_is_masked(self):
        self.admit(0, [WORD, OPEN, CLOSE], polyagent_mask_answer=["han"])
        self.assertEqual(self.masked(self.step([(0, [CLOSE])]), HAN), [True])

    def test_committed_close_marker_starts_the_answer(self):
        self.admit(0, [WORD, OPEN], polyagent_mask_answer=["han"])
        self.step([(0, [OPEN])])
        self.commit(0, [WORD, CLOSE, WORD])
        self.assertEqual(self.masked(self.step([(0, [WORD])]), HAN), [True])

    def test_each_draft_row_gets_its_own_phase(self):
        self.admit(0, [WORD, OPEN], polyagent_mask_answer=["han"])
        self.assertEqual(self.masked(self.step([(0, [OPEN, WORD, CLOSE, WORD])]), HAN), [False, False, True, True])

    def test_rejected_draft_close_leaves_the_block_open(self):
        self.admit(0, [WORD, OPEN], polyagent_mask_answer=["han"])
        self.step([(0, [OPEN, WORD, CLOSE])])
        self.commit(0, [WORD])
        self.assertEqual(self.masked(self.step([(0, [WORD])]), HAN), [False])

    def test_rows_of_other_requests_are_left_alone(self):
        self.admit(0, [WORD], polyagent_mask_all=["han"])
        self.admit(1, [WORD])
        self.assertEqual(self.masked(self.step([(0, [WORD]), (1, [WORD])]), HAN), [True, False])

    def test_recycled_slot_forgets_the_previous_request(self):
        self.admit(0, [WORD], polyagent_mask_all=["han"])
        self.admit(0, [WORD, OPEN], polyagent_mask_answer=["kana"])
        self.assertEqual(self.masked(self.step([(0, [OPEN])]), HAN), [False])


if __name__ == "__main__":
    unittest.main()
