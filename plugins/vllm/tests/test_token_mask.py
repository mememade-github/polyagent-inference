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
LEAD, C81, C82, WORD_LEAD = 10, 11, 12, 13       # bytes e3, 81, 82, and "a" followed by e3
# As script_guard writes it for kana: after e3 the byte 82 (only kana follow e3 82); after e3 81 both 81 and 82
# (each finishes a hiragana letter).
GUARD_TAILS = {"tails": {"e3": [C82], "e381": [C81, C82]}, "ends": {"e3": [LEAD, WORD_LEAD]},
               "continuations": {"81": [C81], "82": [C82]}}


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
        for name, ids in (("han", [HAN]), ("kana", [KANA]), ("guard", [HAN])):
            (self.mask_dir / f"{name}.json").write_text(json.dumps(ids), encoding="utf-8")
        (self.mask_dir / "tails").mkdir()
        (self.mask_dir / "tails" / "guard.json").write_text(json.dumps(GUARD_TAILS), encoding="utf-8")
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
        positions = [int(self.total[slot]) - 1 + local for slot, local, _ in rows]     # row 0 feeds the last token
        ctx = interface.LogitsContext(
            expanded_idx_mapping=torch.tensor([slot for slot, _, _ in rows]), idx_mapping=slots,
            idx_mapping_np=slots, expanded_local_pos=torch.tensor([local for _, local, _ in rows]),
            input_ids=torch.tensor([token for _, _, token in rows]), pos=torch.tensor(positions),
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

    # Tail rules: tokens banned while a tail is pending.

    def guarded(self, slot, history, phase="all"):
        """A request under the guard mask whose committed tokens end with `history`; the masked flags of the next
        token for the continuation tokens 81 and 82."""
        self.admit(slot, [WORD, *history[:1]], **{f"polyagent_mask_{phase}": ["guard"]})
        self.commit(slot, history[1:])
        logits = self.step([(slot, [history[-1]])])
        return self.masked(logits, C81) + self.masked(logits, C82)

    def test_no_pending_tail_bans_nothing_more(self):
        self.assertEqual(self.guarded(0, [WORD]), [False, False])

    def test_a_pending_lead_byte_bans_what_its_rule_lists(self):
        self.assertEqual(self.guarded(0, [LEAD]), [False, True])

    def test_a_token_that_ends_in_the_lead_byte_leaves_it_pending(self):
        self.assertEqual(self.guarded(0, [WORD_LEAD]), [False, True])

    def test_a_continuation_token_extends_the_pending_tail(self):
        self.assertEqual(self.guarded(0, [LEAD, C81]), [True, True])

    def test_a_tail_the_rule_does_not_name_bans_nothing_more(self):
        self.assertEqual(self.guarded(0, [LEAD, C81, C81]), [False, False])

    def test_a_token_with_a_lead_or_ascii_byte_ends_the_tail(self):
        self.assertEqual(self.guarded(0, [LEAD, WORD]), [False, False])

    def test_the_prompt_can_leave_a_tail_pending(self):
        self.admit(0, [WORD, LEAD], polyagent_mask_all=["guard"])
        self.assertEqual(self.masked(self.step([(0, [LEAD])]), C82), [True])

    def test_each_draft_row_follows_the_drafts_before_it(self):
        self.admit(0, [WORD], polyagent_mask_all=["guard"])
        logits = self.step([(0, [WORD, LEAD, C81, WORD])])
        self.assertEqual(self.masked(logits, C81), [False, False, True, False])

    def test_the_tail_rule_keeps_to_the_mask_phase(self):
        self.admit(0, [WORD, OPEN], polyagent_mask_answer=["guard"])
        self.commit(0, [LEAD])
        self.assertEqual(self.masked(self.step([(0, [LEAD])]), C82), [False])

    def test_the_tail_rule_binds_after_the_close_marker(self):
        self.admit(0, [WORD, OPEN], polyagent_mask_answer=["guard"])
        logits = self.step([(0, [OPEN, CLOSE, LEAD])])
        self.assertEqual(self.masked(logits, C82), [False, False, True])

    def test_a_mask_without_a_tail_rule_leaves_rows_beside_a_guarded_one_alone(self):
        self.admit(0, [WORD, LEAD], polyagent_mask_all=["guard"])
        self.admit(1, [WORD, LEAD], polyagent_mask_all=["han"])
        self.assertEqual(self.masked(self.step([(0, [LEAD]), (1, [LEAD])]), C82), [True, False])

    def test_a_union_keeps_the_tail_rule_of_its_member(self):
        self.admit(0, [WORD, LEAD], polyagent_mask_all=["han", "guard"])
        self.assertEqual(self.masked(self.step([(0, [LEAD])]), C82), [True])


if __name__ == "__main__":
    unittest.main()
