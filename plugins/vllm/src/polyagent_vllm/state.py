"""Per-slot mask state and the per-row phase decision. Needs torch; runs on the engine's device."""
from __future__ import annotations

from pathlib import Path

import torch

from .arguments import SCAN_WINDOW, MaskRequest, read_ids, read_markers, read_tails
from .tails import TailTable

NO_MASK = -1
NOT_SEEN = -1


class MaskTable:
    """One vocabulary-wide boolean row per distinct union of mask files, built on first use.

    A mask file is never rewritten with other content under a name already used, so a row is keyed on the ids. The
    union's tail rules take the same row in `tails`.
    """

    def __init__(self, directory: Path, vocab_size: int, device: torch.device):
        self._directory = directory
        self._rows: dict[frozenset[str], int] = {}
        self.table = torch.zeros((0, vocab_size), dtype=torch.bool, device=device)
        self.tails = TailTable(vocab_size, device)

    def row_of(self, mask_ids: tuple[str, ...]) -> int:
        if not mask_ids:
            return NO_MASK
        key = frozenset(mask_ids)
        if key not in self._rows:
            self._rows[key] = self._add(mask_ids)
        return self._rows[key]

    def _add(self, mask_ids: tuple[str, ...]) -> int:
        row = torch.zeros((1, self.table.shape[1]), dtype=torch.bool)
        ids = [token for mask_id in mask_ids for token in read_ids(self._directory, mask_id)]
        row[0, torch.tensor([token for token in ids if token < self.table.shape[1]], dtype=torch.long)] = True
        self.table = torch.cat([self.table, row.to(self.table.device)])
        self.tails.add([read_tails(self._directory, mask_id) for mask_id in mask_ids])
        return self.table.shape[0] - 1

    def rows(self, indices: torch.Tensor) -> torch.Tensor:
        """[len(indices), vocab] masks; an index of NO_MASK masks nothing."""
        if self.table.shape[0] == 0:
            return torch.zeros((indices.shape[0], self.table.shape[1]), dtype=torch.bool, device=indices.device)
        return self.table[indices.clamp(min=0)] & (indices >= 0).unsqueeze(1)


class MaskState:
    """Per request slot: which mask rows apply in which phase, and where the last reasoning markers are."""

    def __init__(self, req_states, directory: Path):
        self._requests = req_states
        slots, device = req_states.max_num_reqs, req_states.device
        self._markers = read_markers(directory)
        self._masks = MaskTable(directory, req_states.vocab_size, device)
        self._active = [False] * slots
        self._pending: list[tuple[int, int, int]] = []
        self._all_row = torch.full((slots,), NO_MASK, dtype=torch.long, device=device)
        self._answer_row = torch.full((slots,), NO_MASK, dtype=torch.long, device=device)
        self._last_open = torch.full((slots,), NOT_SEEN, dtype=torch.long, device=device)
        self._last_close = torch.full((slots,), NOT_SEEN, dtype=torch.long, device=device)
        self._scanned = torch.zeros((slots,), dtype=torch.long, device=device)
        self._window = torch.arange(SCAN_WINDOW, device=device)

    # Admission. A slot may hold a previous request's state; all of it is overwritten.

    def admit(self, slot: int, request: MaskRequest) -> bool:
        self._active[slot] = not request.is_empty()
        self._pending.append((slot, self._masks.row_of(request.all), self._masks.row_of(request.answer)))
        return self._active[slot]

    def flush(self) -> None:
        for slot, all_row, answer_row in self._pending:
            self._all_row[slot] = all_row
            self._answer_row[slot] = answer_row
            self._scan_prompt(slot)
        self._pending.clear()

    def _scan_prompt(self, slot: int) -> None:
        """What the prompt says about reasoning: a template may already have opened the block."""
        length = int(self._requests.prefill_len.np[slot])
        self._scanned[slot] = length
        self._last_open[slot] = NOT_SEEN
        self._last_close[slot] = NOT_SEEN
        if self._markers is None or length == 0:
            return
        history = self._requests.all_token_ids.gpu[slot, :length]
        positions = torch.arange(length, device=history.device)
        self._last_open[slot] = torch.where(history == self._markers.open, positions, NOT_SEEN).max()
        self._last_close[slot] = torch.where(history == self._markers.close, positions, NOT_SEEN).max()

    # Each step.

    def mask(self, logits: torch.Tensor, ctx) -> torch.Tensor:
        if not any(self._active[int(slot)] for slot in ctx.idx_mapping_np):
            return logits
        row_slots = ctx.expanded_idx_mapping.long()
        answer = self._answer_phase(ctx, row_slots)
        banned = self._masks.rows(self._all_row[row_slots])
        banned |= self._masks.rows(self._answer_row[row_slots]) & answer.unsqueeze(1)
        if self._masks.tails.bans_any():
            banned[:, self._masks.tails.ids] |= self._banned_after_tails(ctx, row_slots, answer)
        vocab = banned.shape[1]
        logits[:, :vocab].masked_fill_(banned, float("-inf"))
        return logits

    def _banned_after_tails(self, ctx, row_slots: torch.Tensor, answer: torch.Tensor) -> torch.Tensor:
        """Per row, over the tail rules' ids: those that would go on to a banned letter after the pending tail."""
        tails = self._masks.tails
        pending = tails.pending(ctx, row_slots, self._requests.all_token_ids.gpu)
        found = tails.banned(self._all_row[row_slots], pending)
        return found | tails.banned(self._answer_row[row_slots], pending) & answer.unsqueeze(1)

    def _answer_phase(self, ctx, row_slots: torch.Tensor) -> torch.Tensor:
        """Per logits row: not inside an open reasoning block, counting this step's draft tokens."""
        if self._markers is None:
            return torch.ones_like(row_slots, dtype=torch.bool)
        self._scan_committed(ctx.idx_mapping.long())
        committed_inside = self._last_open[row_slots] > self._last_close[row_slots]
        rows = torch.arange(row_slots.shape[0], device=row_slots.device)
        local = ctx.expanded_local_pos.long()
        open_row = self._last_draft(ctx, rows, local, self._markers.open)
        close_row = self._last_draft(ctx, rows, local, self._markers.close)
        seen_in_step = (open_row >= 0) | (close_row >= 0)
        inside = torch.where(seen_in_step, open_row > close_row, committed_inside)
        return ~inside

    @staticmethod
    def _last_draft(ctx, rows: torch.Tensor, local: torch.Tensor, marker: int) -> torch.Tensor:
        """Per row: the latest row of the same request, up to this one, whose draft input is `marker`."""
        hits = torch.where((local >= 1) & (ctx.input_ids == marker), rows, NOT_SEEN)
        latest = hits.cummax(0).values
        return torch.where(latest >= rows - local, latest, NOT_SEEN)

    def _scan_committed(self, request_slots: torch.Tensor) -> None:
        """Markers among the tokens committed since the last step, accepted draft tokens included."""
        tokens = self._requests.all_token_ids.gpu
        total = self._requests.total_len.gpu[request_slots].long()
        start = self._scanned[request_slots]
        offsets = start.unsqueeze(1) + self._window.unsqueeze(0)
        valid = offsets < total.unsqueeze(1)
        seen = tokens[request_slots.unsqueeze(1), offsets.clamp(max=tokens.shape[1] - 1)]
        found_open = torch.where(valid & (seen == self._markers.open), offsets, NOT_SEEN).max(dim=1).values
        found_close = torch.where(valid & (seen == self._markers.close), offsets, NOT_SEEN).max(dim=1).values
        self._last_open[request_slots] = torch.maximum(self._last_open[request_slots], found_open)
        self._last_close[request_slots] = torch.maximum(self._last_close[request_slots], found_close)
        self._scanned[request_slots] = torch.maximum(start, torch.minimum(total, start + SCAN_WINDOW))
