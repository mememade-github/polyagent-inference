"""The UTF-8 tail each logits row has pending, and the tokens banned while it is pending. Needs torch.

A row's pending tail depends only on its last HISTORY tokens: a token with a non-continuation byte leaves its own
tail whatever came before it, and a token of continuation bytes only extends the tail before it. A tail lacks at most
three bytes and each such token brings at least one, so after three of them in a row no tail is pending. Only the
tails the tail rules name are followed: those both a banned and a permitted letter can complete, whose prefixes are
such tails too. A tail they do not name counts as none, and so do its extensions, which are not such tails either.
"""
from __future__ import annotations

import torch

NO_TAIL = 0
HISTORY = 3


class TailTable:
    """One automaton over the tails of every tail rule loaded, and per union of mask files the tokens each tail bans.
    Unions are added in the order of the mask table's rows, so one row index addresses both."""

    def __init__(self, vocab_size: int, device: torch.device):
        self._vocab_size = vocab_size
        self._device = device
        self._unions: list[dict[bytes, set[int]]] = []
        self._ends: dict[bytes, set[int]] = {}
        self._continuations: dict[bytes, set[int]] = {}
        self.ids = torch.zeros(0, dtype=torch.long, device=device)

    def add(self, rules: list[dict]) -> None:
        """The union of these mask files' tail rules, as the next row."""
        bans: dict[bytes, set[int]] = {}
        for rule in rules:
            _merge(bans, rule.get("tails", {}))
            _merge(self._ends, rule.get("ends", {}))
            _merge(self._continuations, rule.get("continuations", {}))
        self._unions.append(bans)
        self._build()

    def bans_any(self) -> bool:
        return self.ids.numel() > 0

    def _build(self) -> None:
        states = [b"", *sorted(set().union(*self._unions))]
        index = {tail: state for state, tail in enumerate(states)}
        ids = sorted({token for bans in self._unions for tokens in bans.values() for token in tokens
                      if token < self._vocab_size})
        continuations = sorted(self._continuations.items())
        self._table = self._ban_table(index, ids).to(self._device)
        self._steps = self._token_steps(index, continuations).to(self._device)
        self._following = _following(states, index, continuations).to(self._device)
        self.ids = torch.tensor(ids, dtype=torch.long, device=self._device)

    def _ban_table(self, index: dict[bytes, int], ids: list[int]) -> torch.Tensor:
        """[unions, tails, ids]: whether the union bans the id while the tail is pending."""
        column = {token: position for position, token in enumerate(ids)}
        table = torch.zeros((len(self._unions), len(index), len(ids)), dtype=torch.bool)
        for row, bans in enumerate(self._unions):
            for tail, tokens in bans.items():
                table[row, index[tail], _positions([column[token] for token in tokens if token in column])] = True
        return table

    def _token_steps(self, index: dict[bytes, int], continuations: list[tuple[bytes, set[int]]]) -> torch.Tensor:
        """[vocab]: the tail a token leaves by itself (NO_TAIL when none is followed), or -1 - its column in the
        continuation table for a token of continuation bytes only."""
        steps = torch.full((self._vocab_size,), NO_TAIL, dtype=torch.long)
        for tail, tokens in self._ends.items():
            steps[self._valid(tokens)] = index.get(tail, NO_TAIL)
        for column, (_, tokens) in enumerate(continuations):
            steps[self._valid(tokens)] = -1 - column
        return steps

    def _valid(self, tokens: set[int]) -> torch.Tensor:
        return _positions([token for token in tokens if token < self._vocab_size])

    def pending(self, ctx, row_slots: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
        """Per logits row: the tail pending before the token the row samples. A row's own input and those of the rows
        before it in its request are this step's tokens (drafts after the first); earlier ones are committed."""
        rows = torch.arange(row_slots.shape[0], device=row_slots.device)
        local = ctx.expanded_local_pos.long()
        tails = torch.full_like(rows, NO_TAIL)
        for back in range(HISTORY - 1, -1, -1):
            position = ctx.pos.long() - back
            token = torch.where(local >= back, ctx.input_ids[(rows - back).clamp(min=0)],
                                history[row_slots, position.clamp(min=0)]).long()
            tails = self._step(tails, token)
            tails = torch.where(position >= 0, tails, NO_TAIL)
        return tails

    def _step(self, tails: torch.Tensor, token: torch.Tensor) -> torch.Tensor:
        step = self._steps[token]
        extended = self._following[tails, (-1 - step).clamp(min=0)]
        return torch.where(step >= 0, step, extended)

    def banned(self, union_rows: torch.Tensor, tails: torch.Tensor) -> torch.Tensor:
        """[rows, ids]: what each row's union bans after its pending tail; a union row of -1 bans nothing."""
        found = self._table[union_rows.clamp(min=0), tails]
        return found & (union_rows >= 0).unsqueeze(1)


def _following(states: list[bytes], index: dict[bytes, int],
               continuations: list[tuple[bytes, set[int]]]) -> torch.Tensor:
    """[tails, continuation columns]: the tail a continuation token leaves after each tail. With no continuation
    token known, one column that leads nowhere keeps the table indexable."""
    rows = [[index.get(tail + extension, NO_TAIL) for extension, _ in continuations] or [NO_TAIL] for tail in states]
    return torch.tensor(rows, dtype=torch.long)


def _merge(into: dict[bytes, set[int]], rule: dict[str, list[int]]) -> None:
    for hex_bytes, tokens in rule.items():
        into.setdefault(bytes.fromhex(hex_bytes), set()).update(int(token) for token in tokens)


def _positions(values: list[int]) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.long)
