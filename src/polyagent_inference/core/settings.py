"""Launch settings: each has one value for the process (ARCHITECTURE.md section 4.4)."""
from __future__ import annotations

from typing import Mapping


class LaunchSettings:
    """The settings fixed so far. Two owners that need different values of one setting cannot both be served."""

    def __init__(self) -> None:
        self._fixed: dict[str, object] = {}

    def conflict(self, wanted: Mapping[str, object]) -> str | None:
        clashes = [name for name, value in wanted.items() if self._fixed.get(name, value) != value]
        if not clashes:
            return None
        name = clashes[0]
        return f"launch setting conflict: {name} is fixed to {self._fixed[name]!r}, needs {wanted[name]!r}"

    def claim(self, wanted: Mapping[str, object]) -> str | None:
        """Fix `wanted`, or return why it cannot be fixed."""
        clash = self.conflict(wanted)
        if clash is None:
            self._fixed.update(wanted)
        return clash

    def as_dict(self) -> dict[str, object]:
        return dict(self._fixed)
