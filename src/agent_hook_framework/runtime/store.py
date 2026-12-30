"""Storage contract for run content. Temporal only ever receives the keys used here."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True, slots=True)
class StoredRun:
    spec: dict[str, Any]
    task: str


@dataclass(frozen=True, slots=True)
class Step:
    """One committed message. ``call`` is 0 for the model reply and n for its nth tool call."""

    turn: int
    call: int
    message: dict[str, Any]


class RunStore(Protocol):
    async def create_run(self, run_id: str, spec: dict[str, Any], task: str) -> None: ...

    async def read_run(self, run_id: str) -> StoredRun: ...

    async def read_steps(self, run_id: str, *, before_turn: int) -> Sequence[Step]:
        """Return the conversation of earlier turns, ordered by turn and call."""

    async def read_step(self, run_id: str, turn: int, call: int) -> Step | None: ...

    async def append_step(self, run_id: str, step: Step) -> None:
        """Commit one step. A key can be written once and is never overwritten."""

    async def record_error(self, run_id: str, detail: str) -> None: ...

    async def read_error(self, run_id: str) -> str | None: ...
