"""Rotating JSONL trajectory log with a fixed schema.

One line per decision (``kind="decision"``) and one per game end
(``kind="game"``). Files rotate every ``games_per_file`` games and when the
UTC date changes: ``<dir>/trajectories-YYYYMMDD-NNNN.jsonl``.
"""

from __future__ import annotations

import datetime as _dt
import json
from pathlib import Path

SCHEMA_VERSION = 1
DECISION_FIELDS = (
    "kind",
    "schema",
    "game_id",
    "step",
    "seat",
    "agent",
    "state",
    "action",
    "action_index",
    "legal_actions",
    "q",
    "reveal_mode",
    "went_first",
)
GAME_FIELDS = (
    "kind",
    "schema",
    "game_id",
    "outcome",
    "winner",
    "game_length",
    "turns",
    "reveal_mode",
    "went_first",
    "seed",
    "decks",
)


class TrajectoryLogger:
    def __init__(self, directory: Path | str, games_per_file: int = 100) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.games_per_file = games_per_file
        self._file = None
        self._date = None
        self._games_in_file = 0
        self._index = 0
        self.paths: list[Path] = []

    def _open(self) -> None:
        if self._file is not None:
            self._file.close()
        self._date = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%d")
        path = self.directory / f"trajectories-{self._date}-{self._index:04d}.jsonl"
        self._index += 1
        self._games_in_file = 0
        self._file = path.open("a", encoding="utf-8")
        self.paths.append(path)

    def _ensure_file(self) -> None:
        today = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%d")
        if (
            self._file is None
            or today != self._date
            or self._games_in_file >= self.games_per_file
        ):
            self._open()

    def _write(self, record: dict, fields: tuple[str, ...]) -> None:
        self._ensure_file()
        line = {field: record.get(field) for field in fields}
        self._file.write(json.dumps(line, separators=(",", ":")) + "\n")

    def decision(self, **record) -> None:
        self._write(
            {"kind": "decision", "schema": SCHEMA_VERSION, **record}, DECISION_FIELDS
        )

    def game(self, **record) -> None:
        self._write({"kind": "game", "schema": SCHEMA_VERSION, **record}, GAME_FIELDS)
        self._games_in_file += 1
        self._file.flush()

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None


def read_entries(path: Path | str, limit: int | None = None) -> list[dict]:
    """The first ``limit`` JSON records of a trajectory file."""
    entries = []
    with Path(path).open(encoding="utf-8") as fp:
        for line in fp:
            entries.append(json.loads(line))
            if limit is not None and len(entries) >= limit:
                break
    return entries
