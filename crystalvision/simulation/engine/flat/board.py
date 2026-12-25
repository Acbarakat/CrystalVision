"""Calls the rules of ``core.py`` on one block.

``board.pyx`` is the same class for the compiled core.
"""

from __future__ import annotations

import time
from array import array

from . import core
from . import layout as at

#: What :meth:`Board.seconds` can repeat
COPY, PLAY, ACT, SETTLE, LEGAL, PASS = range(6)


class Board:
    """A block, the printing table and room for results."""

    def __init__(self, block: array, table: array) -> None:
        self.block = block
        self.table = table
        self.out = array("i", bytes(4 * at.OUT_MAX))
        self.cp = array("i", bytes(4 * (3 + at.FIELD_MAX + at.HAND_MAX)))
        self.who = array("i", bytes(4 * 6 * at.FIELD_MAX))

    def play(self, code: int, cards: int = 0) -> int:
        """``core.play``: ``DONE``, or why the engine has to play this."""
        return core.play(
            self.block, self.table, code, cards, self.out, self.cp, self.who
        )

    def act(self, code: int, cards: int = 0) -> int:
        return core.act(self.block, self.table, code, cards, self.who)

    def settle(self) -> int:
        return core.settle(self.block, self.table, self.who)

    def pass_priority(self, seat: int) -> int:
        return core.pass_priority(self.block, self.table, seat, self.who)

    def has_priority_point(self) -> bool:
        return bool(core.has_priority_point(self.block))

    def legal(self) -> tuple[int, list[int]]:
        """The answer of ``core.legal``, and the actions."""
        n = core.legal(self.block, self.table, self.out, self.cp, self.who)
        if n < -at.UNSURE:
            count = -n % at.UNSURE
        else:
            count = max(n, 0)
        return n, list(self.out[:count])

    def seconds(self, what: int, a: int, b: int, times: int) -> float:
        """Time ``times`` copies of the block, each followed by one step."""
        block, start = self.block, time.perf_counter()
        try:
            for _ in range(times):
                self.block = block[:]
                if what == PLAY:
                    self.play(a, b)
                elif what == ACT:
                    self.act(a, b)
                elif what == SETTLE:
                    self.settle()
                elif what == LEGAL:
                    core.legal(self.block, self.table, self.out, self.cp, self.who)
                elif what == PASS:
                    self.pass_priority(a)
            return time.perf_counter() - start
        finally:
            self.block = block

    def in_turn(self, moves: list[tuple], times: int, playing: bool) -> float:
        """Time each of ``moves`` (block, code, cards) on a copy, one after the
        other, ``times`` rounds; only the copies unless ``playing``."""
        kept, start = self.block, time.perf_counter()
        try:
            for _ in range(times):
                for block, code, cards in moves:
                    self.block = block[:]
                    if playing:
                        self.play(code, cards)
            return time.perf_counter() - start
        finally:
            self.block = kept
