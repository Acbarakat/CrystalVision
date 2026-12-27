"""Random draws of the hot paths, without the Python code of ``random``.

Each function draws from ``rng`` exactly like the method of
``random.Random`` it names and returns the same, so games with the same seed
stay the same.
"""

from __future__ import annotations

import copy
import random


def pick(rng: random.Random, count: int) -> int:
    """``rng.choice(range(count))``: a uniform position."""
    if count < 1:
        raise IndexError("cannot choose from nothing")
    bits = count.bit_length()
    drawn = rng.getrandbits(bits)
    while drawn >= count:
        drawn = rng.getrandbits(bits)
    return drawn


def shuffle(rng: random.Random, cards: list) -> None:
    """``rng.shuffle(cards)``."""
    if getattr(cards, "_known", None):
        # A zone with cards somebody saw forgets them one swap at a time.
        rng.shuffle(cards)
        return
    order = list(cards)
    for index in range(len(order) - 1, 0, -1):
        other = pick(rng, index + 1)
        order[index], order[other] = order[other], order[index]
    cards[:] = order


class Tape(random.Random):
    """Gives the numbers that were ``drawn`` from ``rng`` already once more, then goes
    on with new ones from there."""

    def __new__(cls, *_arguments):
        return super().__new__(cls, 0)

    def __init__(self, drawn: list, rng: random.Random) -> None:
        self.drawn = drawn
        self.rng = rng
        self.place = 0

    def again(self, kind: type) -> int | float | None:
        """The next of those that were drawn, or None after the last."""
        if self.place == len(self.drawn):
            return None
        value = self.drawn[self.place]
        self.place += 1
        if type(value) is not kind:
            raise RuntimeError("Other random numbers were asked for the first time")
        return value

    def random(self) -> float:
        value = self.again(float)
        return self.rng.random() if value is None else value

    def getrandbits(self, count: int) -> int:
        value = self.again(int)
        return self.rng.getrandbits(count) if value is None else value

    def end(self) -> random.Random:
        """What to draw from from now on."""
        if self.place != len(self.drawn):
            raise RuntimeError("Fewer random numbers were drawn than the first time")
        return self.rng

    def __deepcopy__(self, memo: dict) -> Tape:
        made = Tape(self.drawn, copy.deepcopy(self.rng, memo))
        made.place = self.place
        return made
