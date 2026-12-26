"""Random draws of the hot paths, without the Python code of ``random``.

Each function draws from ``rng`` exactly like the method of
``random.Random`` it names and returns the same, so games with the same seed
stay the same.
"""

from __future__ import annotations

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
