"""What Python and the compiled engine write differently in this package.

``S = pointer(block)`` is the block itself in Python and a C pointer in the
compiled engine (``arrays.pxd``), so ``S[position]`` is the same source in both.
``identity`` is ``id``, which costs a Python call per card there.
"""

from __future__ import annotations

from array import array
from operator import is_

from . import layout

identity = id


def pointer(block: array) -> array:
    return block


def copy_part(to: array, block: array, start: int, count: int) -> None:
    to[start : start + count] = block[start : start + count]


def copy_block(to: array, block: array) -> None:
    """Copy a block; what lies beyond the end of a list need not be the same."""
    to[:] = block


def copy_rest(to: array, block: array) -> None:
    """:func:`copy_block` without the players and the log."""
    copy_part(to, block, 0, layout.S_LOG)


def copy_player(to: array, block: array, p: int) -> None:
    """The part of a block at ``p``, as :func:`copy_block`."""
    copy_part(to, block, p, layout.P_SIZE)


def same_player(a: array, b: array, p: int) -> bool:
    """Whether a player has the same in both blocks. False also if it is only what
    lies beyond the end of a zone that differs."""
    return equal(a, b, p, layout.P_SIZE)


def common(ours: list | None, theirs: list, last: bool) -> int:
    """How many objects at the start of two lists, or at their end, are the same."""
    if ours is None:
        return 0
    pairs = zip(reversed(ours), reversed(theirs)) if last else zip(ours, theirs)
    count = 0
    for a, b in pairs:
        if a is not b:
            break
        count += 1
    return count


def equal(a: array, b: array, start: int, count: int) -> bool:
    """Whether two blocks have the same ``count`` numbers from ``start`` on."""
    return a[start : start + count] == b[start : start + count]


def same(ours: list, theirs: list) -> bool:
    """Whether two lists hold the same objects."""
    return len(ours) == len(theirs) and all(map(is_, ours, theirs))


def refill(zone: list, items: list) -> None:
    """Replace what is in ``zone``, past what the zone classes do then."""
    list.__setitem__(zone, slice(None), items)
