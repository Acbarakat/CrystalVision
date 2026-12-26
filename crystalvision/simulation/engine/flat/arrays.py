"""What Python and the compiled engine write differently in this package.

``S = pointer(block)`` is the block itself in Python and a C pointer in the
compiled engine (``arrays.pxd``), so ``S[position]`` is the same source in both.
``identity`` is ``id``, which costs a Python call per card there.
"""

from __future__ import annotations

from array import array
from operator import is_

identity = id


def pointer(block: array) -> array:
    return block


def copy_block(to: array, block: array) -> None:
    to[:] = block


def copy_part(to: array, block: array, start: int, count: int) -> None:
    to[start : start + count] = block[start : start + count]


def equal(a: array, b: array, start: int, count: int) -> bool:
    """Whether two blocks have the same ``count`` numbers from ``start`` on."""
    return a[start : start + count] == b[start : start + count]


def same(ours: list, theirs: list) -> bool:
    """Whether two lists hold the same objects."""
    return len(ours) == len(theirs) and all(map(is_, ours, theirs))


def refill(zone: list, items: list) -> None:
    """Replace what is in ``zone``, past what the zone classes do then."""
    list.__setitem__(zone, slice(None), items)
