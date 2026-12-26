"""What Python and the compiled engine write differently in ``bridge.py``.

``S = pointer(block)`` is the block itself in Python and a C pointer in the
compiled engine (``arrays.pxd``), so ``S[position]`` is the same source in both.
``identity`` is ``id``, which costs a Python call per card there.
"""

from __future__ import annotations

from array import array

identity = id


def pointer(block: array) -> array:
    return block
