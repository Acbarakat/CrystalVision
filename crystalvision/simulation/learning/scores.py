"""What a linear player that does not learn needs of numpy, without numpy.

That is one product, ``rows @ weights``. numpy has it computed by a library it brings
along (OpenBLAS). The compiled engine calls the same function of the same library with
the same arguments, so every number is the same to the last bit. Without that library
(another build of numpy) or without the compiled engine, numpy does it.
"""

from __future__ import annotations

import importlib.util
from array import array
from functools import lru_cache
from pathlib import Path

from .lazy import np

try:
    from ..engine import _native
except ImportError:  # the Python engine
    _native = None


@lru_cache(maxsize=1)
def without_numpy() -> bool:
    """Whether numpy's library is there and could be loaded on its own."""
    if _native is None:
        return False
    found = importlib.util.find_spec("numpy")
    for folder in (found and found.submodule_search_locations) or ():
        libraries = list(
            (Path(folder).parent / "numpy.libs").glob("libscipy_openblas64_*.so*")
        )
        if len(libraries) == 1:
            return _native.open_blas(str(libraries[0]))
    return False


def zeros(count: int, size: int) -> memoryview:
    """``np.zeros((count, size))`` as a memoryview; ``np.asarray`` makes it an array."""
    if not count:  # such a view can only be taken over
        return memoryview(np.zeros((count, size)))
    return memoryview(bytearray(8 * count * size)).cast("d", (count, size))


def vector(values) -> array:
    """``values`` as floats that :func:`scores` and numpy can read: themselves if they
    are, else a copy."""
    return values if type(values) is array else array("d", values)


def scores(rows, weights) -> list[float]:
    """``(rows @ weights).tolist()``"""
    if without_numpy():
        return _native.products(rows, weights)
    return (np.asarray(rows) @ np.asarray(weights)).tolist()
