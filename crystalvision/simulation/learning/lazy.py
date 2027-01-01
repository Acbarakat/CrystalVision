"""numpy, loaded when something of it is first used.

It takes 12 MB in every process, and games of random, snapshot and ISMCTS players do
not need it. So modules here say ``from .lazy import np``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
else:

    class _Numpy:
        def __getattr__(self, name: str):
            if name.startswith("__") and name != "__version__":
                raise AttributeError(name)
            import numpy

            vars(self).update(vars(numpy))  # from now on this is not called
            return getattr(numpy, name)

    np = _Numpy()


def load_numpy() -> None:
    """For ``game_pool(preload=...)`` where the workers learn: they share one numpy."""
    np.__version__  # noqa: B018


__all__ = ["load_numpy", "np"]
