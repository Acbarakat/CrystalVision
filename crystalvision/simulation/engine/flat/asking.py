"""How the rules on a block (``core.py``) ask what only the engine knows.

The core calls :func:`ask` in the middle of a step, and whoever plays the game
(``play.py``) answers from the objects. An answer is a number and changes nothing.
"""

from __future__ import annotations


class Asked:
    """Somebody who answers the questions about one game."""

    def answer(self, what: int, a: int, b: int) -> int:
        """The answer to ``ASK_...`` ``what`` about ``a`` and ``b``. It must not
        raise: compiled rules cannot pass an exception on."""
        return 0


_asked: Asked | None = None


def answers(asked: Asked) -> None:
    """Questions from now on are for ``asked``."""
    global _asked
    _asked = asked


def ask(what, a, b):
    asked = _asked
    answer = asked.answer(what, a, b)
    answers(asked)  # another game may have been played meanwhile
    return answer
