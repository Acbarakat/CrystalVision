"""The game state as one block of numbers (issue #128, docs/flat-state-plan.md).

Phase 0: nothing plays on the block yet. The rules in ``core.py`` cover part of
the game, and ``shadow.py`` checks them against the engine on real games.

* ``schema.py`` names every field, once; ``layout.py`` has the names as constants.
* ``printings.py`` holds what a card is: one row of numbers per printing.
* ``blocks.py`` writes a ``Game`` into a block and compares two blocks.
* ``core.py`` is the rules on a block. The same file runs as plain Python and
  compiled (``build.py``).
* ``messages.py`` turns the block's log entries into the engine's log lines.
* ``shadow.py`` plays games on the engine and repeats every move on a block.
* ``measure.py`` times both.
"""
