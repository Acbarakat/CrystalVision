"""The game state as one block of numbers (issue #128, docs/flat-state-plan.md).

No game plays on the block yet. The rules in ``core.py`` cover part of the game,
a game can go to the block and back at any decision (``bridge.py``), and
``shadow.py`` checks both against the engine on real games.

* ``schema.py`` names every field, once; ``layout.py`` has the names as constants.
* ``printings.py`` holds what a card is: one row of numbers per printing.
* ``bridge.py`` writes a ``Game`` into a block, and a block back into its objects.
* ``blocks.py`` says what the numbers of a block mean, and compares two blocks.
* ``core.py`` is the rules on a block. The same file runs as plain Python and in
  the compiled engine (``declare.py``); ``board.py`` calls it.
* ``messages.py`` turns the block's log entries into the engine's log lines.
* ``shadow.py`` plays games on the engine and repeats every move on a block.
* ``measure.py`` times the core, the bridge and the engine.
"""
