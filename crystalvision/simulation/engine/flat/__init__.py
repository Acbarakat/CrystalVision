"""The game state as one block of numbers (issue #128, docs/flat-state-plan.md).

Games of the environment are played on the block with the compiled engine. The
rules in ``core.py`` cover part of the game; the engine plays the rest on its
objects, and the block follows.

* ``play.py`` plays the moves of a game: a step on the block, or else the engine.
* ``core.py`` is the rules on a block. The same file runs as plain Python and in
  the compiled engine (``declare.py``).
* ``asking.py`` is how these rules ask the engine a question.
* ``bridge.py`` brings the block up to date with the objects of a ``Game``, and the
  objects with the block.
* ``schema.py`` names every field, once; ``layout.py`` has the names as constants.
* ``printings.py`` holds what a card is: one row of numbers per printing.
* ``blocks.py`` says what the numbers of a block mean, and compares two blocks.
* ``messages.py`` turns the block's log entries into the engine's log lines.
* ``shadow.py`` plays games on the engine and repeats every move on a block.
"""
