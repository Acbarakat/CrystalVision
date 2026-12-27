"""The game state as one block of numbers (issue #128, docs/flat-state-plan.md).

With the compiled engine, games of the environment and those that ``../loop.py`` runs
are played on the block, and recorded and replayed ones too. The
rules and most card scripts run on it; the engine plays the rest on its objects, and
the block follows.

* ``play.py`` plays the moves of a game: a step on the block, or else the engine.
* The rules on a block, of which the same files run as plain Python and in the
  compiled engine (``declare.py``), each on top of the one before:

  * ``board.py`` answers questions about the field: power, keywords, costs, protection;
  * ``core.py`` lists legal actions and payments;
  * ``damage.py`` says how much damage something deals;
  * ``effects.py`` runs programs, breaks and moves cards;
  * ``turns.py`` plays actions, passes, battles and turns;
  * ``facts.py`` says what a player may know of the state and the choices, for features.

* ``asking.py`` is how these rules ask the engine a question.
* What a card does comes from its Lua script alone. ``lua.py`` reads it,
  ``programs.py`` makes programs of its functions, and ``field_abilities.py`` makes
  rows of its tables. What they cannot express stays with the engine.
* ``bridge.py`` brings the block up to date with the objects of a ``Game``, and the
  objects with the block; ``waiting.py`` does so for the stack.
* ``schema.py`` names every field, once; ``layout.py`` has the names as constants.
* ``printings.py`` holds what a card is: one row of numbers per printing.
* ``blocks.py`` says what the numbers of a block mean, and compares two blocks.
* ``messages.py`` turns the block's log entries into the engine's log lines, and
  ``text.py`` finds out which parts of a state digest's text have to be written again.
* ``shadow.py`` plays games on the engine and repeats every move on a block.
"""
