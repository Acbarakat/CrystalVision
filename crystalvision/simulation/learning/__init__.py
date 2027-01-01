"""Phase 0 learning harness: linear Q baseline against RandomAgent.

Modules:

* ``features``  - compact, named (state, action) feature vector.
* ``linear_q``  - linear Q(s, a) = w . phi(s, a) learner (Monte Carlo update).
* ``policies``  - RandomAgent-equivalent policy for the base-action env.
* ``harness``   - play / train / evaluate loops with Wilson 95% CIs.
* ``trajectory``- rotating JSONL decision log with a fixed schema.
* ``decks``     - Opus I deck pool, exclusions and random deck builder.
* ``phase0``    - the end-to-end Phase 0 run (``python -m``).
* ``extended``  - 500-game Phase 0 trend runs and the checkpoint remedies.
* ``phase1_features`` - Phase 1 features: Phase 0's 21 + hand/deck cards.
* ``phase1``    - Phase 1 pre-training runner (``python -m``).
"""

from .. import engine  # noqa: F401 - chooses the compiled engine, which has some of these
