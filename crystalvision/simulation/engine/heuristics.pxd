"""C types of heuristics.py (compiled engine only; see docs/speed.md)."""

cimport cython

from .cards cimport Card
from .state cimport GameState, Permanent, PlayerState
from .rules cimport Game
from .actions cimport Payment
from .abilities cimport ActivateAbility, PermanentRef
