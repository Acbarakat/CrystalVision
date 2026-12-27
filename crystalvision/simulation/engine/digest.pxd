"""C types of digest.py (compiled engine only; see docs/speed.md)."""

cimport cython

from .cards cimport Card
from .rules cimport Game
from .state cimport GameState, Permanent, PlayerState


cpdef object stable(object value)
cpdef str text_of(object value)
cpdef str tuple_text(list parts)
@cython.locals(texts=list, card=Card)
cpdef str codes_text(object cards)
@cython.locals(texts=list)
cpdef str permanent_text(Permanent permanent)
cpdef str zone_text(object zone)
cpdef str player_text(PlayerState player)
@cython.locals(state=GameState, texts=list, stack=list, triggers=list)
cpdef str game_text(Game game, str rng, str rules, str players=*)
