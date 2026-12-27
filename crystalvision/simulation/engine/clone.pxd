"""C types of clone.py (compiled engine only; see docs/speed.md)."""

cimport cython

from .cards cimport Card
from .rules cimport Game
from .abilities cimport AbilityResolver
from .state cimport FieldIndex, GameState, Later, Permanent, PlayerState


cpdef object _copy(object value, dict memo)
cpdef list _copy_list(list value, dict memo)
cpdef dict _copy_dict(dict value, dict memo)
cpdef tuple _copy_tuple(tuple value, dict memo)
cpdef object _copy_hidden_zone(object value, dict memo)
@cython.locals(new=Permanent)
cpdef Permanent _copy_permanent(Permanent value, dict memo)
@cython.locals(new=PlayerState, index=FieldIndex)
cpdef PlayerState _copy_player(PlayerState value, dict memo)
@cython.locals(new=GameState)
cpdef GameState _copy_state(GameState value, dict memo)
cpdef object _copy_field_zone(object value, dict memo)
cpdef Later _copy_later(Later value, dict memo)
@cython.locals(new=AbilityResolver)
cpdef AbilityResolver _copy_resolver(AbilityResolver value, dict memo)
@cython.locals(new=AbilityResolver)
cpdef AbilityResolver _copy_empty_resolver(AbilityResolver value, dict memo)
@cython.locals(new=Game)
cpdef Game _copy_game(Game value, dict memo)
@cython.locals(new=Game, extras=dict)
cpdef Game copy_shell(Game value, dict memo)
@cython.locals(resolver=AbilityResolver)
cpdef object fill_shell(Game value, Game new, dict memo)
