"""C types of text.py (compiled engine only; see docs/speed.md)."""

cimport cython

from ..digest cimport PermanentText, codes_text, tuple_text
from ..rules cimport Game
from ..state cimport GameState, Permanent, PlayerState
from .arrays cimport copy_player, equal, pointer, same_player
from .bridge cimport Bridge
from .layout cimport *


@cython.final
cdef class Texts:
    cdef readonly object printings
    cdef object seen
    cdef list zones
    cdef list rows
    cdef list writers
    cdef list players
    cdef set dealt

    @cython.locals(S=cython.p_int, B=cython.p_int, state=GameState, player=PlayerState, i=int, seat=int, p=int, before=set, dealt=set, both=list)
    cpdef str both(self, Game game, Bridge bridge)
    @cython.locals(texts=list, rows=list, writers=list, w=int, z=int, n=int, count=int, start=int)
    cdef str one(self, int* S, int* B, int p, PlayerState player, set dealt, int seat)


@cython.locals(permanent=Permanent, writer=PermanentText, texts=list, n=int)
cdef str field_text(int* S, int* B, int f, object zone, list rows, list writers, set dealt)
@cython.locals(permanent=Permanent, z=int, f=int)
cdef bint odd(int* S, int p, PlayerState player) except -1
cdef bint whole(Permanent permanent) except -1
