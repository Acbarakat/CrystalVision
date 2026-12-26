"""C types of bridge.py (compiled engine only; see docs/speed.md)."""

cimport cython

from ..cards cimport Card
from ..rules cimport Game, GameRules
from ..state cimport GameState, Permanent, PlayerState
from .arrays cimport identity, pointer
from .layout cimport *


@cython.locals(whole=long)
cpdef int number(object value) except? -1
cpdef object kept(object old, int value)
cpdef int uid_of(Permanent permanent, dict uids) except? -1
cpdef Permanent referred(int uid, Permanent old, dict known)
@cython.locals(i=int)
cpdef bint same(list ours, object theirs) except -1


@cython.final
cdef class Bridge:
    cdef public object block
    cdef public object printings
    cdef public list cards
    cdef public dict codes
    cdef public dict permanents
    cdef public int pairs

    cpdef int code(self, Card card) except -1
    @cython.locals(state=GameState, player=PlayerState, permanent=Permanent, S=cython.p_int, seat=int, p=int, z=int, f=int, uid=int, uids=dict)
    cpdef object write(self, Game game)
    @cython.locals(codes=dict, known=dict, seen=dict, n=int, i=int, step=int, first=int, viewer=int)
    cdef int write_cards(self, int* S, object zone, int count, int start, int most, bint reverse) except -1
    @cython.locals(flags=int)
    cdef int write_permanent(self, int* S, Permanent permanent, int f) except -1
    @cython.locals(permanent=Permanent, n=int, seat=int, z=int, p=int, f=int, _=int)
    cdef int write_references(self, int* S, GameState state, dict uids) except -1
    @cython.locals(rules=GameRules, passed=int, intent=tuple)
    cdef int write_numbers(self, int* S, GameState state, Game game) except -1
    @cython.locals(state=GameState, player=PlayerState, permanent=Permanent, S=cython.p_int, seat=int, p=int, z=int, f=int, _=int, uid=int, before=dict, now=dict, rows=list)
    cpdef object read(self, Game game)
    @cython.locals(cards=list, i=int, step=int, first=int, seen=int, viewer=int, _=int, known=dict)
    cdef int read_cards(self, int* S, object zone, int n, int start, bint reverse) except -1
    @cython.locals(p=Permanent, flags=int)
    cdef int read_permanent(self, int* S, Permanent permanent, int f) except -1
    @cython.locals(permanent=Permanent, dealer=Permanent, old=list, party=list, i=int, uid=int, seat=int, z=int, p=int, f=int, _=int)
    cdef int read_references(self, int* S, GameState state, dict known) except -1
    @cython.locals(kind=int, passed=int)
    cdef int read_numbers(self, int* S, GameState state) except -1
