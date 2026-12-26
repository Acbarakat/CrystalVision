"""C types of play.py (compiled engine only; see docs/speed.md)."""

cimport cython

from ..rules cimport Game
from ..state cimport GameState, Permanent, PlayerState
from .arrays cimport copy_block, pointer
from .asking cimport Asked
from .bridge cimport Bridge
from .core cimport (
    act,
    calm,
    declarations,
    has_priority_point,
    is_over,
    legal,
    pass_priority,
    payments,
    settle,
)
from .layout cimport *


cdef class BlockPlay(Asked):
    cdef public Bridge bridge
    cdef public Game game
    cdef object kept
    cdef object out
    cdef object cp
    cdef object who
    cdef public bint current
    cdef int steady
    cdef bint quiet
    cdef object error
    cdef public object counts

    cpdef object renew(self, Bridge like)
    @cython.locals(current=bint, seat=int)
    cpdef object apply(self, Game game, object action, bint trusted=*)
    @cython.locals(written=bint, code=int, cards=int)
    cdef object move(self, Game game, object action, int seat, bint current, bint trusted)
    @cython.locals(S=cython.p_int, T=cython.p_int, settled=bint, seat=int, actions=list)
    cdef object settled(self, Game game, bint written)
    cdef int write(self, Game game) except -1
    @cython.locals(S=cython.p_int, T=cython.p_int, who=cython.p_int, answer=int)
    cdef bint step(self, int what, int a, int b) except -1
    cdef int checked(self, int answer) except? -1
    cdef int count(self, int step, int answer) except -1
    @cython.locals(seat=int, count=int)
    cpdef object pay(self, Game game, object action, object agent)
    @cython.locals(S=cython.p_int, T=cython.p_int, p=int)
    cpdef int payment(self, int seat, int index, int wanted) except? -1
    @cython.locals(out=cython.p_int, backups=int, discards=int, i=int)
    cpdef object sources(self)
    @cython.locals(S=cython.p_int, T=cython.p_int, out=cython.p_int, n=int, i=int, actions=list)
    cdef object choices(self, Game game, int seat)
    @cython.locals(S=cython.p_int, kind=int, chosen=int, z=int, i=int, j=int, printing=int, key=int)
    cdef object decoded(self, int seat, int code)
    cdef int answer(self, int what, int a, int b) noexcept
    @cython.locals(state=GameState, S=cython.p_int, seat=int, player=PlayerState, permanent=Permanent, z=int, i=int)
    cdef int told(self, Game game, int what, int a, int b) except? -1


@cython.locals(found=int, last=int, place=int)
cpdef int bits(object places, bint ordered) except -1
