"""C types of waiting.py (compiled engine only; see docs/speed.md)."""

cimport cython

from ..cards cimport Card
from ..rules cimport Game, StackObject
from ..state cimport GameState, Permanent
from .arrays cimport equal, identity
from .layout cimport *


@cython.final
cdef class Waiting:
    cdef readonly object bridge
    cdef readonly dict objects
    cdef readonly dict serials

    cpdef object forget(self, int known)
    @cython.locals(serial=object)
    cpdef object copy_from(self, Waiting like, dict memo)
    cpdef object clear(self)
    @cython.locals(e=int, stack=list)
    cdef object write(self, int* S, GameState state, list pending)
    @cython.locals(serial=int, known=object, i=int)
    cdef object start(self, int* S, int e, object item)
    @cython.locals(number=int, place=int, row=int, i=int, special=bint, arguments=tuple)
    cdef bint write_object(self, int* S, int e, GameState state, object item) except -1
    @cython.locals(number=int, place=int)
    cdef bint write_pending(self, int* S, int e, object item) except -1
    @cython.locals(count=int, chosen=int, flags=int, permanent=Permanent)
    cdef bint write_targets(self, int* S, int e, object declaration) except -1
    @cython.locals(what=int, flags=int, i=int)
    cdef bint write_event(self, int* S, int v, object event) except -1
    @cython.locals(n=int, i=int)
    cdef object read(self, int* S, int* B, GameState state, Game game)
    @cython.locals(serial=int)
    cdef object object_of(self, int* S, int e, GameState state, Game game)
    @cython.locals(kind=int, seat=int, card=Card, source=Permanent, number=int, special=bint)
    cdef object on_stack(self, int* S, int e, GameState state, Game game)
    @cython.locals(source=Permanent)
    cdef object pending(self, int* S, int e)
    @cython.locals(place=int, k=int, _=int, pick=int, permanents=list)
    cdef object targets(self, int* S, int e)
    @cython.locals(what=int, player=int, causer=int, flags=int, i=int, source=Permanent, permanents=dict)
    cdef object event(self, int* S, int v)


@cython.locals(card=Card)
cpdef tuple ability_label(object table, int number, int i)
@cython.locals(records=list)
cpdef object apply_note(Permanent permanent, Card card, int seat, int what, int value, object turn, object table)
