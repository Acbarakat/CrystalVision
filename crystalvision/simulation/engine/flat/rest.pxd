"""C types of rest.py (compiled engine only; see docs/speed.md)."""

cimport cython

from ..rules cimport Game
from ..state cimport GameState, PlayerState
from .arrays cimport identity, number_size, octets, pointer, read_number, write_number
from .board cimport find
from .layout cimport *


@cython.final
cdef class Log:
    cdef readonly int count
    cdef readonly tuple packed
    cdef readonly str last

    cpdef object add(self, list lines)
    cpdef list lines(self)


@cython.final
cdef class Resting:
    cdef public Game game
    cdef public bytes numbers
    cdef public object printings
    cdef public bytes printed
    cdef public tuple cards
    cdef public dict kept
    cdef public object bridge
    cdef public object choices
    cdef public Log log
    cdef public bint lazy
    cdef public bint alone
    cdef public bint quiet
    cdef public int draws
    cdef public tuple choosers


@cython.final
cdef class Drawn:
    cdef readonly object seed
    cdef readonly object words

    cpdef object again(self)


@cython.locals(state=tuple, rounds=int, found=Drawn)
cpdef object drawn(object rng, object seed)
cpdef object again(object rng)

@cython.locals(room=bytearray, size=int)
cpdef bytes pack(object block)
cpdef object unpack(bytes packed, bytes printed, object block)
@cython.locals(at=int, seat=int, p=int, z=int, count=int)
cdef int carry(int* S, unsigned char* D, unsigned char* P, bint there) noexcept
@cython.locals(i=int)
cdef int part(int* S, unsigned char* D, int at, int start, int count, bint there) noexcept
@cython.locals(i=int, known=int, place=int)
cdef int cards(int* S, unsigned char* D, unsigned char* P, int at, int start, int count, bint there) noexcept
cpdef bytes printed(object printings, list those)
@cython.locals(copies=dict, P=cython.p_uchar, those=list, codes=dict, i=int, at=int, entry=int, card=object)
cpdef tuple cards_of(object printings, bytes known)
@cython.locals(S=cython.p_int, i=int, seat=int, z=int, p=int, f=int, _=int)
cpdef bint unsaid(object block) except -1
@cython.locals(S=cython.p_int, found=list, seat=int, z=int, p=int, f=int, _=int)
cpdef list noted(object block)
@cython.locals(S=cython.p_int, found=list, i=int, seat=int, z=int, p=int, f=int, _=int)
cpdef list absent(object block)
@cython.locals(i=int, v=int)
cdef object refer_all(int* S, int e, list found)
cdef object refer(int* S, int uid, list found)
cpdef GameState empty_state(tuple names)
