"""C types of encoder.py (compiled engine only; see docs/speed.md)."""

cimport cython

from crystalvision.simulation.engine.cards cimport Card
from crystalvision.simulation.engine.state cimport GameState, Permanent, PlayerState
from crystalvision.simulation.engine.rules cimport Game, StackObject
from crystalvision.simulation.engine.actions cimport Attack, Block, EndTurn, Pass, PlayCard
from crystalvision.simulation.engine.abilities cimport ActivateAbility, PermanentRef
from crystalvision.simulation.envs.pettingzoo cimport DiscardOne, PartyAdd
from crystalvision.simulation.envs.pettingzoo cimport PartyDeclare, PartyStart
from ..engine.flat.arrays cimport floats, pointer, shorts, signs
from ..engine.flat.layout cimport *


@cython.locals(X=cython.p_int, Y=cython.p_int, F=cython.p_float, features=cython.p_float, ranks=cython.p_int, scalar_units=cython.p_int, dyn_units=cython.p_int, entities=int, n=int, i=int, w=int, dyn=int, scalars=int, feats=int, end=int, first=int, N=cython.p_int, numbers=object, chosen=int, printing=int, bucket=int)
cpdef Position encode_position(object known, object seen, object printings)
@cython.final
cdef class Position:
    cdef readonly int entities
    cdef readonly int actions
    cdef readonly object values
    cdef readonly object small
    cdef readonly object about
    cdef readonly object numbers
    cdef readonly object printings
    cdef list _codes
    cdef dict _cards


@cython.locals(row=int, zone=int)
cdef int _entity_of(int* Y, int chosen)
@cython.locals(i=int, k=int, at=int, printing=int, row=int, size=int)
cdef int _put_pool(int* Y, int first, int count, int* ranks, float* features, float* F, int to) except -1
@cython.locals(i=int, k=int, w=int, size=int)
cdef int _put_state(int* Y, int* scalar_units, int* dyn_units, signed char* zones, int first, float* F, int scalars, int dyn) except -1
@cython.locals(i=int, w=int, kind=int, source=int, size=int)
cdef int _put_choices(int* X, int* Y, int* types, signed char* act_type, short* act_src, float* F, int f) except -1
