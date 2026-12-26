"""C types of guided.py (compiled engine only; see docs/speed.md)."""

cimport cython

from crystalvision.simulation.engine.cards cimport Card
from crystalvision.simulation.engine.state cimport GameState, Permanent, PlayerState
from crystalvision.simulation.engine.rules cimport Game


@cython.final
cdef class GNode:
    cdef public dict children
    cdef public long visits
    cdef public long available
    cdef public double reward
    cdef public dict prior
    cdef public object value
    cdef public object value_seat
