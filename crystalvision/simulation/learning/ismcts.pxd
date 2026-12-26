"""C types of ismcts.py (compiled engine only; see docs/speed.md)."""

cimport cython

from crystalvision.simulation.engine.cards cimport Card
from crystalvision.simulation.engine.state cimport GameState, Permanent, PlayerState
from crystalvision.simulation.engine.rules cimport Game
from crystalvision.simulation.engine.actions cimport PlayCard


@cython.final
cdef class Node:
    cdef public dict children
    cdef public long visits
    cdef public long available
    cdef public double reward
