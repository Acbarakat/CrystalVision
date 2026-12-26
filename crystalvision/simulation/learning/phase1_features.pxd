"""C types of phase1_features.py (compiled engine only; see docs/speed.md)."""

from crystalvision.simulation.engine.cards cimport Card
from crystalvision.simulation.engine.state cimport GameState, PlayerState
from crystalvision.simulation.engine.rules cimport Game
from crystalvision.simulation.engine.actions cimport PlayCard
from crystalvision.simulation.envs.pettingzoo cimport DiscardOne

cimport cython


cdef class Phase1Featurizer:
    cdef public Game game
    cdef public int seat
    cdef public list hand_slots
    cdef public dict hand_values
    cdef public double summons
    cdef public tuple deck
    cdef public list base


@cython.locals(hand=dict, mine=double, theirs=double, value=double, row=int, column=int)
cdef object _fill(double[:, ::1] out, list rows, object actions, Phase1Featurizer featurizer)
