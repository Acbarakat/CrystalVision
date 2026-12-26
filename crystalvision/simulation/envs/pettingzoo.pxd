"""C types of pettingzoo.py (compiled engine only; see docs/speed.md)."""

cimport cython

from crystalvision.simulation.engine.cards cimport Card
from crystalvision.simulation.engine.state cimport GameState, Permanent, PlayerState
from crystalvision.simulation.engine.rules cimport Game, GameRules
from crystalvision.simulation.engine.actions cimport DiscardToHandLimit, PartyAttack, PlayCard
from crystalvision.simulation.engine.abilities cimport ActivateAbility
from crystalvision.simulation.engine.flat.play cimport BlockPlay


@cython.final
cdef class DiscardOne:
    cdef readonly object hand_index


@cython.final
cdef class PartyStart:
    cdef readonly tuple forward_indices


@cython.final
cdef class PartyAdd:
    cdef readonly object forward_index
    cdef readonly tuple forward_indices


@cython.final
cdef class PartyDeclare:
    cdef readonly tuple forward_indices
