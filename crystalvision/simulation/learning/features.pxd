"""C types of features.py (compiled engine only; see docs/speed.md)."""

cimport cython

from crystalvision.simulation.engine.cards cimport Card
from crystalvision.simulation.engine.state cimport GameState, Permanent, PlayerState
from crystalvision.simulation.engine.rules cimport Game
from crystalvision.simulation.engine.actions cimport Attack, Block, DiscardToHandLimit
from crystalvision.simulation.engine.actions cimport EndTurn, PartyAttack, Pass, PlayCard
from crystalvision.simulation.engine.abilities cimport ActivateAbility
from crystalvision.simulation.envs.pettingzoo cimport DiscardOne, PartyAdd
from crystalvision.simulation.envs.pettingzoo cimport PartyDeclare, PartyStart
from ..engine.flat.arrays cimport pointer
from ..engine.flat.layout cimport *


@cython.locals(X=cython.p_int, w=int, row=int, kind=int, lose=double)
cpdef object fill_rows(double[:, ::1] out, object facts)
