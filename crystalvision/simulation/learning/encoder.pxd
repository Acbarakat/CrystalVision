"""C types of encoder.py (compiled engine only; see docs/speed.md)."""

cimport cython

from crystalvision.simulation.engine.cards cimport Card
from crystalvision.simulation.engine.state cimport GameState, Permanent, PlayerState
from crystalvision.simulation.engine.rules cimport Game, StackObject
from crystalvision.simulation.engine.actions cimport Attack, Block, EndTurn, Pass, PlayCard
from crystalvision.simulation.engine.abilities cimport ActivateAbility, PermanentRef
from crystalvision.simulation.envs.pettingzoo cimport DiscardOne, PartyAdd
from crystalvision.simulation.envs.pettingzoo cimport PartyDeclare, PartyStart
