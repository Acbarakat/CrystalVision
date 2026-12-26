"""C types of abilities.py (compiled engine only; see docs/speed.md)."""

cimport cython

from .cards cimport Card, CardInfo, card_info
from .state cimport FieldIndex, GameState, Permanent, PlayerState, field_index
from .state cimport Later
from .actions cimport Payment
from .scripting cimport CardScript, LuaActivatedAbility, LuaCardRegistry
from .rules cimport CpSources, Game, StackObject


@cython.final
cdef class PermanentRef:
    cdef readonly int player
    cdef readonly str zone
    cdef readonly int index


@cython.final
cdef class CardEnteredField:
    cdef readonly object player
    cdef readonly Permanent source
    cdef readonly object controller
    cdef readonly object from_zone


@cython.final
cdef class MainPhaseStart:
    cdef readonly object player


@cython.final
cdef class CardAttacked:
    cdef readonly object player
    cdef readonly Permanent source
    cdef readonly bint party


@cython.final
cdef class AttackPhaseStart:
    cdef readonly object player


@cython.final
cdef class CardBlocked:
    cdef readonly object player
    cdef readonly Permanent source
    cdef readonly Permanent attacker
    cdef readonly tuple attackers


@cython.final
cdef class CardDamagedOpponent:
    cdef readonly object player
    cdef readonly Permanent source


@cython.final
cdef class PlayerReceivedDamage:
    cdef readonly object player


@cython.final
cdef class SummonCast:
    cdef readonly object player
    cdef readonly Card card


@cython.final
cdef class CardLeftField:
    cdef readonly object player
    cdef readonly Permanent source
    cdef readonly Card card
    cdef readonly str zone
    cdef readonly bint broken
    cdef readonly bint was_backup
    cdef readonly bint was_monster
    cdef readonly bint was_forward
    cdef readonly object cause_kind
    cdef readonly object cause_controller


@cython.final
cdef class CardChosen:
    cdef readonly object player
    cdef readonly Permanent source
    cdef readonly object chooser
    cdef readonly object by
    cdef readonly object declaration


@cython.final
cdef class ActivateAbility:
    cdef readonly str ability_id
    cdef readonly PermanentRef source
    cdef readonly object target
    cdef readonly object payment


@cython.final
cdef class AbilityDefinition:
    cdef readonly str id
    cdef readonly str card_code
    cdef readonly object trigger
    cdef readonly tuple cp_cost
    cdef readonly bint dull_source
    cdef readonly bint target_forwards
    cdef readonly bint trigger_source_only
    cdef readonly object effect


@cython.final
cdef class PendingAbility:
    cdef readonly AbilityDefinition definition
    cdef readonly object controller
    cdef readonly Permanent source
    cdef readonly object event
    cdef readonly object target
    cdef readonly object lua_handler


@cython.final
cdef class TargetDeclaration:
    cdef public list picks
    cdef public list modes
    cdef public list cards
    cdef public object card_selector
    cdef public bint recording
    cdef public int _cursor
    cdef public int _mode_cursor
    cdef public int _card_cursor
    cdef public bint cancelled


@cython.final
cdef class LuaTarget:
    cdef public Game game
    cdef public Permanent permanent
    cdef public object controller
    cdef public object source
    cdef public object effect
    cdef public object effect_kind


@cython.final
cdef class LuaEffectContext:
    cdef public Game game
    cdef public object controller
    cdef public object source_card
    cdef public object event
    cdef public object x
    cdef public object paid_power
    cdef public TargetDeclaration declaration
    cdef public object effect_kind


@cython.final
cdef class AbilityResolver:
    cdef public list stack
    cdef public object target_selector
    cdef public object multi_target_selector
    cdef public bint target_declinable
