"""C types of rules.py (compiled engine only; see docs/speed.md)."""

cimport cython

from .cards cimport Card, CardInfo, card_info
from .state cimport FieldIndex, GameState, Permanent, PlayerState, field_index
from .state cimport Later
from .actions cimport Attack, Block, DiscardToHandLimit, EndTurn, PartyAttack
from .actions cimport Pass, Payment, PaymentSpec, PlayCard
from .scripting cimport CardScript, LuaActivatedAbility, LuaCardRegistry
from .abilities cimport AbilityResolver, PendingAbility, TargetDeclaration
from .abilities cimport ActivateAbility, LuaEffectContext, PermanentRef
from .abilities cimport AttackPhaseStart, CardAttacked, CardBlocked
from .abilities cimport CardDamagedOpponent, CardEnteredField, CardLeftField
from .abilities cimport MainPhaseStart, PlayerReceivedDamage, SummonCast


@cython.final
cdef class StackObject:
    cdef public str kind
    cdef public object controller
    cdef public str label
    cdef public object resolve
    cdef public Card card
    cdef public Permanent source
    cdef public TargetDeclaration declaration
    cdef public bint special


@cython.final
cdef class CpSources:
    cdef public Game game
    cdef public PlayerState player
    cdef public bint read
    cdef public dict backups
    cdef public dict backups_of
    cdef public dict discards
    cdef public dict discards_of


@cython.final
cdef class GameRules:
    cdef readonly int starting_hand
    cdef readonly int damage_to_lose
    cdef readonly int cp_per_discard
    cdef readonly bint first_player_draws_one
    cdef readonly bint require_matching_element
    cdef readonly int max_backups
    cdef readonly int hand_limit
    cdef readonly int max_turns
    cdef readonly bint enforce_field_limits
    cdef readonly bint ex_burst_on_lethal_damage


@cython.final
cdef class Game:
    # Anything else set on a game (tools, tests) lands in its __dict__.
    cdef dict __dict__
    cdef public GameRules rules
    cdef public object seed
    cdef public tuple names
    cdef public object first_player
    cdef public GameRules initial_rules
    cdef public tuple deck_codes
    cdef public object recorder
    cdef public AbilityResolver ability_resolver
    cdef public bint _in_apply
    cdef public bint _trusted
    cdef public int _trigger_hold
    cdef public object ex_burst_selector
    cdef public object discard_selector
    cdef public bint discard_optional
    cdef public object discard_source
    cdef public object optional_selector
    cdef public object element_selector
    cdef public object backup_overflow_selector
    cdef public object search_choice_selector
    cdef public object damage_division_selector
    cdef public object trigger_order_selector
    cdef public object rng
    cdef public GameState state
    cdef public list _mulligans
    cdef public bint _started
    cdef public list delayed_break_watches
    cdef public list end_of_turn_effects
    cdef public list rule_process_leavers
    cdef public list cast_history
    cdef public list turn_effects
    cdef public object mode_selector
    cdef public object job_selector
    cdef public object effect_payment_selector
    cdef public list _settled_actions
