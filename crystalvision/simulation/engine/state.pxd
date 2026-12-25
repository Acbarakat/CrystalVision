"""C types of state.py (compiled engine only; see docs/speed.md)."""

cimport cython

from .cards cimport Card, CardInfo, card_info


@cython.final
cdef class Permanent:
    cdef readonly Card card
    cdef public bint dull
    cdef public object entered_turn
    cdef public object attacked_turn
    cdef public object attacks_this_turn
    cdef public object damage
    cdef public object power_bonus
    cdef public dict temporary_keywords
    cdef public bint temporary_forward
    cdef public bint forward_expires_end_of_turn
    cdef public object forward_restore_zone
    cdef public object abilities_used_turn
    cdef public bint frozen
    cdef public bint skip_next_activation
    cdef public bint state_trigger_pending
    cdef public object cannot_break_turn
    cdef public object next_damage_zero_turn
    cdef public object power_override
    cdef public object power_override_until
    cdef public object attack_limit
    cdef public Permanent must_block_attacker
    cdef public object abilities_suppressed_turn
    cdef public bint auto_abilities_suppressed
    cdef public dict once_per_turn_used
    cdef public dict granted_uses_left
    cdef public object named_element
    cdef public object named_element_turn
    cdef public list damage_multipliers
    cdef public object break_zone_removal_turn
    cdef public list damaged_by
    cdef public list granted_triggers
    cdef public list granted_abilities
    cdef public dict lost_keywords
    cdef public dict unselectable_elements
    cdef public list next_damage_reduction
    cdef public dict temporary_elements
    cdef public dict temporary_jobs
    cdef public object named_job
    cdef public object named_job_turn
    cdef public object power_double_turn
    cdef public object power_double_sources
    cdef public list effect_records


@cython.final
cdef class FieldIndex:
    cdef public object registry
    cdef public object epoch
    cdef public dict rows
    cdef public list activated
    cdef public set names

    @cython.locals(card=Card, info=CardInfo)
    cpdef build(self, PlayerState player, object registry)


@cython.final
cdef class PlayerState:
    cdef public str name
    # Not ``list``: Cython would then compile ``zone.append(...)`` to the C
    # call for plain lists, past the methods of the zone classes.
    cdef public object deck
    cdef public object hand
    cdef public object forwards
    cdef public object backups
    cdef public object monsters
    cdef public list break_zone
    cdef public list damage_zone
    cdef public list removed_from_game
    cdef public FieldIndex _field_index


@cython.final
cdef class Later:
    cdef public object function
    cdef public tuple arguments


@cython.final
cdef class GameState:
    cdef public list players
    cdef public object turn
    cdef public int turn_player
    cdef public object phase
    cdef public object step
    cdef public Permanent attacker
    cdef public Permanent blocker
    cdef public list party
    cdef public object response_player
    cdef public set response_passed
    cdef public list stack
    cdef public tuple intent
    cdef public bint hand_discard_pending
    cdef public object winner
    cdef public bint draw
    cdef public list log

    cpdef record(self, str message)


cpdef invalidate_field_indexes()

@cython.locals(index=FieldIndex)
cpdef FieldIndex field_index(PlayerState player, object registry)
