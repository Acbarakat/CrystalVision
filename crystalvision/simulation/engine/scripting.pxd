"""C types of scripting.py (compiled engine only; see docs/speed.md)."""

cimport cython


@cython.final
cdef class LuaActivatedAbility:
    cdef readonly str id
    cdef readonly str card_code
    cdef readonly tuple cp_cost
    cdef readonly bint dull_source
    cdef readonly bint discard_source
    cdef readonly bint once_per_turn
    cdef readonly bint special_discard
    cdef readonly bint sacrifice_backup
    cdef readonly bint discard_cost
    cdef readonly bint x_cost
    cdef readonly bint remove_source
    cdef readonly bint sacrifice_forward
    cdef readonly object discard_cost_name
    cdef readonly object dull_character_name
    cdef readonly object min_controller_damage
    cdef readonly bint turn_only
    cdef readonly object window
    cdef readonly object condition
    cdef readonly object handler
    cdef readonly object dull_named
    cdef readonly tuple sacrifice_named
    cdef readonly object special_discard_alt


cdef class ScriptCache:
    cdef public dict _values
    cdef public dict _specs


@cython.final
cdef class CardScript(ScriptCache):
    cdef readonly str code
    cdef readonly frozenset keywords
    cdef readonly dict handlers
    cdef readonly LuaActivatedAbility activated
    cdef readonly tuple extra_activated
    cdef readonly object data
    cdef readonly tuple static_grants
    cdef readonly tuple power_grants
    cdef readonly tuple gained_elements
    cdef readonly bint replace_break_zone_with_removal
    cdef readonly tuple damage_replacements
    cdef readonly bint chooses_targets
    cdef readonly tuple choice_lines
    cdef readonly tuple also_named
    cdef readonly bint printing_override
    cdef readonly bytes packed


@cython.final
cdef class LuaCardRegistry:
    # Anything else set on a registry (tests) lands in its __dict__.
    cdef dict __dict__
    cdef public object script_dir
    cdef public object reprints
    cdef public dict _scripts
    cdef public dict _lookup
    cdef public dict _abilities_by_id
    cdef public dict _handler_choice
    cdef public frozenset state_trigger_codes
    cdef public bint power_grants_nonnegative
    cdef public dict forward_keyword_losses
    cdef public dict party_keyword_grants
