"""C types of actions.py (compiled engine only; see docs/speed.md)."""

cimport cython


@cython.final
cdef class Payment:
    cdef readonly tuple backups
    cdef readonly tuple discards
    cdef readonly tuple backup_elements
    cdef readonly tuple discard_elements
    cdef readonly tuple spent_cp
    cdef readonly object special_discard
    cdef readonly object sacrifice_backup
    cdef readonly object cost_discard
    cdef readonly object sacrifice_forward
    cdef readonly object dull_character


@cython.final
cdef class PaymentSpec:
    cdef readonly object required_total
    cdef readonly tuple required_elements
    cdef readonly object excluded_hand
    cdef readonly object excluded_backup
    cdef readonly object special_discard_code
    cdef readonly object special_discard_name
    cdef readonly object special_discard_alt
    cdef readonly bint sacrifice_backup
    cdef readonly bint discard_cost
    cdef readonly object discard_cost_name
    cdef readonly object excluded_sacrifice
    cdef readonly bint sacrifice_forward
    cdef readonly object dull_character_name
    cdef readonly object cp_backup_element
    cdef readonly bint x_cost
    cdef readonly object x_max


@cython.final
cdef class PlayCard:
    cdef readonly object hand_index
    cdef readonly object payment


@cython.final
cdef class Attack:
    cdef readonly object forward_index


@cython.final
cdef class PartyAttack:
    cdef readonly tuple forward_indices


@cython.final
cdef class Block:
    cdef readonly object forward_index


@cython.final
cdef class Pass:
    pass


@cython.final
cdef class EndTurn:
    pass


@cython.final
cdef class DiscardToHandLimit:
    cdef readonly tuple hand_indices
