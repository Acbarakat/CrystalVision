"""C types of cards.py (compiled engine only; see docs/speed.md)."""

cimport cython


cdef class CardExtras:
    cdef public object _info
    cdef public object _features


# Not final: tests derive from it.
cdef class Card(CardExtras):
    cdef readonly str code
    cdef readonly str name
    cdef readonly tuple elements
    cdef readonly object cost
    cdef readonly object power
    cdef readonly str card_type
    cdef readonly str text
    cdef readonly str job
    cdef readonly tuple categories
    cdef readonly str rarity
    cdef readonly str set_name
    cdef readonly bint ex_burst
    cdef readonly bint multicard
    cdef readonly bint limit_break
    cdef readonly bint sability
    cdef readonly bint crystal_effect
    cdef readonly str canonical_code
    cdef readonly tuple card_numbers


@cython.final
cdef class CardInfo:
    cdef public object registry
    cdef public object epoch
    cdef public object script
    cdef public frozenset keys
    cdef public frozenset names
    cdef public tuple activations
    cdef public object elements
    cdef public object light_dark
    cdef public tuple cp_elements
    cdef public bint any_element_cp
    cdef public int base_cost
    cdef public tuple requirements
    cdef public bint own_cost_rules
    cdef public bint back_attack


@cython.locals(info=CardInfo)
cpdef CardInfo card_info(Card card, object registry)
