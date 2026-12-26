"""C types of play.py (compiled engine only; see docs/speed.md)."""

cimport cython

from ..cards cimport Card
from ..rules cimport Game
from ..state cimport GameState, Permanent, PlayerState
from .arrays cimport copy_state, pointer
from .asking cimport Asked
from .bridge cimport Bridge
from .core cimport (
    ability_payments,
    act,
    calm,
    card_payments,
    count_kind,
    decider,
    declarations,
    find_kind,
    has_priority_point,
    is_over,
    last_chance,
    legal,
    monster_abilities,
    pass_priority,
    payments,
    settle,
)
from .layout cimport *


cdef class BlockPlay(Asked):
    cdef public Bridge bridge
    cdef public Game game
    cdef object kept
    cdef object out
    cdef int n
    cdef object listed
    cdef object paid
    cdef object cp
    cdef object who
    cdef public bint current
    cdef public bint lazy
    cdef readonly bint behind
    cdef int steady
    cdef bint quiet
    cdef object error
    cdef public object counts

    cpdef object renew(self, Bridge like)
    cpdef object refresh(self, Game game)
    cpdef object forget(self)
    @cython.locals(S=cython.p_int, code=int)
    cpdef object hand_card(self, Game game, int seat, int index)
    @cython.locals(current=bint, seat=int, code=int, cards=int)
    cpdef object apply(self, Game game, object action, bint trusted=*)
    cdef object apart(self, Game game, object action, bint trusted)
    cdef tuple numbers(self, Game game, object action)
    cdef object play(self, Game game, object action, int seat, int code, int cards, bint trusted)
    @cython.locals(written=bint)
    cdef object move(self, Game game, object action, int seat, int code, int cards)
    @cython.locals(S=cython.p_int, T=cython.p_int, settled=bint, seat=int)
    cdef object settled(self, Game game, bint written)
    cdef bint only_pass(self) except -1
    cpdef bint over(self, Game game) except -1
    @cython.locals(seat=int)
    cpdef object winner(self, Game game)
    cpdef int decision_player(self, Game game) except? -1
    cpdef bint discarding(self, Game game) except -1
    @cython.locals(S=cython.p_int, seat=int, played=int)
    cpdef int random_moves(self, Game game, object first, object second, object agent, int steps, int limit) except -1
    @cython.locals(S=cython.p_int, out=cython.p_int, paid=cython.p_int, n=int, steps=int, parties=int, i=int, chosen=int, blocks=int, code=int, cards=int, kind=int)
    cdef int random_move(self, Game game, int seat, object rng, object agent, int most) except -1
    @cython.locals(S=cython.p_int, hand=int, count=int, cards=int, i=int, left=int, place=int)
    cdef int random_discards(self, Game game, int seat, object rng, int most) except -1
    cdef int write(self, Game game, bint renew) except -1
    @cython.locals(S=cython.p_int, T=cython.p_int, who=cython.p_int, answer=int)
    cdef bint step(self, int what, int a, int b) except -1
    cdef int checked(self, int answer) except? -1
    cdef int count(self, int step, int answer) except -1
    @cython.locals(seat=int, code=int)
    cpdef object pay(self, Game game, object action, object agent)
    @cython.locals(S=cython.p_int, T=cython.p_int, paid=cython.p_int, cheapest=bint, wanted=int)
    cpdef bint choose_payment(self, Game game, int seat, int code, object agent) except -1
    @cython.locals(S=cython.p_int, T=cython.p_int, paid=cython.p_int, who=cython.p_int, chosen=int, p=int, count=int, z=int, i=int)
    cpdef int payments(self, Game game, int seat, int code, bint cheapest, int wanted) except? -1
    @cython.locals(paid=cython.p_int, i=int, n=int, made=list)
    cpdef object sources(self, bint whole)
    @cython.locals(S=cython.p_int, T=cython.p_int, out=cython.p_int, n=int)
    cdef object choose(self, Game game, int seat)
    @cython.locals(out=cython.p_int, seat=int, i=int)
    cpdef object actions(self)
    @cython.locals(S=cython.p_int, chosen=int, z=int, i=int, j=int, printing=int, key=int)
    cdef object action(self, int seat, int code)
    cdef int answer(self, int what, int a, int b) noexcept
    @cython.locals(state=GameState, S=cython.p_int, seat=int, player=PlayerState, permanent=Permanent, z=int, i=int)
    cdef int told(self, Game game, int what, int a, int b) except? -1


@cython.locals(found=int, last=int, place=int)
cpdef int bits(object places, bint ordered) except -1
@cython.locals(i=int)
cpdef tuple places(int chosen)
@cython.locals(element=int, count=int)
cpdef int cost_of(Game game, int seat, int index) except? -1
@cython.locals(code=int)
cpdef tuple encoded(Game game, object action, object printings)
@cython.locals(kind=int, chosen=int)
cpdef object decoded(int code, int cards)
