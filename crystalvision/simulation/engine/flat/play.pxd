"""C types of play.py (compiled engine only; see docs/speed.md)."""

cimport cython

from ..cards cimport Card
from ..rules cimport Game
from ..state cimport GameState, Permanent
from .arrays cimport clear, copy_block, copy_part, pointer
from .asking cimport Asked
from .bridge cimport Bridge
from .core cimport (
    ability_payments,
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
    payments,
)
from .effects cimport condition, settle
from .facts cimport describe_choices, describe_position, describe_state, position_size
from .layout cimport *
from .messages cimport lines
from .rest cimport Log, Resting, absent, noted, pack, unpack, unsaid
from .text cimport Texts
from .turns cimport act, pass_priority


cdef class BlockPlay(Asked):
    cdef public Bridge bridge
    cdef public Game game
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
    cdef object selector
    cdef object ex_burst
    cdef object optional
    cdef object discard
    cdef object selectors
    cdef list drawn
    cdef list shuffled
    cdef object recorder
    cdef list noted
    cdef object feed
    cdef int repeated
    cdef public bint alone
    cdef readonly int draws
    cdef Texts texts
    cdef Log log
    cdef int untold

    cpdef object renew(self, Bridge like, object blocks=*)
    @cython.locals(new=BlockPlay)
    cpdef object copied(self, Game game, dict memo)
    cdef object continue_from(self, BlockPlay like, Game game, dict memo)
    cpdef bint has_no_objects(self) except -1
    @cython.locals(bridge=Bridge)
    cpdef bint start_again(self, BlockPlay like) except -1
    @cython.locals(S=cython.p_int, W=cython.p_int, ranks=cython.p_int, p=int, o=int, n=int, last=int, hand=int, kept=int, i=int, card=int)
    cpdef int redeal(self, int observer, object rng, bint persist) except -1
    @cython.locals(bridge=Bridge)
    cpdef object release(self)
    @cython.locals(state=GameState)
    cpdef object refresh(self, Game game)
    cdef object update(self, Game game)
    @cython.locals(S=cython.p_int, resting=Resting, whole=bint, stays=list, permanents=dict, kept=dict, i=int, permanent=Permanent)
    cpdef object rest(self, Game game)
    @cython.locals(state=GameState, first=int, found=list)
    cdef list lines(self, Game game)
    @cython.locals(S=cython.p_int, bridge=Bridge)
    cpdef object wake(self, Resting resting)
    cpdef object forget(self)
    @cython.locals(S=cython.p_int, code=int)
    cpdef object hand_card(self, Game game, int seat, int index)
    cpdef int hand_size(self, Game game, int seat) except -1
    cpdef object apply(self, Game game, object action, bint trusted=*)
    @cython.locals(current=bint, seat=int, code=int, cards=int)
    cdef object apply_unrecorded(self, Game game, object action, bint trusted)
    @cython.locals(out=cython.p_int, seat=int, i=int)
    cdef bint offers(self, Game game, object action) except -1
    cdef object apart(self, Game game, object action, bint trusted)
    cdef tuple numbers(self, Game game, object action)
    @cython.locals(paid=cython.p_int, code=int, n=int)
    cdef int write_payment(self, Game game, object action) except? -1
    cdef bint same_selectors(self, Game game) except -1
    @cython.locals(S=cython.p_int, B=cython.p_int, asks=int, seat=int, place=int)
    cdef object find_selectors(self, Game game)
    cdef object rewind(self, Game game)
    cdef object end_tape(self, Game game)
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
    @cython.locals(printings=object)
    cpdef object players_text(self, Game game)
    @cython.locals(S=cython.p_int, seat=int, played=int)
    cpdef int random_moves(self, Game game, object first, object second, object agent, int steps, int limit) except -1
    @cython.locals(S=cython.p_int, seat=int, moves=int, lazy=bint)
    cpdef int agent_moves(self, Game game, object agents, int limit) except -1
    @cython.locals(S=cython.p_int, out=cython.p_int, n=int, hand=int, count=int, chosen=int, i=int)
    cdef bint agent_move(self, Game game, int seat, object agent) except -1
    @cython.locals(S=cython.p_int, out=cython.p_int, n=int, blocks=int)
    cdef int random_action(self, int seat, object rng) except? -1
    @cython.locals(out=cython.p_int, n=int, steps=int, parties=int, i=int, chosen=int)
    cdef int random_move(self, Game game, int seat, object rng, object agent, int most) except -1
    @cython.locals(S=cython.p_int, hand=int, count=int, cards=int, i=int, left=int, place=int)
    cdef int random_discards(self, Game game, int seat, object rng, int most) except -1
    @cython.locals(paid=cython.p_int, kind=int)
    cdef object play_code(self, Game game, int seat, int code, int cards, object agent)
    @cython.locals(S=cython.p_int, out=cython.p_int, n=int, hand=int, parties=int)
    cpdef int choices(self, list picked) except -1
    @cython.locals(S=cython.p_int, T=cython.p_int, X=cython.p_int, out=cython.p_int, n=int, found=int)
    cpdef object facts(self, Game game, list picked, int seat, int sees)
    @cython.locals(S=cython.p_int, T=cython.p_int, out=cython.p_int, n=int, found=int, picks=int)
    cpdef object position(self, Game game, list picked, int seat)
    @cython.locals(S=cython.p_int, out=cython.p_int, n=int, seat=int, chosen=int, place=int, hand=int, parties=int, first=int)
    cpdef int choose(self, Game game, int index, list picked, object agent) except -1
    cdef int write(self, Game game, bint renew) except -1
    @cython.locals(S=cython.p_int, T=cython.p_int, who=cython.p_int, kept=cython.p_int, D=cython.p_int, R=cython.p_int, room=tuple, answer=int)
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
    cdef object list_choices(self, Game game, int seat)
    @cython.locals(out=cython.p_int, seat=int, i=int)
    cpdef object actions(self)
    @cython.locals(chosen=int, z=int, i=int, j=int, key=int)
    cdef object action(self, int seat, int code)
    @cython.locals(S=cython.p_int, z=int, i=int, j=int, printing=int)
    cdef int ability_key(self, int seat, int chosen)
    @cython.locals(S=cython.p_int, out=cython.p_int, n=int, seat=int, hand=int, mark=int, chosen=int, i=int, kind=int)
    cpdef list choice_codes(self, list picked)
    @cython.locals(known=int)
    cdef int answer(self, int what, int a, int b) noexcept
    @cython.locals(S=cython.p_int, T=cython.p_int, R=cython.p_int, room=tuple, known=int)
    cdef int condition(self, int f, int j) except? -1
    @cython.locals(seat=int, place=int, z=int)
    cdef int recorded(self, int what, int a, int b) except? -1
    @cython.locals(chance=double, drawn=list, size=int, number_=int)
    cdef int lot(self, int what, int count) except? -1
    @cython.locals(state=GameState, S=cython.p_int, seat=int, permanent=Permanent, z=int, i=int)
    cdef int told(self, Game game, int what, int a, int b) except? -1


cpdef tuple new_room()
@cython.locals(i=int, at=int, card=int, rank=int, other=int)
cdef int shuffle_sorted(int* W, int n, int* ranks, object rng) except -1
@cython.locals(found=int, last=int, place=int)
cpdef int bits(object places, bint ordered) except -1
@cython.locals(found=int, place=int, others=int)
cpdef int nth_choice(int count, int most, int index)
@cython.locals(i=int)
cpdef tuple places(int chosen)
@cython.locals(element=int, count=int)
cpdef int cost_of(Game game, int seat, int index) except? -1
@cython.locals(code=int)
cpdef tuple encoded(Game game, object action, object printings)
@cython.locals(kind=int, chosen=int)
cpdef object decoded(int code, int cards)
