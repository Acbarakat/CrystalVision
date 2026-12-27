"""C types of bridge.py (compiled engine only; see docs/speed.md)."""

cimport cython

from ..cards cimport Card
from ..rules cimport Game, GameRules
from ..state cimport GameState, Permanent, PlayerState
from .arrays cimport (
    common,
    copy_block,
    copy_player,
    copy_rest,
    equal,
    identity,
    pointer,
    refill,
    same,
    same_player,
)
from .layout cimport *
from .rest cimport Resting
from .waiting cimport Waiting, apply_note


@cython.locals(whole=long, known=long)
cpdef int number(object value) except? -1
@cython.locals(known=long)
cpdef object kept(object old, int value)
cpdef bint passing(dict keywords, list records, object turn) except -1


@cython.final
cdef class Bridge:
    cdef public object block
    cdef public object synced
    cdef public object printings
    cdef public list cards
    cdef public dict codes
    cdef public list zones
    cdef public dict permanents
    cdef public dict uids
    cdef public int next_uid
    cdef public dict floats
    cdef public Waiting waiting
    cdef public dict noted
    cdef public object since
    cdef public int logged
    cdef public bint quiet
    cdef public object printed
    cdef public bint shared
    cdef public Resting asleep
    cdef public tuple original
    cdef public object seed

    @cython.locals(game=Game)
    cpdef object rest(self, Resting resting)
    @cython.locals(permanent=Permanent)
    cpdef object wake(self, Resting resting)
    @cython.locals(resting=Resting, game_=Game, bridge=Bridge, memo=dict, S=cython.p_int, B=cython.p_int)
    cpdef object open(self, Game game)
    @cython.locals(S=cython.p_int)
    cpdef object copy_from(self, Bridge like, Game game, dict memo)
    cpdef object numbers(self, Game game)
    cpdef int code(self, Card card) except -1
    cpdef int uid(self, Permanent permanent) except? -1
    cdef int remember(self, int uid, Permanent permanent) except -1
    @cython.locals(S=cython.p_int, first=int, i=int, seat=int, z=int, p=int, f=int, _=int)
    cpdef object meet(self)
    cpdef object renew_printings(self)
    @cython.locals(known=int, permanent=Permanent, S=cython.p_int)
    cpdef object forget(self)
    @cython.locals(state=GameState, player=PlayerState, permanent=Permanent, S=cython.p_int, seat=int, p=int, w=int, z=int, f=int)
    cpdef object write(self, Game game, bint renew=*)
    @cython.locals(S=cython.p_int, B=cython.p_int)
    cpdef object begin(self, Game game)
    @cython.locals(codes=dict, known=dict, seen=dict, last=list, reverse=bint, n=int, i=int, step=int, viewer=int)
    cdef object write_cards(self, int* S, object zone, int which, int count, int start, int most)
    @cython.locals(flags=int, keywords=dict, records=list, lost=dict, known=int, others=int)
    cdef int write_permanent(self, int* S, Permanent permanent, int f, object turn) except -1
    @cython.locals(permanent=Permanent, n=int, seat=int, z=int, p=int, f=int, _=int)
    cdef int write_references(self, int* S, GameState state) except -1
    @cython.locals(rules=GameRules, passed=int, intent=tuple, n=int, w=int, card=Card)
    cdef int write_numbers(self, int* S, GameState state, Game game) except -1
    @cython.locals(state=GameState, player=PlayerState, S=cython.p_int, B=cython.p_int, seat=int, p=int, w=int, z=int, f=int, n=int, i=int, watches=list)
    cpdef object read(self, Game game)
    @cython.locals(permanent=Permanent, n=int, i=int, known=int, rows=list)
    cdef bint read_field(self, int* S, int* B, object zone, int count, int f) except -1
    @cython.locals(cards=list, reverse=bint, n=int, i=int, step=int, first=int, seen=int, viewer=int, _=int, known=dict)
    cdef object read_cards(self, int* S, int* B, object zone, int which, int count, int start)
    @cython.locals(p=Permanent, flags=int)
    cdef int read_permanent(self, int* S, Permanent permanent, int f) except -1
    @cython.locals(n=int, first=int, turn=int, i=int, f=int, permanent=Permanent, lists=tuple)
    cdef object read_notes(self, int* S, int* B)
    cdef object read_log(self, int* S, int* B, GameState state)
    @cython.locals(state=GameState, S=cython.p_int, B=cython.p_int)
    cpdef object empty_log(self, Game game)
    @cython.locals(source=Permanent)
    cdef tuple watch(self, int* S, GameState state, int w)
    @cython.locals(permanent=Permanent, dealer=Permanent, n=int, first=int, i=int)
    cdef object read_dealt(self, int* S, int* B, GameState state)
    @cython.locals(kind=int, passed=int, n=int, i=int)
    cdef int read_numbers(self, int* S, int* B, GameState state, Game game) except -1
