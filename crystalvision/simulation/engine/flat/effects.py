"""Effects of cards on a block: runs their programs, and what surrounds them.

A program (``programs.py``) is made of nodes in the table ``T``. While one runs, ``R``
holds its frame: a copy of the entry of the stack that it belongs to, its variables and
lists, and ``R_STATUS``. ``R[0]`` is where the frame of the program that runs now is;
programs inside of others get the next one. Everything follows ``LuaEffectContext`` and
``LuaTarget`` in ``abilities.py``, log lines and random numbers included.

Targets are chosen before an effect resolves. For that a program runs in the mode
``FIRST``, which ends at its first choice, or, if it changes something before that, in
``RECORDS`` on a copy of the block. ``S`` is then the copy and ``G`` the game.
"""

# ruff: noqa: F405
from .arrays import copy_block
from .asking import ask as ask_engine
from .board import *  # noqa: F403
from .core import *  # noqa: F403
from .layout import *  # noqa: F403


# ----------------------------------------------------------------------
# Frames
# ----------------------------------------------------------------------
def open_frame(R):
    """Room for another program. Returns where it is, 0 if there is none."""
    r = R[0] + R_SIZE if R[0] else 1
    if r > (FRAMES_MAX - 1) * R_SIZE + 1:
        return 0
    R[0] = r
    for i in range(E_SIZE):
        R[r + i] = 0
    start(R, LIVE)
    return r


def close_frame(R):
    R[0] = 0 if R[0] == 1 else R[0] - R_SIZE


def start(R, mode):
    """Before the program of the frame runs."""
    r = R[0]
    R[r + R_MODE] = mode
    R[r + R_STATUS] = RUNS
    R[r + R_RESULT] = NONE
    R[r + R_CURSOR] = R[r + R_USED] = R[r + R_NLISTS] = 0
    if mode != LIVE:
        R[r + E_NPICKS] = R[r + E_NCHOSEN] = 0


def stop(R, status):
    """End the program, unless it has ended already."""
    r = R[0]
    if R[r + R_STATUS] == RUNS:
        R[r + R_STATUS] = status


def kind_of_effect(R):
    """How the damage of the entry counts: BY_..."""
    r = R[0]
    if R[r + E_KIND] == IS_SUMMON:
        return BY_SUMMON
    return BY_SPECIAL if R[r + E_SPECIAL] else BY_ABILITY


# ----------------------------------------------------------------------
# The stack
# ----------------------------------------------------------------------
def settle(S, D, T, R, who):
    """Rule processes, then the auto-abilities that wait go on the stack, until
    neither has anything left (``Game._settle_triggers``)."""
    while not S[S_OVERFLOW]:
        left = processes(S, T, who)
        if left or is_over(S):
            return left
        board = field_has(S, T, S_PLAYERS, Q_FLAGS)
        if (board | field_has(S, T, S_PLAYERS + P_SIZE, Q_FLAGS)) & STATE_TRIGGER:
            if ask(S, ASK_STATE_TRIGGER, 0, 0):
                return LEFT_TRIGGER
        if not S[S_NPENDING]:
            return DONE
        left = place_all(S, D, T, R)
        if left:
            return left
    return LEFT_OVERFLOW


def place_all(S, D, T, R):
    """The turn player places all of theirs, then the other player."""
    placed = False
    seat = S[S_TURN_PLAYER]
    for _ in range(2):
        count = 0
        for i in range(S[S_NPENDING]):
            count += S[S_PENDING + i * E_SIZE + E_SEAT] == seat
        if count > 1 and S[S_ASKS] & ASKS_ORDER:
            return LEFT_CHOICE
        for _ in range(count):
            i = 0  # new ones queue up behind these
            while S[S_PENDING + i * E_SIZE + E_SEAT] != seat:
                i += 1
            if S[S_PENDING + i * E_SIZE + E_KIND] == OPAQUE:
                return LEFT_TRIGGER
            r = open_frame(R)
            if not r:
                return LEFT_LIMIT
            for k in range(E_SIZE):
                R[r + k] = S[S_PENDING + i * E_SIZE + k]
            S[S_NPENDING] -= 1
            for k in range(i * E_SIZE, S[S_NPENDING] * E_SIZE):
                S[S_PENDING + k] = S[S_PENDING + k + E_SIZE]
            left = declare(S, D, T, R)
            if left:
                return left
            if R[r + E_DECLARED] and lacks_target(R):
                say(S, SAYS_REMOVED, R[r + E_CARD], IS_TRIGGER, 0)
            else:
                push(S, R)
                placed = True
            close_frame(R)
        seat = 1 - seat
    if placed:
        S[S_PASSED] = 0
    return DONE


def push(S, R):
    """The entry of the frame goes on the stack."""
    n, r = S[S_NSTACK], R[0]
    if n >= STACK_MAX:
        S[S_OVERFLOW] = 1
        return
    R[r + E_SERIAL] = S[S_NEXT_SERIAL]
    S[S_NEXT_SERIAL] += 1
    for i in range(E_SIZE):
        S[S_STACK + n * E_SIZE + i] = R[r + i]
    S[S_NSTACK] = n + 1
    say(S, SAYS_ON_STACK, R[r + E_CARD], R[r + E_KIND], R[r + E_ABILITY])


def resolve(S, T, R):
    """What is on top of the stack takes effect."""
    e = S_STACK + (S[S_NSTACK] - 1) * E_SIZE
    handler = S[e + E_HANDLER]
    if S[e + E_KIND] == OPAQUE:
        return LEFT_STACK
    if handler and not T[handler + H_PROGRAM]:
        return LEFT_SCRIPT
    r = open_frame(R)
    if not r:
        return LEFT_LIMIT
    for i in range(E_SIZE):
        R[r + i] = S[e + i]
    S[S_NSTACK] -= 1
    say(S, SAYS_RESOLVES, R[r + E_CARD], R[r + E_KIND], R[r + E_ABILITY])
    left = perform(S, T, R) if handler else DONE
    if R[r + E_KIND] == IS_SUMMON:
        p = S_PLAYERS + R[r + E_SEAT] * P_SIZE
        put(S, p + P_NBREAK, p + P_BREAK, BREAK_MAX, R[r + E_CARD])
    close_frame(R)
    S[S_PRIORITY] = S[S_TURN_PLAYER]
    return left


def perform(S, T, R):
    """``run_lua_effect`` for the entry of the frame, which has a program."""
    r = R[0]
    if R[r + E_DECLARED]:
        if R[r + E_CANCELLED]:
            tell(S, SAYS_STOPPED, R[r + E_CARD], 0, 0, 0)
            return DONE
        if all_gone(S, R):
            tell(S, SAYS_CANCELLED, R[r + E_CARD], 0, 0, 0)
            return DONE
    start(R, LIVE)
    run(S, S, T, R, T[R[r + E_HANDLER] + H_PROGRAM])
    status = R[r + R_STATUS]
    if status == CANCELS:
        tell(S, SAYS_CANCELLED, R[r + E_CARD], 0, 0, 0)
    return status if status < 0 else DONE


def condition(S, T, R, f, j):
    """Whether the condition of ability ``j`` of the permanent at ``f`` holds;
    ``NONE``: only Lua can tell."""
    test = T[(S[f + F_CARD] & PRINTING) * Q_SIZE + Q_ABILITIES + j * A_SIZE + A_TEST]
    r = open_frame(R) if test else 0
    if not r:
        return NONE
    R[r + E_KIND] = IS_ABILITY
    R[r + E_SEAT] = side_of(f)
    R[r + E_CARD] = S[f + F_CARD] & CARD
    R[r + E_UID] = S[f + F_UID]
    run(S, S, T, R, test)
    status, result = R[r + R_STATUS], R[r + R_RESULT]
    close_frame(R)
    if status == RETURNED:
        return result == 1
    return 0 if status == RUNS else NONE


# ----------------------------------------------------------------------
# Targets that are chosen before the effect resolves
# ----------------------------------------------------------------------
def declare(S, D, T, R):
    """``Game.declare_targets`` for the entry of the frame; ``D`` is room for a copy
    of the block."""
    r = R[0]
    handler = R[r + E_HANDLER]
    R[r + E_DECLARED] = R[r + E_NPICKS] = R[r + E_NCHOSEN] = 0
    if not handler or T[handler + H_KIND] == CHOOSES_NOT:
        return DONE
    R[r + E_DECLARED] = 1
    if T[handler + H_KIND] == CHOOSES_ELSEWHERE:
        return DONE
    if not T[handler + H_PROGRAM]:
        return LEFT_SCRIPT
    if not T[handler + H_CHOICES]:
        return DONE
    status = ACTED
    if T[handler + H_CHOICES] == 1:
        start(R, FIRST)
        run(S, S, T, R, T[handler + H_PROGRAM])
        status = R[r + R_STATUS]
    if status == ACTED:
        copy_block(D, S)
        D[S_COPY] = 1
        start(R, RECORDS)
        run(D, S, T, R, T[handler + H_PROGRAM])
        status = R[r + R_STATUS]
        if D[S_OVERFLOW]:
            return LEFT_OVERFLOW
    if status < 0:
        return status
    return announce(S, T, R)


def announce(S, T, R):
    """Say what was chosen, and what cards have to say about that."""
    r = R[0]
    first = notifies = 0
    for k in range(R[r + E_NPICKS]):
        pick = R[r + E_PICKS + k]
        count = pick & PICKED
        if count and not pick & SNAPSHOT:
            say_chosen(S, R, first, count)
            notifies |= pick & NOTIFIES
        first += count
    return minds(S, T) if notifies else DONE


def say_chosen(S, R, first, count):
    r = R[0]
    tell(S, SAYS_CHOOSES, R[r + E_CARD], count, 0, 0)
    for i in range(first, first + count):
        say(S, SAYS_MEMBER, R[r + E_CHOSEN + 2 * i + 1], 0, 0)


def minds(S, T):
    """Whether a card may do something when a target is chosen."""
    events = field_has(S, T, S_PLAYERS, Q_EVENTS)
    if (events | field_has(S, T, S_PLAYERS + P_SIZE, Q_EVENTS)) & ON_CHOSEN:
        return LEFT_CHOSEN
    return DONE


def lacks_target(R):
    """Whether a choice that had to be made could not be, and no other was."""
    r = R[0]
    lacking = 0
    for k in range(R[r + E_NPICKS]):
        if R[r + E_PICKS + k] & PICKED:
            return False
        lacking |= R[r + E_PICKS + k] & UNFULFILLED
    return lacking != 0


def all_gone(S, R):
    """Whether there were targets, and all of them have left the field."""
    r = R[0]
    first = some = 0
    for k in range(R[r + E_NPICKS]):
        pick = R[r + E_PICKS + k]
        if not pick & SNAPSHOT:
            for i in range(first, first + (pick & PICKED)):
                if find(S, R[r + E_CHOSEN + 2 * i]):
                    return False
                some = 1
        first += pick & PICKED
    return some != 0


def record(S, R, at, flags):
    """Remember the targets in the list ``at`` as the next pick."""
    r = R[0]
    k, n, count = R[r + E_NPICKS], R[r + E_NCHOSEN], R[r + R_LISTS + at]
    if k >= PICKS_MAX or n + count > CHOSEN_MAX:
        stop(R, LEFT_LIMIT)
        return
    R[r + E_PICKS + k] = count | flags
    for i in range(count):
        uid = R[r + R_LISTS + at + 1 + i]
        R[r + E_CHOSEN + 2 * (n + i)] = uid
        R[r + E_CHOSEN + 2 * (n + i) + 1] = S[find(S, uid) + F_CARD] & CARD
    R[r + E_NPICKS] = k + 1
    R[r + E_NCHOSEN] = n + count
    if R[r + R_MODE] == FIRST:
        stop(R, CHOSE)


def declared(S, T, R, spec):
    """The next pick that was made before, as a list of those that are still valid,
    or ``NONE`` if this choice is made now."""
    r = R[0]
    k = R[r + R_CURSOR]
    if not R[r + E_DECLARED] or R[r + R_MODE] != LIVE or k >= R[r + E_NPICKS]:
        return NONE
    pick, first = R[r + E_PICKS + k], R[r + R_USED]
    R[r + R_CURSOR] = k + 1
    R[r + R_USED] = first + (pick & PICKED)
    if pick & UNDECLARED:
        return NONE
    at = new_list(R)
    for i in range(first, first + (pick & PICKED)):
        uid = R[r + E_CHOSEN + 2 * i]
        f = find(S, uid)
        if f and fits(S, T, R, f, spec) and may_choose(S, T, R, f):
            add(R, at, uid)
        else:
            tell(S, SAYS_NOT_VALID, R[r + E_CARD], R[r + E_CHOSEN + 2 * i + 1], 0, 0)
    if pick & PICKED and not R[r + R_LISTS + at]:
        for i in range(R[r + E_NPICKS]):
            other = R[r + E_PICKS + i]
            if i != k and other & PICKED and not other & SNAPSHOT:
                return at
        stop(R, CANCELS)  # its one target is gone (11.11.2)
    return at


# ----------------------------------------------------------------------
# Choices
# ----------------------------------------------------------------------
def new_list(R):
    """An empty list; it can grow until the next one is made."""
    r = R[0]
    at = R[r + R_NLISTS]
    if at >= LISTS_MAX:
        stop(R, LEFT_LIMIT)
        at = 0
    R[r + R_LISTS + at] = 0
    R[r + R_NLISTS] = at + 1
    return at


def add(R, at, value):
    r = R[0]
    if R[r + R_NLISTS] >= LISTS_MAX:
        stop(R, LEFT_LIMIT)
        return
    R[r + R_LISTS + at] += 1
    R[r + R_LISTS + at + R[r + R_LISTS + at]] = value
    R[r + R_NLISTS] += 1


def fits(S, T, R, f, spec):
    """:func:`matches`, and on the side that ``spec`` asks for."""
    r = R[0]
    scope = T[spec + SP_SCOPE]
    if scope and (scope == 1) != (side_of(f) == R[r + E_SEAT]):
        return False
    return matches(S, T, f, spec, R[r + E_UID])


def may_choose(S, T, R, f):
    """``not Game.is_protected_from(permanent, "choose", ...)``."""
    r = R[0]
    holder = side_of(f)
    if S[f + F_FLAGS] & (RARE | MINOR) or (
        field_has(S, T, S_PLAYERS + holder * P_SIZE, Q_MORE) & UNSELECTABLE
    ):
        stop(R, LEFT_PROTECTED)
        return False
    keywords = S[f + F_KEYWORDS]
    if keywords & UNCHOSEN:
        return False
    if keywords & UNCHOSEN_BY_OPPONENT and holder != R[r + E_SEAT]:
        return False
    return not keywords & UNCHOSEN_BY_SUMMONS or R[r + E_KIND] != IS_SUMMON


def candidates(S, T, R, spec, free):
    """A list of the permanents that ``spec`` describes, the controller's first.
    ``free``: only those that may be chosen (``filter_target_refs``)."""
    r = R[0]
    at, seat, forced = new_list(R), R[r + E_SEAT], 0
    for side in range(2):
        if T[spec + SP_SCOPE] and T[spec + SP_SCOPE] != side + 1:
            continue
        p = S_PLAYERS + (seat if side == 0 else 1 - seat) * P_SIZE
        for z in range(3):
            if not T[spec + SP_ZONES] >> z & 1:
                continue
            for i in range(S[p + P_NFIELD + z]):
                f = p + P_FIELD + z * ZONE + i * F_SIZE
                if not matches(S, T, f, spec, R[r + E_UID]):
                    continue
                if free and not may_choose(S, T, R, f):
                    continue
                q = (S[f + F_CARD] & PRINTING) * Q_SIZE
                if free and side == 1 and T[q + Q_MORE] & FORCE_TARGET:
                    if not forced:  # only such ones from here on
                        forced = 1
                        R[r + R_NLISTS] -= R[r + R_LISTS + at]
                        R[r + R_LISTS + at] = 0
                    add(R, at, S[f + F_UID])
                elif not forced:
                    add(R, at, S[f + F_UID])
    return at


def polarity(G, T, R):
    """What heuristics think that the effects of the card do."""
    return T[(R[R[0] + E_CARD] & PRINTING) * Q_SIZE + Q_AIM]


def value_of(G, T, uid):
    """``heuristics.permanent_value`` as one number."""
    f = find(G, uid)
    q = (G[f + F_CARD] & PRINTING) * Q_SIZE
    if T[q + Q_KIND] != FORWARD:
        return T[q + Q_PRICE]
    board = field_has(G, T, S_PLAYERS, Q_FLAGS)
    board |= field_has(G, T, S_PLAYERS + P_SIZE, Q_FLAGS)
    return power_of(G, T, f, board) * 64 + T[q + Q_PRICE]


def ranked(G, T, R, at, right, strongest):
    """``heuristics._ranked``: a new list of those in ``at`` that belong to the
    controller (``right`` 1), to the opponent (0) or to anybody (2), best first."""
    r = R[0]
    found = new_list(R)
    for i in range(R[r + R_LISTS + at]):
        uid = R[r + R_LISTS + at + 1 + i]
        if right == 2 or (side_of(find(G, uid)) == R[r + E_SEAT]) == right:
            add(R, found, uid)
    first, n = r + R_LISTS + found + 1, R[r + R_LISTS + found]
    for i in range(n - 1, 0, -1):
        k = ask_engine(ASK_PICK, i + 1, 0)
        uid = R[first + i]
        R[first + i] = R[first + k]
        R[first + k] = uid
    for i in range(1, n):  # equal ones stay in this order
        uid = R[first + i]
        value = value_of(G, T, uid)
        k = i - 1
        while k >= 0:
            other = value_of(G, T, R[first + k])
            if not (other < value if strongest else other > value):
                break
            R[first + k + 1] = R[first + k]
            k -= 1
        R[first + k + 1] = uid
    return found


def choose_one(G, T, R, at):
    """What the ``target_selector`` of the controller picks: a uid."""
    r = R[0]
    first, n = r + R_LISTS + at + 1, R[r + R_LISTS + at]
    how = G[S_SELECTS + R[r + E_SEAT]]
    if how == OTHERWISE:
        stop(R, LEFT_CHOICE)
        return NONE
    if how == DRAWS_LOTS:
        return R[first + ask_engine(ASK_PICK, n, 0)]
    aim = polarity(G, T, R)
    if how == TAKES_FIRST or aim == NEITHER:
        return R[first]
    found = ranked(G, T, R, at, aim == HELPS, True)
    if not R[r + R_LISTS + found]:
        found = ranked(G, T, R, at, 2, False)
    return R[r + R_LISTS + found + 1]


def choose_several(G, T, R, at, least, most):
    """What the selector for several targets picks: a new list."""
    r = R[0]
    how, aim = G[S_SELECTS + R[r + E_SEAT]], polarity(G, T, R)
    if how == OTHERWISE or G[S_ASKS] & ASKS_SEVERAL:
        stop(R, LEFT_CHOICE)
        return at
    if how == AIMS and aim != NEITHER:
        right = ranked(G, T, R, at, aim == HELPS, True)
        if R[r + R_LISTS + right] >= most:
            R[r + R_LISTS + right] = most
        if R[r + R_LISTS + right] >= least:
            return right
        wrong = ranked(G, T, R, at, aim != HELPS, False)
        found = new_list(R)
        for i in range(R[r + R_LISTS + right]):
            add(R, found, R[r + R_LISTS + right + 1 + i])
        for i in range(least - R[r + R_LISTS + right]):
            if i < R[r + R_LISTS + wrong]:
                add(R, found, R[r + R_LISTS + wrong + 1 + i])
        return found
    found = new_list(R)
    first, left = r + R_LISTS + at + 1, R[r + R_LISTS + at]
    for _ in range(most):
        k = ask_engine(ASK_PICK, left, 0) if how == DRAWS_LOTS else 0
        add(R, found, R[first + k])
        left -= 1
        for i in range(k, left):
            R[first + i] = R[first + i + 1]
    return found


def known_there(S, G, R, at):
    """Whether all in the list are in the game itself, not only on its copy."""
    r = R[0]
    if R[r + R_MODE] == RECORDS:
        for i in range(R[r + R_LISTS + at]):
            if not find(G, R[r + R_LISTS + at + 1 + i]):
                stop(R, LEFT_CHOICE)
                return False
    return True


def choose(S, G, T, R, spec):
    """``LuaEffectContext._choose``: one target, or ``NONE`` if there is none."""
    r = R[0]
    at = declared(S, T, R, spec)
    if at != NONE:
        return R[r + R_LISTS + at + 1] if R[r + R_LISTS + at] else NONE
    at = candidates(S, T, R, spec, True)
    if R[r + R_STATUS] != RUNS or not known_there(S, G, R, at):
        return NONE
    chosen, lacking = NONE, R[r + R_LISTS + at] == 0
    if not lacking:
        chosen = choose_one(G, T, R, at)
        if R[r + R_STATUS] != RUNS:
            return NONE
        at = new_list(R)
        add(R, at, chosen)
    if R[r + R_MODE] != LIVE:
        record(S, R, at, NOTIFIES | UNFULFILLED if lacking else NOTIFIES)
    elif not lacking:
        tell(S, SAYS_CHOOSES, R[r + E_CARD], 1, 0, 0)
        say(S, SAYS_MEMBER, S[find(S, chosen) + F_CARD], 0, 0)
        if minds(S, T):
            stop(R, LEFT_CHOSEN)
    return chosen


def choose_some(S, G, T, R, spec):
    """``LuaEffectContext._select_targets``: a list."""
    r = R[0]
    at = declared(S, T, R, spec)
    if at != NONE:
        return at
    at = candidates(S, T, R, spec, True)
    if R[r + R_STATUS] != RUNS or not known_there(S, G, R, at):
        return at
    wanted, n = T[spec + SP_COUNT], R[r + R_LISTS + at]
    if wanted < 0:
        wanted = 0
    most = wanted if wanted < n else n
    least = 0 if T[spec + SP_UP_TO] == 1 else most
    if most == 0:
        if R[r + R_MODE] != LIVE:
            record(S, R, at, UNFULFILLED if wanted and T[spec + SP_UP_TO] != 1 else 0)
        else:
            tell(S, SAYS_NO_TARGET, R[r + E_CARD], 0, 0, 0)
        R[r + R_LISTS + at] = 0
        return at
    if least == 1 and most == 1:
        chosen = choose_one(G, T, R, at)
        at = new_list(R)
        add(R, at, chosen)
    else:
        at = choose_several(G, T, R, at, least, most)
    if R[r + R_STATUS] != RUNS:
        return at
    if R[r + R_MODE] != LIVE:
        record(S, R, at, NOTIFIES)
    elif not R[r + R_LISTS + at]:
        tell(S, SAYS_NONE_CHOSEN, R[r + E_CARD], 0, 0, 0)
    else:
        tell(S, SAYS_CHOOSES, R[r + E_CARD], R[r + R_LISTS + at], 0, 0)
        for i in range(R[r + R_LISTS + at]):
            f = find(S, R[r + R_LISTS + at + 1 + i])
            say(S, SAYS_MEMBER, S[f + F_CARD], 0, 0)
        if minds(S, T):
            stop(R, LEFT_CHOSEN)
    return at


def discarded(S, G, T, R, seat):
    """The place in hand of the card that ``seat`` discards."""
    how, p = G[S_SELECTS + seat], S_PLAYERS + seat * P_SIZE
    n = S[p + P_NHAND]
    if R[R[0] + R_MODE] != LIVE or how == TAKES_FIRST:
        return 0
    if how == DRAWS_LOTS:
        return ask_engine(ASK_PICK, n, 0)
    if how == OTHERWISE:
        stop(R, LEFT_CHOICE)
        return 0
    least, ties = -NONE, 0
    for i in range(n):
        cost = T[(S[p + P_HAND + i] & PRINTING) * Q_SIZE + Q_PRICE]
        if cost < least:
            least, ties = cost, 0
        ties += cost == least
    wanted = ask_engine(ASK_PICK, ties, 0)
    for i in range(n):
        if T[(S[p + P_HAND + i] & PRINTING) * Q_SIZE + Q_PRICE] == least:
            if wanted == 0:
                return i
            wanted -= 1
    return 0


def discard_one(S, G, T, R, seat, says):
    """``seat`` discards a card because of an effect."""
    p = S_PLAYERS + seat * P_SIZE
    index = discarded(S, G, T, R, seat)
    if R[R[0] + R_STATUS] != RUNS:
        return
    card = take(S, p + P_NHAND, p + P_HAND, index)
    put(S, p + P_NBREAK, p + P_BREAK, BREAK_MAX, card)
    say(S, says, seat, card, 0)


def only_hurts_itself(S, T, card, seat):
    """``heuristics._only_own_targets``: the effect harms, and could only do that to
    the player's own permanents."""
    q = (card & PRINTING) * Q_SIZE
    if T[q + Q_AIM] != HARMS:
        return False
    mine = theirs = 0
    for z in range(3):
        if T[q + Q_AIMS_AT] >> z & 1:
            mine += S[S_PLAYERS + seat * P_SIZE + P_NFIELD + z]
            theirs += S[S_PLAYERS + (1 - seat) * P_SIZE + P_NFIELD + z]
    return mine > 0 and theirs == 0


def accepts(S, G, T, R):
    """What the controller answers to "you may"."""
    r = R[0]
    if R[r + R_MODE] != LIVE:
        return 1
    how = G[S_SELECTS + R[r + E_SEAT]]
    if how == TAKES_FIRST:
        return 1
    if how == DRAWS_LOTS:
        return ask_engine(ASK_COIN, 0, 0)
    if how == OTHERWISE:
        stop(R, LEFT_CHOICE)
        return 0
    return not only_hurts_itself(S, T, R[r + E_CARD], R[r + E_SEAT])


# ----------------------------------------------------------------------
# What effects do
# ----------------------------------------------------------------------
def draw(S, seat, amount):
    p, drawn = S_PLAYERS + seat * P_SIZE, 0
    if amount > 0 and S[S_COPY] == 2:  # nobody knows the order of this deck
        S[S_OVERFLOW] = 1
    for _ in range(amount):
        if S[p + P_NDECK] == 0:
            say(S, SAYS_CANNOT_DRAW, seat, 0, 0)
            win(S, 1 - seat)
            break
        card = take(S, p + P_NDECK, p + P_DECK, S[p + P_NDECK] - 1)
        put(S, p + P_NHAND, p + P_HAND, HAND_MAX, card)
        drawn += 1
    if drawn:
        say(S, SAYS_DRAWS, seat, drawn, 0)


def search(S, T, R, spec):
    """Look for a card in the deck, add it to the hand and shuffle."""
    r = R[0]
    p, by = S_PLAYERS + R[r + E_SEAT] * P_SIZE, R[r + E_CARD]
    n, found = S[p + P_NDECK], NONE
    if S[S_ASKS] & ASKS_SEARCH:
        stop(R, LEFT_CHOICE)
        return 0
    seen = 0
    for i in range(n):  # the last one is the top card
        q = (S[p + P_DECK + i] & PRINTING) * Q_SIZE
        seen |= S[p + P_DECK + i]
        if T[spec + 1] != NONE and T[q + Q_KIND] != T[spec + 1]:
            continue
        if T[spec + 2] or T[spec + 3]:
            shared = T[q + Q_CATEGORIES] & T[spec + 2]
            if not shared | T[q + Q_CATEGORIES + 1] & T[spec + 3]:
                continue
        if T[T[spec + 4]] and not has_any(T, q, T[spec + 4]):
            continue
        found = i
    if seen >= SEEN:
        stop(R, LEFT_LIMIT)
        return 0
    card = 0
    if found == NONE:
        tell(S, SAYS_FINDS_NONE, by, 0, 0, 0)
    else:
        card = take(S, p + P_NDECK, p + P_DECK, found)
        tell(S, SAYS_FINDS, by, card, 0, 0)
        n -= 1
    if S[S_COPY]:
        S[S_COPY] = 2
    else:
        top = p + P_DECK + n - 1
        for i in range(n - 1, 0, -1):
            k = ask_engine(ASK_SHUFFLE, i + 1, 0)
            other = S[top - i]
            S[top - i] = S[top - k]
            S[top - k] = other
    if found == NONE:
        return 0
    put(S, p + P_NHAND, p + P_HAND, HAND_MAX, card | SEEN | SEEN << 1)
    say(S, SAYS_TO_HAND, R[r + E_SEAT], card, 0)
    return 1


def return_card(S, T, seat, only_characters):
    """Add the first card of the Break Zone to the hand."""
    p = S_PLAYERS + seat * P_SIZE
    for i in range(S[p + P_NBREAK]):
        card = S[p + P_BREAK + i]
        if only_characters and T[(card & PRINTING) * Q_SIZE + Q_KIND] == SUMMON:
            continue
        card = take(S, p + P_NBREAK, p + P_BREAK, i)
        put(S, p + P_NHAND, p + P_HAND, HAND_MAX, card)
        return 1
    return 0


def deal(S, T, R, f, amount):
    """Damage by an effect to the permanent at ``f`` (``Game.deal_damage``)."""
    r = R[0]
    board = field_has(S, T, S_PLAYERS, Q_FLAGS)
    board |= field_has(S, T, S_PLAYERS + P_SIZE, Q_FLAGS)
    dealer = find(S, R[r + E_UID])
    if board & DAMAGE_RULE or S[S_PYTHON_EFFECTS]:
        stop(R, LEFT_DAMAGE_RULE)
        return
    member = missing = 0  # one that has left its party still protects it (1-165C)
    for i in range(S[S_NPARTY]):
        member |= S[S_PARTY + i] == S[f + F_UID]
        missing |= not find(S, S[S_PARTY + i])
    if member and missing:
        stop(R, LEFT_DAMAGE_RULE)
        return
    if S[f + F_FLAGS] & RARE or dealer and S[dealer + F_FLAGS] & RARE:
        stop(R, LEFT_RARE)
        return
    applied = amount if amount > 0 else 0
    if applied and S[f + F_SHIELD] == S[S_TURN]:
        S[f + F_SHIELD] = NONE
        applied = 0
    S[f + F_DAMAGE] += applied
    if applied and R[r + E_UID] != NONE and is_forward(S, T, f):
        k = S[S_NDEALT]
        if k >= DEALT_MAX:
            S[S_OVERFLOW] = 1
            return
        S[S_DEALT + 2 * k] = S[f + F_UID]
        S[S_DEALT + 2 * k + 1] = R[r + E_UID]
        S[S_NDEALT] = k + 1
    tell(S, SAYS_DEALS, R[r + E_CARD], S[f + F_CARD], amount, applied)


def protected(S, T, f):
    """Whether an effect may not do something to the permanent at ``f``, maybe."""
    side = S_PLAYERS + side_of(f) * P_SIZE
    return field_has(S, T, side, Q_MORE) & PROTECTS != 0


def change(S, T, R, op, uid, x):
    """What an effect does to one permanent."""
    r = R[0]
    f, by, seat = find(S, uid), R[r + E_CARD], R[r + E_SEAT]
    if not f:
        # It has left the field. Only the log would tell what an effect did to it.
        if op == V_DESTROY or op == V_RETURN:
            return 0
        g = last_known(S, uid)
        if not g or op == V_DAMAGE or op == V_ONCE:
            stop(R, LEFT_LIMIT)
            return 0
        say_change(S, op, by, S[g + F_CARD] & CARD, x)
        return 0
    card = S[f + F_CARD] & CARD
    if op == V_DAMAGE:
        deal(S, T, R, f, x)
    elif op == V_GAIN_POWER:
        S[f + F_BONUS] += x
        note(S, NOTE_POWER, f, by, seat, x)
    elif op == V_SET_POWER:
        S[f + F_OVERRIDE] = x
        S[f + F_OVERRIDE_UNTIL] = S[S_TURN]
        S[f + F_BONUS] = 0
        note(S, NOTE_OVERRIDE, f, by, seat, x)
    elif op == V_SUPPRESS:
        S[f + F_SUPPRESSED] = S[S_TURN]
        note(S, NOTE_SUPPRESSED, f, by, seat, 0)
    elif op == V_UNBREAKABLE:
        S[f + F_UNBREAKABLE] = S[S_TURN]
        note(S, NOTE_UNBREAKABLE, f, by, seat, 0)
    elif op == V_SHIELD:
        S[f + F_SHIELD] = S[S_TURN]
        note(S, NOTE_SHIELD, f, by, seat, 0)
    elif op == V_DULL:
        if protected(S, T, f):
            stop(R, LEFT_PROTECTED)
        S[f + F_FLAGS] |= DULL
    elif op == V_ACTIVATE:
        S[f + F_FLAGS] &= ~DULL
    elif op == V_FREEZE:
        S[f + F_FLAGS] |= FROZEN
    elif op == V_GRANT:
        if S[f + F_FLAGS] & RARE:
            stop(R, LEFT_RARE)
        S[f + F_KEYWORDS] |= x
        note(S, NOTE_KEYWORD, f, by, seat, x)
    elif op == V_ONCE:
        if S[f + F_ONCE] & x:
            return 0
        S[f + F_ONCE] |= x
        note(S, NOTE_ONCE, f, by, seat, x)
        return 1
    elif op == V_RETURN:
        q = (card & PRINTING) * Q_SIZE
        if side_of(f) == seat or not T[q + Q_MORE] & UNRETURNABLE:
            left = depart(S, T, f, TEXT_HAND, SAYS_RETURNS, False, BY_NOTHING, NONE)
            if left:
                stop(R, left)
    elif op == V_DESTROY:
        if protected(S, T, f):
            stop(R, LEFT_PROTECTED)
            return 0
        tell(S, SAYS_DESTROYS, by, card, 0, 0)
        if S[f + F_UNBREAKABLE] == S[S_TURN]:
            return 0
        left = destroy(S, T, f, kind_of_effect(R), seat)
        if left:
            stop(R, left)
        return 1
    say_change(S, op, by, card, x)
    return 0


def say_change(S, op, by, card, x):
    if op == V_GAIN_POWER:
        tell(S, SAYS_GIVES, by, card, x, 0)
    elif op == V_SET_POWER:
        tell(S, SAYS_SETS, by, card, x, 0)
    elif op == V_DULL:
        tell(S, SAYS_DULLS, by, card, 0, 0)
    elif op == V_ACTIVATE:
        tell(S, SAYS_ACTIVATES, by, card, 0, 0)
    elif op == V_FREEZE:
        tell(S, SAYS_FREEZES, by, card, 0, 0)
    elif op == V_GRANT:
        tell(S, SAYS_GRANTS, by, card, x, 0)


# ----------------------------------------------------------------------
# Programs
# ----------------------------------------------------------------------
def run(S, G, T, R, node):
    """Run the statements from ``node`` on."""
    r = R[0]
    while node and R[r + R_STATUS] == RUNS:
        op, a, b = T[node + N_OP], T[node + N_A], T[node + N_B]
        if op == V_DO:
            value(S, G, T, R, a)
        elif op == V_SET:
            R[r + R_LOCALS + a] = value(S, G, T, R, b)
        elif op == V_IF:
            test = value(S, G, T, R, a)
            run(S, G, T, R, b if test == 1 else T[node + N_C])
        elif op == V_RETURN:
            if a:
                result = value(S, G, T, R, a)
                R[r + R_RESULT] = result
            stop(R, RETURNED)
        elif op == V_EACH:
            at = value(S, G, T, R, b)
            if R[r + R_STATUS] == RUNS:
                for i in range(R[r + R_LISTS + at]):
                    R[r + R_LOCALS + a] = R[r + R_LISTS + at + 1 + i]
                    R[r + R_LOCALS + T[node + N_D]] = i + 1
                    run(S, G, T, R, T[node + N_C])
                    if R[r + R_STATUS] != RUNS:
                        break
        node = T[node + N_NEXT]


def value(S, G, T, R, node):
    """The number that an expression stands for."""
    r = R[0]
    op, a, b = T[node + N_OP], T[node + N_A], T[node + N_B]
    if op == V_CONSTANT:
        return a
    if op == V_LOCAL:
        return R[r + R_LOCALS + a]
    if R[r + R_STATUS] != RUNS:
        return NONE
    if op < V_SEAT:
        return worked_out(S, G, T, R, node, op, a, b)
    if op > V_ACTS:
        if R[r + R_MODE] == FIRST:
            stop(R, ACTED)
            return NONE
        return act_on(S, G, T, R, op, a, b)
    if op >= V_POWER:
        return ask_about(S, G, T, R, op, a, b)
    if op < V_SOURCE:
        return about_event(S, T, R, op)
    seat, uid = R[r + E_SEAT], R[r + E_UID]
    p = S_PLAYERS + seat * P_SIZE
    if op == V_SOURCE:
        return uid
    if op == V_FORWARDS:
        return S[p + P_NFIELD + FORWARD]
    if op == V_CONTROLS:
        name = value(S, G, T, R, a)
        for z in range(3):
            for i in range(S[p + P_NFIELD + z]):
                f = p + P_FIELD + z * ZONE + i * F_SIZE
                if has_name(T, (S[f + F_CARD] & PRINTING) * Q_SIZE, name):
                    return 1
        return 0
    if op == V_CAST:
        name = value(S, G, T, R, a)
        for i in range(S[S_NCASTS]):
            if S[S_CASTS + 2 * i] == seat:
                q = (S[S_CASTS + 2 * i + 1] & PRINTING) * Q_SIZE
                if name == NONE or has_name(T, q, name):
                    return 1
        return 0
    if op == V_IS_BLOCKING:
        target = value(S, G, T, R, a)
        return target == S[S_BLOCKER] and find(S, target) != 0
    if op == V_SOURCE_BLOCKS:
        return uid == S[S_BLOCKER] and find(S, uid) != 0
    if op == V_HAS_BLOCKER:
        return find(S, S[S_BLOCKER]) != 0
    if op == V_BLOCKER:
        return S[S_BLOCKER] if find(S, S[S_BLOCKER]) else NONE
    if op == V_ATTACKER:
        at = attacking(S, R)
        return R[r + R_LISTS + at + 1] if R[r + R_LISTS + at] else NONE
    if op == V_SOURCE_ATTACKS:
        at = attacking(S, R)
        for i in range(R[r + R_LISTS + at]):
            if R[r + R_LISTS + at + 1 + i] == uid:
                return 1
        return 0
    if op == V_DAMAGE_TAKEN:
        return S[p + P_NDAMAGE]
    if op == V_MY_TURN:
        return S[S_TURN_PLAYER] == seat
    if op == V_X:
        return R[r + E_X]
    if op == V_PAID_POWER:
        return R[r + E_POWER]
    if op == V_HAND:
        whose = value(S, G, T, R, a)
        count = S[p + P_NHAND] if whose != 2 else 0
        if whose != 1:
            count += S[S_PLAYERS + (1 - seat) * P_SIZE + P_NHAND]
        return count
    if op == V_LIST_FORWARDS:
        whose, at = value(S, G, T, R, a), new_list(R)
        for side in range(2):
            if whose == 0 or whose == side + 1:
                o = S_PLAYERS + (seat if side == 0 else 1 - seat) * P_SIZE
                for i in range(S[o + P_NFIELD + FORWARD]):
                    add(R, at, S[o + P_FIELD + i * F_SIZE + F_UID])
        return at
    if op == V_LIST:
        return candidates(S, T, R, a, False)
    if op == V_COUNT:
        return counted(S, T, p, uid, a, b)
    if op == V_MEETS:
        return meets(S, T, p, uid, a)
    if op == V_SUMMONS:
        count = 0
        for i in range(S[S_NSTACK]):
            kind = S[S_STACK + i * E_SIZE + E_KIND]
            if kind == OPAQUE:
                stop(R, LEFT_STACK)
            count += kind == IS_SUMMON
        return count
    if op == V_ATTACKS_WITH:
        element, at = value(S, G, T, R, a), attacking(S, R)
        for i in range(R[r + R_LISTS + at]):
            if elements_of(S, T, find(S, R[r + R_LISTS + at + 1 + i])) & element:
                return 1
        return 0
    if op == V_HAS_TARGET:
        return R[r + R_LISTS + candidates(S, T, R, a, True)] > 0
    stop(R, LEFT_SCRIPT)
    return NONE


def attacking(S, R):
    """A list of the attacking Forwards that are still on the field."""
    at = new_list(R)
    for i in range(S[S_NPARTY]):
        if find(S, S[S_PARTY + i]):
            add(R, at, S[S_PARTY + i])
    if not R[R[0] + R_LISTS + at] and find(S, S[S_ATTACKER]):
        add(R, at, S[S_ATTACKER])
    return at


def worked_out(S, G, T, R, node, op, a, b):
    """Operators, and what holds other expressions."""
    r = R[0]
    if op == V_CALL:
        run(S, G, T, R, a)
        R[r + R_RESULT] = NONE
        run(S, G, T, R, b)
        if R[r + R_STATUS] == RETURNED:
            R[r + R_STATUS] = RUNS
        return R[r + R_RESULT]
    if op == V_NOTHING:
        return NONE
    left = value(S, G, T, R, a)
    if op == V_NOT:
        return left != 1
    if op == V_GIVEN:
        return left != NONE
    if op == V_LENGTH:
        return R[r + R_LISTS + left] if R[r + R_STATUS] == RUNS else NONE
    if op == V_AND:
        return left == 1 and value(S, G, T, R, b) == 1
    if op == V_OR:
        return left == 1 or value(S, G, T, R, b) == 1
    if op == V_CHOICE:
        return value(S, G, T, R, b if left == 1 else T[node + N_C])
    if op == V_ELSE:
        return left if left != NONE else value(S, G, T, R, b)
    right = value(S, G, T, R, b)
    if op == V_EQUAL:
        return left == right
    if left == NONE or right == NONE:  # Lua cannot count with nil
        stop(R, LEFT_SCRIPT)
        return NONE
    if op == V_LESS:
        return left < right
    if op == V_AT_MOST:
        return left <= right
    if op == V_ADD:
        return left + right
    if op == V_SUBTRACT:
        return left - right
    if op == V_MULTIPLY:
        return left * right
    stop(R, LEFT_SCRIPT)
    return NONE


def about_event(S, T, R, op):
    r = R[0]
    e = r + E_EVENT
    what = R[e + EV_WHAT]
    if op == V_SEAT:
        return R[r + E_SEAT]
    if op == V_EVENT:
        return 1 if what else NONE
    if op == V_PARTY:
        return R[e + EV_FLAGS] & AS_PARTY != 0
    if not what:
        return NONE
    if op == V_EVENT_PLAYER:
        return R[e + EV_PLAYER]
    if op == V_EVENT_SOURCE:
        has_none = what == EVENT_ATTACK_PHASE or what == EVENT_MAIN_1
        if has_none or what == EVENT_DAMAGED or what == EVENT_SUMMON:
            return NONE
        return R[e + EV_UID]
    if what != EVENT_LEAVES and (op != V_EVENT_TITLE or what != EVENT_SUMMON):
        if op != V_EVENT_ZONE and op != V_EVENT_TITLE:
            stop(R, LEFT_SCRIPT)  # such an event has no such field
        return NONE
    if op == V_EVENT_ZONE:
        return R[e + EV_ZONE]
    if op == V_EVENT_TITLE:
        return T[(R[e + EV_CARD] & PRINTING) * Q_SIZE + Q_TITLE]
    if op == V_EVENT_BROKEN:
        return R[e + EV_FLAGS] & BROKEN != 0
    if op == V_WAS_BACKUP:
        return R[e + EV_FLAGS] & WAS_BACKUP != 0
    return R[e + EV_FLAGS] & WAS_FORWARD != 0


def ask_about(S, G, T, R, op, a, b):
    """What a permanent is like, and choices."""
    r = R[0]
    if op == V_CHOOSE:
        return choose(S, G, T, R, a)
    if op == V_CHOOSE_SOME:
        at = choose_some(S, G, T, R, a)
        if b:
            return at
        return R[r + R_LISTS + at + 1] if R[r + R_LISTS + at] else NONE
    uid = value(S, G, T, R, a)
    if uid == NONE:  # an error in Lua
        stop(R, LEFT_SCRIPT)
        return NONE
    f = find(S, uid)
    if op == V_ON_FIELD:
        return f != 0
    if op == V_SAME:
        return value(S, G, T, R, b) == uid
    if not f:
        f = last_known(S, uid)
        if not f or op == V_POWER or op == V_HAS_ELEMENT or op == V_DAMAGED:
            stop(R, LEFT_LIMIT)
            return NONE
    q = (S[f + F_CARD] & PRINTING) * Q_SIZE
    if op == V_POWER:
        board = field_has(S, T, S_PLAYERS, Q_FLAGS)
        board |= field_has(S, T, S_PLAYERS + P_SIZE, Q_FLAGS)
        return power_of(S, T, f, board)
    if op == V_COST:
        return T[q + Q_PRICE]
    if op == V_IS_ACTIVE:
        return S[f + F_FLAGS] & DULL == 0
    if op == V_IS_DULL:
        return S[f + F_FLAGS] & DULL != 0
    if op == V_IS_FORWARD:
        return is_forward(S, T, f)
    if op == V_HAS_NAME:
        return has_name(T, q, value(S, G, T, R, b))
    if op == V_HAS_ELEMENT:
        return elements_of(S, T, f) & value(S, G, T, R, b) != 0
    if op == V_DAMAGED:
        return S[f + F_DAMAGE]
    stop(R, LEFT_SCRIPT)
    return NONE


def act_on(S, G, T, R, op, a, b):
    """Everything that changes the game."""
    r = R[0]
    seat, uid = R[r + E_SEAT], R[r + E_UID]
    p, o = S_PLAYERS + seat * P_SIZE, S_PLAYERS + (1 - seat) * P_SIZE
    if op == V_MAY:
        return accepts(S, G, T, R)
    if op == V_SEARCH:
        return search(S, T, R, a)
    if op == V_RETURN_CARD:
        return return_card(S, T, seat, a)
    if op == V_ACTIVATE_BACKUPS:
        for i in range(S[p + P_NFIELD + BACKUP]):
            f = p + P_FIELD + ZONE + i * F_SIZE
            S[f + F_FLAGS] &= ~DULL
            tell(S, SAYS_ACTIVATES, R[r + E_CARD], S[f + F_CARD], 0, 0)
        return NONE
    if op == V_MAY_DISCARD or op == V_DISCARD:
        if S[p + P_NHAND] == 0 or op == V_MAY_DISCARD and R[r + R_MODE] != LIVE:
            return 0
        discard_one(S, G, T, R, seat, SAYS_FROM_HAND)
        return 1
    target = value(S, G, T, R, a)
    if op == V_ONCE:
        if uid == NONE:
            return 1
        return change(S, T, R, op, uid, target)
    x = value(S, G, T, R, b) if b else 0
    if R[r + R_STATUS] != RUNS:
        return NONE
    if target == NONE or x == NONE:  # an error in Lua
        stop(R, LEFT_SCRIPT)
        return NONE
    if op == V_DRAW:
        draw(S, seat, target)
        return NONE
    if op == V_SWEEP:
        for i in range(S[o + P_NFIELD + FORWARD]):
            if R[r + R_STATUS] == RUNS:
                deal(S, T, R, o + P_FIELD + i * F_SIZE, target)
        return NONE
    if op == V_DISCARD_FROM:
        count, whose = 0, target
        for side in range(2):
            # Each player: the turn player first
            other = S[S_TURN_PLAYER] if side == 0 else 1 - S[S_TURN_PLAYER]
            if whose and (whose == 1) != (other == seat):
                continue
            for _ in range(x):
                if S[S_PLAYERS + other * P_SIZE + P_NHAND] == 0:
                    break
                discard_one(S, G, T, R, other, SAYS_DISCARDS)
                if R[r + R_STATUS] != RUNS:
                    return NONE
                count += 1
        return count
    return change(S, T, R, op, target, x)
