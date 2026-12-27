"""What a player looks at to score its choices, as whole numbers.

``learning/features.py`` makes its features of them. The state comes first (``X_...``),
seen from the player's seat, then a record for each choice (``W_...``), in the order of
the environment's legal actions: all parties together are one choice there, and cards
beyond the hand limit are discarded one at a time.

The network sees more of the state: every card on the field, in its hand and on the
stack, and which cards the other public zones have (``Y_...`` and ``Z_...``, for
``learning/encoder.py``).
"""

# ruff: noqa: F405
from .board import field_has, find, has_keyword, is_forward, power_of
from .core import may_attack
from .layout import *  # noqa: F403


def strongest(S, T, p, board):
    """The power of the strongest active Forward of a player, 0 if there is none."""
    best = NONE
    for i in range(S[p + P_NFIELD + FORWARD]):
        f = p + P_FIELD + i * F_SIZE
        if not S[f + F_FLAGS] & DULL and is_forward(S, T, f):
            power = power_of(S, T, f, board)
            if power > best:
                best = power
    return 0 if best == NONE else best


def attack_possible(S, T, p, board):
    """Whether any Forward of the turn player could attack now."""
    for i in range(S[p + P_NFIELD + FORWARD]):
        f = p + P_FIELD + i * F_SIZE
        if is_forward(S, T, f) and may_attack(S, T, f, board):
            return True
    return False


def went_first(S, seat):
    """Seats take turns, starting with turn 1."""
    turn_player = S[S_TURN_PLAYER]
    return seat == (turn_player if S[S_TURN] % 2 == 1 else 1 - turn_player)


def describe_state(S, T, X, seat, sees):
    """The part about the state. ``sees``: 0 nothing of the opponent's hand, 1 what the
    seat has seen of it, 2 all."""
    p, o = S_PLAYERS + seat * P_SIZE, S_PLAYERS + (1 - seat) * P_SIZE
    X[X_DAMAGE_LIMIT] = S[S_DAMAGE_LIMIT]
    X[X_MY_DAMAGE], X[X_THEIR_DAMAGE] = S[p + P_NDAMAGE], S[o + P_NDAMAGE]
    X[X_FORWARDS] = S[p + P_NFIELD + FORWARD] - S[o + P_NFIELD + FORWARD]
    X[X_BACKUPS] = S[p + P_NFIELD + BACKUP] - S[o + P_NFIELD + BACKUP]
    X[X_HAND] = S[p + P_NHAND] - S[o + P_NHAND]
    X[X_WENT_FIRST] = went_first(S, seat)
    X[X_MY_TURN] = seat == S[S_TURN_PLAYER]
    X[X_MY_DECK], X[X_THEIR_DECK] = S[p + P_NDECK], S[o + P_NDECK]
    X[X_THEIR_HAND] = S[o + P_NHAND]
    known = summons = 0
    for i in range(S[o + P_NHAND] if sees else 0):
        card = S[o + P_HAND + i]
        if sees == 2 or card & SEEN << seat:
            known += 1
            summons += T[(card & PRINTING) * Q_SIZE + Q_KIND] == SUMMON
    X[X_KNOWN], X[X_SUMMONS] = known, summons
    X[X_NHAND] = S[p + P_NHAND]
    for i in range(S[p + P_NHAND]):
        X[X_CARDS + i] = S[p + P_HAND + i] & PRINTING


def describe_choices(S, T, X, seat, out, n, picked):
    """The part about the choices: the ``n`` legal actions in ``out``, or the cards in
    hand without those ``picked`` (bits) to be discarded. Returns False if only the
    engine can say."""
    p, o = S_PLAYERS + seat * P_SIZE, S_PLAYERS + (1 - seat) * P_SIZE
    w = X_SIZE
    if S[S_DISCARDING]:
        for i in range(S[p + P_NHAND]):
            if not picked >> i & 1:
                q = (S[p + P_HAND + i] & PRINTING) * Q_SIZE
                X[w + W_KIND], X[w + W_COST], X[w + W_INDEX] = (
                    DO_DISCARD,
                    T[q + Q_PRICE],
                    i,
                )
                w += W_SIZE
        X[X_NCHOICES] = (w - X_SIZE) // W_SIZE
        return True
    board = field_has(S, T, p, Q_FLAGS) | field_has(S, T, o, Q_FLAGS)
    theirs = NONE  # the power of their strongest Forward, once it matters
    i = 0
    while i < n:
        kind, chosen, power = out[i] & ~CARD, out[i] & CARD, NONE
        i += 1
        X[w + W_KIND], X[w + W_TYPE], X[w + W_COST] = kind, 0, 0
        if kind == DO_PLAY:
            q = (S[p + P_HAND + chosen] & PRINTING) * Q_SIZE
            X[w + W_TYPE], X[w + W_COST] = T[q + Q_KIND], T[q + Q_PRICE]
            X[w + W_INDEX] = chosen
            if T[q + Q_KIND] == FORWARD:
                power = T[q + Q_POWER]
        elif kind == DO_ATTACK:
            X[w + W_INDEX] = chosen
            power = power_of(S, T, p + P_FIELD + chosen * F_SIZE, board)
        elif kind == DO_PARTY:
            while i < n and out[i] & ~CARD == DO_PARTY:
                chosen |= out[i] & CARD
                i += 1
            power = 0
            for j in range(FIELD_MAX):
                if chosen >> j & 1:
                    X[w + W_TYPE] += 1
                    power += power_of(S, T, p + P_FIELD + j * F_SIZE, board)
        elif kind == DO_BLOCK:
            X[w + W_INDEX] = chosen
            attacker = find(S, S[S_ATTACKER])
            if not attacker:
                return False
            power = power_of(S, T, p + P_FIELD + chosen * F_SIZE, board)
            power -= power_of(S, T, attacker, board)
        elif kind == DO_ABILITY:
            X[w + W_INDEX] = chosen
        elif kind == DO_END_TURN:
            X[w + W_TYPE] = attack_possible(S, T, p, board)
        if power == NONE:
            power = 0
        elif kind != DO_BLOCK:
            if theirs == NONE:
                theirs = strongest(S, T, o, board)
            power -= theirs
        X[w + W_MARGIN] = power
        w += W_SIZE
    X[X_NCHOICES] = (w - X_SIZE) // W_SIZE
    return True


# ----------------------------------------------------------------------
# What the network sees
# ----------------------------------------------------------------------
def describe_permanent(S, T, X, w, f, board):
    turn, flags = S[S_TURN], S[f + F_FLAGS]
    printing, uid = S[f + F_CARD] & PRINTING, S[f + F_UID]
    X[w + Z_CARD], X[w + Z_PRICE] = printing, T[printing * Q_SIZE + Q_PRICE]
    X[w + Z_DULL], X[w + Z_FROZEN] = flags & DULL != 0, flags & FROZEN != 0
    X[w + Z_DAMAGE], X[w + Z_POWER] = S[f + F_DAMAGE], power_of(S, T, f, board)
    X[w + Z_MORE] = X[w + Z_POWER] - T[printing * Q_SIZE + Q_POWER]
    X[w + Z_ENTERED] = S[f + F_ENTERED] == turn
    X[w + Z_ATTACKED] = S[f + F_ATTACKED] == turn
    X[w + Z_FORWARD] = is_forward(S, T, f)
    if X[w + Z_FORWARD]:
        X[w + Z_HASTE] = has_keyword(S, T, f, HASTE, board)
        X[w + Z_BRAVE] = has_keyword(S, T, f, BRAVE, board)
        X[w + Z_FIRST_STRIKE] = has_keyword(S, T, f, FIRST_STRIKE, board)
    attacks = uid == S[S_ATTACKER]
    for i in range(S[S_NPARTY]):
        attacks |= S[S_PARTY + i] == uid
    X[w + Z_ATTACKING], X[w + Z_BLOCKING] = attacks, uid == S[S_BLOCKER]
    X[w + Z_TEMPORARY] = flags & TEMPORARY_FORWARD != 0
    X[w + Z_SKIPS] = flags & SKIPS_ACTIVATION != 0


def describe_zone(S, X, w, count, cards):
    """The printings of a zone. Returns where they end."""
    for i in range(S[count]):
        X[w + i] = S[cards + i] & PRINTING
    return w + S[count]


def describe_position(S, T, X, seat, picked):
    """What the network sees of the state, into ``X``, which is all 0. ``picked``: how
    many cards were chosen to be discarded so far. Returns False if only the engine can
    say."""
    p, o = S_PLAYERS + seat * P_SIZE, S_PLAYERS + (1 - seat) * P_SIZE
    for side in range(2):
        a = o if side else p
        X[Y_HANDS + side], X[Y_DECKS + side] = S[a + P_NHAND], S[a + P_NDECK]
        X[Y_DAMAGES + side], X[Y_BREAKS + side] = S[a + P_NDAMAGE], S[a + P_NBREAK]
        X[Y_FORWARDS + side] = S[a + P_NFIELD + FORWARD]
        X[Y_BACKUPS + side] = S[a + P_NFIELD + BACKUP]
        for i in range(S[a + P_NFIELD + BACKUP]):
            f = a + P_FIELD + BACKUP * ZONE + i * F_SIZE
            X[Y_ACTIVE + side] += S[f + F_FLAGS] & DULL == 0
    X[Y_TURN], X[Y_MY_TURN] = S[S_TURN], seat == S[S_TURN_PLAYER]
    X[Y_WENT_FIRST] = went_first(S, seat)
    X[Y_PHASES + S[S_PHASE]] = 1
    X[Y_NO_STEP if S[S_STEP] == NONE else Y_STEPS + S[S_STEP]] = 1
    X[Y_STACK], X[Y_DISCARDING] = S[S_NSTACK], S[S_DISCARDING] != 0
    X[Y_PICKED], X[Y_RESPONDS] = picked, S[S_PRIORITY] == seat
    if S[p + P_NHAND] > S[S_HAND_LIMIT]:
        X[Y_EXCESS] = S[p + P_NHAND] - S[S_HAND_LIMIT]
    X[Y_ONE] = 1

    w = Y_SIZE
    for i in range(S[p + P_NHAND]):
        X[w + Z_CARD] = S[p + P_HAND + i] & PRINTING
        w += Z_SIZE
    board = field_has(S, T, p, Q_FLAGS) | field_has(S, T, o, Q_FLAGS)
    for side in range(2):
        a = o if side else p
        for z in range(3):
            for i in range(S[a + P_NFIELD + z]):
                f = a + P_FIELD + z * ZONE + i * F_SIZE
                describe_permanent(S, T, X, w, f, board)
                X[w + Z_PLACE] = 1 + 3 * side + z
                w += Z_SIZE
    for i in range(S[S_NSTACK]):
        e = S_STACK + i * E_SIZE
        if S[e + E_KIND] == OPAQUE:
            return False
        X[w + Z_CARD] = S[e + E_CARD] & PRINTING
        X[w + Z_PLACE] = 7 if S[e + E_SEAT] == seat else 8
        X[w + Z_KINDS + S[e + E_KIND] - IS_SUMMON] = 1
        X[w + Z_SPECIAL] = S[e + E_SPECIAL] != 0
        X[w + Z_DEPTH] = S[S_NSTACK] - 1 - i
        w += Z_SIZE
    X[Y_NENTITIES] = (w - Y_SIZE) // Z_SIZE

    X[Y_POOLS] = S[p + P_NDECK]
    w = describe_zone(S, X, w, p + P_NDECK, p + P_DECK)
    for side in range(2):
        a = o if side else p
        X[Y_POOLS + 1 + side] = S[a + P_NBREAK]
        w = describe_zone(S, X, w, a + P_NBREAK, a + P_BREAK)
    for side in range(2):
        a = o if side else p
        X[Y_POOLS + 3 + side] = S[a + P_NDAMAGE]
        w = describe_zone(S, X, w, a + P_NDAMAGE, a + P_DAMAGE)
    for side in range(2):
        a = o if side else p
        X[Y_POOLS + 5 + side] = S[a + P_NREMOVED]
        w = describe_zone(S, X, w, a + P_NREMOVED, a + P_REMOVED)
    return True


def position_size(S, seat):
    """How many numbers :func:`describe_position` needs."""
    p, o = S_PLAYERS + seat * P_SIZE, S_PLAYERS + (1 - seat) * P_SIZE
    entities, cards = S[p + P_NHAND] + S[S_NSTACK], S[p + P_NDECK]
    for side in range(2):
        a = o if side else p
        for z in range(3):
            entities += S[a + P_NFIELD + z]
        cards += S[a + P_NBREAK] + S[a + P_NDAMAGE] + S[a + P_NREMOVED]
    return Y_SIZE + entities * Z_SIZE + cards
