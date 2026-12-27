"""What a player looks at to score its choices, as whole numbers.

``learning/features.py`` makes its features of them. The state comes first (``X_...``),
seen from the player's seat, then a record for each choice (``W_...``), in the order of
the environment's legal actions: all parties together are one choice there, and cards
beyond the hand limit are discarded one at a time.
"""

# ruff: noqa: F405
from .board import field_has, find, is_forward, power_of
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


def describe_state(S, T, X, seat, sees):
    """The part about the state. ``sees``: 0 nothing of the opponent's hand, 1 what the
    seat has seen of it, 2 all."""
    p, o = S_PLAYERS + seat * P_SIZE, S_PLAYERS + (1 - seat) * P_SIZE
    turn_player = S[S_TURN_PLAYER]
    X[X_DAMAGE_LIMIT] = S[S_DAMAGE_LIMIT]
    X[X_MY_DAMAGE], X[X_THEIR_DAMAGE] = S[p + P_NDAMAGE], S[o + P_NDAMAGE]
    X[X_FORWARDS] = S[p + P_NFIELD + FORWARD] - S[o + P_NFIELD + FORWARD]
    X[X_BACKUPS] = S[p + P_NFIELD + BACKUP] - S[o + P_NFIELD + BACKUP]
    X[X_HAND] = S[p + P_NHAND] - S[o + P_NHAND]
    # Seats take turns, starting with turn 1.
    X[X_WENT_FIRST] = seat == (turn_player if S[S_TURN] % 2 == 1 else 1 - turn_player)
    X[X_MY_TURN] = seat == turn_player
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
            power = power_of(S, T, p + P_FIELD + chosen * F_SIZE, board)
        elif kind == DO_PARTY:
            while i < n and out[i] & ~CARD == DO_PARTY:
                chosen |= out[i] & CARD
                i += 1
            power = 0
            for j in range(FIELD_MAX):
                if chosen >> j & 1:
                    power += power_of(S, T, p + P_FIELD + j * F_SIZE, board)
        elif kind == DO_BLOCK:
            attacker = find(S, S[S_ATTACKER])
            if not attacker:
                return False
            power = power_of(S, T, p + P_FIELD + chosen * F_SIZE, board)
            power -= power_of(S, T, attacker, board)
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
