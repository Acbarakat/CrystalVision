"""Damage to Forwards and players on a block, as in ``core.py``.

Whoever deals damage first names the dealers (:func:`by_one`, :func:`by_attackers`).
Field abilities that change damage are rows of the printing table, as in ``board.py``.
"""

# ruff: noqa: F405
from .board import *  # noqa: F403
from .core import *  # noqa: F403
from .layout import *  # noqa: F403


# ----------------------------------------------------------------------
# Dealers
# ----------------------------------------------------------------------
def by_one(S, uid, card):
    """One permanent deals the next damage, or nobody (``NONE``: a Summon)."""
    S[S_NDEALERS] = uid != NONE
    S[S_DEALERS], S[S_DEALERS + 1] = uid, card & CARD


def by_attackers(S, who):
    """The attacking Forwards on the field deal it. Returns how many there are."""
    n = attackers(S, who)
    for i in range(n):
        S[S_DEALERS + 2 * i] = who[i]
        S[S_DEALERS + 2 * i + 1] = S[find(S, who[i]) + F_CARD] & CARD
    S[S_NDEALERS] = n
    return n


def working(S, i):
    """Where dealer ``i`` is, or 0 if it has left or lost its abilities."""
    f = find(S, S[S_DEALERS + 2 * i])
    return f if f and S[f + F_SUPPRESSED] != S[S_TURN] else 0


def dealt_none(S, T, whom):
    """Whether a dealer's damage to ``whom`` (``TO_``) becomes 0."""
    for i in range(S[S_NDEALERS]):
        f = working(S, i)
        d = T[(S[f + F_CARD] & PRINTING) * Q_SIZE + Q_DAMAGE] if f else 0
        while d:
            if T[d + D_WHAT] == DEALS_NONE and T[d + D_WHOSE] & whom:
                if not T[d + D_DULL] or S[f + F_FLAGS] & DULL:
                    return True
            d = T[d + D_NEXT]
    return False


# ----------------------------------------------------------------------
# Damage to a Forward
# ----------------------------------------------------------------------
def add_step(S, what, x):
    """One more thing that changes the damage, once."""
    n = S[S_NSTEPS]
    for i in range(n):  # several cards say the same about the power
        if what == TAKES_NO_LITTLE and S[S_STEPS + 2 * i] == what:
            return
    if n >= STEPS_MAX:
        S[S_OVERFLOW] = 1
        return
    S[S_STEPS + 2 * n], S[S_STEPS + 2 * n + 1] = what, x
    S[S_NSTEPS] = n + 1


def least(S, used, amount):
    """The damage after all other steps, in the order that leaves the least."""
    best = NONE
    for i in range(S[S_NSTEPS]):
        if used >> i & 1:
            continue
        what, x = S[S_STEPS + 2 * i], S[S_STEPS + 2 * i + 1]
        if what == TAKES_NO_LITTLE:
            after = 0 if amount < x else amount
        elif what == TAKES_HALF:
            after = (amount + 1999) // 2000 * 1000
        elif what == DEALS_TIMES:
            after = amount * x
        else:
            after = amount + x if amount + x > 0 else 0
        after = least(S, used | 1 << i, after)
        if best == NONE or after < best:
            best = after
    return amount if best == NONE else best


def dealt_by(S, T, kinds):
    """Whether a dealer is, or was when it left, one of ``kinds`` (bits)."""
    for i in range(S[S_NDEALERS]):
        f = find(S, S[S_DEALERS + 2 * i])
        q = (S[S_DEALERS + 2 * i + 1] & PRINTING) * Q_SIZE
        if kinds >> (zone_of(f) if f else T[q + Q_KIND]) & 1:
            return True
    return False


def in_party(S, uid):
    for i in range(S[S_NPARTY]):
        if S[S_PARTY + i] == uid:
            return True
    return False


def shielded(S, T, uid):
    """Whether another member of its party keeps damage from a Forward: 1 or 0, or a
    ``LEFT_...`` code. It still does when it has left (1-165C)."""
    if not in_party(S, uid):
        return 0
    for i in range(S[S_NPARTY]):
        other = S[S_PARTY + i]
        if other == uid:
            continue
        f = find(S, other)
        if not f:
            f = last_known(S, other)
        if not f:
            return LEFT_DAMAGE_RULE
        d = T[(S[f + F_CARD] & PRINTING) * Q_SIZE + Q_DAMAGE]
        while d:
            if T[d + D_WHAT] == SHIELDS_PARTY:
                return 1
            d = T[d + D_NEXT]
    return 0


def is_about(S, T, d, f, source):
    """Whether the row ``d`` of the permanent at ``source`` is about damage to the one
    at ``f``."""
    whose = T[d + D_WHOSE]
    if whose == OF_ITSELF and f != source:
        return False
    if whose == OF_PARTY and f != source:
        if not in_party(S, S[f + F_UID]) or not in_party(S, S[source + F_UID]):
            return False
    if whose == OF_FORWARDS or whose == OF_OTHERS:
        if zone_of(f) != FORWARD or whose == OF_OTHERS and f == source:
            return False
    q = (S[f + F_CARD] & PRINTING) * Q_SIZE
    if T[d + D_JOB] and not has_job(S, T, f, q, T[d + D_JOB]):
        return False
    if T[d + D_NAME] != NONE and not has_name(T, q, T[d + D_NAME]):
        return False
    return not T[d + D_DULL] or S[f + F_FLAGS] & DULL != 0


def from_field(S, T, f, kind):
    """Add what the field abilities of both players change about damage to the
    permanent at ``f``. Returns whether it becomes 0."""
    for side in range(2):
        p, own = S_PLAYERS + side * P_SIZE, side == side_of(f)
        whose_turn = 1 if side == S[S_TURN_PLAYER] else 2
        for z in range(3):
            for i in range(S[p + P_NFIELD + z]):
                source = p + P_FIELD + z * ZONE + i * F_SIZE
                d = T[(S[source + F_CARD] & PRINTING) * Q_SIZE + Q_DAMAGE]
                if S[source + F_SUPPRESSED] == S[S_TURN]:
                    continue
                while d:
                    what = T[d + D_WHAT]
                    if what < CHANGES and not own or what > CHANGES:
                        pass
                    elif what == CHANGES and not is_forward(S, T, f):
                        pass
                    elif T[d + D_TURN] and T[d + D_TURN] != whose_turn:
                        pass
                    elif not T[d + D_KINDS] >> kind & 1:
                        pass
                    elif T[d + D_DEALERS] and not dealt_by(S, T, T[d + D_DEALERS]):
                        pass
                    elif is_about(S, T, d, f, source):
                        if what == TAKES_NONE:
                            return True
                        add_step(S, what, T[d + D_AMOUNT])
                    d = T[d + D_NEXT]
    return False


def multiplied(S, T, f):
    """What the dealers multiply damage to a Forward with."""
    factor = 1
    cost = T[(S[f + F_CARD] & PRINTING) * Q_SIZE + Q_PRICE]
    for i in range(S[S_NDEALERS] if is_forward(S, T, f) else 0):
        g = working(S, i)
        d = T[(S[g + F_CARD] & PRINTING) * Q_SIZE + Q_DAMAGE] if g else 0
        while d:
            if T[d + D_WHAT] == DEALS_TIMES and cost >= T[d + D_COST]:
                factor *= T[d + D_AMOUNT]
            d = T[d + D_NEXT]
    return factor


def becomes(S, T, f, amount, kind):
    """How much of ``amount`` the permanent at ``f`` takes, or a ``LEFT_...`` code
    (``Game.deal_damage``). ``kind``: ``BY_...``, ``BY_NOTHING`` in a battle."""
    if amount <= 0:
        return 0
    if S[S_TURN_EFFECTS]:
        return LEFT_EFFECTS
    rare = S[f + F_FLAGS]
    for i in range(S[S_NDEALERS]):
        g = find(S, S[S_DEALERS + 2 * i])
        if g:
            rare |= S[g + F_FLAGS]
    if rare & RARE:
        return LEFT_RARE
    if S[f + F_SHIELD] == S[S_TURN]:
        S[f + F_SHIELD] = NONE
        return 0
    safe = shielded(S, T, S[f + F_UID])
    if safe:
        return safe if safe < 0 else 0
    board = field_has(S, T, S_PLAYERS, Q_FLAGS)
    board |= field_has(S, T, S_PLAYERS + P_SIZE, Q_FLAGS)
    if not board & DAMAGE_RULE:
        return amount
    S[S_NSTEPS] = 0
    if from_field(S, T, f, kind) or dealt_none(S, T, TO_FORWARD):
        return 0
    for i in range(S[S_NSTEPS]):
        if S[S_STEPS + 2 * i] == TAKES_NO_LITTLE:
            S[S_STEPS + 2 * i + 1] = power_of(S, T, f, board)
    factor = multiplied(S, T, f)
    if factor != 1:
        add_step(S, DEALS_TIMES, factor)
    return least(S, 0, amount)


def hurt(S, T, f, amount):
    """The permanent at ``f`` takes so much damage."""
    S[f + F_DAMAGE] += amount
    if amount == 0 or not is_forward(S, T, f):
        return
    for i in range(S[S_NDEALERS]):
        k = S[S_NDEALT]
        if k >= DEALT_MAX:
            S[S_OVERFLOW] = 1
            return
        S[S_DEALT + 2 * k] = S[f + F_UID]
        S[S_DEALT + 2 * k + 1] = S[S_DEALERS + 2 * i]
        S[S_NDEALT] = k + 1


# ----------------------------------------------------------------------
# Damage to a player
# ----------------------------------------------------------------------
def silenced(S, T, card):
    """Whether a dealer's ability keeps an EX Burst from happening."""
    cost = T[(card & PRINTING) * Q_SIZE + Q_PRICE]
    for i in range(S[S_NDEALERS]):
        uid = S[S_DEALERS + 2 * i]
        f = find(S, uid)
        if not f:
            f = last_known(S, uid)
        if f and S[f + F_SUPPRESSED] == S[S_TURN]:
            continue
        d = T[(S[S_DEALERS + 2 * i + 1] & PRINTING) * Q_SIZE + Q_DAMAGE]
        while d:
            if T[d + D_WHAT] == NO_BURST and cost <= T[d + D_COST]:
                return True
            d = T[d + D_NEXT]
    return False


def lose_card(S, T, seat):
    """One point of damage: the top card of the deck. Returns whether its EX Burst
    can happen, or ``NONE`` if there is no card."""
    p = S_PLAYERS + seat * P_SIZE
    if S[p + P_NDECK] == 0:
        return NONE
    card = take(S, p + P_NDECK, p + P_DECK, S[p + P_NDECK] - 1)
    put(S, p + P_NDAMAGE, p + P_DAMAGE, DAMAGE_MAX, card)
    if not T[(card & PRINTING) * Q_SIZE + Q_FLAGS] & EX_BURST:
        return 0
    if S[p + P_NDAMAGE] >= S[S_DAMAGE_LIMIT] and not S[S_EX_AT_LIMIT]:
        return 0
    return not silenced(S, T, card)
