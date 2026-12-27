"""What is on the board, and what field abilities make of it.

Power, keywords, Elements, Jobs and costs as they are now, and which permanents or
cards a description fits. Nothing here changes the block. ``core.py`` explains the
arrays and how these files are compiled.

The rules of a card that are always on are rows of the printing table
(``field_abilities.py``). A question (:func:`ask`) goes to the engine if such a rule,
or a permanent (``RARE``), is one that the block does not know.
"""

# ruff: noqa: F405
from .asking import ask as ask_engine
from .layout import *  # noqa: F403


def ask(S, what, a, b):
    """A question about the board. The engine only knows the real one."""
    if S[S_COPY]:
        S[S_OVERFLOW] = 1
        return 0
    return ask_engine(what, a, b)


# ----------------------------------------------------------------------
# Names and places
# ----------------------------------------------------------------------
def share_name(T, a, b):
    for i in range(T[a + Q_NNAMES]):
        for j in range(T[b + Q_NNAMES]):
            if T[a + Q_NAMES + i] == T[b + Q_NAMES + j]:
                return True
    return False


def has_name(T, q, name):
    for i in range(T[q + Q_NNAMES]):
        if T[q + Q_NAMES + i] == name:
            return True
    return False


def has_any(T, q, names):
    """Whether a printing has one of these names: how many, then each."""
    for i in range(1, T[names] + 1):
        if has_name(T, q, T[names + i]):
            return True
    return False


def side_of(f):
    """Whose permanent is at ``f``."""
    return (f - S_PLAYERS) // P_SIZE


def zone_of(f):
    return ((f - S_PLAYERS) % P_SIZE - P_FIELD) // ZONE


def find(S, uid):
    """Where the permanent is, or 0 when it is not on the field."""
    if uid == NONE:
        return 0
    for p in (S_PLAYERS, S_PLAYERS + P_SIZE):
        for z in range(3):
            for i in range(S[p + P_NFIELD + z]):
                f = p + P_FIELD + z * ZONE + i * F_SIZE
                if S[f + F_UID] == uid:
                    return f
    return 0


def field_has(S, T, p, what):
    """All flags (``Q_FLAGS``) or events (``Q_EVENTS``) of a player's field."""
    found = 0
    for z in range(3):
        for i in range(S[p + P_NFIELD + z]):
            f = p + P_FIELD + z * ZONE + i * F_SIZE
            found |= T[(S[f + F_CARD] & PRINTING) * Q_SIZE + what]
    return found


def field_flags(S, p):
    """All flags of a player's permanents themselves."""
    found = 0
    for z in range(3):
        for i in range(S[p + P_NFIELD + z]):
            found |= S[p + P_FIELD + z * ZONE + i * F_SIZE + F_FLAGS]
    return found


def has_working(S, T, p, flag):
    """Whether a permanent of the player has a flag, and its abilities."""
    for z in range(3):
        for i in range(S[p + P_NFIELD + z]):
            f = p + P_FIELD + z * ZONE + i * F_SIZE
            if T[(S[f + F_CARD] & PRINTING) * Q_SIZE + Q_FLAGS] & flag:
                if S[f + F_SUPPRESSED] != S[S_TURN]:
                    return True
    return False


def is_forward(S, T, f):
    if S[f + F_FLAGS] & TEMPORARY_FORWARD:
        return True
    return T[(S[f + F_CARD] & PRINTING) * Q_SIZE + Q_KIND] == FORWARD


# ----------------------------------------------------------------------
# Which permanents or cards a description fits
# ----------------------------------------------------------------------
def elements_of(S, T, f):
    """The Elements of a permanent now, as bits."""
    if S[f + F_FLAGS] & RARE:
        return ask(S, ASK_ELEMENTS, f, 0)
    q = (S[f + F_CARD] & PRINTING) * Q_SIZE
    if S[f + F_SUPPRESSED] == S[S_TURN]:
        return T[q + Q_PRINTED]
    has = T[q + Q_ELEMENTS]
    return has if has else ask(S, ASK_ELEMENTS, f, 0)  # 1-103C has no own


def has_job(S, T, f, q, jobs):
    """Whether a permanent has one of these Jobs: how many, then each."""
    if S[f + F_FLAGS] & (RARE | MINOR) or T[q + Q_MORE] & JOB_RULE:
        return ask(S, ASK_JOB, f, jobs)
    if T[q + Q_MORE] & ALL_JOBS and S[f + F_SUPPRESSED] != S[S_TURN]:
        return True
    return printed_job(T, q, jobs)


def printed_job(T, q, jobs):
    for i in range(1, T[jobs] + 1):
        if T[q + Q_JOB] == T[jobs + i]:
            return True
    return False


def card_fits(T, q, spec):
    """The part of a description that only depends on the printing at ``q``."""
    cost = T[q + Q_PRICE]
    if T[spec + SP_MIN] != NONE and cost < T[spec + SP_MIN]:
        return False
    if T[spec + SP_MAX] != NONE and cost > T[spec + SP_MAX]:
        return False
    if T[spec + SP_COSTS] and not T[spec + SP_COSTS] >> cost & 1:
        return False
    if T[spec + SP_NAMES] and not has_any(T, q, T[spec + SP_NAMES]):
        return False
    if T[spec + SP_NOT_NAMES] and has_any(T, q, T[spec + SP_NOT_NAMES]):
        return False
    if T[spec + SP_CATEGORIES] or T[spec + SP_CATEGORIES_2]:
        shared = T[q + Q_CATEGORIES] & T[spec + SP_CATEGORIES]
        if not shared | T[q + Q_CATEGORIES + 1] & T[spec + SP_CATEGORIES_2]:
            return False
    return True


def matches(S, T, f, spec, me):
    """``permanent_matches``: whether the permanent at ``f`` is one that ``spec``
    describes, for an effect of the permanent ``me``."""
    if not T[spec + SP_ZONES] >> zone_of(f) & 1:
        return False
    q, uid = (S[f + F_CARD] & PRINTING) * Q_SIZE, S[f + F_UID]
    if T[spec + SP_NOT_SELF] and uid == me:
        return False
    if T[spec + SP_ELEMENTS] or T[spec + SP_NOT_ELEMENTS]:
        has = elements_of(S, T, f)
        if T[spec + SP_ELEMENTS] and not has & T[spec + SP_ELEMENTS]:
            return False
        if has & T[spec + SP_NOT_ELEMENTS]:
            return False
    if not card_fits(T, q, spec):
        return False
    wanted = T[spec + SP_DULL]
    if wanted != NONE and (S[f + F_FLAGS] & DULL != 0) != wanted:
        return False
    wanted = T[spec + SP_DAMAGED]
    if wanted != NONE and (S[f + F_DAMAGE] > 0) != wanted:
        return False
    wanted = T[spec + SP_ATTACKING]
    if wanted != NONE:
        attacks_now = uid == S[S_ATTACKER]
        for i in range(S[S_NPARTY]):
            attacks_now |= S[S_PARTY + i] == uid
        if attacks_now != wanted:
            return False
    wanted = T[spec + SP_BLOCKING]
    if wanted != NONE and (uid == S[S_BLOCKER]) != wanted:
        return False
    if T[spec + SP_JOBS] and not has_job(S, T, f, q, T[spec + SP_JOBS]):
        return False
    other = T[spec + SP_ANY]
    if other:
        while other and not matches(S, T, f, other, me):
            other = T[other + SP_NEXT]
        return other != 0
    return True


def card_matches(T, q, spec):
    """``card_matches``: whether a card that is not on the field is one that ``spec``
    describes."""
    if not T[spec + SP_ZONES] >> T[q + Q_KIND] & 1 or not card_fits(T, q, spec):
        return False
    has = T[q + Q_PRINTED]
    if T[spec + SP_ELEMENTS] and not has & T[spec + SP_ELEMENTS]:
        return False
    if has & T[spec + SP_NOT_ELEMENTS]:
        return False
    if T[spec + SP_JOBS] and not printed_job(T, q, T[spec + SP_JOBS]):
        return False
    other = T[spec + SP_ANY]
    if other:
        while other and not card_matches(T, q, other):
            other = T[other + SP_NEXT]
        return other != 0
    return True


# ----------------------------------------------------------------------
# Conditions
# ----------------------------------------------------------------------
def controls(S, T, p, names):
    """Whether a permanent of the player at ``p`` has one of these names."""
    for z in range(3):
        for i in range(S[p + P_NFIELD + z]):
            f = p + P_FIELD + z * ZONE + i * F_SIZE
            if has_any(T, (S[f + F_CARD] & PRINTING) * Q_SIZE, names):
                return True
    return False


def count_cards(S, T, count, cards, spec):
    """How many of these cards ``spec`` describes."""
    found = 0
    for i in range(S[count]):
        found += card_matches(T, (S[cards + i] & PRINTING) * Q_SIZE, spec)
    return found


def counted(S, T, p, me, how, spec):
    """How much there is of what ``spec`` describes and ``how`` (``COUNTS_``) counts,
    for the player at ``p`` and the permanent ``me``."""
    found = elements = 0
    for side in range(2):
        if T[spec + SP_SCOPE] and T[spec + SP_SCOPE] != side + 1:
            continue
        o = p if side == 0 else S_PLAYERS + (1 - side_of(p)) * P_SIZE
        if how == COUNTS_DAMAGE:
            found += S[o + P_NDAMAGE]
        elif how == COUNTS_HAND:
            found += count_cards(S, T, o + P_NHAND, o + P_HAND, spec)
        elif how == COUNTS_BREAK:
            found += count_cards(S, T, o + P_NBREAK, o + P_BREAK, spec)
        elif how == COUNTS_REMOVED:
            found += count_cards(S, T, o + P_NREMOVED, o + P_REMOVED, spec)
        else:
            for z in range(3):
                if not T[spec + SP_ZONES] >> z & 1:
                    continue
                for i in range(S[o + P_NFIELD + z]):
                    f = o + P_FIELD + z * ZONE + i * F_SIZE
                    fits = matches(S, T, f, spec, me)
                    found += fits != (how == COUNTS_OTHERS)
                    if fits and how == COUNTS_ELEMENTS:
                        elements |= elements_of(S, T, f)
    if how == COUNTS_ELEMENTS:
        found = 0
        for i in range(8):
            found += elements >> i & 1
    return found


def meets(S, T, p, me, c):
    """Whether all conditions from ``c`` on hold (``condition_met``)."""
    while c:
        turn = T[c + C_TURN]
        if turn and (turn == 1) != (side_of(p) == S[S_TURN_PLAYER]):
            return False
        if T[c + C_NAMES] and not controls(S, T, p, T[c + C_NAMES]):
            return False
        if S[p + P_NDAMAGE] < T[c + C_DAMAGE]:
            return False
        if T[c + C_COUNTS]:
            found = counted(S, T, p, me, T[c + C_COUNTS], T[c + C_SPEC])
            if found < T[c + C_MIN] or found > T[c + C_MAX]:
                return False
        c = T[c + C_NEXT]
    return True


# ----------------------------------------------------------------------
# Power and keywords
# ----------------------------------------------------------------------
def gets(S, T, f, g, source, p):
    """Whether what the row ``g`` of the permanent at ``source`` gives goes to the one
    at ``f``, both of the player at ``p``."""
    me = S[source + F_UID]
    if T[g + G_TO]:
        if T[g + G_FORWARDS] and not is_forward(S, T, f):
            return False
        if not matches(S, T, f, T[g + G_TO], me):
            return False
    elif f != source:
        return False
    return meets(S, T, p, me, T[g + G_IF])


def own_power(S, T, f):
    """Power without what field abilities add."""
    power = S[f + F_OVERRIDE]
    if power == NONE:
        power = T[(S[f + F_CARD] & PRINTING) * Q_SIZE + Q_POWER]
    return power + S[f + F_BONUS]


def power_of(S, T, f, board):
    """Power now; ``board``: the flags of all printings on the field."""
    if S[f + F_FLAGS] & RARE:
        return ask(S, ASK_POWER, f, 0)
    power = own_power(S, T, f)
    if not board & POWER_GRANTS or zone_of(f) != FORWARD:
        return power
    p = S_PLAYERS + side_of(f) * P_SIZE
    for z in range(3):
        for i in range(S[p + P_NFIELD + z]):
            source = p + P_FIELD + z * ZONE + i * F_SIZE
            g = T[(S[source + F_CARD] & PRINTING) * Q_SIZE + Q_POWERS]
            if S[source + F_SUPPRESSED] == S[S_TURN]:
                continue
            if g == NONE:
                return ask(S, ASK_POWER, f, 0)
            while g:
                if gets(S, T, f, g, source, p):
                    times, spec = 1, T[g + G_SPEC]
                    if T[g + G_EACH]:
                        me = S[source + F_UID]
                        times = counted(S, T, p, me, T[g + G_EACH], spec)
                    power += T[g + G_WHAT] * times
                g = T[g + G_NEXT]
    return power


def has_keyword(S, T, f, keyword, board):
    """1 or 0; ``board`` as above."""
    if S[f + F_SUPPRESSED] == S[S_TURN] or S[f + F_LOST] & keyword:
        return 0
    if S[f + F_FLAGS] & RARE or board & KEYWORD_RULE:
        return ask(S, ASK_KEYWORD, f, keyword)
    q = (S[f + F_CARD] & PRINTING) * Q_SIZE
    if (S[f + F_KEYWORDS] | T[q + Q_FLAGS]) & keyword:
        return 1
    p = S_PLAYERS + side_of(f) * P_SIZE
    g = T[q + Q_KEYWORDS]
    if g == NONE:
        return ask(S, ASK_KEYWORD, f, keyword)
    while g:
        if T[g + G_WHAT] & keyword and gets(S, T, f, g, f, p):
            if T[g + G_POWER] == NONE or power_of(S, T, f, board) >= T[g + G_POWER]:
                return 1
        g = T[g + G_NEXT]
    if not board & KEYWORD_GRANTS:
        return 0
    for z in range(3):
        for i in range(S[p + P_NFIELD + z]):
            source = p + P_FIELD + z * ZONE + i * F_SIZE
            g = T[(S[source + F_CARD] & PRINTING) * Q_SIZE + Q_GRANTS]
            if S[source + F_SUPPRESSED] == S[S_TURN]:
                continue
            if g == NONE:
                return ask(S, ASK_KEYWORD, f, keyword)
            while g:
                if T[g + G_WHAT] & keyword and gets(S, T, f, g, source, p):
                    return 1
                g = T[g + G_NEXT]
    return 0


# ----------------------------------------------------------------------
# Protection
# ----------------------------------------------------------------------
def protected(S, T, f, what, by, seat):
    """Whether field abilities keep a Summon or ability of ``seat`` from doing
    ``what`` (``NOT_``) to the permanent at ``f`` (``Game.is_protected_from``). ``by``:
    ``FROM_SUMMON``, ``FROM_BACKUP`` for one of a Backup, else ``FROM_ABILITY``."""
    holder = side_of(f)
    p = S_PLAYERS + holder * P_SIZE
    for z in range(3):
        for i in range(S[p + P_NFIELD + z]):
            source = p + P_FIELD + z * ZONE + i * F_SIZE
            u = T[(S[source + F_CARD] & PRINTING) * Q_SIZE + Q_PROTECTS]
            if S[source + F_SUPPRESSED] == S[S_TURN]:
                continue
            while u:
                if T[u + U_WHAT] == what and (seat != holder or not T[u + U_OPPONENT]):
                    if covers(S, T, u, f, source, by):
                        return True
                u = T[u + U_NEXT]
    return False


def covers(S, T, u, f, source, by):
    """Whether the row ``u`` of the permanent at ``source`` is about the one at ``f``
    now, and about what does something to it."""
    if T[u + U_ITSELF] and f != source:
        return False
    if T[u + U_NAME] != NONE and not has_name(
        T, (S[f + F_CARD] & PRINTING) * Q_SIZE, T[u + U_NAME]
    ):
        return False
    if not T[u + U_ZONES] >> zone_of(f) & 1:
        return False
    if T[u + U_FROM] == FROM_SUMMON and by != FROM_SUMMON:
        return False
    if T[u + U_FROM] == FROM_ABILITY and by == FROM_SUMMON:
        return False
    if T[u + U_FROM] == FROM_BACKUP and by != FROM_BACKUP:
        return False
    if T[u + U_DULL] != NONE and T[u + U_DULL] != (S[f + F_FLAGS] & DULL != 0):
        return False
    p, turn = S_PLAYERS + side_of(f) * P_SIZE, T[u + U_TURN]
    if turn and (turn == 1) != (side_of(f) == S[S_TURN_PLAYER]):
        return False
    return not T[u + U_NAMES] or controls(S, T, p, T[u + U_NAMES])


# ----------------------------------------------------------------------
# Costs
# ----------------------------------------------------------------------
def less(total, amount, floor):
    """A cost after a reduction, which never raises it to its ``floor``."""
    if floor > total:
        floor = total
    return total - amount if total - amount > floor else floor


def titles(S, T, p, job):
    """How many cards of different names with this Job a Break Zone has."""
    found = 0
    for i in range(S[p + P_NBREAK]):
        q = (S[p + P_BREAK + i] & PRINTING) * Q_SIZE
        new = T[q + Q_JOB] == job
        for k in range(i if new else 0):
            other = (S[p + P_BREAK + k] & PRINTING) * Q_SIZE
            if T[other + Q_JOB] == job and T[other + Q_TITLE] == T[q + Q_TITLE]:
                new = 0
        found += new
    return found


def of_category(S, T, p, k):
    """How many Forwards have the category of the row ``k``."""
    found = 0
    for i in range(S[p + P_NFIELD + FORWARD]):
        q = (S[p + P_FIELD + i * F_SIZE + F_CARD] & PRINTING) * Q_SIZE
        has = T[q + Q_CATEGORIES] & T[k + K_CATEGORIES]
        found += (has | T[q + Q_CATEGORIES + 1] & T[k + K_CATEGORIES_2]) != 0
    return found


def changed(S, T, p, q, total, what):
    """A cost after the rules of one kind (``COSTS_``) on the field."""
    for side in range(2 if what == COSTS_SUMMON_MORE else 1):
        o = p if side == 0 else S_PLAYERS + (1 - side_of(p)) * P_SIZE
        for z in range(3):
            for i in range(S[o + P_NFIELD + z]):
                f = o + P_FIELD + z * ZONE + i * F_SIZE
                k = T[(S[f + F_CARD] & PRINTING) * Q_SIZE + Q_COSTS]
                # A reduction for Summons goes on without abilities.
                if S[f + F_SUPPRESSED] == S[S_TURN] and what != COSTS_SUMMON:
                    continue
                while k:
                    if T[k + K_WHAT] == what and lowers(T, q, k, side):
                        if what == COSTS_SUMMON_MORE:
                            total += T[k + K_AMOUNT]
                        else:
                            total = less(total, T[k + K_AMOUNT], T[k + K_FLOOR])
                    k = T[k + K_NEXT]
    return total


def lowers(T, q, k, side):
    """Whether the row ``k`` is about cards such as ``q``, on this ``side``."""
    if T[k + K_SIDE] and T[k + K_SIDE] != side + 1:
        return False
    if not T[k + K_KINDS] >> T[q + Q_KIND] & 1:
        return False
    if T[k + K_NAMES] and not has_any(T, q, T[k + K_NAMES]):
        return False
    if T[k + K_JOB] != NONE and T[q + Q_JOB] != T[k + K_JOB]:
        return False
    return not T[k + K_ELEMENTS] or T[q + Q_PRINTED] & T[k + K_ELEMENTS] != 0


def cost_of(S, T, p, index):
    """What the card at ``index`` in hand costs now: the CP, 256 times the Element and
    4096 times how much of it. ``ODD_COST`` if it is not that simple; it says then
    whether the player can pay it."""
    q = (S[p + P_HAND + index] & PRINTING) * Q_SIZE
    total, element, count = T[q + Q_COST], T[q + Q_NEED], T[q + Q_COUNT]
    k, only = T[q + Q_OWN_COST], NONE
    if T[q + Q_FLAGS] & ODD_NEED or k == NONE:
        return ask(S, ASK_COST, p, index)
    while k:
        what, amount = T[k + K_WHAT], T[k + K_AMOUNT]
        if what == COSTS_ONLY:
            only = T[k + K_ELEMENTS]
        elif what == COSTS_SET:
            if amount < total and meets(S, T, p, NONE, T[k + K_IF]):
                total = amount
        elif meets(S, T, p, NONE, T[k + K_IF]):
            if what == COSTS_LESS_DAMAGE:
                amount *= S[p + P_NDAMAGE]
            elif what == COSTS_LESS_BREAK:
                amount *= titles(S, T, p, T[k + K_JOB])
            elif what == COSTS_LESS_FIELD:
                amount *= of_category(S, T, p, k)
            total = less(total, amount, T[k + K_FLOOR])
        k = T[k + K_NEXT]
    if T[q + Q_KIND] == SUMMON:
        total = changed(S, T, p, q, total, COSTS_SUMMON_MORE)
        total = changed(S, T, p, q, total, COSTS_SUMMON)
    else:
        total = changed(S, T, p, q, total, COSTS_PLAY)
        total = changed(S, T, p, q, total, COSTS_CHARACTER)
    if only != NONE and total:
        element, count = only, total
    if count > total:
        return ask(S, ASK_COST, p, index)
    return total | element << 8 | count << 12
