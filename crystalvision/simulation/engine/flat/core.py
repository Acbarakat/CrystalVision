"""Rules of the game on a block of numbers.

``S`` is a block (``bridge.py``) and ``T`` the printing table
(``printings.py``); ``schema.py`` names their fields. ``out``, ``cp`` and ``who``
are room for a result: legal actions, CP sources and attackers.

This file is plain Python, and Cython compiles it as it is: ``declare.py`` makes
every parameter and variable a C ``int`` and the arrays C pointers. So it only
adds, compares and moves numbers, and never makes an object. C does not check
that a position is inside an array; the same games in Python do.

What only a card script or a rare rule knows is a question to the engine
(``asking.py``). What it has to do itself is answered with a ``LEFT_...`` code; the
block is then half changed, and the caller goes back to its copy.
"""

# ruff: noqa: F405
from .asking import ask
from .layout import *  # noqa: F403


# ----------------------------------------------------------------------
# Paying
# ----------------------------------------------------------------------
def reachable(total, needed, backups, backups_of, discards, discards_of, capped):
    """Whether sources can make ``total`` CP, ``needed`` of one Element."""
    most = total + 1 if capped else backups + 2 * discards
    for used in range(discards + 1):
        made = 2 * used
        if made > most:
            break
        active = backups if backups < most - made else most - made
        if made + active < total:
            continue
        of = active if active < backups_of else backups_of
        of += 2 * (used if used < discards_of else discards_of)
        if of >= needed:
            return True
    return False


def read_sources(S, T, p, cp):
    """``cp``: read already, Backups, discards, then the Elements of each."""
    backups = discards = 0
    for i in range(S[p + P_NFIELD + BACKUP]):
        f = p + P_FIELD + ZONE + i * F_SIZE
        q = (S[f + F_CARD] & PRINTING) * Q_SIZE
        if S[f + F_FLAGS] & DULL:
            made = 0
        elif T[q + Q_FLAGS] & ANY_CP:
            made = 63
        elif S[f + F_FLAGS] & RARE or not T[q + Q_ELEMENTS]:  # 1-103C has no own
            made = ask(ASK_ELEMENTS, f, 0)
        else:
            made = T[q + Q_ELEMENTS]
        cp[3 + i] = made
        backups += made != 0
    for i in range(S[p + P_NHAND]):
        made = T[(S[p + P_HAND + i] & PRINTING) * Q_SIZE + Q_CP]
        cp[3 + FIELD_MAX + i] = made
        discards += made != 0
    cp[0], cp[1], cp[2] = 1, backups, discards


def can_pay(S, T, p, cp, total, element, needed, capped, not_b, not_b2, not_c, not_c2):
    """Whether the player can pay without the given Backups and hand cards."""
    if not cp[0]:
        read_sources(S, T, p, cp)
    backups, discards = cp[1], cp[2]
    backups_of = discards_of = 0
    bit = 1 << element if needed else 0
    for i in range(S[p + P_NFIELD + BACKUP]):
        made = cp[3 + i]
        if i == not_b or i == not_b2:
            backups -= made != 0
        else:
            backups_of += (made & bit) != 0
    for i in range(S[p + P_NHAND]):
        made = cp[3 + FIELD_MAX + i]
        if i == not_c or i == not_c2:
            discards -= made != 0
        else:
            discards_of += (made & bit) != 0
    return reachable(total, needed, backups, backups_of, discards, discards_of, capped)


def card_payments(S, T, p, index, out, who):
    """Count the payments for the card at ``index`` in hand (:func:`payments`)."""
    q = (S[p + P_HAND + index] & PRINTING) * Q_SIZE
    board = field_has(S, T, S_PLAYERS, Q_FLAGS)
    board |= field_has(S, T, S_PLAYERS + P_SIZE, Q_FLAGS)
    out[PAY_TOTAL], out[PAY_NEED] = T[q + Q_COST], T[q + Q_NEED]
    out[PAY_OF] = T[q + Q_COUNT]
    if T[q + Q_FLAGS] & (OWN_COST | ODD_NEED) or board & (FIELD_COST | SUMMON_COST):
        cost = ask(ASK_COST, p, index)
        if cost & ODD_COST:
            return LEFT_COST
        out[PAY_TOTAL], out[PAY_NEED] = cost & 255, cost >> 8 & 15
        out[PAY_OF] = cost >> 12
    out[PAY_CARD], out[PAY_BACKUP], out[PAY_ABILITY] = index, NONE, NONE
    return payments(S, T, p, out, who)


def ability_payments(S, T, p, z, i, j, out, who):
    """Count the payments for ability ``j`` of a Character (:func:`payments`)."""
    f = p + P_FIELD + z * ZONE + i * F_SIZE
    q = (S[f + F_CARD] & PRINTING) * Q_SIZE
    a = q + Q_ABILITIES + j * A_SIZE
    if T[a + A_FLAGS] & (ODD | X_COST):
        return LEFT_COST
    if S[f + F_FLAGS] & RARE:
        return LEFT_RARE
    out[PAY_TOTAL], out[PAY_NEED] = T[a + A_COST], T[a + A_NEED]
    out[PAY_OF] = T[a + A_COUNT]
    out[PAY_CARD], out[PAY_BACKUP] = NONE, i if z == BACKUP else NONE
    out[PAY_ABILITY], out[PAY_NAMES] = a, q
    return payments(S, T, p, out, who)


def payments(S, T, p, out, who):
    """Count the payments that ``Game.payment_rows_for_action`` lists, in its order.
    ``out`` (``PAY_``) says for what, and which one to write down: number ``WANTED``,
    or with ``CHEAPEST``, number ``WANTED`` of those that ``HeuristicPaymentAgent``
    likes best.

    Returns a ``LEFT_...`` code for a cost that depends on more than the block."""
    for i in range(S[p + P_NFIELD + BACKUP]):
        f = p + P_FIELD + ZONE + i * F_SIZE
        q = (S[f + F_CARD] & PRINTING) * Q_SIZE
        if not S[f + F_FLAGS] & DULL and not T[q + Q_FLAGS] & ANY_CP:
            if S[f + F_FLAGS] & RARE or not T[q + Q_ELEMENTS]:  # as read_sources
                return LEFT_RARE
    if S[p + P_NHAND] > HAND_BITS or out[PAY_TOTAL] >= CP_MAX:
        return LEFT_LIMIT
    out[PAY_COUNT] = out[PAY_TIES] = 0
    for i in range(8):
        who[i] = 0  # how much CP of each Element there is
    for backups in range(S[p + P_NFIELD + BACKUP] + 1):
        if backups <= out[PAY_TOTAL] + 1:
            if pick_backups(S, T, p, backups, 0, 0, out, who):
                break
    return out[PAY_COUNT]


def pick_backups(S, T, p, left, start, chosen, out, who):
    """Every choice of ``left`` more Backups. These return whether to stop."""
    if not left:
        return pick_elements(S, T, p, chosen, 0, 0, out, who)
    for i in range(start, S[p + P_NFIELD + BACKUP]):
        if i != out[PAY_BACKUP]:
            if not S[p + P_FIELD + ZONE + i * F_SIZE + F_FLAGS] & DULL:
                mask = chosen | 1 << i
                if pick_backups(S, T, p, left - 1, i + 1, mask, out, who):
                    return True
    return False


def pick_elements(S, T, p, chosen, i, made, out, who):
    """Every choice of an Element for each chosen Backup from ``i`` on."""
    while chosen >> i and not chosen >> i & 1:
        i += 1
    if not chosen >> i:
        for discards in range(S[p + P_NHAND] + 1):
            if out[PAY_TOTAL] <= made + 2 * discards <= out[PAY_TOTAL] + 1:
                if pick_discards(S, T, p, chosen, discards, 0, 0, made, out, who):
                    return True
        return False
    other = (S[p + P_FIELD + ZONE + i * F_SIZE + F_CARD] & PRINTING) * Q_SIZE
    order = 0x654321 if T[other + Q_FLAGS] & ANY_CP else T[other + Q_ORDER]
    while order:
        out[PAY_MADE + made] = (order & 15) - 1
        who[(order & 15) - 1] += 1
        stop = pick_elements(S, T, p, chosen, i + 1, made + 1, out, who)
        who[(order & 15) - 1] -= 1
        if stop:
            return True
        order >>= 4
    return False


def pick_discards(S, T, p, chosen, left, start, cards, made, out, who):
    """Every choice of ``left`` more hand cards to discard."""
    if not left:
        return pick_made(S, T, p, chosen, cards, 0, made, out, who)
    for i in range(start, S[p + P_NHAND]):
        if i != out[PAY_CARD] and T[(S[p + P_HAND + i] & PRINTING) * Q_SIZE + Q_CP]:
            mask = cards | 1 << i
            if pick_discards(S, T, p, chosen, left - 1, i + 1, mask, made, out, who):
                return True
    return False


def pick_made(S, T, p, chosen, cards, i, made, out, who):
    """Every choice of an Element for each discarded card from ``i`` on; then every
    way to spend the total of the CP, which is as much or one more."""
    while cards >> i and not cards >> i & 1:
        i += 1
    if cards >> i:
        order = T[(S[p + P_HAND + i] & PRINTING) * Q_SIZE + Q_CP_ORDER]
        while order:
            out[PAY_MADE + made] = out[PAY_MADE + made + 1] = (order & 15) - 1
            who[(order & 15) - 1] += 2
            stop = pick_made(S, T, p, chosen, cards, i + 1, made + 2, out, who)
            who[(order & 15) - 1] -= 2
            if stop:
                return True
            order >>= 4
        return False
    total, count, have = out[PAY_TOTAL], out[PAY_OF], who[out[PAY_NEED]]
    if count and have < count or not total and made:
        return False
    ways = 1
    if made > total:  # one Element expires, but not one that is needed
        ways = -1 if count and have == count else 0
        for element in range(8):
            ways += who[element] > 0
    for way in range(ways):
        out[PAY_WAY] = way
        if out[PAY_ABILITY] == NONE:
            if pay_with(S, T, p, chosen, cards, NONE, NONE, NONE, out):
                return True
        elif pick_extras(S, T, p, chosen, cards, out):
            return True
    return False


def pick_extras(S, T, p, chosen, cards, out):
    """Every choice of what else an ability costs, as in :func:`usable`."""
    a, hand = out[PAY_ABILITY], p + P_HAND
    flags, name = T[a + A_FLAGS], T[a + A_NAME]
    for x in range(S[p + P_NHAND] if flags & SPECIAL else 1):
        if flags & SPECIAL:
            if not share_name(T, (S[hand + x] & PRINTING) * Q_SIZE, out[PAY_NAMES]):
                continue
            if cards >> x & 1:
                continue
        for y in range(S[p + P_NFIELD + BACKUP] if flags & SACRIFICE_BACKUP else 1):
            if flags & SACRIFICE_BACKUP:
                if flags & OTHER_BACKUP and y == out[PAY_BACKUP] or chosen >> y & 1:
                    continue
            for k in range(S[p + P_NHAND] if flags & DISCARD else 1):
                if flags & DISCARD:
                    if cards >> k & 1 or flags & SPECIAL and x == k:
                        continue
                    q = (S[hand + k] & PRINTING) * Q_SIZE
                    if name >= 0 and not has_name(T, q, name):
                        continue
                if pay_with(
                    S,
                    T,
                    p,
                    chosen,
                    cards,
                    x if flags & SPECIAL else NONE,
                    y if flags & SACRIFICE_BACKUP else NONE,
                    k if flags & DISCARD else NONE,
                    out,
                ):
                    return True
    return False


def pay_with(S, T, p, chosen, cards, special, sacrifice, discarded, out):
    """Count a payment, and write it down if it is the one that is wanted."""
    number = out[PAY_COUNT]
    if out[PAY_CHEAPEST]:
        score = 0  # how many cards it discards, what they cost, how many Backups
        for i in range(S[p + P_NHAND]):
            if cards >> i & 1 or i == special or i == discarded:
                q = (S[p + P_HAND + i] & PRINTING) * Q_SIZE
                score += (1 << 20) + (T[q + Q_PRICE] << 8)
        for i in range(S[p + P_NFIELD + BACKUP]):
            score += chosen >> i & 1
        if score < out[PAY_BEST]:
            out[PAY_BEST], out[PAY_TIES] = score, 0
        number = NONE
        if score == out[PAY_BEST]:
            number = out[PAY_TIES]
            out[PAY_TIES] += 1
    if number == out[PAY_WANTED]:
        out[PAY_BACKUPS], out[PAY_DISCARDS] = chosen, cards
        out[PAY_SPECIAL], out[PAY_SACRIFICE] = special, sacrifice
        out[PAY_DISCARD] = discarded
        spend(out, chosen, cards)
        if number or not out[PAY_CHEAPEST]:  # a cheaper one may follow number 0
            return True
    out[PAY_COUNT] += 1
    return out[PAY_COUNT] >= PAYMENTS_MAX


def spend(out, chosen, cards):
    """Write down the Element of each CP of this payment: first of the Backups, then
    two for each discarded card. The one that expires gets 8 more."""
    made = 0
    while chosen:
        made += chosen & 1
        chosen >>= 1
    while cards:
        made += 2 * (cards & 1)
        cards >>= 1
    left, seen, needed = out[PAY_WAY], 0, 0
    for i in range(made):
        out[PAY_CP + i] = out[PAY_MADE + i]
        needed += out[PAY_MADE + i] == out[PAY_NEED]
    if made <= out[PAY_TOTAL]:
        return
    for i in range(made - 1, -1, -1):  # as ``Game._spend_options`` finds them
        element = out[PAY_MADE + i]
        if seen >> element & 1:
            continue
        seen |= 1 << element
        if out[PAY_OF] and element == out[PAY_NEED] and needed == out[PAY_OF]:
            continue
        if left == 0:
            out[PAY_CP + i] += 8
            return
        left -= 1


# ----------------------------------------------------------------------
# Reading the board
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


def is_forward(S, T, f):
    if S[f + F_FLAGS] & TEMPORARY_FORWARD:
        return True
    return T[(S[f + F_CARD] & PRINTING) * Q_SIZE + Q_KIND] == FORWARD


def has_keyword(S, T, f, keyword, board):
    """1 or 0; ``board``: the flags of all printings on the field."""
    if S[f + F_SUPPRESSED] == S[S_TURN]:
        return 0
    flags = T[(S[f + F_CARD] & PRINTING) * Q_SIZE + Q_FLAGS]
    if S[f + F_FLAGS] & RARE or board & KEYWORD_RULE or flags & OWN_KEYWORD_RULE:
        return ask(ASK_KEYWORD, f, keyword)
    return 1 if flags & keyword else 0


def own_power(S, T, f):
    """Power without what field abilities add."""
    power = S[f + F_OVERRIDE]
    if power == NONE:
        power = T[(S[f + F_CARD] & PRINTING) * Q_SIZE + Q_POWER]
    return power + S[f + F_BONUS]


def power_of(S, T, f, board):
    """Power now; ``board`` as above."""
    if board & POWER_GRANTS or S[f + F_FLAGS] & RARE:
        return ask(ASK_POWER, f, 0)
    return own_power(S, T, f)


def is_over(S):
    return S[S_WINNER] != NONE or S[S_DRAWN]


def has_priority_point(S):
    """Whether somebody holds priority now (CR 9.3, 10.1, 11.1)."""
    if is_over(S):
        return False
    phase, step = S[S_PHASE], S[S_STEP]
    if phase == MAIN_1 or phase == MAIN_2:
        return step == NONE
    if phase == ATTACK:
        return step != ATTACK_DECLARATION and step != BLOCKER_DECLARATION
    return False


def decider(S):
    """The seat that decides now (``Game.decision_player``)."""
    if S[S_STEP] == BLOCKER_DECLARATION:
        return 1 - S[S_TURN_PLAYER]
    if S[S_PRIORITY] != NONE and has_priority_point(S):
        return S[S_PRIORITY]
    return S[S_TURN_PLAYER]


def last_chance(S, seat):
    """Whether ``seat`` is about to lose to an attack that it may still block:
    where ``RandomAgent._avoid_lethal_pass`` looks at its actions."""
    step, phase = S[S_STEP], S[S_PHASE]
    if step != BLOCKER_DECLARATION and step != ATTACK_RESPONSE:
        if step != NONE or S[S_INTENT] != TO_ATTACK:
            return False
        if phase != MAIN_1 and phase != ATTACK:
            return False
    if seat == S[S_TURN_PLAYER]:
        return False
    return S[S_PLAYERS + seat * P_SIZE + P_NDAMAGE] >= S[S_DAMAGE_LIMIT] - 1


def count_kind(out, n, kind):
    """How many of the first ``n`` actions are of a kind."""
    found = 0
    for i in range(n):
        if out[i] & ~CARD == kind:
            found += 1
    return found


def find_kind(out, n, kind, wanted):
    """The place of the action that comes after ``wanted`` others of its kind."""
    for i in range(n):
        if out[i] & ~CARD == kind:
            if wanted == 0:
                return i
            wanted -= 1
    return NONE


def monster_abilities(out, n):
    """Whether an ability of a Monster is among the first ``n`` actions."""
    for i in range(n):
        if out[i] & ~CARD == DO_ABILITY and (out[i] & CARD) >> 16 == 2:
            return True
    return False


# ----------------------------------------------------------------------
# Legal actions
# ----------------------------------------------------------------------
def may_attack(S, T, f, board):
    flags = S[f + F_FLAGS]
    if flags & DULL:
        return 0
    if flags & RARE:
        return ask(ASK_ATTACK, f, 0)
    if S[f + F_ATTACKED] == S[S_TURN]:
        if T[(S[f + F_CARD] & PRINTING) * Q_SIZE + Q_FLAGS] & LIMIT_RULE:
            return ask(ASK_ATTACK, f, 0)
        most = S[f + F_ATTACK_LIMIT]
        if S[f + F_ATTACKS] >= (most if most >= 1 else 1):
            return 0
    if S[f + F_ENTERED] == S[S_TURN]:
        return has_keyword(S, T, f, HASTE, board)
    return 1


def parties(S, T, p, who, count, left, start, mask, shared, out, n):
    """Add every party of ``left`` more members that share an Element."""
    for i in range(start, count - left + 1):
        f = p + P_FIELD + who[i] * F_SIZE
        both = shared & T[(S[f + F_CARD] & PRINTING) * Q_SIZE + Q_ELEMENTS]
        if left == 1:
            if both:
                out[n] = DO_PARTY | mask | 1 << who[i]
                n += 1
        elif n < OUT_MAX - 2 * FIELD_MAX:
            n = parties(
                S, T, p, who, count, left - 1, i + 1, mask | 1 << who[i], both, out, n
            )
        else:
            S[S_OVERFLOW] = 1
    return n


def attacks(S, T, p, mine, board, out, who, n):
    """Add the turn player's attacks and party attacks."""
    count = rare = 0
    for i in range(S[p + P_NFIELD + FORWARD]):
        f = p + P_FIELD + i * F_SIZE
        if not is_forward(S, T, f):
            continue
        if may_attack(S, T, f, board):
            out[n] = DO_ATTACK | i
            n += 1
            flags = T[(S[f + F_CARD] & PRINTING) * Q_SIZE + Q_FLAGS]
            if not flags & CANNOT_PARTY or S[f + F_SUPPRESSED] == S[S_TURN]:
                who[count] = i
                count += 1
                rare |= S[f + F_FLAGS] & RARE
    if count >= 2:
        if mine & PARTY_RULE:
            return LEFT_FIELD_RULE
        if rare:  # maybe another Element
            return LEFT_RARE
        for size in range(2, count + 1):
            n = parties(S, T, p, who, count, size, 0, 0, 255, out, n)
    return n


def usable(S, T, seat, p, z, i, j, f, q, cp, board):
    """Whether activated ability ``j`` can be used."""
    a = q + Q_ABILITIES + j * A_SIZE
    step, flags, window = S[S_STEP], T[a + A_FLAGS], T[a + A_WINDOW]
    if window != 0:
        if window == 1:
            if step < 0:
                return 0
        elif window == 2:
            if step != BLOCK_RESPONSE and step != DAMAGE_RESOLUTION:
                return 0
        else:
            return 0
    if flags & TURN_ONLY and seat != S[S_TURN_PLAYER]:
        return 0
    if S[p + P_NDAMAGE] < T[a + A_DAMAGE]:
        return 0
    if flags & ONCE and S[f + F_USED] == S[S_TURN]:
        return 0
    if flags & DULLS and S[f + F_FLAGS] & DULL:
        return 0
    if flags & ODD:
        return ask(ASK_ABILITY, f, j)
    if flags & DULLS and z != MONSTER and S[f + F_ENTERED] == S[S_TURN]:
        if not has_keyword(S, T, f, HASTE, board):
            return 0
    me = i if z == BACKUP else -1
    cost, need, count = T[a + A_COST], T[a + A_NEED], T[a + A_COUNT]
    capped = not flags & X_COST
    if not can_pay(S, T, p, cp, cost, need, count, capped, me, -1, -1, -1):
        return 0
    if flags & (SPECIAL | SACRIFICE_BACKUP | DISCARD):
        hand, found = p + P_HAND, 0
        for x in range(S[p + P_NHAND] if flags & SPECIAL else 1):
            if flags & SPECIAL and not share_name(
                T, (S[hand + x] & PRINTING) * Q_SIZE, q
            ):
                continue
            for y in range(S[p + P_NFIELD + BACKUP] if flags & SACRIFICE_BACKUP else 1):
                if flags & OTHER_BACKUP and y == i and z == BACKUP:
                    continue
                for k in range(S[p + P_NHAND] if flags & DISCARD else 1):
                    if flags & DISCARD:
                        name = T[a + A_NAME]
                        if name >= 0 and not has_name(
                            T, (S[hand + k] & PRINTING) * Q_SIZE, name
                        ):
                            continue
                        if flags & SPECIAL and x == k:
                            continue
                    if can_pay(
                        S,
                        T,
                        p,
                        cp,
                        cost,
                        need,
                        count,
                        capped,
                        me,
                        y if flags & SACRIFICE_BACKUP and y != me else -1,
                        x if flags & SPECIAL else -1,
                        k if flags & DISCARD else -1,
                    ):
                        found = 1
                        break
                if found:
                    break
            if found:
                break
        if not found:
            return 0
    if flags & CONDITION:
        return ask(ASK_CONDITION, f, j)
    return 1


def name_free(S, T, p, i, mine):
    """Whether the Character ``i`` in hand may enter next to those of its player:
    no shared name (CR 7.7.3) and no second Light or Dark one."""
    q = (S[p + P_HAND + i] & PRINTING) * Q_SIZE
    flags, two = T[q + Q_FLAGS], 0
    for z in range(3):
        for k in range(S[p + P_NFIELD + z]):
            other = (
                S[p + P_FIELD + z * ZONE + k * F_SIZE + F_CARD] & PRINTING
            ) * Q_SIZE
            if not (T[other + Q_FLAGS] | flags) & GENERIC and share_name(T, q, other):
                return 0
            if T[q + Q_LIGHT_DARK] >= 0 and T[other + Q_LIGHT_DARK] >= 0:
                if (flags | mine) & LIGHT_DARK_RULE:
                    two = 1
                elif T[q + Q_LIGHT_DARK] == T[other + Q_LIGHT_DARK]:
                    return 0
    if two:
        return ask(ASK_LIGHT_DARK, p, i)
    return 1


def legal(S, T, out, cp, who):
    """Write the legal actions at a priority point into ``out``. Returns how many,
    or a ``LEFT_...`` code."""
    turn_player = S[S_TURN_PLAYER]
    seat = turn_player if S[S_PRIORITY] == NONE else S[S_PRIORITY]
    p = S_PLAYERS + seat * P_SIZE
    o = S_PLAYERS + (1 - seat) * P_SIZE
    mine, theirs = field_has(S, T, p, Q_FLAGS), field_has(S, T, o, Q_FLAGS)
    board = mine | theirs
    phase, waiting = S[S_PHASE], S[S_STEP] == NONE
    main = waiting and phase != ATTACK
    first = seat == turn_player and S[S_NSTACK] == 0
    n = 0
    cp[0] = 0
    for i in range(S[p + P_NHAND]):
        q = (S[p + P_HAND + i] & PRINTING) * Q_SIZE
        flags = T[q + Q_FLAGS]
        if T[q + Q_KIND] != SUMMON:
            if not (main and first) and not flags & BACK_ATTACK:
                continue
            if T[q + Q_KIND] == BACKUP and (
                S[p + P_NFIELD + BACKUP] >= S[S_MAX_BACKUPS]
            ):
                continue
            if not name_free(S, T, p, i, mine):
                continue
        if flags & (OWN_COST | ODD_NEED) or mine & FIELD_COST or board & SUMMON_COST:
            cost = ask(ASK_COST, p, i)
            need, count = cost >> 8 & 15, cost >> 12
        else:
            cost, need, count = T[q + Q_COST], T[q + Q_NEED], T[q + Q_COUNT]
        if cost & ODD_COST:
            may = cost & 1
        else:
            may = can_pay(S, T, p, cp, cost & 255, need, count, True, -1, -1, i, -1)
        if may:
            out[n] = DO_PLAY | i
            n += 1
    if first and waiting and phase != MAIN_2:
        n = attacks(S, T, p, mine, board, out, who, n)
        if n < 0:
            return n
    locked = ask(ASK_LOCKED, p, 0) if theirs & LOCKS else 0
    for z in range(0 if locked else 3):
        for i in range(S[p + P_NFIELD + z]):
            f = p + P_FIELD + z * ZONE + i * F_SIZE
            if S[f + F_FLAGS] & RARE and ask(ASK_GRANTED, f, 0):
                return LEFT_RARE
            if S[f + F_SUPPRESSED] == S[S_TURN]:
                continue
            q = (S[f + F_CARD] & PRINTING) * Q_SIZE
            for j in range(T[q + Q_NABILITIES]):
                if usable(S, T, seat, p, z, i, j, f, q, cp, board):
                    out[n] = DO_ABILITY | z << 16 | i << 8 | j
                    n += 1
    out[n] = DO_END_TURN if main and first else DO_PASS
    n += 1
    return n


def declarations(S, T, out, who):
    """The legal actions of a decision without priority: an attack or a block, or
    none. As :func:`legal`."""
    turn_player = S[S_TURN_PLAYER]
    p = S_PLAYERS + turn_player * P_SIZE
    o = S_PLAYERS + (1 - turn_player) * P_SIZE
    mine, theirs = field_has(S, T, p, Q_FLAGS), field_has(S, T, o, Q_FLAGS)
    n = 0
    if S[S_STEP] == ATTACK_DECLARATION:
        n = attacks(S, T, p, mine, mine | theirs, out, who, 0)
        if n < 0:
            return n
        if mine & MUST_ATTACK and ask(ASK_MUST_ATTACK, 0, 0):
            return LEFT_FIELD_RULE
        out[n] = DO_PASS
        return n + 1
    if S[S_ATTACKER] == NONE or (mine | theirs) & BLOCK_RULE:
        return LEFT_BLOCK_RULE
    # Its limits still count after it has left its party (1-027H).
    if not find(S, S[S_ATTACKER]):
        return LEFT_BLOCK_RULE
    if (field_flags(S, p) | field_flags(S, o)) & RARE:
        return LEFT_RARE
    for i in range(S[o + P_NFIELD + FORWARD]):
        f = o + P_FIELD + i * F_SIZE
        if S[f + F_MUST_BLOCK] != NONE:
            return LEFT_BLOCK_RULE
        if is_forward(S, T, f) and not S[f + F_FLAGS] & DULL:
            out[n] = DO_BLOCK | i
            n += 1
    out[n] = DO_PASS
    return n + 1


# ----------------------------------------------------------------------
# Changing the block
# ----------------------------------------------------------------------
def say(S, code, a, b, c):
    """Add a log entry (``messages.py`` words it)."""
    if S[S_QUIET]:
        return
    n = S[S_NLOG]
    if n >= LOG_MAX:
        S[S_OVERFLOW] = 1
        return
    i = S_LOG + n * L_SIZE
    S[i + L_TURN] = S[S_TURN]
    S[i + L_CODE] = code
    S[i + L_A] = a
    S[i + L_B] = b
    S[i + L_C] = c
    S[S_NLOG] = n + 1


def put(S, count, cards, most, card):
    """Add a card at the end of a zone."""
    n = S[count]
    if n >= most:
        S[S_OVERFLOW] = 1
        return
    S[cards + n] = card
    S[count] = n + 1


def take(S, count, cards, index):
    """Remove the card at ``index`` from a zone; it is no longer known."""
    card = S[cards + index] & CARD
    n = S[count] - 1
    for i in range(index, n):
        S[cards + i] = S[cards + i + 1]
    S[cards + n] = 0
    S[count] = n
    return card


def enter(S, T, p, card, flags):
    """Put a new permanent on the field; returns where it is."""
    z = T[(card & PRINTING) * Q_SIZE + Q_KIND]
    n = S[p + P_NFIELD + z]
    if n >= FIELD_MAX:
        S[S_OVERFLOW] = 1
        return 0
    f = p + P_FIELD + z * ZONE + n * F_SIZE
    for i in range(F_SIZE):
        S[f + i] = NONE
    S[f + F_CARD] = card
    S[f + F_UID] = S[S_NEXT_UID]
    S[S_NEXT_UID] += 1
    S[f + F_FLAGS] = flags
    S[f + F_ENTERED] = S[S_TURN]
    S[f + F_ATTACKS] = S[f + F_DAMAGE] = S[f + F_BONUS] = 0
    S[p + P_NFIELD + z] = n + 1
    return f


def leave(S, f):
    """Remove the permanent at ``f`` from its zone; the later ones move up."""
    side = (f - S_PLAYERS) // P_SIZE
    p = S_PLAYERS + side * P_SIZE
    z = (f - p - P_FIELD) // ZONE
    n = S[p + P_NFIELD + z] - 1
    last = p + P_FIELD + z * ZONE + n * F_SIZE
    for i in range(f, last):
        S[i] = S[i + F_SIZE]
    for i in range(last, last + F_SIZE):
        S[i] = 0
    S[p + P_NFIELD + z] = n


def win(S, seat):
    S[S_WINNER] = seat
    S[S_PHASE] = END
    say(S, SAYS_WINS, seat, 0, 0)


def reacts(S, T, f, event):
    """Whether the permanent's own script reacts to what happens to it."""
    if S[f + F_FLAGS] & NO_AUTO or S[f + F_SUPPRESSED] == S[S_TURN]:
        return False
    return T[(S[f + F_CARD] & PRINTING) * Q_SIZE + Q_EVENTS] & event != 0


def anybody_reacts(S, T, event):
    """Whether a card of either player reacts to such events of any card."""
    for p in (S_PLAYERS, S_PLAYERS + P_SIZE):
        if field_has(S, T, p, Q_EVENTS) & event or field_flags(S, p) & GRANTED:
            return True
    return False


# ----------------------------------------------------------------------
# Rule processes (CR 12.3)
# ----------------------------------------------------------------------
def calm(S, T):
    """Whether :func:`settle` has nothing to do for certain. Changes nothing."""
    a, b = S_PLAYERS, S_PLAYERS + P_SIZE
    board = field_has(S, T, a, Q_FLAGS) | field_has(S, T, b, Q_FLAGS)
    if board & (STATE_TRIGGER | BREAK_RULE):
        return False
    if S[a + P_NDAMAGE] >= S[S_DAMAGE_LIMIT] or S[b + P_NDAMAGE] >= S[S_DAMAGE_LIMIT]:
        return False
    for p in (a, b):
        for z in range(3):
            for i in range(S[p + P_NFIELD + z]):
                f = p + P_FIELD + z * ZONE + i * F_SIZE
                damage = S[f + F_DAMAGE]
                if damage > 0 or is_forward(S, T, f):
                    if own_power(S, T, f) <= (damage if damage > 0 else 0):
                        return False
    return True


def settle(S, T, who):
    """The rule processes, and whether an auto-ability triggers from the state."""
    left = processes(S, T, who)
    if left or is_over(S):
        return left
    board = field_has(S, T, S_PLAYERS, Q_FLAGS)
    if (board | field_has(S, T, S_PLAYERS + P_SIZE, Q_FLAGS)) & STATE_TRIGGER:
        if ask(ASK_STATE_TRIGGER, 0, 0):
            return LEFT_TRIGGER
    return DONE


def processes(S, T, who):
    """Break what has to break, until nothing does; then check for a loss."""
    if is_over(S):
        return DONE
    a, b = S_PLAYERS, S_PLAYERS + P_SIZE
    while True:
        n = 0
        board = field_has(S, T, a, Q_FLAGS) | field_has(S, T, b, Q_FLAGS)
        for p in (a, b):
            for z in range(3):
                for i in range(S[p + P_NFIELD + z]):
                    f = p + P_FIELD + z * ZONE + i * F_SIZE
                    damage = S[f + F_DAMAGE]
                    if damage <= 0:
                        if not is_forward(S, T, f):
                            continue
                        damage = 0
                    # What a script adds never lowers it.
                    if own_power(S, T, f) > damage:
                        continue
                    if S[f + F_UNBREAKABLE] == S[S_TURN]:
                        continue
                    power = power_of(S, T, f, board)
                    if power > damage or power <= 0 and not is_forward(S, T, f):
                        continue
                    who[n] = S[f + F_UID]
                    n += 1
        if n == 0:
            if board & BREAK_RULE and ask(ASK_BREAK_RULE, 0, 0):
                return LEFT_FIELD_RULE
            break
        for i in range(n):
            left = destroy(S, T, find(S, who[i]))
            if left:
                return left
    limit = S[S_DAMAGE_LIMIT]
    if S[a + P_NDAMAGE] >= limit:
        if S[b + P_NDAMAGE] >= limit:
            S[S_DRAWN] = 1
            S[S_PHASE] = END
            say(S, SAYS_BOTH_LOSE, 0, 0, 0)
        else:
            win(S, 1)
    elif S[b + P_NDAMAGE] >= limit:
        win(S, 0)
    return DONE


def destroy(S, T, f):
    """Break the permanent at ``f``: it goes to the Break Zone."""
    if (
        S[f + F_REMOVAL] == S[S_TURN]
        or reacts(S, T, f, ON_LEAVE | ON_ANY_LEAVE)
        or S[f + F_FLAGS] & GRANTED
        or S[S_PYTHON_EFFECTS]
    ):
        return LEFT_TRIGGER
    card = S[f + F_CARD]
    p = S_PLAYERS + (f - S_PLAYERS) // P_SIZE * P_SIZE
    leave(S, f)
    put(S, p + P_NBREAK, p + P_BREAK, BREAK_MAX, card)
    say(S, SAYS_BREAKS, card, 0, 0)
    if anybody_reacts(S, T, ON_ANY_LEAVE):
        return LEFT_TRIGGER
    return DONE


# ----------------------------------------------------------------------
# Combat
# ----------------------------------------------------------------------
def attackers(S, who):
    """The attacking Forwards still on the field, party first."""
    n = 0
    for i in range(S[S_NPARTY]):
        if find(S, S[S_PARTY + i]):
            who[n] = S[S_PARTY + i]
            n += 1
    if n == 0 and find(S, S[S_ATTACKER]):
        who[0] = S[S_ATTACKER]
        n = 1
    return n


def begin_attack_phase(S, T, p):
    if S[S_PHASE] == ATTACK:
        return DONE
    S[S_PHASE] = ATTACK
    if field_has(S, T, p, Q_EVENTS) & ON_ATTACK_PHASE or field_flags(S, p) & GRANTED:
        return LEFT_TRIGGER
    return DONE


def attack(S, T, code, who):
    """Declare an attack or a party attack."""
    seat = S[S_TURN_PLAYER]
    p = S_PLAYERS + seat * P_SIZE
    left = begin_attack_phase(S, T, p)
    if left:
        return left
    board = field_has(S, T, p, Q_FLAGS)
    board |= field_has(S, T, S_PLAYERS + (1 - seat) * P_SIZE, Q_FLAGS)
    party = code & ~CARD == DO_PARTY
    chosen = code & CARD
    n = triggers = 0
    for i in range(S[p + P_NFIELD + FORWARD]):
        if not (chosen >> i & 1 if party else chosen == i):
            continue
        f = p + P_FIELD + i * F_SIZE
        if S[f + F_ATTACKED] != S[S_TURN]:
            S[f + F_ATTACKS] = 0
        S[f + F_ATTACKED] = S[S_TURN]
        S[f + F_ATTACKS] += 1
        if not has_keyword(S, T, f, BRAVE, board):
            S[f + F_FLAGS] |= DULL
        triggers |= reacts(S, T, f, ON_ATTACK)
        who[n] = f
        n += 1
    S[S_ATTACKER] = S[who[0] + F_UID]
    if party:
        S[S_NPARTY] = n
        say(S, SAYS_PARTY, seat, n, 0)
        for i in range(n):
            S[S_PARTY + i] = S[who[i] + F_UID]
            say(S, SAYS_MEMBER, S[who[i] + F_CARD], 0, 0)
    else:
        say(S, SAYS_ATTACKS, seat, S[who[0] + F_CARD], 0)
    if triggers or anybody_reacts(S, T, ON_ANY_ATTACK):
        return LEFT_TRIGGER
    open_step(S, ATTACK_RESPONSE)
    return DONE


def open_step(S, step):
    S[S_STEP] = step
    S[S_PASSED] = 0
    S[S_PRIORITY] = S[S_TURN_PLAYER]


def block(S, T, index, who):
    defender = S_PLAYERS + (1 - S[S_TURN_PLAYER]) * P_SIZE
    f = defender + P_FIELD + index * F_SIZE
    S[S_BLOCKER] = S[f + F_UID]
    n = attackers(S, who)
    say(S, SAYS_BLOCKS, S[f + F_CARD], n, 0)
    triggers = reacts(S, T, f, ON_BLOCK) or anybody_reacts(S, T, 0)
    for i in range(n):
        g = find(S, who[i])
        say(S, SAYS_MEMBER, S[g + F_CARD], 0, 0)
        triggers |= reacts(S, T, g, ON_BLOCKED)
    if triggers:
        return LEFT_TRIGGER
    open_step(S, BLOCK_RESPONSE)
    return DONE


def hurt(S, T, target, amount, who, n, board):
    """Battle damage to the Forward ``target`` from ``n`` permanents."""
    f = find(S, target)
    dealt = amount if amount > 0 and S[f + F_SHIELD] != S[S_TURN] else 0
    # The powers it names are those from before the damage.
    if n == 1:
        say(S, SAYS_TAKES, S[f + F_CARD], dealt, amount)
        say(S, SAYS_MEMBER, S[find(S, who[0]) + F_CARD], 0, 0)
    else:
        say(S, SAYS_TAKES_PARTY, S[f + F_CARD], dealt, amount)
        for i in range(n):
            g = find(S, who[i])
            say(S, SAYS_MEMBER, S[g + F_CARD], power_of(S, T, g, board), 0)
    if amount > 0 and not dealt:
        S[f + F_SHIELD] = NONE
    if not dealt:
        return
    S[f + F_DAMAGE] += dealt
    for i in range(n):
        k = S[S_NDEALT]
        if k >= DEALT_MAX:
            S[S_OVERFLOW] = 1
            return
        S[S_DEALT + 2 * k] = target
        S[S_DEALT + 2 * k + 1] = who[i]
        S[S_NDEALT] = k + 1


def strike(S, T, who, board):
    """The attacking Forwards still there deal their damage to the blocker."""
    n = attackers(S, who)
    total = 0
    for i in range(n):
        total += power_of(S, T, find(S, who[i]), board)
    hurt(S, T, S[S_BLOCKER], total, who, n, board)


def strike_back(S, T, who, board):
    """The blocker deals its damage to the first attacking Forward."""
    f = find(S, S[S_BLOCKER])
    if not f or not attackers(S, who):
        return
    target = who[0]
    who[0] = S[S_BLOCKER]
    hurt(S, T, target, power_of(S, T, f, board), who, 1, board)


def battle(S, T, who):
    """Battle damage between the attacking Forwards and the blocker."""
    n = attackers(S, who)
    if n == 0:
        return DONE
    if not find(S, S[S_BLOCKER]):
        say(S, SAYS_BLOCKER_GONE, 0, 0, 0)
        return DONE
    a, b = S_PLAYERS, S_PLAYERS + P_SIZE
    board = field_has(S, T, a, Q_FLAGS) | field_has(S, T, b, Q_FLAGS)
    # A member of the party that has left still protects the others (1-165C).
    if board & DAMAGE_RULE or S[S_PYTHON_EFFECTS] or n < S[S_NPARTY]:
        return LEFT_DAMAGE_RULE
    if (field_flags(S, a) | field_flags(S, b)) & RARE:
        return LEFT_RARE
    attack_first = 1
    for i in range(n):
        attack_first &= has_keyword(S, T, find(S, who[i]), FIRST_STRIKE, board)
    block_first = has_keyword(S, T, find(S, S[S_BLOCKER]), FIRST_STRIKE, board)
    if attack_first == block_first:
        strike(S, T, who, board)
        strike_back(S, T, who, board)
        return DONE
    if attack_first:
        strike(S, T, who, board)
    else:
        strike_back(S, T, who, board)
    left = processes(S, T, who)
    if left or is_over(S):
        return left
    if attack_first:
        strike_back(S, T, who, board)
    elif attackers(S, who) and find(S, S[S_BLOCKER]):
        strike(S, T, who, board)
    elif attackers(S, who):
        return LEFT_LIMIT
    return DONE


def hit_player(S, T, who):
    """An unblocked attack: one point of damage to the defending player."""
    n = attackers(S, who)
    if n == 0:
        return DONE
    seat = 1 - S[S_TURN_PLAYER]
    p, o = S_PLAYERS + seat * P_SIZE, S_PLAYERS + (1 - seat) * P_SIZE
    say(S, SAYS_UNBLOCKED, seat, 0, 0)
    board = field_has(S, T, p, Q_FLAGS) | field_has(S, T, o, Q_FLAGS)
    if board & (DAMAGE_RULE | BREAK_RULE):
        return LEFT_DAMAGE_RULE
    if S[p + P_NDECK] == 0:
        win(S, 1 - seat)
        return DONE
    card = take(S, p + P_NDECK, p + P_DECK, S[p + P_NDECK] - 1)
    put(S, p + P_NDAMAGE, p + P_DAMAGE, DAMAGE_MAX, card)
    damage = S[p + P_NDAMAGE]
    if T[(card & PRINTING) * Q_SIZE + Q_FLAGS] & EX_BURST and (
        damage < S[S_DAMAGE_LIMIT] or S[S_EX_AT_LIMIT]
    ):
        return LEFT_EX_BURST
    if (
        field_has(S, T, p, Q_EVENTS) & ON_RECEIVE_DAMAGE
        or field_has(S, T, o, Q_EVENTS) & ON_OPPONENT_DAMAGE
        or anybody_reacts(S, T, 0)
    ):
        return LEFT_TRIGGER
    say(S, SAYS_DAMAGE, seat, 1, damage)
    if damage >= S[S_DAMAGE_LIMIT]:
        win(S, 1 - seat)
    for i in range(n):
        if reacts(S, T, find(S, who[i]), ON_DAMAGE_OPPONENT):
            return LEFT_TRIGGER
    return DONE


def end_combat(S):
    S[S_ATTACKER] = S[S_BLOCKER] = S[S_PRIORITY] = S[S_INTENT] = NONE
    S[S_NPARTY] = S[S_PASSED] = 0
    S[S_STEP] = ATTACK_DECLARATION


def end_attack_phase(S, intent):
    S[S_PHASE] = MAIN_2
    S[S_STEP] = S[S_PRIORITY] = NONE
    S[S_PASSED] = 0
    S[S_INTENT] = intent
    say(S, SAYS_ATTACK_ENDS, 0, 0, 0)


# ----------------------------------------------------------------------
# Turns
# ----------------------------------------------------------------------
def end_turn(S, T):
    """The End Phase up to the discard to the hand limit."""
    S[S_PHASE] = END
    seat = S[S_TURN_PLAYER]
    if S[S_PYTHON_EFFECTS]:
        return LEFT_EFFECTS
    over = S[S_PLAYERS + seat * P_SIZE + P_NHAND] - S[S_HAND_LIMIT]
    if over > 0:
        S[S_DISCARDING] = 1
        say(S, SAYS_MUST_DISCARD, seat, over, 0)
        return DONE
    return clean_up(S, T)


def discard(S, T, cards):
    """The turn player discards the chosen cards to the hand limit."""
    seat = S[S_TURN_PLAYER]
    p = S_PLAYERS + seat * P_SIZE
    if S[p + P_NHAND] > HAND_BITS:
        return LEFT_LIMIT
    S[S_DISCARDING] = 0
    for i in range(S[p + P_NHAND] - 1, -1, -1):
        if cards >> i & 1:
            card = take(S, p + P_NHAND, p + P_HAND, i)
            put(S, p + P_NBREAK, p + P_BREAK, BREAK_MAX, card)
            say(S, SAYS_DISCARDS, seat, card, 0)
    return clean_up(S, T)


def clean_up(S, T):
    """What lasts until the end of the turn ends (9.5.1.3); the next begins."""
    if S[S_PYTHON_EFFECTS]:
        return LEFT_EFFECTS
    turn = S[S_TURN]
    for p in (S_PLAYERS, S_PLAYERS + P_SIZE):
        for z in range(3):
            for i in range(S[p + P_NFIELD + z]):
                f = p + P_FIELD + z * ZONE + i * F_SIZE
                flags = S[f + F_FLAGS]
                if flags & (GRANTED | FORWARD_EXPIRES):
                    return LEFT_RARE
                if flags & (RARE | MINOR):
                    if not flags & PASSING:
                        return LEFT_RARE
                    S[f + F_FLAGS] = flags & ~(RARE | MINOR | PASSING)
                S[f + F_DAMAGE] = S[f + F_BONUS] = 0
                S[f + F_USED] = S[f + F_MUST_BLOCK] = NONE
                if S[f + F_ATTACK_LIMIT] > 1:
                    S[f + F_ATTACK_LIMIT] = 1
                if S[f + F_OVERRIDE_UNTIL] == turn:
                    S[f + F_OVERRIDE] = S[f + F_OVERRIDE_UNTIL] = NONE
                if S[f + F_SUPPRESSED] == turn:
                    S[f + F_SUPPRESSED] = NONE
    S[S_CASTS] = S[S_NDEALT] = 0
    S[S_PHASE] = END
    if turn >= S[S_MAX_TURNS]:
        S[S_DRAWN] = 1
        say(S, SAYS_TURN_LIMIT, 0, 0, 0)
        return DONE
    S[S_TURN_PLAYER] = 1 - S[S_TURN_PLAYER]
    S[S_TURN] = turn + 1
    return start_turn(S, T)


def start_turn(S, T):
    seat = S[S_TURN_PLAYER]
    p, o = S_PLAYERS + seat * P_SIZE, S_PLAYERS + (1 - seat) * P_SIZE
    if (field_has(S, T, p, Q_FLAGS) | field_has(S, T, o, Q_FLAGS)) & ACTIVATION_RULE:
        return LEFT_FIELD_RULE
    for z in range(3):
        for i in range(S[p + P_NFIELD + z]):
            f = p + P_FIELD + z * ZONE + i * F_SIZE
            if S[f + F_FLAGS] & (FROZEN | SKIPS_ACTIVATION):
                S[f + F_FLAGS] &= ~(FROZEN | SKIPS_ACTIVATION)
            else:
                S[f + F_FLAGS] &= ~DULL
    S[S_PHASE] = DRAW
    for i in range(2):
        if S[p + P_NDECK] == 0:
            win(S, 1 - seat)
            return DONE
        card = take(S, p + P_NDECK, p + P_DECK, S[p + P_NDECK] - 1)
        put(S, p + P_NHAND, p + P_HAND, HAND_MAX, card)
    S[S_PHASE] = MAIN_1
    end_combat(S)
    S[S_STEP] = NONE
    S[S_NSTACK] = 0
    say(S, SAYS_TURN, seat, 0, 0)
    if field_has(S, T, p, Q_EVENTS) & ON_MAIN_1 or field_flags(S, p) & GRANTED:
        return LEFT_TRIGGER
    return DONE


# ----------------------------------------------------------------------
# Priority (CR 11.1)
# ----------------------------------------------------------------------
def pass_priority(S, T, seat, who):
    """``seat`` forfeits priority; when both have, the step ends."""
    S[S_PASSED] |= 1 << seat
    if not S[S_PASSED] >> (1 - seat) & 1:
        S[S_PRIORITY] = 1 - seat
        return DONE
    S[S_PASSED] = 0
    if S[S_NSTACK]:
        return LEFT_STACK
    S[S_PRIORITY] = NONE
    return end_step(S, T, who)


def end_step(S, T, who):
    """Both players passed on an empty stack."""
    phase, step, intent = S[S_PHASE], S[S_STEP], S[S_INTENT]
    p = S_PLAYERS + S[S_TURN_PLAYER] * P_SIZE
    if phase == MAIN_1:
        S[S_STEP] = NONE
        return begin_attack_phase(S, T, p)
    if phase == MAIN_2:
        S[S_INTENT] = NONE
        return end_turn(S, T)
    if step == NONE:
        S[S_INTENT] = NONE
        if intent == TO_ATTACK:
            return attack_if_legal(S, T, who)
        if field_has(S, T, p, Q_FLAGS) & MUST_ATTACK and ask(ASK_MUST_ATTACK, 0, 0):
            return LEFT_FIELD_RULE
        end_attack_phase(S, NONE if intent == NONE else TO_END_TURN)
    elif step == ATTACK_RESPONSE:
        if attackers(S, who):
            S[S_STEP] = BLOCKER_DECLARATION
        else:
            say(S, SAYS_ATTACK_GONE, 0, 0, 0)
            end_combat(S)
    elif step == BLOCK_RESPONSE:
        left = battle(S, T, who) if S[S_BLOCKER] != NONE else hit_player(S, T, who)
        S[S_STEP] = DAMAGE_RESOLUTION
        return left
    elif step == DAMAGE_RESOLUTION:
        end_combat(S)
    return DONE


def attack_if_legal(S, T, who):
    """Declare the attack the turn player passed priority for."""
    p = S_PLAYERS + S[S_TURN_PLAYER] * P_SIZE
    board = field_has(S, T, S_PLAYERS, Q_FLAGS)
    board |= field_has(S, T, S_PLAYERS + P_SIZE, Q_FLAGS)
    code = S[S_INTENT_ACTION]
    chosen, shared = code & CARD, 255
    party = code & ~CARD == DO_PARTY
    if party and field_has(S, T, p, Q_FLAGS) & PARTY_RULE:
        return LEFT_FIELD_RULE
    legal_now = party or chosen < S[p + P_NFIELD + FORWARD]
    for i in range(S[p + P_NFIELD + FORWARD]):
        if not (chosen >> i & 1 if party else chosen == i):
            continue
        f = p + P_FIELD + i * F_SIZE
        may = may_attack(S, T, f, board)
        if party and S[f + F_FLAGS] & RARE:
            return LEFT_RARE
        shared &= T[(S[f + F_CARD] & PRINTING) * Q_SIZE + Q_ELEMENTS]
        if not may or not is_forward(S, T, f):
            legal_now = 0
    if party and (not shared or chosen >> S[p + P_NFIELD + FORWARD]):
        legal_now = 0
    if not legal_now:
        say(S, SAYS_NOT_LEGAL, 0, 0, 0)
        S[S_STEP] = ATTACK_DECLARATION
        return DONE
    return attack(S, T, code, who)


# ----------------------------------------------------------------------
# Actions
# ----------------------------------------------------------------------
def play_card(S, T, seat, code, cards):
    """Play a Character from hand, paid with Backups and discards."""
    p = S_PLAYERS + seat * P_SIZE
    index, backups = code & 255, code >> 8 & 0xFFFF
    card = S[p + P_HAND + index] & CARD
    q = (card & PRINTING) * Q_SIZE
    kind = T[q + Q_KIND]
    if kind == SUMMON:
        return LEFT_SUMMON
    if S[p + P_NHAND] > HAND_BITS:
        return LEFT_LIMIT
    board = field_has(S, T, S_PLAYERS, Q_FLAGS) | T[q + Q_FLAGS]
    board |= field_has(S, T, S_PLAYERS + P_SIZE, Q_FLAGS)
    if board & ENTRY_RULE:
        return LEFT_FIELD_RULE
    for i in range(S[p + P_NFIELD + BACKUP]):
        if backups >> i & 1:
            S[p + P_FIELD + ZONE + i * F_SIZE + F_FLAGS] |= DULL
    for i in range(S[p + P_NHAND]):
        if cards >> i & 1:
            put(S, p + P_NBREAK, p + P_BREAK, BREAK_MAX, S[p + P_HAND + i] & CARD)
    for i in range(S[p + P_NHAND] - 1, -1, -1):
        if i == index or cards >> i & 1:
            take(S, p + P_NHAND, p + P_HAND, i)
    say(S, SAYS_PLAYS, seat, card, 0)
    f = enter(S, T, p, card, DULL if kind == BACKUP else 0)
    if not f:
        return LEFT_OVERFLOW
    if S[p + P_NFIELD + BACKUP] > S[S_MAX_BACKUPS]:
        return LEFT_LIMIT
    if T[q + Q_LIGHT_DARK] >= 0:
        for z in range(3):
            for i in range(S[p + P_NFIELD + z]):
                g = p + P_FIELD + z * ZONE + i * F_SIZE
                if (
                    g != f
                    and T[(S[g + F_CARD] & PRINTING) * Q_SIZE + Q_LIGHT_DARK] >= 0
                ):
                    return LEFT_LIMIT
    if reacts(S, T, f, ON_ENTER) or anybody_reacts(S, T, ON_ANY_ENTER):
        return LEFT_TRIGGER
    return DONE


def act(S, T, code, cards, who):
    """Do what the action says, before priority is settled again."""
    kind = code & ~CARD
    step, seat = S[S_STEP], decider(S)
    if kind == DO_PLAY:
        S[S_INTENT] = NONE
        return play_card(S, T, seat, code, cards)
    if kind == DO_ABILITY:
        return LEFT_ABILITY
    if kind == DO_ATTACK or kind == DO_PARTY:
        if step == ATTACK_DECLARATION:
            return attack(S, T, code, who)
        S[S_INTENT] = TO_ATTACK
        S[S_INTENT_ACTION] = code
        return pass_priority(S, T, seat, who)
    if kind == DO_BLOCK:
        return block(S, T, code & CARD, who)
    if kind == DO_END_TURN:
        S[S_INTENT] = TO_END_TURN
        return pass_priority(S, T, seat, who)
    if kind == DO_DISCARD:
        return discard(S, T, cards)
    if step == BLOCKER_DECLARATION:
        say(S, SAYS_NO_BLOCK, 0, 0, 0)
        open_step(S, BLOCK_RESPONSE)
        return DONE
    if step == ATTACK_DECLARATION:
        if field_has(S, T, S_PLAYERS + seat * P_SIZE, Q_FLAGS) & MUST_ATTACK:
            if ask(ASK_MUST_ATTACK, 0, 0):
                return LEFT_FIELD_RULE
        end_attack_phase(S, NONE)
        return DONE
    if S[S_PHASE] == ATTACK and step == NONE:
        if seat == S[S_TURN_PLAYER] and S[S_NSTACK] == 0:
            S[S_INTENT] = NO_ATTACK
    return pass_priority(S, T, seat, who)
