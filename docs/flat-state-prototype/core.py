"""Flat core (prototype): plain Python that Cython also compiles."""

GENERIC = 1
HASTE = 2
BACKATTACK = 4
OWNCOST = 8
FIELDCOST = 16
ANYCP = 32
LOCKS = 64
GRANTS = 128
CONDKEY = 256
LOSEKEY = 512
CANNOTPARTY = 1024
PARTYANY = 2048
PARTYTEXT = 4096
ATTACKLIMIT = 8192
PHASESTART = 16384
LDEXEMPT = 32768
LDEXC = 65536
ODDNEED = 262144
SUMMONCOST = 524288
STATETRIGGER = 1048576
DAMAGEZONE = 2097152
DULL = 1
TEMPFORWARD = 4
RARE = 8
A_TURNONLY = 1
A_ONCE = 2
A_DULL = 4
A_XCOST = 8
A_SPECIAL = 16
A_SACBACKUP = 32
A_DISCARD = 64
A_ODD = 128
A_CONDITION = 256
A_EXCLSAC = 512
Q_FLAGS = 0
Q_POWER = 1
Q_KIND = 2
Q_COST = 3
Q_NEED = 4
Q_COUNT = 5
Q_LD = 6
Q_NNAMES = 7
Q_NABIL = 8
Q_ELEMENTS = 9
Q_CP = 10
Q_NAMES = 11
Q_ABIL = 15
Q_SIZE = 43
A_F_FLAGS = 0
A_F_WINDOW = 1
A_F_NEED = 2
A_F_COUNT = 3
A_F_COST = 4
A_F_DAMAGE = 5
A_F_NAME = 6
A_F_SIZE = 7
F_CARD = 0
F_ENTERED = 1
F_ATTACKED = 2
F_ATTACKS = 3
F_USED = 4
F_SUPPRESSED = 5
F_LIMIT = 6
F_SIDE = 7
F_DAMAGE = 8
F_BONUS = 9
F_OVERRIDE = 10
F_FLAGS = 11
F_SIZE = 12
P_NFIELD = 0
P_NDECK = 3
P_NHAND = 4
P_NBREAK = 5
P_NDAMAGE = 6
P_NREMOVED = 7
P_HAND = 8
P_DECK = 32
P_BREAK = 92
P_DZONE = 192
P_REMOVED = 200
P_FIELD = 300
P_SIZE = 876
S_TURN = 0
S_TP = 1
S_PHASE = 2
S_STEP = 3
S_RESPONSE = 4
S_PASSED = 5
S_NSTACK = 6
S_INTENT = 7
S_RNG = 8
S_PLAYERS = 633
S_SIZE = 2385
SUMMON = 3
FORWARD = 0
PLAY = 16777216
ATTACK = 33554432
PARTY = 50331648
ABILITY = 67108864
PASS = 83886080
ENDTURN = 100663296
FZ = 192


def reachable(total, needed, backups, backups_of, discards, discards_of, capped):
    most = total + 1 if capped else backups + 2 * discards
    for used in range(discards + 1):
        made = 2 * used
        if made > most:
            break
        active = backups if backups < most - made else most - made
        if made + active < total:
            continue
        if (active if active < backups_of else backups_of) + 2 * (
            used if used < discards_of else discards_of
        ) >= needed:
            return True
    return False


def read_sources(S, T, p, C):
    b = d = 0
    for i in range(S[p + P_NFIELD + 1]):
        f = p + P_FIELD + FZ + i * F_SIZE
        q = S[f + F_CARD] * Q_SIZE
        m = (
            0
            if S[f + F_FLAGS] & DULL
            else 63 if T[q + Q_FLAGS] & ANYCP else T[q + Q_ELEMENTS]
        )
        C[3 + i] = m
        b += m != 0
    for i in range(S[p + P_NHAND]):
        m = T[S[p + P_HAND + i] * Q_SIZE + Q_CP]
        C[19 + i] = m
        d += m != 0
    C[0], C[1], C[2] = 1, b, d


def can_pay(S, T, p, C, total, element, needed, capped, nb, nb2, nc, nc2):
    if not C[0]:
        read_sources(S, T, p, C)
    b, d, bo, do = C[1], C[2], 0, 0
    bit = 1 << element if needed else 0
    for i in range(S[p + P_NFIELD + 1]):
        if i == nb or i == nb2:
            b -= C[3 + i] != 0
        else:
            bo += (C[3 + i] & bit) != 0
    for i in range(S[p + P_NHAND]):
        if i == nc or i == nc2:
            d -= C[19 + i] != 0
        else:
            do += (C[19 + i] & bit) != 0
    return reachable(total, needed, b, bo, d, do, capped)


def share_name(T, a, b):
    for i in range(T[a + Q_NNAMES]):
        for j in range(T[b + Q_NNAMES]):
            if T[a + Q_NAMES + i] == T[b + Q_NAMES + j]:
                return True
    return False


def field_flags(S, T, p):
    found = 0
    for z in range(3):
        for i in range(S[p + P_NFIELD + z]):
            found |= T[S[p + P_FIELD + z * FZ + i * F_SIZE] * Q_SIZE + Q_FLAGS]
    return found


def has_haste(S, T, f, both):
    q = S[f + F_CARD] * Q_SIZE
    if S[f + F_SUPPRESSED] == S[S_TURN]:
        return 0
    if S[f + F_FLAGS] & RARE or both & (LOSEKEY | GRANTS) or T[q + Q_FLAGS] & CONDKEY:
        return -1
    return 1 if T[q + Q_FLAGS] & HASTE else 0


def may_attack(S, T, f, both):
    if S[f + F_FLAGS] & DULL:
        return 0
    if S[f + F_FLAGS] & RARE:
        return -1
    if S[f + F_ATTACKED] == S[S_TURN]:
        if T[S[f + F_CARD] * Q_SIZE + Q_FLAGS] & ATTACKLIMIT:
            return -1
        if S[f + F_ATTACKS] >= (S[f + F_LIMIT] if S[f + F_LIMIT] >= 1 else 1):
            return 0
    if S[f + F_ENTERED] == S[S_TURN]:
        return has_haste(S, T, f, both)
    return 1


def parties(S, T, p, E, n_e, left, start, mask, shared, out, n):
    for i in range(start, n_e - left + 1):
        both = shared & T[S[p + P_FIELD + E[i] * F_SIZE] * Q_SIZE + Q_ELEMENTS]
        if left == 1:
            if both:
                out[n] = PARTY | mask | 1 << E[i]
                n += 1
        else:
            n = parties(
                S, T, p, E, n_e, left - 1, i + 1, mask | 1 << E[i], both, out, n
            )
    return n


def usable(S, T, seat, p, z, i, f, q, a, C, both):
    step, flags, window = S[S_STEP], T[a + A_F_FLAGS], T[a + A_F_WINDOW]
    if step < 0:
        if window != 0:
            return 0
    elif (
        window != 0
        and not (window == 1 and step in (1, 3, 4))
        and not (window == 2 and step in (3, 4))
    ):
        return 0
    if flags & A_TURNONLY and seat != S[S_TP]:
        return 0
    if S[p + P_NDAMAGE] < T[a + A_F_DAMAGE]:
        return 0
    if flags & A_ONCE and S[f + F_USED] == S[S_TURN]:
        return 0
    if flags & A_DULL and S[f + F_FLAGS] & DULL:
        return 0
    if flags & A_ODD:
        return -1
    if flags & A_DULL and z != 2 and S[f + F_ENTERED] == S[S_TURN]:
        r = has_haste(S, T, f, both)
        if r <= 0:
            return r
    nb = i if z == 1 else -1
    cost, need, count, capped = (
        T[a + A_F_COST],
        T[a + A_F_NEED],
        T[a + A_F_COUNT],
        not flags & A_XCOST,
    )
    if not can_pay(S, T, p, C, cost, need, count, capped, nb, -1, -1, -1):
        return 0
    if flags & (A_SPECIAL | A_SACBACKUP | A_DISCARD):
        r = 0
        for x in range(S[p + P_NHAND] if flags & A_SPECIAL else 1):
            if flags & A_SPECIAL and not share_name(T, S[p + P_HAND + x] * Q_SIZE, q):
                continue
            for y in range(S[p + P_NFIELD + 1] if flags & A_SACBACKUP else 1):
                if flags & A_EXCLSAC and y == i and z == 1:
                    continue
                for k in range(S[p + P_NHAND] if flags & A_DISCARD else 1):
                    if (
                        flags & A_DISCARD
                        and T[a + A_F_NAME] >= 0
                        and not has_name(T, S[p + P_HAND + k] * Q_SIZE, T[a + A_F_NAME])
                    ):
                        continue
                    if flags & A_DISCARD and flags & A_SPECIAL and x == k:
                        continue
                    if can_pay(
                        S,
                        T,
                        p,
                        C,
                        cost,
                        need,
                        count,
                        capped,
                        nb,
                        y if flags & A_SACBACKUP and y != nb else -1,
                        x if flags & A_SPECIAL else -1,
                        k if flags & A_DISCARD else -1,
                    ):
                        r = 1
                        break
                if r:
                    break
            if r:
                break
        if not r:
            return 0
    return -2 if flags & A_CONDITION else 1


def has_name(T, q, name):
    for i in range(T[q + Q_NNAMES]):
        if T[q + Q_NAMES + i] == name:
            return True
    return False


def legal(S, T, out, C, E):
    """Legal actions at a priority point, as codes; -1: not modelled, below -1: a condition in Lua."""
    seat = S[S_RESPONSE] if S[S_RESPONSE] >= 0 else S[S_TP]
    p, o = S_PLAYERS + seat * P_SIZE, S_PLAYERS + (1 - seat) * P_SIZE
    mine, theirs = field_flags(S, T, p), field_flags(S, T, o)
    both = mine | theirs
    main, prep = S[S_STEP] < 0 and S[S_PHASE] != 1, S[S_STEP] < 0 and S[S_PHASE] == 1
    empty = S[S_NSTACK] == 0
    deploys = main and seat == S[S_TP] and empty
    n = n_e = lua = 0
    C[0] = 0
    for i in range(S[p + P_NHAND]):
        q = S[p + P_HAND + i] * Q_SIZE
        flags = T[q + Q_FLAGS]
        if T[q + Q_KIND] != SUMMON:
            if not deploys and not flags & BACKATTACK:
                continue
            if T[q + Q_KIND] == 1 and S[p + P_NFIELD + 1] >= 5:
                continue
            blocked = False
            for z in range(3):
                for j in range(S[p + P_NFIELD + z]):
                    w = S[p + P_FIELD + z * FZ + j * F_SIZE] * Q_SIZE
                    if (
                        not T[w + Q_FLAGS] & GENERIC
                        and not flags & GENERIC
                        and share_name(T, q, w)
                    ):
                        blocked = True
                    if T[q + Q_LD] >= 0 and T[w + Q_LD] >= 0:
                        if flags & LDEXEMPT or mine & LDEXC:
                            return -1
                        if T[q + Q_LD] == T[w + Q_LD]:
                            blocked = True
            if blocked:
                continue
        if flags & (OWNCOST | ODDNEED) or mine & FIELDCOST or both & SUMMONCOST:
            return -1
        if can_pay(
            S,
            T,
            p,
            C,
            T[q + Q_COST],
            T[q + Q_NEED],
            T[q + Q_COUNT],
            True,
            -1,
            -1,
            i,
            -1,
        ):
            out[n] = PLAY | i
            n += 1
    if seat == S[S_TP] and empty and (prep or main and S[S_PHASE] == 0):
        for i in range(S[p + P_NFIELD]):
            f = p + P_FIELD + i * F_SIZE
            q = S[f + F_CARD] * Q_SIZE
            if T[q + Q_KIND] != FORWARD and not S[f + F_FLAGS] & TEMPFORWARD:
                continue
            r = may_attack(S, T, f, both)
            if r < 0:
                return -1
            if r:
                out[n] = ATTACK | i
                n += 1
                if not (
                    T[q + Q_FLAGS] & CANNOTPARTY and S[f + F_SUPPRESSED] != S[S_TURN]
                ):
                    E[n_e] = i
                    n_e += 1
        if n_e >= 2:
            if mine & (PARTYANY | PARTYTEXT) or S[S_PHASE] != 1 and mine & PHASESTART:
                return -1
            for k in range(2, n_e + 1):
                n = parties(S, T, p, E, n_e, k, 0, 0, 255, out, n)
    if theirs & LOCKS:
        return -1
    for z in range(3):
        for i in range(S[p + P_NFIELD + z]):
            f = p + P_FIELD + z * FZ + i * F_SIZE
            q = S[f + F_CARD] * Q_SIZE
            if S[f + F_FLAGS] & RARE:
                return -1
            if S[f + F_SUPPRESSED] == S[S_TURN]:
                continue
            for j in range(T[q + Q_NABIL]):
                r = usable(
                    S, T, seat, p, z, i, f, q, q + Q_ABIL + j * A_F_SIZE, C, both
                )
                if r == -1:
                    return -1
                if r:
                    lua += r == -2
                    out[n] = ABILITY | z << 16 | i << 8 | j
                    n += 1
    out[n] = ENDTURN if deploys else PASS
    n += 1
    return -2 - 1000 * lua - n if lua else n
