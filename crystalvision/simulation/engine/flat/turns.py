"""Combat, turns, priority and actions on a block, as in ``core.py``."""

# ruff: noqa: F405
from .board import *  # noqa: F403
from .core import *  # noqa: F403
from .effects import *  # noqa: F403
from .layout import *  # noqa: F403


# ----------------------------------------------------------------------
# Combat
# ----------------------------------------------------------------------
def begin_attack_phase(S, T):
    if S[S_PHASE] == ATTACK:
        return DONE
    S[S_PHASE] = ATTACK
    event(S, EVENT_ATTACK_PHASE, S[S_TURN_PLAYER], NONE, 0)
    return collect(S, T)


def attack(S, T, code, who):
    """Declare an attack or a party attack."""
    seat = S[S_TURN_PLAYER]
    p = S_PLAYERS + seat * P_SIZE
    left = begin_attack_phase(S, T)
    if left:
        return left
    board = field_has(S, T, p, Q_FLAGS)
    board |= field_has(S, T, S_PLAYERS + (1 - seat) * P_SIZE, Q_FLAGS)
    party = code & ~CARD == DO_PARTY
    chosen = code & CARD
    n = 0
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
    for i in range(n):
        event(S, EVENT_ATTACKS, seat, S[who[i] + F_UID], S[who[i] + F_CARD])
        if party:
            S[S_EVENT + EV_FLAGS] = AS_PARTY
        left = collect(S, T)
        if left:
            return left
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
    event(S, EVENT_BLOCKS, 1 - S[S_TURN_PLAYER], S[f + F_UID], S[f + F_CARD])
    S[S_EVENT + EV_CAUSER] = S[S_ATTACKER]
    if n > MEMBERS_MAX:
        return LEFT_LIMIT
    S[S_EVENT + EV_NMEMBERS] = n
    for i in range(n):
        S[S_EVENT + EV_MEMBERS + i] = who[i]
        say(S, SAYS_MEMBER, S[find(S, who[i]) + F_CARD], 0, 0)
    left = collect(S, T)
    if left:
        return left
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


def burst(S, T, R, seat, card):
    """The EX Burst of a card that ``seat`` took as damage, if they use it."""
    q, how = (card & PRINTING) * Q_SIZE, S[S_SELECTS + seat]
    if how == OTHERWISE:
        return LEFT_EX_BURST
    if how == DRAWS_LOTS and not ask_engine(ASK_COIN, 0, 0):
        return DONE
    if how == AIMS and only_hurts_itself(S, T, card, seat):
        return DONE
    summon = T[q + Q_KIND] == SUMMON
    handler = T[q + Q_ON + (ON_PLAY_HANDLER if summon else ON_EX_BURST_HANDLER)]
    if not handler:
        return DONE
    if not T[handler + H_PROGRAM]:
        return LEFT_SCRIPT
    r = open_frame(R)
    if not r:
        return LEFT_LIMIT
    R[r + E_KIND] = IS_SUMMON if summon else IS_ABILITY
    R[r + E_SEAT] = seat
    R[r + E_CARD] = card
    R[r + E_UID] = NONE
    R[r + E_HANDLER] = handler
    say(S, SAYS_BURST, card, 0, 0)
    left = perform(S, T, R)
    close_frame(R)
    return left


def hit_player(S, T, R, who):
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
        left = burst(S, T, R, seat, card)
        if left:
            return left
    event(S, EVENT_DAMAGED, seat, NONE, 0)
    left = collect(S, T)
    if left:
        return left
    say(S, SAYS_DAMAGE, seat, 1, S[p + P_NDAMAGE])
    if S[p + P_NDAMAGE] >= S[S_DAMAGE_LIMIT]:
        win(S, 1 - seat)
    for i in range(n):
        f = find(S, who[i])
        if f:
            event(S, EVENT_DAMAGES, 1 - seat, who[i], S[f + F_CARD])
            left = collect(S, T)
            if left:
                return left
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
                if flags & (RARE | MINOR) and not flags & PASSING:
                    return LEFT_RARE
                S[f + F_FLAGS] = flags & ~(RARE | MINOR | PASSING | NOTED)
                S[f + F_KEYWORDS] = S[f + F_ONCE] = 0
                S[f + F_DAMAGE] = S[f + F_BONUS] = 0
                S[f + F_USED] = S[f + F_MUST_BLOCK] = NONE
                if S[f + F_ATTACK_LIMIT] > 1:
                    S[f + F_ATTACK_LIMIT] = 1
                if S[f + F_OVERRIDE_UNTIL] == turn:
                    S[f + F_OVERRIDE] = S[f + F_OVERRIDE_UNTIL] = NONE
                if S[f + F_SUPPRESSED] == turn:
                    S[f + F_SUPPRESSED] = NONE
    S[S_NCASTS] = S[S_NDEALT] = S[S_NNOTES] = 0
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
    event(S, EVENT_MAIN_1, seat, NONE, 0)
    return collect(S, T)


# ----------------------------------------------------------------------
# Priority (CR 11.1)
# ----------------------------------------------------------------------
def pass_priority(S, T, R, seat, who):
    """``seat`` forfeits priority; when both have, the step ends."""
    S[S_PASSED] |= 1 << seat
    if not S[S_PASSED] >> (1 - seat) & 1:
        S[S_PRIORITY] = 1 - seat
        return DONE
    S[S_PASSED] = 0
    if S[S_NSTACK]:
        return resolve(S, T, R)
    S[S_PRIORITY] = NONE
    return end_step(S, T, R, who)


def end_step(S, T, R, who):
    """Both players passed on an empty stack."""
    phase, step, intent = S[S_PHASE], S[S_STEP], S[S_INTENT]
    p = S_PLAYERS + S[S_TURN_PLAYER] * P_SIZE
    if phase == MAIN_1:
        S[S_STEP] = NONE
        return begin_attack_phase(S, T)
    if phase == MAIN_2:
        S[S_INTENT] = NONE
        return end_turn(S, T)
    if step == NONE:
        S[S_INTENT] = NONE
        if intent == TO_ATTACK:
            return attack_if_legal(S, T, who)
        if field_has(S, T, p, Q_FLAGS) & MUST_ATTACK and ask(S, ASK_MUST_ATTACK, 0, 0):
            return LEFT_FIELD_RULE
        end_attack_phase(S, NONE if intent == NONE else TO_END_TURN)
    elif step == ATTACK_RESPONSE:
        if attackers(S, who):
            S[S_STEP] = BLOCKER_DECLARATION
        else:
            say(S, SAYS_ATTACK_GONE, 0, 0, 0)
            end_combat(S)
    elif step == BLOCK_RESPONSE:
        if S[S_BLOCKER] != NONE:
            left = battle(S, T, who)
        else:
            left = hit_player(S, T, R, who)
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
def cast(S, D, T, R, seat, card):
    """A paid Summon goes on the stack (``Game.cast_summon``)."""
    n = S[S_NCASTS]
    if n >= CASTS_MAX:
        return LEFT_LIMIT
    S[S_CASTS + 2 * n] = seat
    S[S_CASTS + 2 * n + 1] = card
    S[S_NCASTS] = n + 1
    event(S, EVENT_SUMMON, seat, NONE, card)
    left = collect(S, T)
    if left:
        return left
    r = open_frame(R)
    R[r + E_KIND] = IS_SUMMON
    R[r + E_SEAT] = seat
    R[r + E_CARD] = card
    R[r + E_UID] = NONE
    R[r + E_HANDLER] = T[(card & PRINTING) * Q_SIZE + Q_ON + ON_PLAY_HANDLER]
    return use(S, D, T, R)


def use(S, D, T, R):
    """The Summon or ability of the frame, which was paid for, goes on the stack and
    its controller regains priority."""
    left = declare(S, D, T, R)
    if left:
        return left
    push(S, R)
    S[S_PASSED] = 0
    S[S_PRIORITY] = R[R[0] + E_SEAT]
    close_frame(R)
    return DONE


def pay_hand(S, p, chosen, says):
    """Put hand cards into the Break Zone for an ability, the last one first."""
    for i in range(S[p + P_NHAND] - 1, -1, -1):
        if chosen >> i & 1:
            card = take(S, p + P_NHAND, p + P_HAND, i)
            put(S, p + P_NBREAK, p + P_BREAK, BREAK_MAX, card)
            say(S, says, card, 0, 0)


def say_paid(S, T, p, a, out, card, spent):
    """How an ability is paid for: one entry for each part."""
    j = S[S_NLOG]
    tell(S, SAYS_USES, card, 0, 0, 0)
    for i in range(spent):
        if out[PAY_CP + i] < 8:
            say(S, SAYS_PAID, PAID_CP, out[PAY_CP + i], 0)
    if out[PAY_SPECIAL] != NONE:
        say(S, SAYS_PAID, PAID_SPECIAL, S[p + P_HAND + out[PAY_SPECIAL]] & CARD, 0)
    if out[PAY_DISCARD] != NONE:
        say(S, SAYS_PAID, PAID_CARD, S[p + P_HAND + out[PAY_DISCARD]] & CARD, 0)
    if out[PAY_SACRIFICE] != NONE:
        f = p + P_FIELD + ZONE + out[PAY_SACRIFICE] * F_SIZE
        say(S, SAYS_PAID, PAID_BACKUP, S[f + F_CARD], 0)
    if T[a + A_FLAGS] & DULLS:
        say(S, SAYS_PAID, PAID_DULL, 0, 0)
    if T[a + A_FLAGS] & SPENDS_SOURCE:
        say(S, SAYS_PAID, PAID_SOURCE, 0, 0)
    if T[a + A_FLAGS] & REMOVES_SOURCE:
        say(S, SAYS_PAID, PAID_REMOVED, 0, 0)
    if not S[S_QUIET] and not S[S_OVERFLOW]:
        S[S_LOG + j * L_SIZE + L_A] = S[S_NLOG] - j - 1


def activate(S, D, T, R, code, out):
    """Use an ability of a Character, paid with ``out`` (``resolve_activation``)."""
    seat = decider(S)
    p = S_PLAYERS + seat * P_SIZE
    z, i, j = (code & CARD) >> 16, (code & CARD) >> 8 & 255, code & 255
    f = p + P_FIELD + z * ZONE + i * F_SIZE
    card, uid = S[f + F_CARD] & CARD, S[f + F_UID]
    a = (card & PRINTING) * Q_SIZE + Q_ABILITIES + j * A_SIZE
    flags = T[a + A_FLAGS]
    if flags & (ODD | X_COST):
        return LEFT_COST
    if S[p + P_NHAND] > HAND_BITS:
        return LEFT_LIMIT
    say_paid(S, T, p, a, out, card, out[PAY_SPENT])
    for k in range(S[p + P_NFIELD + BACKUP]):
        if out[PAY_BACKUPS] >> k & 1:
            S[p + P_FIELD + ZONE + k * F_SIZE + F_FLAGS] |= DULL
    cards = out[PAY_DISCARDS]
    if out[PAY_SPECIAL] != NONE:
        cards |= 1 << out[PAY_SPECIAL]
    if out[PAY_DISCARD] != NONE:
        cards |= 1 << out[PAY_DISCARD]
    pay_hand(S, p, cards, SAYS_FOR_COST)
    left = DONE
    if out[PAY_SACRIFICE] != NONE:
        g = p + P_FIELD + ZONE + out[PAY_SACRIFICE] * F_SIZE
        left = depart(
            S, T, g, TEXT_BREAK_ZONE, SAYS_BACKUP_FOR_COST, False, BY_NOTHING, NONE
        )
    f = find(S, uid)
    if left or not f:
        return left if left else LEFT_LIMIT
    if flags & DULLS:
        S[f + F_FLAGS] |= DULL
    if flags & ONCE:
        S[f + F_USED] = S[S_TURN]
    if flags & SPENDS_SOURCE:
        left = depart(S, T, f, TEXT_BREAK_ZONE, SAYS_LEAVES, False, BY_NOTHING, NONE)
    elif flags & REMOVES_SOURCE:
        zone = TEXT_REMOVED_FROM_GAME
        left = depart(S, T, f, zone, SAYS_REMOVED_CARD, False, BY_NOTHING, NONE)
    if left:
        return left
    r = open_frame(R)
    R[r + E_KIND] = IS_ABILITY
    R[r + E_SEAT] = seat
    R[r + E_CARD] = card
    R[r + E_UID] = uid
    R[r + E_HANDLER] = T[a + A_HANDLER]
    R[r + E_ABILITY] = j
    R[r + E_SPECIAL] = flags & SPECIAL != 0
    return use(S, D, T, R)


def play_card(S, D, T, R, seat, code, cards):
    """Play a card from hand, paid with Backups and discards."""
    p = S_PLAYERS + seat * P_SIZE
    index, backups = code & 255, code >> 8 & 0xFFFF
    card = S[p + P_HAND + index] & CARD
    q = (card & PRINTING) * Q_SIZE
    kind = T[q + Q_KIND]
    if S[p + P_NHAND] > HAND_BITS:
        return LEFT_LIMIT
    board = field_has(S, T, S_PLAYERS, Q_FLAGS) | T[q + Q_FLAGS]
    board |= field_has(S, T, S_PLAYERS + P_SIZE, Q_FLAGS)
    if board & ENTRY_RULE and kind != SUMMON:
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
    if kind == SUMMON:
        return cast(S, D, T, R, seat, card)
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
    event(S, EVENT_ENTERS, S[S_TURN_PLAYER], S[f + F_UID], card)
    S[S_EVENT + EV_CAUSER] = seat
    S[S_EVENT + EV_ZONE] = TEXT_HAND
    return collect(S, T)


def act(S, D, T, R, code, cards, out, who):
    """Do what the action says, before priority is settled again. ``out`` is what an
    ability is paid with, ``cards`` the hand cards that pay for a card."""
    kind = code & ~CARD
    step, seat = S[S_STEP], decider(S)
    if kind == DO_PLAY:
        S[S_INTENT] = NONE
        return play_card(S, D, T, R, seat, code, cards)
    if kind == DO_ABILITY:
        S[S_INTENT] = NONE
        return activate(S, D, T, R, code, out)
    if kind == DO_ATTACK or kind == DO_PARTY:
        if step == ATTACK_DECLARATION:
            return attack(S, T, code, who)
        S[S_INTENT] = TO_ATTACK
        S[S_INTENT_ACTION] = code
        return pass_priority(S, T, R, seat, who)
    if kind == DO_BLOCK:
        return block(S, T, code & CARD, who)
    if kind == DO_END_TURN:
        S[S_INTENT] = TO_END_TURN
        return pass_priority(S, T, R, seat, who)
    if kind == DO_DISCARD:
        return discard(S, T, cards)
    if step == BLOCKER_DECLARATION:
        say(S, SAYS_NO_BLOCK, 0, 0, 0)
        open_step(S, BLOCK_RESPONSE)
        return DONE
    if step == ATTACK_DECLARATION:
        if field_has(S, T, S_PLAYERS + seat * P_SIZE, Q_FLAGS) & MUST_ATTACK:
            if ask(S, ASK_MUST_ATTACK, 0, 0):
                return LEFT_FIELD_RULE
        end_attack_phase(S, NONE)
        return DONE
    if S[S_PHASE] == ATTACK and step == NONE:
        if seat == S[S_TURN_PLAYER] and S[S_NSTACK] == 0:
            S[S_INTENT] = NO_ATTACK
    return pass_priority(S, T, R, seat, who)
