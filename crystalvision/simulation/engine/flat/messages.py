"""The engine's log lines from the log entries of a block."""

# ruff: noqa: F405
from __future__ import annotations

from array import array

from ..abilities import _ability_name
from ..cards import Card
from .arrays import pointer
from .layout import *  # noqa: F403
from .printings import ELEMENTS, Printings
from .waiting import KEYWORD_OF, ability_label

PLAIN = {
    SAYS_NO_BLOCK: "No block is declared",
    SAYS_BLOCKER_GONE: (
        "The blocking Forward left the field: the attack stays blocked "
        "and deals no damage"
    ),
    SAYS_BOTH_LOSE: "Both players are defeated; draw",
    SAYS_TURN_LIMIT: "Turn limit reached",
    SAYS_ATTACK_ENDS: "Attack phase ends",
    SAYS_ATTACK_GONE: "The attack ends: no attacking Forward remains",
    SAYS_NOT_LEGAL: "The declared attack is no longer legal",
}
#: What happens to a card, after its code
MOVES = {
    SAYS_BREAKS: "breaks",
    SAYS_RETURNS: "returns to hand",
    SAYS_FOR_COST: "is discarded to pay an ability cost",
    SAYS_BACKUP_FOR_COST: "is put in the Break Zone to pay an ability cost",
    SAYS_LEAVES: "is discarded",
    SAYS_REMOVED_CARD: "is removed from the game",
    SAYS_ENTERS: "is put onto the field",
    SAYS_CANNOT_ENTER: "cannot be played onto the field",
    SAYS_ON_TOP: "is put on top of the deck",
    SAYS_AT_BOTTOM: "is put at the bottom of the deck",
    SAYS_TO_BREAK: "is put into the Break Zone",
    SAYS_IN_BREAK: "is put in the Break Zone",
    SAYS_BURST: "EX Burst resolves",
}
#: What happens to a Summon or an ability
WAITS = {
    SAYS_ON_STACK: "is put on the stack",
    SAYS_RESOLVES: "resolves",
    SAYS_REMOVED: "has no legal target and is removed",
}
#: What an effect does
EFFECTS = {
    SAYS_NO_TARGET: "no legal target",
    SAYS_NO_MODE: "no mode can be selected",
    SAYS_NONE_CHOSEN: "chooses no target",
    SAYS_CANCELLED: "no valid target remains; it is cancelled",
    SAYS_STOPPED: "its effect is cancelled",
    SAYS_FINDS_NONE: "searches; finds no matching card",
}
VERBS = {
    SAYS_DULLS: "dulls",
    SAYS_ACTIVATES: "activates",
    SAYS_FREEZES: "freezes",
    SAYS_DESTROYS: "breaks",
    SAYS_NOT_BROKEN: "cannot break",
    SAYS_NOT_DULLED: "cannot dull",
}
ZONE_NAMES = {
    TEXT_HAND: "hand",
    TEXT_DECK: "deck",
    TEXT_BREAK_ZONE: "break zone",
    TEXT_REMOVED_FROM_GAME: "removed from game",
}
KINDS = {1 << FORWARD: "Forward", 1 << BACKUP: "Backup", 1 << MONSTER: "Monster"}
COSTS = {
    PAID_DULL: "dull source",
    PAID_SOURCE: "put source in Break Zone",
    PAID_REMOVED: "remove source from the game",
}


def lines(block: array, printings: Printings, names: tuple[str, str]) -> list[str]:
    """The log lines of the entries in ``block``, as ``GameState.record`` writes
    them. ``names`` are the players'."""
    S, cards = pointer(block), printings.cards
    found = []
    entry, end = S_LOG, S_LOG + S[S_NLOG] * L_SIZE
    while entry < end:
        turn, what = S[entry + L_TURN], S[entry + L_CODE]
        a, b, c = S[entry + L_A], S[entry + L_B], S[entry + L_C]
        by = S[entry + L_BY]
        entry += L_SIZE
        # The entries of the members of a party follow, or those of the targets or of
        # the parts of a cost.
        count = 0
        if what == SAYS_PARTY or what == SAYS_BLOCKS or what == SAYS_MILLS:
            count = b
        elif what == SAYS_CHOOSES or what == SAYS_USES or what == SAYS_SELECTS:
            count = a
        elif what == SAYS_TAKES:
            count = 1
        elif what == SAYS_TAKES_PARTY:
            while entry + count * L_SIZE < end and (
                S[entry + count * L_SIZE + L_CODE] == SAYS_MEMBER
            ):
                count += 1
        members = [printings.texts[a]] if what == SAYS_MODE else []
        for _ in range(count):
            if what == SAYS_PARTY:
                members.append(code(cards, S[entry + L_A]))
            elif what == SAYS_TAKES_PARTY:
                power = S[entry + L_B]
                members.append(f"{forward(cards, S[entry + L_A])} ({power} power)")
            elif what == SAYS_CHOOSES:
                members.append(label(cards, S[entry + L_A]))
            elif what == SAYS_MILLS or what == SAYS_SELECTS:
                members.append(card(cards, S[entry + L_A]))
            elif what == SAYS_USES:
                members.append(cost(cards, S[entry + L_A], S[entry + L_B]))
            else:
                members.append(forward(cards, S[entry + L_A]))
            entry += L_SIZE
        if by:
            text = about_effect(cards, what, by, a, b, c, members)
        elif what == SAYS_TURN:
            text = f"Turn for {names[a]}"
        elif what == SAYS_PLAYS:
            text = f"{names[a]} plays {card(cards, b)}"
        elif what == SAYS_ATTACKS:
            text = f"{names[a]} attacks with {code(cards, b)}"
        elif what == SAYS_PARTY:
            text = f"{names[a]} attacks with a party of {', '.join(members)}"
        elif what == SAYS_BLOCKS:
            if count > 1:
                blocked = "party attack by " + ", ".join(members)
            else:
                blocked = members[0] if members else "attacking Forward"
            text = f"{forward(cards, a)} blocks {blocked}"
        elif what == SAYS_UNBLOCKED:
            text = f"Unblocked attack on {names[a]}"
        elif what == SAYS_TAKES or what == SAYS_TAKES_PARTY:
            source = ", ".join(members)
            if what == SAYS_TAKES_PARTY:
                source = "party attack by " + source
            text = (
                f"{forward(cards, a)} takes {b} damage from {source}"
                f" [{c} requested; {b} applied]"
            )
        elif what in MOVES:
            text = f"{code(cards, a)} {MOVES[what]}"
        elif what in WAITS:
            text = f"{waiting(printings, a, b, c)} {WAITS[what]}"
        elif what == SAYS_NO_DAMAGE:
            text = f"Damage to {names[a]} becomes 0"
        elif what == SAYS_DAMAGE:
            text = f"{names[a]} takes {b} damage ({c})"
        elif what == SAYS_WINS:
            text = f"{names[a]} wins"
        elif what == SAYS_MUST_DISCARD:
            text = f"{names[a]} must discard {b} card(s) to the hand limit"
        elif what == SAYS_DISCARDS:
            text = f"{names[a]} discards {card(cards, b)}"
        elif what == SAYS_TO_HAND:
            text = f"{code(cards, b)} is added to {names[a]}'s hand"
            if c:
                text += f" from the {ZONE_NAMES[c]}"
        elif what == SAYS_MILLS:
            text = (
                f"{names[a]} puts the top {b} card(s) of their deck into the Break "
                f"Zone: {', '.join(members)}"
            )
        elif what == SAYS_FROM_HAND:
            text = f"{code(cards, b)} is discarded from hand"
        elif what == SAYS_DRAWS:
            text = f"{names[a]} draws {b} card(s)"
        elif what == SAYS_CANNOT_DRAW:
            text = f"{names[a]} cannot draw from an empty deck"
        elif what in PLAIN:
            text = PLAIN[what]
        else:
            raise ValueError(f"No words for log entry {what}")
        found.append(f"[turn {turn}] {text}")
    return found


def about_effect(cards, what, by, a, b, c, members) -> str:
    """What an effect ``by`` a card does."""
    source: Card = cards[by & PRINTING]
    if what == SAYS_USES:
        elements = sorted([part for part in members if part in ELEMENTS])
        others = [part for part in members if part not in ELEMENTS]
        text = "activates"
        if members:
            text += "; paid " + ", ".join(elements + others)
    elif what == SAYS_CHOOSES:
        text = f"chooses {', '.join(members)}"
    elif what in EFFECTS:
        text = EFFECTS[what]
    elif what == SAYS_FINDS:
        text = f"searches; chooses {card(cards, a)}"
    elif what == SAYS_FROM_BREAK:
        text = f"chooses {card(cards, a)} from the Break Zone"
    elif what == SAYS_MODE:
        text = f'selects "{members[0]}"'
    elif what == SAYS_REMOVES_KEYWORD:
        text = f"removes {label(cards, a)} {KEYWORD_OF[b]} until end of turn"
    elif what == SAYS_SELECTS:
        text = f"chooses {', '.join(members)} in the {ZONE_NAMES[b]}"
    elif what == SAYS_NONE_BROKEN:
        kind = KINDS.get(a, "Character")
        limit = f" of cost {b} or less" if b != -NONE else ""
        text = f"no {kind}{limit} in Break Zone"
    elif what in VERBS:
        text = f"{VERBS[what]} {label(cards, a)}"
        if what == SAYS_NOT_BROKEN or what == SAYS_NOT_DULLED:
            text += " [protected]"
    elif what == SAYS_NOT_VALID:
        text = f"{label(cards, a)} is no longer a valid target"
    elif what == SAYS_DEALS:
        text = f"deals damage to {label(cards, a)} [{b} requested; {c} applied]"
    elif what == SAYS_GIVES:
        text = f"gives {label(cards, a)} {b:+d} power"
    elif what == SAYS_SETS:
        text = f"sets power {label(cards, a)} to {b}"
    elif what == SAYS_GRANTS:
        text = f"grants {label(cards, a)} {KEYWORD_OF[b]} [duration=end_of_turn]"
    else:
        raise ValueError(f"No words for log entry {what}")
    return f"{card(cards, by)} - {_ability_name(source)}: {text}"


def waiting(printings: Printings, number: int, kind: int, ability: int) -> str:
    """A Summon or an ability, as the stack calls it."""
    if kind == IS_ABILITY:
        return ability_label(printings, number & PRINTING, ability)[0]
    of = " (Summon)" if kind == IS_SUMMON else " auto-ability"
    return card(printings.cards, number) + of


def cost(cards: list, what: int, number: int) -> str:
    """A part of what an ability costs."""
    if what == PAID_CP:
        return ELEMENTS[number]
    if what == PAID_SPECIAL:
        return f"discard {card(cards, number)} for Special"
    if what == PAID_CARD:
        return f"discard {card(cards, number)}"
    if what == PAID_BACKUP:
        return f"sacrifice {card(cards, number)}"
    return COSTS[what]


def label(cards: list, number: int) -> str:
    found: Card = cards[number & PRINTING]
    return f"{found.code} {found.name} ({found.card_type})"


def card(cards: list, number: int) -> str:
    found: Card = cards[number & PRINTING]
    return f"{found.code} {found.name}"


def code(cards: list, number: int) -> str:
    found: Card = cards[number & PRINTING]
    return found.code


def forward(cards: list, number: int) -> str:
    return f"{card(cards, number)} (Forward)"
