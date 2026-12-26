"""The engine's log lines from the log entries of a block."""

# ruff: noqa: F405
from __future__ import annotations

from array import array

from ..cards import Card
from .arrays import pointer
from .layout import *  # noqa: F403
from .printings import Printings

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


def lines(block: array, printings: Printings, names: tuple[str, str]) -> list[str]:
    """The log lines of the entries in ``block``, as ``GameState.record`` writes
    them. ``names`` are the players'."""
    S, cards = pointer(block), printings.cards
    found = []
    entry, end = S_LOG, S_LOG + S[S_NLOG] * L_SIZE
    while entry < end:
        turn, what = S[entry + L_TURN], S[entry + L_CODE]
        a, b, c = S[entry + L_A], S[entry + L_B], S[entry + L_C]
        entry += L_SIZE
        # The entries of the members of a party follow.
        count = 0
        if what == SAYS_PARTY or what == SAYS_BLOCKS:
            count = b
        elif what == SAYS_TAKES:
            count = 1
        elif what == SAYS_TAKES_PARTY:
            while entry + count * L_SIZE < end and (
                S[entry + count * L_SIZE + L_CODE] == SAYS_MEMBER
            ):
                count += 1
        members = []
        for _ in range(count):
            if what == SAYS_PARTY:
                members.append(code(cards, S[entry + L_A]))
            elif what == SAYS_TAKES_PARTY:
                power = S[entry + L_B]
                members.append(f"{forward(cards, S[entry + L_A])} ({power} power)")
            else:
                members.append(forward(cards, S[entry + L_A]))
            entry += L_SIZE
        if what == SAYS_TURN:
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
        elif what == SAYS_BREAKS:
            text = f"{code(cards, a)} breaks"
        elif what == SAYS_DAMAGE:
            text = f"{names[a]} takes {b} damage ({c})"
        elif what == SAYS_WINS:
            text = f"{names[a]} wins"
        elif what == SAYS_MUST_DISCARD:
            text = f"{names[a]} must discard {b} card(s) to the hand limit"
        elif what == SAYS_DISCARDS:
            text = f"{names[a]} discards {card(cards, b)}"
        elif what in PLAIN:
            text = PLAIN[what]
        else:
            raise ValueError(f"No words for log entry {what}")
        found.append(f"[turn {turn}] {text}")
    return found


def card(cards: list, number: int) -> str:
    found: Card = cards[number & PRINTING]
    return f"{found.code} {found.name}"


def code(cards: list, number: int) -> str:
    found: Card = cards[number & PRINTING]
    return found.code


def forward(cards: list, number: int) -> str:
    return f"{card(cards, number)} (Forward)"
