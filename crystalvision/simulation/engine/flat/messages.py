"""The engine's log lines from the log entries of a block."""

from __future__ import annotations

from array import array

from . import layout as at
from .printings import Printings


def lines(block: array, printings: Printings, names: tuple[str, str]) -> list[str]:
    """The log lines of the entries in ``block``, as ``GameState.record`` writes
    them. ``names`` are the players'."""
    entries = []
    for i in range(block[at.S_NLOG]):
        start = at.S_LOG + i * at.L_SIZE
        entries.append(block[start : start + at.L_SIZE])

    def card(number: int) -> str:
        found = printings.cards[number & at.PRINTING]
        return f"{found.code} {found.name}"

    def code(number: int) -> str:
        return printings.cards[number & at.PRINTING].code

    def forward(number: int) -> str:
        return f"{card(number)} (Forward)"

    found: list[str] = []
    position = 0

    def members(count: int) -> list[tuple[int, int]]:
        nonlocal position
        rows = entries[position : position + count]
        position += count
        return [(row[at.L_A], row[at.L_B]) for row in rows]

    while position < len(entries):
        turn, what, a, b, c = entries[position]
        position += 1
        if what == at.SAYS_TURN:
            text = f"Turn for {names[a]}"
        elif what == at.SAYS_PLAYS:
            text = f"{names[a]} plays {card(b)}"
        elif what == at.SAYS_ATTACKS:
            text = f"{names[a]} attacks with {code(b)}"
        elif what == at.SAYS_PARTY:
            codes = ", ".join(code(number) for number, _ in members(b))
            text = f"{names[a]} attacks with a party of {codes}"
        elif what == at.SAYS_NO_BLOCK:
            text = "No block is declared"
        elif what == at.SAYS_BLOCKS:
            labels = [forward(number) for number, _ in members(b)]
            if len(labels) > 1:
                blocked = "party attack by " + ", ".join(labels)
            else:
                blocked = labels[0] if labels else "attacking Forward"
            text = f"{forward(a)} blocks {blocked}"
        elif what == at.SAYS_UNBLOCKED:
            text = f"Unblocked attack on {names[a]}"
        elif what == at.SAYS_BLOCKER_GONE:
            text = (
                "The blocking Forward left the field: the attack stays blocked "
                "and deals no damage"
            )
        elif what in (at.SAYS_TAKES, at.SAYS_TAKES_PARTY):
            if what == at.SAYS_TAKES:
                source = forward(members(1)[0][0])
            else:
                rows = []
                while position < len(entries) and (
                    entries[position][at.L_CODE] == at.SAYS_MEMBER
                ):
                    rows += members(1)
                source = "party attack by " + ", ".join(
                    f"{forward(number)} ({power} power)" for number, power in rows
                )
            text = (
                f"{forward(a)} takes {b} damage from {source}"
                f" [{c} requested; {b} applied]"
            )
        elif what == at.SAYS_BREAKS:
            text = f"{code(a)} breaks"
        elif what == at.SAYS_DAMAGE:
            text = f"{names[a]} takes {b} damage ({c})"
        elif what == at.SAYS_WINS:
            text = f"{names[a]} wins"
        elif what == at.SAYS_BOTH_LOSE:
            text = "Both players are defeated; draw"
        elif what == at.SAYS_MUST_DISCARD:
            text = f"{names[a]} must discard {b} card(s) to the hand limit"
        elif what == at.SAYS_DISCARDS:
            text = f"{names[a]} discards {card(b)}"
        elif what == at.SAYS_TURN_LIMIT:
            text = "Turn limit reached"
        elif what == at.SAYS_ATTACK_ENDS:
            text = "Attack phase ends"
        elif what == at.SAYS_ATTACK_GONE:
            text = "The attack ends: no attacking Forward remains"
        elif what == at.SAYS_NOT_LEGAL:
            text = "The declared attack is no longer legal"
        else:
            raise ValueError(f"No words for log entry {what}")
        found.append(f"[turn {turn}] {text}")
    return found
