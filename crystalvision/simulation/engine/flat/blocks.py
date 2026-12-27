"""What the numbers of a block stand for: phases and actions, and a comparison of
two blocks in words."""

from __future__ import annotations

from array import array

from ..abilities import ActivateAbility
from ..actions import (
    Attack,
    Block,
    DiscardToHandLimit,
    EndTurn,
    PartyAttack,
    Pass,
    PlayCard,
)
from ..state import Phase, Step
from . import layout as at
from .printings import NotFlat, Printings

PHASES = {
    Phase.ACTIVE: at.ACTIVE,
    Phase.DRAW: at.DRAW,
    Phase.MAIN_1: at.MAIN_1,
    Phase.ATTACK: at.ATTACK,
    Phase.MAIN_2: at.MAIN_2,
    Phase.END: at.END,
}
STEPS = {
    None: at.NONE,
    Step.ATTACK_DECLARATION: at.ATTACK_DECLARATION,
    Step.ATTACK_RESPONSE: at.ATTACK_RESPONSE,
    Step.BLOCKER_DECLARATION: at.BLOCKER_DECLARATION,
    Step.BLOCK_RESPONSE: at.BLOCK_RESPONSE,
    Step.DAMAGE_RESOLUTION: at.DAMAGE_RESOLUTION,
}
INTENTS = {
    "attack": at.TO_ATTACK,
    "end_turn": at.TO_END_TURN,
    "no_attack": at.NO_ATTACK,
}
ZONES = ("forwards", "backups", "monsters")
PHASE_OF = {number: phase for phase, number in PHASES.items()}
STEP_OF = {number: step for step, number in STEPS.items()}
INTENT_OF = {number: name for name, number in INTENTS.items()}


def encode(game, action, printings: Printings) -> tuple[int, int]:
    """The two numbers of an action (``core.play``)."""
    if isinstance(action, PlayCard):
        payment = action.payment
        code = at.DO_PLAY | action.hand_index
        if payment is None:
            return code, 0
        if list(payment.discards) != sorted(payment.discards) or (
            max(payment.discards, default=0) > 30 or action.hand_index > 255
        ):
            raise NotFlat(f"Cannot write {payment!r}")
        backups = sum(1 << i for i in payment.backups)
        return code | backups << 8, sum(1 << i for i in payment.discards)
    if isinstance(action, Attack):
        return at.DO_ATTACK | action.forward_index, 0
    if isinstance(action, PartyAttack):
        indices = action.forward_indices
        if list(indices) != sorted(indices):
            raise NotFlat(f"Cannot write {action!r}")
        return at.DO_PARTY | sum(1 << i for i in indices), 0
    if isinstance(action, Block):
        return at.DO_BLOCK | action.forward_index, 0
    if isinstance(action, DiscardToHandLimit):
        return at.DO_DISCARD, sum(1 << i for i in action.hand_indices)
    if isinstance(action, ActivateAbility):
        source = action.source
        zone = getattr(game.state.players[source.player], source.zone)
        names = printings.abilities[printings.number(zone[source.index].card)]
        if action.ability_id not in names:
            raise NotFlat(f"An ability from another card: {action.ability_id}")
        place = ZONES.index(source.zone) << 16 | source.index << 8
        return at.DO_ABILITY | place | names.index(action.ability_id), 0
    if isinstance(action, Pass):
        return at.DO_PASS, 0
    if isinstance(action, EndTurn):
        return at.DO_END_TURN, 0
    raise NotFlat(f"Cannot write {action!r}")


def decode_attack(code: int) -> Attack | PartyAttack:
    """The declaration that :func:`encode` wrote as ``code``."""
    chosen = code & at.CARD
    if code & ~at.CARD != at.DO_PARTY:
        return Attack(chosen)
    return PartyAttack(tuple([i for i in range(at.FIELD_MAX) if chosen >> i & 1]))


def describe(block: array) -> dict[str, object]:
    """What a block says, without what may differ between equal states: uids
    become places on the field, and room that is not used is left out."""
    places = {at.NONE: None, 0: "gone"}
    for seat in (0, 1):
        p = at.S_PLAYERS + seat * at.P_SIZE
        for z, name in enumerate(ZONES):
            for i in range(block[p + at.P_NFIELD + z]):
                f = p + at.P_FIELD + z * at.ZONE + i * at.F_SIZE
                places[block[f + at.F_UID]] = f"{name} {i} of {seat}"

    def place(uid: int):
        return places.get(uid, "gone")

    names = {
        name: value
        for name, value in vars(at).items()
        if name.startswith("S_") and value < at.S_NNOTES
    }
    known: dict[str, object] = {
        name: block[position] for name, position in names.items()
    }
    for name in ("S_ATTACKER", "S_BLOCKER"):
        known[name] = place(block[names[name]])
    party = block[at.S_PARTY : at.S_PARTY + block[at.S_NPARTY]]
    known["S_PARTY"] = [place(uid) for uid in party]
    known["S_NEXT_UID"] = known["S_NEXT_SERIAL"] = None
    known["S_SELECTS"] = known["S_ASKS"] = None  # who chooses is not in a game's state
    if block[at.S_INTENT] != at.TO_ATTACK:
        known["S_INTENT_ACTION"] = None
    pairs = block[at.S_DEALT : at.S_DEALT + 2 * block[at.S_NDEALT]]
    dealt = [(place(a), place(b)) for a, b in zip(pairs[::2], pairs[1::2])]
    dealt = [pair for pair in dealt if pair[0] != "gone"]
    known["dealt"] = sorted(dealt, key=lambda pair: str(pair[0]))
    known["S_NDEALT"] = len(dealt)
    known["watches"] = [
        (place(watch[0]), watch[1], place(watch[2]), watch[3])
        for i in range(block[at.S_NWATCHES])
        for watch in [block[at.S_WATCHES + i * at.WATCH_SIZE :][: at.WATCH_SIZE]]
    ]
    known["casts"] = list(block[at.S_CASTS :][: 2 * block[at.S_NCASTS]])
    for name, start, count in (
        ("stack", at.S_STACK, block[at.S_NSTACK]),
        ("pending", at.S_PENDING, block[at.S_NPENDING]),
    ):
        entries = [block[start + i * at.E_SIZE :][: at.E_SIZE] for i in range(count)]
        known[name] = [describe_entry(entry, place) for entry in entries]
    for seat in (0, 1):
        p = at.S_PLAYERS + seat * at.P_SIZE
        for name, count, start in (
            ("deck", at.P_NDECK, at.P_DECK),
            ("hand", at.P_NHAND, at.P_HAND),
            ("break zone", at.P_NBREAK, at.P_BREAK),
            ("damage zone", at.P_NDAMAGE, at.P_DAMAGE),
            ("removed", at.P_NREMOVED, at.P_REMOVED),
        ):
            zone = block[p + start : p + start + block[p + count]]
            known[f"{name} of {seat}"] = list(zone)
        for z, name in enumerate(ZONES):
            rows = []
            for i in range(block[p + at.P_NFIELD + z]):
                f = p + at.P_FIELD + z * at.ZONE + i * at.F_SIZE
                row = list(block[f : f + at.F_SIZE])
                row[at.F_UID] = None
                row[at.F_MUST_BLOCK] = place(row[at.F_MUST_BLOCK])
                rows.append(row)
            known[f"{name} of {seat}"] = rows
    return known


def describe_entry(entry: array, place) -> dict[str, object]:
    """What an entry of the stack says."""
    known: dict[str, object] = {
        name: entry[value]
        for name, value in vars(at).items()
        if name.startswith("E_") and value < at.E_SIZE and name != "E_SERIAL"
    }
    known["E_UID"] = place(entry[at.E_UID])
    event = list(entry[at.E_EVENT : at.E_EVENT + at.EV_SIZE])
    members = event[at.EV_MEMBERS :][: event[at.EV_NMEMBERS]]
    event[at.EV_UID] = place(event[at.EV_UID])
    if event[at.EV_WHAT] == at.EVENT_BLOCKS:
        event[at.EV_CAUSER] = place(event[at.EV_CAUSER])
    known["E_EVENT"] = event[: at.EV_MEMBERS], [place(uid) for uid in members]
    known["E_MODES"] = list(entry[at.E_MODES :][: entry[at.E_NMODES]])
    known["E_PICKS"] = list(entry[at.E_PICKS :][: entry[at.E_NPICKS]])
    chosen = entry[at.E_CHOSEN :][: 2 * entry[at.E_NCHOSEN]]
    known["E_CHOSEN"] = [(place(a), b) for a, b in zip(chosen[::2], chosen[1::2])]
    return known


def differences(ours: array, theirs: array) -> list[str]:
    """What two blocks say differently (empty when they are the same state)."""
    a, b = describe(ours), describe(theirs)
    return [f"{key}: {a[key]} != {b[key]}" for key in a if a[key] != b[key]]
