"""Between a ``Game`` and its block: writing, comparing, naming actions."""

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
from ..state import Permanent, Phase, Step
from . import layout as at
from .printings import Printings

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
#: Where each number of a permanent comes from
NUMBERS = {
    at.F_ENTERED: "entered_turn",
    at.F_ATTACKED: "attacked_turn",
    at.F_ATTACKS: "attacks_this_turn",
    at.F_ATTACK_LIMIT: "attack_limit",
    at.F_USED: "abilities_used_turn",
    at.F_SUPPRESSED: "abilities_suppressed_turn",
    at.F_DAMAGE: "damage",
    at.F_BONUS: "power_bonus",
    at.F_OVERRIDE: "power_override",
    at.F_OVERRIDE_UNTIL: "power_override_until",
    at.F_UNBREAKABLE: "cannot_break_turn",
    at.F_SHIELD: "next_damage_zero_turn",
    at.F_REMOVAL: "break_zone_removal_turn",
}
FLAGS = {
    "dull": at.DULL,
    "frozen": at.FROZEN,
    "temporary_forward": at.TEMPORARY_FORWARD,
    "forward_expires_end_of_turn": at.FORWARD_EXPIRES,
    "skip_next_activation": at.SKIPS_ACTIVATION,
    "state_trigger_pending": at.TRIGGER_PENDING,
    "auto_abilities_suppressed": at.NO_AUTO,
    # Fields that only 6% of permanents use and the block does not have
    "granted_triggers": at.GRANTED,
    "temporary_keywords": at.RARE,
    "granted_abilities": at.RARE,
    "granted_uses_left": at.RARE,
    "lost_keywords": at.RARE,
    "next_damage_reduction": at.RARE,
    "damage_multipliers": at.RARE,
    "temporary_elements": at.RARE,
    "named_element": at.RARE,
    "named_element_turn": at.RARE,
    "power_double_turn": at.RARE,
    "power_double_sources": at.RARE,
    "forward_restore_zone": at.MINOR,
    "once_per_turn_used": at.MINOR,
    "unselectable_elements": at.MINOR,
    "temporary_jobs": at.MINOR,
    "named_job": at.MINOR,
    "named_job_turn": at.MINOR,
    "effect_records": at.MINOR,
}
#: Fields that are written on their own below
OTHERS = ("card", "must_block_attacker", "damaged_by")


class NotFlat(ValueError):
    """The block has no way to say this."""


def _number(value) -> int:
    if value is None:
        return at.NONE
    number = int(value)
    if number != value or number == at.NONE:
        raise NotFlat(f"Not a whole number: {value!r}")
    return number


def _fill(block: array, count: int, start: int, most: int, values: list[int]) -> None:
    if len(values) > most:
        raise NotFlat(f"{len(values)} cards, room for {most}")
    block[count] = len(values)
    block[start : start + len(values)] = array("i", values)


def flatten(game, printings: Printings) -> array:
    """The state of ``game`` as a new block."""
    state, rules = game.state, game.rules
    block = array("i", bytes(4 * at.S_SIZE))
    # Uids: 1, 2, ... in field order. A card that has left has none.
    uids: dict[int, int] = {}
    for player in state.players:
        for name in ZONES:
            for permanent in getattr(player, name):
                uids[id(permanent)] = len(uids) + 1

    def uid(permanent: Permanent | None) -> int:
        return at.NONE if permanent is None else uids.get(id(permanent), 0)

    intent = state.intent
    for position, value in (
        (at.S_TURN, state.turn),
        (at.S_TURN_PLAYER, state.turn_player),
        (at.S_PHASE, PHASES[state.phase]),
        (at.S_STEP, STEPS[state.step]),
        (at.S_PRIORITY, _number(state.response_player)),
        (at.S_PASSED, sum(1 << seat for seat in state.response_passed)),
        (at.S_NSTACK, len(state.stack)),
        (at.S_INTENT, INTENTS[intent[0]] if intent else at.NONE),
        (at.S_ATTACKER, uid(state.attacker)),
        (at.S_BLOCKER, uid(state.blocker)),
        (at.S_DISCARDING, int(state.hand_discard_pending)),
        (at.S_WINNER, _number(state.winner)),
        (at.S_DRAWN, int(state.draw)),
        (at.S_CASTS, len(game.cast_history)),
        (
            at.S_PYTHON_EFFECTS,
            len(game.turn_effects)
            + len(game.delayed_break_watches)
            + len(game.end_of_turn_effects)
            + len(game.ability_resolver.stack),
        ),
        (at.S_NEXT_UID, len(uids) + 1),
        (at.S_DAMAGE_LIMIT, rules.damage_to_lose),
        (at.S_HAND_LIMIT, rules.hand_limit),
        (at.S_MAX_BACKUPS, rules.max_backups),
        (at.S_MAX_TURNS, rules.max_turns),
        (at.S_EX_AT_LIMIT, int(rules.ex_burst_on_lethal_damage)),
    ):
        block[position] = value
    if rules.cp_per_discard != 2 or not (
        rules.enforce_field_limits and rules.require_matching_element
    ):
        raise NotFlat(f"core.py does not have these rules: {rules!r}")
    if intent and intent[0] == "attack":
        block[at.S_INTENT_ACTION], _ = encode(game, intent[1], printings)
    _fill(block, at.S_NPARTY, at.S_PARTY, at.FIELD_MAX, [uid(m) for m in state.party])
    dealt: list[int] = []
    for seat, player in enumerate(state.players):
        p = at.S_PLAYERS + seat * at.P_SIZE
        for zone, count, start, most in (
            (player.deck, at.P_NDECK, at.P_DECK, at.DECK_MAX),
            (player.hand, at.P_NHAND, at.P_HAND, at.HAND_MAX),
            (player.break_zone, at.P_NBREAK, at.P_BREAK, at.BREAK_MAX),
            (player.damage_zone, at.P_NDAMAGE, at.P_DAMAGE, at.DAMAGE_MAX),
            (player.removed_from_game, at.P_NREMOVED, at.P_REMOVED, at.REMOVED_MAX),
        ):
            values = [printings.number(card) for card in zone]
            for viewer in (0, 1):
                known = zone.known_to(viewer) if hasattr(zone, "known_to") else ()
                if known:
                    values = [
                        value | (at.SEEN << viewer if id(card) in known else 0)
                        for value, card in zip(values, zone)
                    ]
            if zone is player.deck:
                values.reverse()
            _fill(block, p + count, p + start, most, values)
        for z, name in enumerate(ZONES):
            zone = getattr(player, name)
            if len(zone) > at.FIELD_MAX:
                raise NotFlat(f"{len(zone)} {name}, room for {at.FIELD_MAX}")
            block[p + at.P_NFIELD + z] = len(zone)
            for i, permanent in enumerate(zone):
                f = p + at.P_FIELD + z * at.ZONE + i * at.F_SIZE
                block[f + at.F_CARD] = printings.number(permanent.card)
                block[f + at.F_UID] = uid(permanent)
                for position, field in NUMBERS.items():
                    block[f + position] = _number(getattr(permanent, field))
                flags = 0
                for field, flag in FLAGS.items():
                    value = getattr(permanent, field)
                    if value is not None and value is not False and value != {}:
                        if value != []:
                            flags |= flag
                block[f + at.F_FLAGS] = flags
                block[f + at.F_MUST_BLOCK] = uid(permanent.must_block_attacker)
                for turn, dealer in permanent.damaged_by:
                    if turn != state.turn:
                        raise NotFlat("Damage of another turn is remembered")
                    dealt += [uid(permanent), uid(dealer)]
    if len(dealt) > 2 * at.DEALT_MAX:
        raise NotFlat("Too many damage dealers in one turn")
    block[at.S_NDEALT] = len(dealt) // 2
    block[at.S_DEALT : at.S_DEALT + len(dealt)] = array("i", dealt)
    return block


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
        if name.startswith("S_") and value < at.S_NDEALT
    }
    known: dict[str, object] = {
        name: block[position] for name, position in names.items()
    }
    for name in ("S_ATTACKER", "S_BLOCKER"):
        known[name] = place(block[names[name]])
    party = block[at.S_PARTY : at.S_PARTY + block[at.S_NPARTY]]
    known["S_PARTY"] = [place(uid) for uid in party]
    known["S_NEXT_UID"] = None
    if block[at.S_INTENT] != at.TO_ATTACK:
        known["S_INTENT_ACTION"] = None
    pairs = block[at.S_DEALT : at.S_DEALT + 2 * block[at.S_NDEALT]]
    dealt = [(place(a), place(b)) for a, b in zip(pairs[::2], pairs[1::2])]
    dealt = [pair for pair in dealt if pair[0] != "gone"]
    known["dealt"] = sorted(dealt, key=lambda pair: str(pair[0]))
    known["S_NDEALT"] = len(dealt)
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


def differences(ours: array, theirs: array) -> list[str]:
    """What two blocks say differently (empty when they are the same state)."""
    a, b = describe(ours), describe(theirs)
    return [f"{key}: {a[key]} != {b[key]}" for key in a if a[key] != b[key]]
