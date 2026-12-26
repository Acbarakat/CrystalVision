"""Between the objects of a game (``state.py``) and its block.

The rules in ``rules.py`` play on objects, those in ``core.py`` on a block. A game
can change over at any decision:

* :meth:`Bridge.write` writes the whole state of a game into the block;
* :meth:`Bridge.read` brings the objects up to date after ``core.py`` changed the
  block. Cards and permanents stay the same objects.

``write`` always writes everything. Only a move that the block cannot play needs it
afterwards, and it is short next to such a move (``measure.py`` times both), so the
objects do not have to remember what changed.

What a block cannot say (17 Backups, half a point of damage) raises
:class:`~.printings.NotFlat`, and what the block of the bridge then holds is
worthless.
"""

# ruff: noqa: F405
from __future__ import annotations

from array import array
from typing import Any

from ..cards import Card
from ..rules import Game
from ..state import GameState, Permanent, PlayerState
from .arrays import identity, pointer
from .blocks import (
    INTENT_OF,
    INTENTS,
    PHASE_OF,
    PHASES,
    STEP_OF,
    STEPS,
    decode_attack,
    encode,
)
from .layout import *  # noqa: F403
from .messages import lines
from .printings import NotFlat, Printings, current_printings


def number(value: Any) -> int:
    """``value`` as a number of the block; None is ``NONE``."""
    if value is None:
        return NONE
    whole = int(value)
    if whole != value or whole <= NONE or whole >= -NONE:
        raise NotFlat(f"Not a number for a block: {value!r}")
    return whole


def kept(old: Any, value: int) -> int | None:
    """What a field that was ``old`` is now, if the block says ``value``. A
    script can have made it a float, which stays one while it is as large."""
    if value == NONE:
        return None
    return old if old == value else value


def uid_of(permanent: Permanent | None, uids: dict[int, int]) -> int:
    return NONE if permanent is None else uids.get(identity(permanent), 0)


def referred(
    uid: int, old: Permanent | None, known: dict[int, Permanent]
) -> Permanent | None:
    """The permanent with this uid. 0 stays the one that had left before."""
    if uid == NONE:
        return None
    return known[uid] if uid else old


def same(ours: list, theirs: Any) -> bool:
    """Whether two lists hold the same objects."""
    if len(ours) != len(theirs):
        return False
    for i in range(len(ours)):
        if ours[i] is not theirs[i]:
            return False
    return True


class Bridge:
    """The block of a game and what connects it to the game's objects.

    ``like`` is the bridge of another copy of the same game: a card then has the
    same number in both blocks.
    """

    __slots__ = ("block", "printings", "cards", "codes", "permanents", "pairs")

    def __init__(self, like: Bridge | None = None) -> None:
        self.block = array("i", bytes(4 * S_SIZE))
        self.printings: Printings | None = None
        # Two copies of a card are two objects, and so two numbers: the printing
        # and ``COPY`` times the place in ``cards``. ``codes``: id(card) -> number
        self.cards: list[Card | None] = [None]
        self.codes: dict[int, int] = {}
        if like is not None:
            self.printings = like.printings
            self.cards = like.cards
            self.codes = like.codes
        #: uid -> permanent, of those on the field
        self.permanents: dict[int, Permanent] = {}
        self.pairs = 0  # entries of S_DEALT that the objects have too

    def code(self, card: Card) -> int:
        """The number of ``card``, a new one if it was not seen before."""
        found = self.codes.get(identity(card))
        if found is None:
            if len(self.cards) >= COPIES_MAX:
                raise NotFlat(f"More than {COPIES_MAX - 1} cards")
            found = self.printings.number(card) + COPY * len(self.cards)
            self.cards.append(card)  # which also keeps its id its own
            self.codes[identity(card)] = found
        return found

    # ------------------------------------------------------------------
    # From the objects to the block
    # ------------------------------------------------------------------
    def write(self, game: Game) -> array:
        """The state of ``game`` as numbers: ``self.block``."""
        state: GameState = game.state
        table = current_printings()
        if table is not self.printings:  # new, or the scripts were read again
            self.printings, self.cards, self.codes = table, [None], {}
        S = pointer(self.block)
        self.permanents = {}
        uids: dict[int, int] = {}
        for seat in range(2):
            player: PlayerState = state.players[seat]
            p = S_PLAYERS + seat * P_SIZE
            self.write_cards(S, player.deck, p + P_NDECK, p + P_DECK, DECK_MAX, 1)
            self.write_cards(S, player.hand, p + P_NHAND, p + P_HAND, HAND_MAX, 0)
            zone = player.break_zone
            self.write_cards(S, zone, p + P_NBREAK, p + P_BREAK, BREAK_MAX, 0)
            zone = player.damage_zone
            self.write_cards(S, zone, p + P_NDAMAGE, p + P_DAMAGE, DAMAGE_MAX, 0)
            zone = player.removed_from_game
            self.write_cards(S, zone, p + P_NREMOVED, p + P_REMOVED, REMOVED_MAX, 0)
            z = 0
            for zone in (player.forwards, player.backups, player.monsters):
                if len(zone) > FIELD_MAX:
                    raise NotFlat(f"{len(zone)} permanents, room for {FIELD_MAX}")
                S[p + P_NFIELD + z] = len(zone)
                f = p + P_FIELD + z * ZONE
                for item in zone:
                    permanent: Permanent = item
                    uid = len(uids) + 1
                    uids[identity(permanent)] = uid
                    self.permanents[uid] = permanent
                    S[f + F_UID] = uid
                    self.write_permanent(S, permanent, f)
                    f += F_SIZE
                z += 1
        S[S_NEXT_UID] = len(uids) + 1
        self.write_references(S, state, uids)
        self.write_numbers(S, state, game)
        return self.block

    def write_cards(self, S, zone, count, start, most, reverse) -> None:
        """A zone of cards. The deck is written bottom card first, so that a draw
        takes the last one."""
        n = len(zone)
        if n > most:
            raise NotFlat(f"{n} cards, room for {most}")
        S[count] = n
        step = -1 if reverse else 1
        i = start + n - 1 if reverse else start
        first = i
        codes = self.codes
        for card in zone:
            number_ = codes.get(identity(card))
            S[i] = self.code(card) if number_ is None else number_
            i += step
        known = getattr(zone, "_known", None)
        if known:  # {seat: {id(card): card}} (HiddenZone)
            for viewer in range(2):
                seen = known.get(viewer)
                if seen:
                    i = first
                    for card in zone:
                        if identity(card) in seen:
                            S[i] += SEEN << viewer
                        i += step

    def write_permanent(self, S, permanent: Permanent, f) -> None:
        """A row, but for what refers to other permanents."""
        S[f + F_CARD] = self.code(permanent.card)
        S[f + F_ENTERED] = number(permanent.entered_turn)
        S[f + F_ATTACKED] = number(permanent.attacked_turn)
        S[f + F_ATTACKS] = number(permanent.attacks_this_turn)
        S[f + F_ATTACK_LIMIT] = number(permanent.attack_limit)
        S[f + F_USED] = number(permanent.abilities_used_turn)
        S[f + F_SUPPRESSED] = number(permanent.abilities_suppressed_turn)
        S[f + F_DAMAGE] = number(permanent.damage)
        S[f + F_BONUS] = number(permanent.power_bonus)
        S[f + F_OVERRIDE] = number(permanent.power_override)
        S[f + F_OVERRIDE_UNTIL] = number(permanent.power_override_until)
        S[f + F_UNBREAKABLE] = number(permanent.cannot_break_turn)
        S[f + F_SHIELD] = number(permanent.next_damage_zero_turn)
        S[f + F_REMOVAL] = number(permanent.break_zone_removal_turn)
        flags = 0
        if permanent.dull:
            flags = DULL
        if permanent.frozen:
            flags |= FROZEN
        if permanent.temporary_forward:
            flags |= TEMPORARY_FORWARD
        if permanent.forward_expires_end_of_turn:
            flags |= FORWARD_EXPIRES
        if permanent.skip_next_activation:
            flags |= SKIPS_ACTIVATION
        if permanent.state_trigger_pending:
            flags |= TRIGGER_PENDING
        if permanent.auto_abilities_suppressed:
            flags |= NO_AUTO
        # 94% of permanents use none of the fields below. The block only says
        # that one is in use, and the core then leaves the move to the engine.
        if permanent.granted_triggers:
            flags |= GRANTED
        if (
            permanent.temporary_keywords
            or permanent.next_damage_reduction
            or permanent.lost_keywords
            or permanent.granted_abilities
            or permanent.granted_uses_left
            or permanent.damage_multipliers
            or permanent.temporary_elements
            or permanent.named_element is not None
            or permanent.named_element_turn is not None
            or permanent.power_double_turn is not None
            or permanent.power_double_sources is not None
        ):
            flags |= RARE
        if (
            permanent.effect_records
            or permanent.once_per_turn_used
            or permanent.unselectable_elements
            or permanent.temporary_jobs
            or permanent.forward_restore_zone is not None
            or permanent.named_job is not None
            or permanent.named_job_turn is not None
        ):
            flags |= MINOR
        S[f + F_FLAGS] = flags

    def write_references(self, S, state: GameState, uids: dict[int, int]) -> None:
        """What refers to permanents. One that has left the field is 0."""
        S[S_ATTACKER] = uid_of(state.attacker, uids)
        S[S_BLOCKER] = uid_of(state.blocker, uids)
        if len(state.party) > FIELD_MAX:
            raise NotFlat(f"A party of {len(state.party)}")
        n = 0
        for member in state.party:
            S[S_PARTY + n] = uid_of(member, uids)
            n += 1
        S[S_NPARTY] = n
        n = 0
        for seat in range(2):
            for z in range(3):
                p = S_PLAYERS + seat * P_SIZE
                f = p + P_FIELD + z * ZONE
                for _ in range(S[p + P_NFIELD + z]):
                    permanent: Permanent = self.permanents[S[f + F_UID]]
                    S[f + F_MUST_BLOCK] = uid_of(permanent.must_block_attacker, uids)
                    for turn, dealer in permanent.damaged_by:
                        if turn != state.turn:
                            raise NotFlat("Damage of another turn is remembered")
                        if n >= DEALT_MAX:
                            raise NotFlat("Too many damage dealers in one turn")
                        S[S_DEALT + 2 * n] = S[f + F_UID]
                        S[S_DEALT + 2 * n + 1] = uid_of(dealer, uids)
                        n += 1
                    f += F_SIZE
        S[S_NDEALT] = n
        self.pairs = n

    def write_numbers(self, S, state: GameState, game: Game) -> None:
        """Turn, phase, priority, what waits, and the rules of the game."""
        S[S_TURN] = number(state.turn)
        S[S_TURN_PLAYER] = state.turn_player
        S[S_PHASE] = PHASES[state.phase]
        S[S_STEP] = STEPS[state.step]
        S[S_PRIORITY] = number(state.response_player)
        passed = 0
        for seat in state.response_passed:
            passed |= 1 << seat
        S[S_PASSED] = passed
        S[S_NSTACK] = len(state.stack)
        intent = state.intent
        S[S_INTENT] = INTENTS[intent[0]] if intent else NONE
        if intent and intent[0] == "attack":
            S[S_INTENT_ACTION] = encode(game, intent[1], self.printings)[0]
        S[S_DISCARDING] = state.hand_discard_pending
        S[S_WINNER] = number(state.winner)
        S[S_DRAWN] = state.draw
        S[S_CASTS] = len(game.cast_history)
        S[S_PYTHON_EFFECTS] = (
            len(game.turn_effects)
            + len(game.delayed_break_watches)
            + len(game.end_of_turn_effects)
            + len(game.ability_resolver.stack)
        )
        S[S_OVERFLOW] = S[S_NLOG] = 0
        rules = game.rules
        if rules.cp_per_discard != 2 or not (
            rules.enforce_field_limits and rules.require_matching_element
        ):
            raise NotFlat(f"core.py does not have these rules: {rules!r}")
        S[S_DAMAGE_LIMIT] = rules.damage_to_lose
        S[S_HAND_LIMIT] = rules.hand_limit
        S[S_MAX_BACKUPS] = rules.max_backups
        S[S_MAX_TURNS] = rules.max_turns
        S[S_EX_AT_LIMIT] = rules.ex_burst_on_lethal_damage

    # ------------------------------------------------------------------
    # From the block to the objects
    # ------------------------------------------------------------------
    def read(self, game: Game) -> None:
        """Bring ``game``, the one written last, up to date with the block.

        ``core.py`` leaves a move to the engine when something would change that
        has no place in the block, so all else stays as it is."""
        state: GameState = game.state
        S = pointer(self.block)
        game._settled_actions = None  # those of the state before
        if S[S_CASTS] == 0:
            game.cast_history = []
        if S[S_TURN] != state.turn:
            self.pairs = 0
        before, now = self.permanents, {}
        for seat in range(2):
            player: PlayerState = state.players[seat]
            p = S_PLAYERS + seat * P_SIZE
            z = 0
            for zone in (player.forwards, player.backups, player.monsters):
                rows = []
                f = p + P_FIELD + z * ZONE
                for _ in range(S[p + P_NFIELD + z]):
                    uid = S[f + F_UID]
                    permanent: Permanent | None = before.get(uid)
                    if permanent is None:
                        permanent = Permanent(
                            self.cards[(S[f + F_CARD] & CARD) // COPY]
                        )
                    self.read_permanent(S, permanent, f)
                    if self.pairs == 0 and permanent.damaged_by:
                        permanent.damaged_by.clear()
                    now[uid] = permanent
                    rows.append(permanent)
                    f += F_SIZE
                if not same(rows, zone):
                    zone[:] = rows
                z += 1
            self.read_cards(S, player.deck, S[p + P_NDECK], p + P_DECK, 1)
            self.read_cards(S, player.hand, S[p + P_NHAND], p + P_HAND, 0)
            self.read_cards(S, player.break_zone, S[p + P_NBREAK], p + P_BREAK, 0)
            self.read_cards(S, player.damage_zone, S[p + P_NDAMAGE], p + P_DAMAGE, 0)
            zone = player.removed_from_game
            self.read_cards(S, zone, S[p + P_NREMOVED], p + P_REMOVED, 0)
        self.permanents = now
        self.read_numbers(S, state)
        self.read_references(S, state, {**before, **now})

    def read_cards(self, S, zone, n, start, reverse) -> None:
        step = -1 if reverse else 1
        i = start + n - 1 if reverse else start
        first, seen, cards = i, 0, []
        for _ in range(n):
            cards.append(self.cards[(S[i] & CARD) // COPY])
            seen |= S[i]
            i += step
        if not same(cards, zone):
            zone[:] = cards
        if seen >= SEEN or getattr(zone, "_known", None):
            for viewer in range(2):
                known: dict[int, Card] = {}
                i = first
                for card in cards:
                    if S[i] & SEEN << viewer:
                        known[identity(card)] = card
                    i += step
                if known != zone._known.get(viewer, {}):
                    zone._known[viewer] = known

    def read_permanent(self, S, permanent: Permanent, f) -> None:
        """A row, but for what refers to other permanents."""
        p = permanent
        p.entered_turn = kept(p.entered_turn, S[f + F_ENTERED])
        p.attacked_turn = kept(p.attacked_turn, S[f + F_ATTACKED])
        p.attacks_this_turn = kept(p.attacks_this_turn, S[f + F_ATTACKS])
        p.attack_limit = kept(p.attack_limit, S[f + F_ATTACK_LIMIT])
        p.abilities_used_turn = kept(p.abilities_used_turn, S[f + F_USED])
        p.abilities_suppressed_turn = kept(
            p.abilities_suppressed_turn, S[f + F_SUPPRESSED]
        )
        p.damage = kept(p.damage, S[f + F_DAMAGE])
        p.power_bonus = kept(p.power_bonus, S[f + F_BONUS])
        p.power_override = kept(p.power_override, S[f + F_OVERRIDE])
        p.power_override_until = kept(p.power_override_until, S[f + F_OVERRIDE_UNTIL])
        p.cannot_break_turn = kept(p.cannot_break_turn, S[f + F_UNBREAKABLE])
        p.next_damage_zero_turn = kept(p.next_damage_zero_turn, S[f + F_SHIELD])
        p.break_zone_removal_turn = kept(p.break_zone_removal_turn, S[f + F_REMOVAL])
        flags = S[f + F_FLAGS]
        p.dull = flags & DULL != 0
        p.frozen = flags & FROZEN != 0
        p.temporary_forward = flags & TEMPORARY_FORWARD != 0
        p.forward_expires_end_of_turn = flags & FORWARD_EXPIRES != 0
        p.skip_next_activation = flags & SKIPS_ACTIVATION != 0
        p.state_trigger_pending = flags & TRIGGER_PENDING != 0
        p.auto_abilities_suppressed = flags & NO_AUTO != 0

    def read_references(self, S, state: GameState, known: dict[int, Permanent]) -> None:
        """What refers to permanents; ``known`` are those now and just before."""
        state.attacker = referred(S[S_ATTACKER], state.attacker, known)
        state.blocker = referred(S[S_BLOCKER], state.blocker, known)
        # A member that had left before (0) is only there while nothing changed.
        old, party = state.party, []
        for i in range(S[S_NPARTY]):
            uid = S[S_PARTY + i]
            party.append(known[uid] if uid else old[i])
        if not same(party, old):
            state.party = party
        for seat in range(2):
            for z in range(3):
                p = S_PLAYERS + seat * P_SIZE
                f = p + P_FIELD + z * ZONE
                for _ in range(S[p + P_NFIELD + z]):
                    permanent: Permanent = known[S[f + F_UID]]
                    permanent.must_block_attacker = referred(
                        S[f + F_MUST_BLOCK], permanent.must_block_attacker, known
                    )
                    f += F_SIZE
        for i in range(self.pairs, S[S_NDEALT]):
            permanent = known[S[S_DEALT + 2 * i]]
            dealer = known[S[S_DEALT + 2 * i + 1]]
            permanent.damaged_by.append((state.turn, dealer))
        self.pairs = S[S_NDEALT]

    def read_numbers(self, S, state: GameState) -> None:
        """Turn, phase, priority, and the log entries that are new."""
        state.turn = S[S_TURN]
        state.turn_player = S[S_TURN_PLAYER]
        state.phase = PHASE_OF[S[S_PHASE]]
        state.step = STEP_OF[S[S_STEP]]
        state.response_player = kept(None, S[S_PRIORITY])
        passed = S[S_PASSED]
        state.response_passed = {seat for seat in (0, 1) if passed >> seat & 1}
        kind = S[S_INTENT]
        if kind == TO_ATTACK:
            state.intent = ("attack", decode_attack(S[S_INTENT_ACTION]))
        else:
            state.intent = None if kind == NONE else (INTENT_OF[kind],)
        state.hand_discard_pending = S[S_DISCARDING] != 0
        state.winner = kept(None, S[S_WINNER])
        state.draw = S[S_DRAWN] != 0
        if S[S_NLOG]:
            names = tuple([player.name for player in state.players])
            state.log.extend(lines(self.block, self.printings, names))
            S[S_NLOG] = 0
