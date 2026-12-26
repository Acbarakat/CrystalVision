"""Between the objects of a game (``state.py``) and its block.

The rules in ``rules.py`` play on objects, those in ``core.py`` on a block. A game
can change over at any step of a move:

* :meth:`Bridge.write` brings the block up to date after the engine changed the
  objects. They do not remember what changed, so it looks at all of them, but it
  only writes the zones whose cards are others than before;
* :meth:`Bridge.read` brings the objects up to date after ``core.py`` changed the
  block. A copy of the block as the objects have it says what is different, so this
  also takes back moves. Cards and permanents stay the same objects.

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
from ..state import PERMANENT, GameState, Permanent, PlayerState
from .arrays import (
    common,
    copy_part,
    copy_player,
    copy_state,
    equal,
    identity,
    pointer,
    refill,
    same,
    same_player,
)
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
    if type(value) is int:  # nearly always
        known = value
        if NONE < known < -NONE:
            return known
    if value is None:
        return NONE
    whole = int(value)
    if whole != value or whole <= NONE or whole >= -NONE:
        raise NotFlat(f"Not a number for a block: {value!r}")
    return whole


def kept(old: Any, value: int) -> int | None:
    """What a field that was ``old`` is now, if the block says ``value``. A
    script can have made it a float, which stays one while it is as large."""
    if type(old) is int:
        known = old
        if known == value:
            return old
    if value == NONE:
        return None
    return old if old == value else value


def passing(keywords: dict, records: list, turn: int) -> bool:
    """Whether these temporary keywords and effect records of a permanent all end
    with this turn (``Game._finish_end_turn``)."""
    for expires in keywords.values():
        if expires > turn:
            return False
    for record in records:
        if record.kind != "power" and (
            record.duration == PERMANENT
            or (record.expires_turn is not None and record.expires_turn > turn)
        ):
            return False
    return True


class Bridge:
    """The block of a game and what connects it to the game's objects.

    ``like`` is the bridge of another copy of the same game: a card then has the
    same number in both blocks.
    """

    __slots__ = (
        "block",
        "synced",
        "printings",
        "cards",
        "codes",
        "zones",
        "permanents",
        "uids",
        "next_uid",
        "floats",
        "casts",
        "logged",
        "quiet",
    )

    def __init__(self, like: Bridge | None = None) -> None:
        self.block = array("i", bytes(4 * S_SIZE))
        #: the block as the objects have it
        self.synced = array("i", bytes(4 * S_SIZE))
        self.printings: Printings | None = None
        # Two copies of a card are two objects, and so two numbers: the printing
        # and ``COPY`` times the place in ``cards``. ``codes``: id(card) -> number
        self.cards: list[Card | None] = [None]
        self.codes: dict[int, int] = {}
        if like is not None:
            self.printings = like.printings
            self.cards = like.cards
            self.codes = like.codes
        #: the cards in the zones that are not on the field, as the block has them;
        #: None where the block also says who has seen one
        self.zones: list[list[Card] | None] = [None] * 10
        #: uid -> permanent, of all that were ever on the field, and id -> uid
        self.permanents: dict[int, Permanent] = {}
        self.uids: dict[int, int] = {}
        self.next_uid = 1
        self.floats: dict[int, float] = {}  # uid -> a bonus that is no int
        self.casts: list = []  # ``Game.cast_history`` before this turn ended
        self.logged = 0  # log lines before those that the block has
        self.quiet = False  # leave out log lines: nobody reads them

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

    def uid(self, permanent: Permanent | None) -> int:
        """The uid of ``permanent``, a new one if it has none."""
        if permanent is None:
            return NONE
        found = self.uids.get(identity(permanent))
        if found is None:
            found = self.next_uid
            self.remember(found, permanent)
        return found

    def remember(self, uid: int, permanent: Permanent) -> None:
        self.permanents[uid] = permanent
        self.uids[identity(permanent)] = uid
        self.next_uid = uid + 1

    def meet(self) -> None:
        """Make the permanents that ``core.py`` put on the field. The block may
        refer to one after it has left again."""
        S = pointer(self.block)
        for seat in range(2):
            for z in range(3):
                p = S_PLAYERS + seat * P_SIZE
                f = p + P_FIELD + z * ZONE
                for _ in range(S[p + P_NFIELD + z]):
                    if S[f + F_UID] >= self.next_uid:
                        card = self.cards[(S[f + F_CARD] & CARD) // COPY]
                        self.remember(S[f + F_UID], Permanent(card))
                    f += F_SIZE

    def forget(self) -> None:
        """Drop the permanents that the block no longer knows: a step that was
        taken back had made them."""
        known = self.block[S_NEXT_UID]
        while self.next_uid > known:
            self.next_uid -= 1
            permanent = self.permanents.pop(self.next_uid)
            del self.uids[identity(permanent)]

    def renew_printings(self) -> None:
        """Take the current printing table. It is another one when the scripts were
        read again."""
        table = current_printings()
        if table is not self.printings:
            self.printings, self.cards, self.codes = table, [None], {}
            self.zones = [None] * 10

    # ------------------------------------------------------------------
    # From the objects to the block
    # ------------------------------------------------------------------
    def write(self, game: Game, renew: bool = True) -> array:
        """The state of ``game`` as numbers: ``self.block``.

        The block must be as the last ``write`` or ``read`` left it. ``renew``:
        the scripts may have been read again since then."""
        state: GameState = game.state
        if renew:
            self.renew_printings()
        S = pointer(self.block)
        if self.floats:
            self.floats = {}
        for seat in range(2):
            player: PlayerState = state.players[seat]
            p = S_PLAYERS + seat * P_SIZE
            w = 5 * seat
            self.write_cards(S, player.deck, w, p + P_NDECK, p + P_DECK, DECK_MAX)
            self.write_cards(S, player.hand, w + 1, p + P_NHAND, p + P_HAND, HAND_MAX)
            zone = player.break_zone
            self.write_cards(S, zone, w + 2, p + P_NBREAK, p + P_BREAK, BREAK_MAX)
            zone = player.damage_zone
            self.write_cards(S, zone, w + 3, p + P_NDAMAGE, p + P_DAMAGE, DAMAGE_MAX)
            zone = player.removed_from_game
            self.write_cards(S, zone, w + 4, p + P_NREMOVED, p + P_REMOVED, REMOVED_MAX)
            z = 0
            for zone in (player.forwards, player.backups, player.monsters):
                if len(zone) > FIELD_MAX:
                    raise NotFlat(f"{len(zone)} permanents, room for {FIELD_MAX}")
                S[p + P_NFIELD + z] = len(zone)
                f = p + P_FIELD + z * ZONE
                for item in zone:
                    permanent: Permanent = item
                    S[f + F_UID] = self.uid(permanent)
                    self.write_permanent(S, permanent, f, state.turn)
                    f += F_SIZE
                z += 1
        self.write_references(S, state)
        self.write_numbers(S, state, game)
        S[S_NEXT_UID] = self.next_uid
        copy_state(self.synced, self.block)
        self.begin(game)
        return self.block

    def begin(self, game: Game) -> None:
        """The block is the state of ``game``; what happens from here on can be
        taken back."""
        S, B = pointer(self.block), pointer(self.synced)
        S[S_NLOG] = B[S_NLOG] = 0
        self.logged = len(game.state.log)
        self.casts = game.cast_history

    def write_cards(self, S, zone, which, count, start, most) -> None:
        """A zone of cards. The deck is written bottom card first, so that a draw
        takes the last one."""
        known = getattr(zone, "_known", None)  # {seat: {id(card): card}}
        last = self.zones[which]
        if last is not None and not known and same(last, zone):
            return
        n = len(zone)
        if n > most:
            raise NotFlat(f"{n} cards, room for {most}")
        S[count] = n
        reverse = which == 0 or which == 5  # a deck
        codes = self.codes
        self.zones[which] = None  # until all of them are written
        for i in range(common(last, zone, reverse), n):  # the others are there
            card = zone[n - 1 - i if reverse else i]
            number_ = codes.get(identity(card))
            S[start + i] = self.code(card) if number_ is None else number_
        if not known:
            self.zones[which] = list(zone)
        else:
            step = -1 if reverse else 1
            for viewer in range(2):
                seen = known.get(viewer)
                if seen:
                    i = start + n - 1 if reverse else start
                    for card in zone:
                        if identity(card) in seen:
                            S[i] += SEEN << viewer
                        i += step

    def write_permanent(self, S, permanent: Permanent, f, turn) -> None:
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
        if type(permanent.power_bonus) is float:  # which only a script makes
            self.floats[S[f + F_UID]] = permanent.power_bonus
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
            permanent.next_damage_reduction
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
            permanent.unselectable_elements
            or permanent.temporary_jobs
            or permanent.forward_restore_zone is not None
            or permanent.named_job is not None
            or permanent.named_job_turn is not None
        ):
            flags |= MINOR
        # These are most of them, and most of these end with the turn.
        keywords, records = permanent.temporary_keywords, permanent.effect_records
        if keywords or records or permanent.once_per_turn_used:
            if not flags & (RARE | MINOR) and passing(keywords, records, turn):
                flags |= PASSING
            if keywords:
                flags |= RARE
            if records or permanent.once_per_turn_used:
                flags |= MINOR
        S[f + F_FLAGS] = flags

    def write_references(self, S, state: GameState) -> None:
        """What refers to permanents, on the field or not."""
        S[S_ATTACKER] = self.uid(state.attacker)
        S[S_BLOCKER] = self.uid(state.blocker)
        if len(state.party) > FIELD_MAX:
            raise NotFlat(f"A party of {len(state.party)}")
        n = 0
        for member in state.party:
            S[S_PARTY + n] = self.uid(member)
            n += 1
        S[S_NPARTY] = n
        n = 0
        for seat in range(2):
            for z in range(3):
                p = S_PLAYERS + seat * P_SIZE
                f = p + P_FIELD + z * ZONE
                for _ in range(S[p + P_NFIELD + z]):
                    permanent: Permanent = self.permanents[S[f + F_UID]]
                    S[f + F_MUST_BLOCK] = self.uid(permanent.must_block_attacker)
                    for turn, dealer in permanent.damaged_by:
                        if turn != state.turn:
                            raise NotFlat("Damage of another turn is remembered")
                        if n >= DEALT_MAX:
                            raise NotFlat("Too many damage dealers in one turn")
                        S[S_DEALT + 2 * n] = S[f + F_UID]
                        S[S_DEALT + 2 * n + 1] = self.uid(dealer)
                        n += 1
                    f += F_SIZE
        S[S_NDEALT] = n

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
        S[S_OVERFLOW] = 0
        S[S_QUIET] = self.quiet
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
        S, B = pointer(self.block), pointer(self.synced)
        if not equal(S, B, 0, S_DEALT):
            self.read_numbers(S, B, state, game)
        for seat in range(2):
            player: PlayerState = state.players[seat]
            p = S_PLAYERS + seat * P_SIZE
            if same_player(S, B, p):
                continue
            z = 0
            for zone in (player.forwards, player.backups, player.monsters):
                f = p + P_FIELD + z * ZONE
                if self.read_field(S, B, zone, p + P_NFIELD + z, f):
                    player._field_index.registry = None  # other cards
                z += 1
            w = 5 * seat
            self.read_cards(S, B, player.deck, w, p + P_NDECK, p + P_DECK)
            self.read_cards(S, B, player.hand, w + 1, p + P_NHAND, p + P_HAND)
            self.read_cards(S, B, player.break_zone, w + 2, p + P_NBREAK, p + P_BREAK)
            zone = player.damage_zone
            self.read_cards(S, B, zone, w + 3, p + P_NDAMAGE, p + P_DAMAGE)
            zone = player.removed_from_game
            self.read_cards(S, B, zone, w + 4, p + P_NREMOVED, p + P_REMOVED)
            copy_player(B, S, p)
        self.read_dealt(S, B, state)
        if S[S_NLOG] != B[S_NLOG]:
            if B[S_NLOG]:
                del state.log[self.logged :]
            if S[S_NLOG]:
                names = tuple([player.name for player in state.players])
                state.log.extend(lines(self.block, self.printings, names))
        copy_part(B, S, 0, S_LOG)

    def read_field(self, S, B, zone, count, f) -> bool:
        """The permanents of a zone, and what is different in them. Returns whether
        they are others than before."""
        n = S[count]
        if n == B[count] and equal(S, B, f, n * F_SIZE):
            return False
        rows = []
        for _ in range(n):
            permanent: Permanent | None = self.permanents.get(S[f + F_UID])
            if permanent is None:
                self.meet()
                permanent = self.permanents[S[f + F_UID]]
            if not equal(S, B, f, F_SIZE):
                self.read_permanent(S, permanent, f)
            rows.append(permanent)
            f += F_SIZE
        if same(rows, zone):
            return False
        refill(zone, rows)
        return True

    def read_cards(self, S, B, zone, which, count, start) -> None:
        n = S[count]
        if n == B[count] and equal(S, B, start, n):
            return
        reverse = which == 0 or which == 5
        step = -1 if reverse else 1
        i = start + n - 1 if reverse else start
        first, seen, cards = i, 0, []
        for _ in range(n):
            cards.append(self.cards[(S[i] & CARD) // COPY])
            seen |= S[i]
            i += step
        if not same(cards, zone):
            refill(zone, cards)
        self.zones[which] = cards
        if seen >= SEEN or getattr(zone, "_known", None):
            self.zones[which] = None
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
        """A row, but for the card."""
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
        if self.floats and self.floats.get(S[f + F_UID]) == p.power_bonus:
            p.power_bonus = self.floats[S[f + F_UID]]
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
        p.must_block_attacker = self.permanents.get(S[f + F_MUST_BLOCK])
        if not flags & (RARE | MINOR):  # what was PASSING has ended
            if p.temporary_keywords:
                p.temporary_keywords = {}
            if p.effect_records:
                p.effect_records.clear()
            if p.once_per_turn_used:
                p.once_per_turn_used.clear()

    def read_dealt(self, S, B, state: GameState) -> None:
        """Who dealt damage to whom this turn. Usually there are more pairs than
        before, or none."""
        n, first = S[S_NDEALT], B[S_NDEALT]
        if n == first and S[S_TURN] == B[S_TURN]:
            return
        if n < first or S[S_TURN] != B[S_TURN] or not equal(S, B, S_DEALT, 2 * first):
            for i in range(first):
                self.permanents[B[S_DEALT + 2 * i]].damaged_by.clear()
            first = 0
        for i in range(first, n):
            permanent: Permanent = self.permanents[S[S_DEALT + 2 * i]]
            dealer: Permanent = self.permanents[S[S_DEALT + 2 * i + 1]]
            permanent.damaged_by.append((state.turn, dealer))

    def read_numbers(self, S, B, state: GameState, game: Game) -> None:
        """Turn, phase, priority, combat and what else is one number."""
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
        state.attacker = self.permanents.get(S[S_ATTACKER])
        state.blocker = self.permanents.get(S[S_BLOCKER])
        n = S[S_NPARTY]
        if n != B[S_NPARTY] or not equal(S, B, S_PARTY, n):
            state.party = [self.permanents[S[S_PARTY + i]] for i in range(n)]
        state.hand_discard_pending = S[S_DISCARDING] != 0
        state.winner = kept(None, S[S_WINNER])
        state.draw = S[S_DRAWN] != 0
        if S[S_CASTS] != B[S_CASTS]:
            game.cast_history = self.casts if S[S_CASTS] else []
