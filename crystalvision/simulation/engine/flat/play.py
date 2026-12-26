"""Plays the moves of a game on its block, and calls the engine for the rest.

:meth:`BlockPlay.apply` does what ``Game.apply`` does, in the same order: the action,
then rule processes, legal actions and passes until somebody has a choice. Each of
these steps is played by ``core.py`` on the block. Where it answers ``LEFT_...``, the
step is taken back and the engine plays it on the objects; the block follows them.

When ``apply`` returns, the objects of the game are up to date.
"""

# ruff: noqa: F405
from __future__ import annotations

import os
from array import array
from typing import Any

from .. import compiled
from ..abilities import (
    ACTIVATED_ABILITIES,
    WINDOW_ABILITY_SCOPES,
    ActivateAbility,
    LuaEffectContext,
    PermanentRef,
    _ability_usable,
    abilities_locked,
    condition_met,
    has_keyword,
    resolve_activation,
)
from ..actions import (
    Attack,
    Block,
    DiscardToHandLimit,
    EndTurn,
    PartyAttack,
    Pass,
    Payment,
    PlayCard,
)
from ..agents import RandomAgent
from ..draws import pick
from ..rules import RESPONSE_WINDOWS, Game
from ..scripting import get_registry
from ..state import GameState, Permanent, Step
from .arrays import copy_block, pointer
from .asking import Asked, answers
from .blocks import ZONES, decode_attack, encode
from .bridge import Bridge, number
from .core import (
    act,
    calm,
    declarations,
    has_priority_point,
    is_over,
    legal,
    pass_priority,
    payments,
    settle,
)
from .layout import *  # noqa: F403
from .printings import NotFlat, elements

SWITCH = "CRYSTALVISION_BLOCK_PLAY"
KEYWORDS = {HASTE: "Haste", BRAVE: "Brave", FIRST_STRIKE: "First Strike"}
PLAYS = tuple([PlayCard(i) for i in range(HAND_MAX)])
ATTACKS = tuple([Attack(i) for i in range(FIELD_MAX)])
BLOCKS = tuple([Block(i) for i in range(FIELD_MAX)])
PASS, END_OF_TURN = Pass(), EndTurn()
#: The steps of a move, as :meth:`BlockPlay.step` numbers them, and the last one
STEPS = ("actions", "rule processes", "passes", "lists of legal actions")


def plays_on_block() -> bool:
    """Whether new games of the environment are played on a block: with the compiled
    engine, unless ``CRYSTALVISION_BLOCK_PLAY`` says ``on`` or ``off``.

    In plain Python the block takes about 1.5 times as long as the objects."""
    chosen = os.environ.get(SWITCH, "auto")
    if chosen not in ("auto", "on", "off"):
        raise ValueError(f"{SWITCH} must be auto, on or off, not {chosen!r}")
    return chosen == "on" or chosen == "auto" and compiled.active()


class BlockPlay(Asked):
    """The block of one running game and what plays on it."""

    __slots__ = (
        "bridge",
        "game",
        "kept",
        "out",
        "cp",
        "who",
        "current",
        "steady",
        "quiet",
        "error",
        "counts",
    )

    def __init__(self, like: BlockPlay | None = None) -> None:
        self.game: Game | None = None  # while a move is played
        self.kept = array("i", bytes(4 * S_SIZE))  # the block before a step
        self.out = array("i", bytes(4 * OUT_MAX))
        self.cp = array("i", bytes(4 * (3 + FIELD_MAX + HAND_MAX)))
        self.who = array("i", bytes(4 * 6 * FIELD_MAX))
        #: Whether the block was the state of the game after the last move
        self.current = False
        #: Whether a question finds the objects up to date: 0 no, 1 not yet, but
        #: the block stays as it is while questions are asked, 2 yes
        self.steady = 0
        self.quiet = False
        self.renew(None if like is None else like.bridge)
        self.error: BaseException | None = None  # raised by a question
        #: ``(step, answer)`` -> how often, for who wants to know (``shadow.py``)
        self.counts: dict[tuple[int, int], int] | None = None

    def renew(self, like: Bridge | None) -> None:
        """Start with an empty block."""
        self.bridge = Bridge(like)
        self.bridge.quiet = self.quiet

    def silence(self) -> None:
        """Leave out the log from now on: nobody reads it."""
        self.quiet = self.bridge.quiet = True

    def clone_for(self, _memo: dict) -> BlockPlay:
        """The player for a copy of the game (``clone.py``)."""
        return BlockPlay(self)

    def __reduce__(self) -> tuple:
        """``copy`` and ``pickle`` get an empty one: it knows cards by their id."""
        return BlockPlay, ()

    # ------------------------------------------------------------------
    # A move
    # ------------------------------------------------------------------
    def apply(self, game: Game, action: Any, trusted: bool = False) -> None:
        """``game.apply(action, game.decision_player, trusted)``.

        With ``trusted``, nothing but this method changes the game between two
        moves, so the block is still its state."""
        current, self.current = self.current, False
        if game.recorder is not None or ACTIVATED_ABILITIES:
            game.apply(action, game.decision_player, trusted)
            return
        if not trusted:
            game._check_legal(action, game.decision_player)
        if isinstance(action, PlayCard) and not self.paid(game, action, trusted):
            game.apply(action, game.decision_player, trusted)  # which raises
            return
        seat = game.decision_player
        game._settled_actions = None
        game._in_apply = True
        game._trusted = trusted
        self.game = game
        try:
            game._settled_actions = self.move(
                game, action, seat, current and trusted, trusted
            )
        except BaseException:
            self.renew(self.bridge)  # its block may be in the middle of a step
            raise
        finally:
            self.game = None
            game._in_apply = False
            game._trusted = False

    @staticmethod
    def paid(game: Game, action: PlayCard, trusted: bool) -> bool:
        payment = action.payment
        if payment is None:
            return False
        if trusted:
            return True
        hand = game.state.players[game.decision_player].hand
        return game.can_pay(hand[action.hand_index], payment, action.hand_index)

    def move(
        self, game: Game, action: Any, seat: int, current: bool, trusted: bool
    ) -> list | None:
        """Play ``action`` and everything up to the next decision; returns its
        legal actions, if they are known."""
        written = True
        try:
            if current:
                self.bridge.begin(game)
            else:
                self.write(game)
            code, cards = 0, 0
            if isinstance(action, Pass):
                code = DO_PASS
            elif isinstance(action, PlayCard) and action.hand_index < HAND_BITS:
                code = DO_PLAY | action.hand_index
                code |= bits(action.payment.backups, False) << 8
                cards = bits(action.payment.discards, True)
            elif isinstance(action, EndTurn):
                code = DO_END_TURN
            elif isinstance(action, Attack):
                code = DO_ATTACK | action.forward_index
            elif not isinstance(action, ActivateAbility):
                code, cards = encode(game, action, self.bridge.printings)
        except NotFlat:
            written = False
        if not written or not code or not self.step(0, code, cards):
            engine_act(game, action, seat)
            written = False
        return self.settled(game, written)

    def settled(self, game: Game, written: bool) -> list | None:
        """``Game._run_priority``: settle, then hand out priority until somebody
        has a choice; returns the choices. ``written``: whether the block is up
        to date; the objects are where it is not."""
        S = pointer(self.bridge.block)
        settled = False
        actions: list | None = None
        while True:
            if not written:
                if not settled and game.ability_resolver.stack:
                    game._settle_triggers()
                    settled = True
                try:
                    self.write(game)
                except NotFlat:
                    game._run_priority()
                    return game.take_settled_actions()
                written = True
            T = pointer(self.bridge.printings.table)
            if is_over(S):
                break
            if settled or calm(S, T):
                self.count(1, DONE)
            else:
                if not self.step(1, 0, 0):
                    game._settle_triggers()
                    settled, written = True, False
                    continue
                if is_over(S):
                    break
            if not has_priority_point(S):
                if S[S_STEP] != NONE and S[S_PHASE] == ATTACK:
                    actions = self.choices(game, S[S_TURN_PLAYER])
                break
            seat = S[S_PRIORITY]
            if seat == NONE:
                seat = S[S_PRIORITY] = S[S_TURN_PLAYER]
            if S[S_INTENT] == NONE or S[S_NSTACK] or seat != S[S_TURN_PLAYER]:
                actions = self.choices(game, seat)
                if len(actions) != 1 or type(actions[0]) is not Pass:
                    break
                actions = None
            # Handing priority to the other player changes nothing that rule
            # processes read.
            settled = not S[S_PASSED] >> (1 - seat) & 1
            if settled:
                pass_priority(S, T, seat, pointer(self.who))
                self.count(2, DONE)
            elif not self.step(2, seat, 0):
                game._priority_pass(seat)
                written = False
        self.bridge.read(game)
        self.current = True
        return actions

    def write(self, game: Game) -> None:
        try:
            self.bridge.write(game)
        except NotFlat:
            self.renew(self.bridge)
            raise

    def step(self, what: int, a: int, b: int) -> bool:
        """Play a step (``STEPS``) on the block. If it is one for the engine, take
        it back, bring the objects up to date and return False."""
        S, T = pointer(self.bridge.block), pointer(self.bridge.printings.table)
        who = pointer(self.who)
        copy_block(self.kept, self.bridge.block)
        self.steady = 0
        answers(self)
        if what == 0:
            answer = act(S, T, a, b, who)
        elif what == 1:
            answer = settle(S, T, who)
        else:
            answer = pass_priority(S, T, a, who)
        answer = self.checked(answer)
        if S[S_OVERFLOW]:
            answer = LEFT_OVERFLOW
        self.count(what, answer)
        if answer == DONE:
            return True
        copy_block(self.bridge.block, self.kept)
        self.bridge.forget()
        self.bridge.read(self.game)
        return False

    def count(self, step: int, answer: int) -> None:
        if self.counts is not None:
            key = (step, answer)
            self.counts[key] = self.counts.get(key, 0) + 1

    def checked(self, answer: int) -> int:
        """``answer``, unless something went wrong in a question."""
        error, self.error = self.error, None
        if error is None:
            return answer
        if isinstance(error, NotFlat):
            return LEFT_LIMIT
        raise error

    # ------------------------------------------------------------------
    # Payments
    # ------------------------------------------------------------------
    def pay(self, game: Game, action: Any, agent: Any) -> Any:
        """``agent.choose_payment(game, action)`` while the block is the state of
        the game. A card that a random agent pays for gets the same payment, but
        it only says which cards pay: enough to play it, not to show it."""
        if isinstance(action, PlayCard) and type(agent) is RandomAgent:
            seat = game.decision_player
            count = self.payment(seat, action.hand_index, -1)
            if count > 0:
                self.payment(seat, action.hand_index, pick(agent.rng, count))
                return PlayCard(action.hand_index, self.sources())
        return agent.choose_payment(game, action)

    def payment(self, seat: int, index: int, wanted: int) -> int:
        """``core.payments``: how many there are for a card in hand."""
        S, T = pointer(self.bridge.block), pointer(self.bridge.printings.table)
        p = S_PLAYERS + seat * P_SIZE
        return payments(S, T, p, index, wanted, pointer(self.out), pointer(self.who))

    def sources(self) -> Payment:
        """The payment that :meth:`payment` was asked for."""
        out = pointer(self.out)
        backups, discards = out[2], out[3]
        return Payment(
            tuple([i for i in range(FIELD_MAX) if backups >> i & 1]),
            tuple([i for i in range(HAND_BITS) if discards >> i & 1]),
        )

    # ------------------------------------------------------------------
    # Legal actions
    # ------------------------------------------------------------------
    def choices(self, game: Game, seat: int) -> list:
        """The legal actions."""
        out = pointer(self.out)
        S, T = pointer(self.bridge.block), pointer(self.bridge.printings.table)
        self.steady = 1
        answers(self)
        if has_priority_point(S):
            n = legal(S, T, out, pointer(self.cp), pointer(self.who))
        else:
            n = declarations(S, T, out, pointer(self.who))
        n = self.checked(n)
        if S[S_OVERFLOW]:
            n, S[S_OVERFLOW] = LEFT_OVERFLOW, 0
        self.count(3, DONE if n >= 0 else n)
        if n < 0:
            self.bridge.read(game)
            return game.legal_actions()
        return [self.decoded(seat, out[i]) for i in range(n)]

    def decoded(self, seat: int, code: int) -> Any:
        """The action that ``core.legal`` wrote as ``code``."""
        kind, chosen = code & ~CARD, code & CARD
        if kind == DO_PLAY:
            return PLAYS[chosen]
        if kind == DO_ATTACK:
            return ATTACKS[chosen]
        if kind == DO_PASS:
            return PASS
        if kind == DO_END_TURN:
            return END_OF_TURN
        if kind == DO_PARTY:
            return decode_attack(code)
        if kind == DO_BLOCK:
            return BLOCKS[chosen]
        S, printings = pointer(self.bridge.block), self.bridge.printings
        z, i, j = chosen >> 16, chosen >> 8 & 255, chosen & 255
        printing = S[S_PLAYERS + seat * P_SIZE + P_FIELD + z * ZONE + i * F_SIZE]
        printing &= PRINTING
        key = ((printing * 4 + z) * FIELD_MAX + i) * 2 * ABILITIES_MAX + 2 * j + seat
        found = printings.actions.get(key)
        if found is None:
            name = printings.abilities[printing][j]
            found = ActivateAbility(name, PermanentRef(seat, ZONES[z], i), None, None)
            printings.actions[key] = found
        return found

    # ------------------------------------------------------------------
    # Questions
    # ------------------------------------------------------------------
    def answer(self, what: int, a: int, b: int) -> int:
        """The answer to a question of ``core.py``, from the objects."""
        if self.error is not None:
            return 0
        try:
            if self.steady < 2:
                self.bridge.read(self.game)
                self.steady *= 2
            return self.told(self.game, what, a, b)
        except BaseException as error:
            self.error = error
            return 0

    def told(self, game: Game, what: int, a: int, b: int) -> int:
        """``a`` is the place of a permanent or a player in the block."""
        state: GameState = game.state
        S = pointer(self.bridge.block)
        seat = (a - S_PLAYERS) // P_SIZE
        player = state.players[seat]
        if what == ASK_COST:
            return 1 if game._hand_play_actions(seat, hand_index=b) else 0
        if what == ASK_LIGHT_DARK:
            return 1 if game._light_dark_play_allowed(player, player.hand[b]) else 0
        if what == ASK_LOCKED:
            return 1 if abilities_locked(game, seat) else 0
        if what == ASK_STATE_TRIGGER:
            return 1 if state_triggers(game) else 0
        if what == ASK_BREAK_RULE:
            return 1 if damage_breaks(game) else 0
        if what == ASK_MUST_ATTACK:
            return 1 if game._compulsory_attackers() else 0
        permanent: Permanent = self.bridge.permanents[S[a + F_UID]]
        if what == ASK_KEYWORD:
            return 1 if has_keyword(permanent, KEYWORDS[b], state.turn, game) else 0
        if what == ASK_POWER:
            return number(game.power_of(permanent))
        if what == ASK_ELEMENTS:
            return elements(game.elements_of(permanent))
        if what == ASK_ATTACK:
            return 1 if game._can_attack(permanent) else 0
        if what == ASK_GRANTED:
            return 1 if permanent.granted_abilities else 0
        name = self.bridge.printings.abilities[S[a + F_CARD] & PRINTING][b]
        ability = get_registry().activated_by_id(name)
        if what == ASK_CONDITION:
            context = LuaEffectContext(game, seat, permanent)
            return 1 if ability.condition(context) else 0
        z = (a - S_PLAYERS - seat * P_SIZE - P_FIELD) // ZONE
        i = (a - S_PLAYERS - seat * P_SIZE - P_FIELD - z * ZONE) // F_SIZE
        place = (ZONES[z], i, permanent)
        window = RESPONSE_WINDOWS.get(state.step)
        scopes = WINDOW_ABILITY_SCOPES[window]
        return 1 if _ability_usable(game, seat, place, ability, scopes, None) else 0


def bits(places: Any, ordered: bool) -> int:
    """A number with a bit for each of ``places``. ``ordered``: they must be
    ascending, because a bit does not say which one came first."""
    found, last = 0, -1
    for place in places:
        if place >= HAND_BITS or (ordered and place < last):
            raise NotFlat(f"Cannot write {places!r}")
        found |= 1 << place
        last = place
    return found


def engine_act(game: Game, action: Any, seat: int) -> None:
    """The action itself, as ``Game._apply`` does it before priority."""
    state: GameState = game.state
    if isinstance(action, PlayCard):
        state.intent = None
        game._play_card(action)
    elif isinstance(action, ActivateAbility):
        state.intent = None
        resolve_activation(game, action)
    elif isinstance(action, (Attack, PartyAttack)):
        if state.step is Step.ATTACK_DECLARATION:
            game._declare(action)
        else:
            state.intent = ("attack", action)
            game._priority_pass(seat)
    elif isinstance(action, Block):
        game._declare_block(action)
    elif isinstance(action, Pass):
        game._pass(seat)
    elif isinstance(action, DiscardToHandLimit):
        game._discard_to_hand_limit(action)
    else:
        state.intent = ("end_turn",)
        game._priority_pass(seat)


def state_triggers(game: Game) -> bool:
    """Whether ``Game._check_state_triggers`` would find one."""
    turn = game.state.turn
    for index, player in enumerate(game.state.players):
        for permanent in game._field_rows(player).get("state_trigger", ()):
            if (
                permanent.state_trigger_pending
                or permanent.abilities_suppressed_turn == turn
            ):
                continue
            row = game._script_for(permanent).spec("state_trigger")
            if row and condition_met(game, index, permanent, row.get("condition")):
                return True
    return False


def damage_breaks(game: Game) -> bool:
    """Whether ``Game._damage_zone_checks`` would move a card."""
    turn = game.state.turn
    for player in game.state.players:
        for permanent in game._field_rows(player).get("break_zone_at_damage", ()):
            if permanent.abilities_suppressed_turn != turn:
                limit = game._script_for(permanent).value("break_zone_at_damage")
                if player.damage >= int(limit):
                    return True
    return False
