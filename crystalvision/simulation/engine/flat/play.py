"""Plays the moves of a game on its block, and calls the engine for the rest.

:meth:`BlockPlay.apply` does what ``Game.apply`` does, in the same order: the action,
then rule processes, legal actions and passes until somebody has a choice. Each of
these steps is played by ``core.py`` on the block. Where it answers ``LEFT_...``, the
step is taken back and the engine plays it on the objects; the block follows them.

When ``apply`` returns, the objects of the game are up to date, unless the player is
``lazy``: then they only are after :meth:`BlockPlay.refresh`.
"""

# ruff: noqa: F405
from __future__ import annotations

import os
from array import array
from dataclasses import replace
from functools import cache
from math import comb
from typing import Any

from .. import compiled
from ..abilities import (
    ACTIVATED_ABILITIES,
    WINDOW_ABILITY_SCOPES,
    ActivateAbility,
    LuaEffectContext,
    PermanentRef,
    _ability_usable,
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
from ..cards import Card
from ..draws import Tape, pick
from ..heuristics import HeuristicPaymentAgent, SeatPayments
from ..rules import RESPONSE_WINDOWS, Game
from ..scripting import get_registry
from ..state import GameState, Permanent, Step
from .arrays import clear, copy_block, copy_part, pointer
from .asking import Asked, answers
from .blocks import ZONES, decode_attack, encode
from .bridge import Bridge, number
from .core import (
    ability_payments,
    calm,
    card_payments,
    count_kind,
    decider,
    declarations,
    find_kind,
    has_priority_point,
    is_over,
    last_chance,
    legal,
    monster_abilities,
    payments,
)
from .effects import condition, settle
from .facts import describe_choices, describe_position, describe_state, position_size
from .layout import *  # noqa: F403
from .messages import lines
from .printings import ELEMENTS, NotFlat, elements, need
from .rest import Log, Resting, absent, noted, pack, unpack, unsaid
from .text import Texts
from .turns import act, pass_priority

SWITCH = "CRYSTALVISION_BLOCK_PLAY"
KEYWORDS = {HASTE: "Haste", BRAVE: "Brave", FIRST_STRIKE: "First Strike"}
PLAYS = tuple([PlayCard(i) for i in range(HAND_MAX)])
ATTACKS = tuple([Attack(i) for i in range(FIELD_MAX)])
BLOCKS = tuple([Block(i) for i in range(FIELD_MAX)])
PASS, END_OF_TURN = Pass(), EndTurn()
MANY = 1000  # close to more actions than the environment allows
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


#: Room for a step: for the block before it, for a copy on which targets are chosen,
#: and for what runs. Each step takes one and gives it back, so that a game that waits
#: for its next move needs none.
ROOM: list[tuple[array, array, array]] = []
#: The arrays of games that rest, for the next ones that are played: two blocks, and what
#: ``BlockPlay`` has besides
SPARE: list[tuple] = []
SPARE_MAX = 16
CHOICES = {"deterministic": TAKES_FIRST, "random": DRAWS_LOTS, "heuristic": AIMS}
#: ``..._CHOICE`` -> what the record of a game calls such a choice (``replay.KINDS``)
CHOICES_OF = ("target", "ex_burst", "optional", "discard")


def new_room() -> tuple[array, array, array]:
    sizes = S_SIZE, S_SIZE, 1 + FRAMES_MAX * R_SIZE
    return tuple([array("i", bytes(4 * size)) for size in sizes])


def new_arrays() -> tuple[array, ...]:
    sizes = (
        *(S_SIZE, S_SIZE, OUT_MAX, PAY_SIZE),
        *(3 + FIELD_MAX + HAND_MAX, 6 * FIELD_MAX),
    )
    return tuple([array("i", bytes(4 * size)) for size in sizes])


class BlockPlay(Asked):
    """The block of one running game and what plays on it."""

    __slots__ = (
        "bridge",
        "game",
        "out",
        "n",
        "listed",
        "paid",
        "cp",
        "who",
        "current",
        "lazy",
        "behind",
        "steady",
        "quiet",
        "error",
        "counts",
        "selector",
        "ex_burst",
        "optional",
        "discard",
        "selectors",
        "drawn",
        "shuffled",
        "recorder",
        "noted",
        "feed",
        "repeated",
        "alone",
        "draws",
        "texts",
        "log",
        "untold",
    )

    def __init__(self, like: BlockPlay | None = None, empty: bool = True) -> None:
        """``empty``: whether the block has to be."""
        self.game: Game | None = None  # while a move is played
        if SPARE:
            arrays = SPARE.pop()
            if empty:
                clear(arrays[0])
                clear(arrays[1])
        else:
            arrays = new_arrays()
        block, synced, self.out, self.paid, self.cp, self.who = arrays
        # ``paid`` is for ``core.payments``.
        #: The choices after a move: this many codes in ``out``, or a list of
        #: actions from the engine or made of the codes
        self.n = 0
        self.listed: list | None = None
        #: Whether the block was the state of the game after the last move
        self.current = False
        #: Whether objects are only brought up to date on demand, and whether they
        #: may not be so now
        self.lazy = False
        self.behind = False
        #: Whether a question finds the objects up to date: 0 no, 1 not yet, but
        #: the block stays as it is while questions are asked, 2 yes
        self.steady = 0
        self.quiet = False
        self.renew(None if like is None else like.bridge, (block, synced))
        self.error: BaseException | None = None  # raised by a question
        #: ``(step, answer)`` -> how often, for who wants to know (``shadow.py``)
        self.counts: dict[tuple[int, int], int] | None = None
        #: Who chose for the players of the game when it was last looked at, and the
        #: ``SeededSelectors`` that makes all choices if there is one
        self.selector: Any = None
        self.ex_burst: Any = None
        self.optional: Any = None
        self.discard: Any = None
        self.selectors: Any = None
        #: What a step has drawn from the random numbers of ``selectors`` and of the
        #: game: the engine gets the same if it has to play the step after all
        self.drawn: list = []
        self.shuffled: list = []
        #: Of a game that is recorded: who wants to know of choices, and those of a step
        self.recorder: Any = None
        self.noted: list = []
        #: Of one that is replayed: who knows them, and how many a step has repeated
        self.feed: Any = None
        self.repeated = 0
        #: Whether nothing else changes the game between two moves, although its actions
        #: come from elsewhere and have to be checked
        self.alone = False
        #: Is another number after a move that may have drawn from the game's random
        #: numbers
        self.draws = 0
        #: The first lines of the log if the game has rested, and how many of them the
        #: objects do not have
        self.log: Log | None = None
        self.untold = 0

    def renew(self, like: Bridge | None, blocks: Any = None) -> None:
        """Start with an empty block."""
        self.bridge = Bridge(like, blocks)
        self.bridge.quiet = self.quiet
        self.selector = None
        self.texts: Texts | None = None  # for ``players_text``

    def silence(self) -> None:
        """Leave out the log from now on: nobody reads it."""
        self.quiet = self.bridge.quiet = True
        self.bridge.block[S_QUIET] = self.bridge.synced[S_QUIET] = 1

    def refresh(self, game: Game) -> None:
        """Bring the objects of ``game`` up to date."""
        if self.behind:
            self.update(game)
        if self.untold:
            state: GameState = game.state
            state.log[:0] = self.log.lines()
            self.bridge.logged += self.untold
            self.untold = 0

    def update(self, game: Game) -> None:
        """The same, but for the lines of the log that only :attr:`log` has."""
        self.bridge.read(game)
        self.bridge.begin(game)
        self.behind = False

    def forget(self) -> None:
        """Another game is played from now on, or this one was changed."""
        self.current = self.behind = False
        self.n, self.listed = 0, None

    def clone_for(self, _memo: dict) -> BlockPlay:
        """The player for a copy of the game (``clone.py``)."""
        return BlockPlay(self)

    def __reduce__(self) -> tuple:
        """``copy`` and ``pickle`` get an empty one: it knows cards by their id."""
        return BlockPlay, ()

    # ------------------------------------------------------------------
    # Copies for a search
    # ------------------------------------------------------------------
    def copied(self, game: Game, memo: dict) -> BlockPlay:
        """The player for a copy of ``game`` that has no objects until it needs them:
        ``clone.copy_shell(game, memo)``. ``game`` is up to date, and nobody may play on
        with it as long as there are such copies. The log of the copy is not kept."""
        new = BlockPlay(self, False)
        new.quiet = new.bridge.quiet = new.lazy = True
        new.continue_from(self, game, memo)
        return new

    def continue_from(self, like: BlockPlay, game: Game, memo: dict) -> None:
        self.bridge.copy_from(like.bridge, game, memo)
        self.n, self.listed = like.n, like.listed
        copy_part(pointer(self.out), pointer(like.out), 0, like.n)
        self.current = self.behind = True

    def has_no_objects(self) -> bool:
        """Whether this is the player of a copy (:meth:`copied`) that has not needed any
        so far: it can be a copy once more, wherever it was played to."""
        return self.bridge.original is not None

    def start_again(self, like: BlockPlay) -> bool:
        """Be the player of a new copy of the game that ``like`` plays, with no more
        than the numbers of the last one to replace. False if that cannot be."""
        bridge = self.bridge
        if bridge.original is None or bridge.original[1] is not like.bridge:
            return False
        if like.behind or not like.current:
            return False
        self.continue_from(like, bridge.original[0], bridge.original[2])
        return True

    def redeal(self, observer: int, rng: Any, persist: bool) -> int:
        """``ismcts.determinize`` on the block."""
        S, ranks = pointer(self.bridge.block), pointer(self.bridge.printings.ranks())
        p, o = S_PLAYERS + observer * P_SIZE, S_PLAYERS + (1 - observer) * P_SIZE
        cards = array("i", bytes(4 * (HAND_MAX + DECK_MAX)))
        W = pointer(cards)
        n, last = S[p + P_NDECK], p + P_DECK + S[p + P_NDECK] - 1  # the top card
        for i in range(n):
            W[i] = S[last - i]
        shuffle_sorted(W, n, ranks, rng)
        for i in range(n):
            S[last - i] = W[i]

        hand, kept, n = S[o + P_NHAND], 0, 0
        for i in range(hand):
            card = S[o + P_HAND + i]
            if persist and card & SEEN << observer:
                kept += 1
            else:
                W[n] = card | FROM_THERE
                n += 1
        last = o + P_DECK + S[o + P_NDECK] - 1
        for i in range(S[o + P_NDECK]):
            W[n] = S[last - i]
            n += 1
        shuffle_sorted(W, n, ranks, rng)
        # Who has seen a card forgets it when it goes to the other zone.
        n = 0
        for i in range(hand):
            if not (persist and S[o + P_HAND + i] & SEEN << observer):
                card = W[n]
                S[o + P_HAND + i] = card & (
                    CARD | 3 * SEEN if card & FROM_THERE else CARD
                )
                n += 1
        for i in range(S[o + P_NDECK]):
            card = W[n]
            S[last - i] = card & CARD if card & FROM_THERE else card
            n += 1
        return kept

    def release(self) -> None:
        """Nobody plays this game any more: others can have its arrays."""
        bridge = self.bridge
        if bridge.block is not None and len(SPARE) < SPARE_MAX:
            arrays = bridge.block, bridge.synced, self.out, self.paid, self.cp, self.who
            SPARE.append(arrays)
        bridge.block = bridge.synced = self.out = None
        bridge.original = None
        self.current = False

    # ------------------------------------------------------------------
    # Between two moves (``rest.py``)
    # ------------------------------------------------------------------
    def rest(self, game: Game) -> Resting | None:
        """What there is of ``game`` until :meth:`wake`, for a new player. This one, and
        the objects of the game, are of no use any more. None, and nothing has changed,
        if no block can say what the game is."""
        if self.game is not None or ACTIVATED_ABILITIES:
            return None
        if not self.current or self.bridge.original is not None:
            self.refresh(game)
            try:
                self.write(game, True)
            except NotFlat:
                return None
        S = pointer(self.bridge.block)
        resting = Resting(game)
        block = self.bridge.block
        whole, stays = unsaid(block), absent(block)
        lines_, permanents = self.lines(game), self.bridge.permanents
        if self.behind and (whole or stays or S[S_NNOTES]):
            self.update(game)
        if whole:
            game.state.log = []
            resting.bridge = self.bridge
        else:
            stays += noted(block)
            kept = {uid: permanents[uid] for uid in stays}
            for i in range(S[S_NDEALT]):  # which the block says
                if S[S_DEALT + 2 * i] in kept:
                    kept[S[S_DEALT + 2 * i]].damaged_by = []
            resting.kept = kept or None
            game.state = None
            game.ability_resolver.stack = []
            game.cast_history, game.delayed_break_watches = [], []
        self.bridge.rest(resting)
        S[S_NNOTES] = S[S_NGONE] = S[S_TAKEN] = S[S_NLOG] = 0
        resting.numbers = pack(block)
        resting.choices = self.out[: self.n].tobytes() if self.n else self.listed
        if len(SPARE) < SPARE_MAX:
            arrays = block, self.bridge.synced, self.out, self.paid, self.cp, self.who
            SPARE.append(arrays)
        resting.log = Log() if self.log is None else self.log
        resting.log.add(lines_)
        resting.choosers = (
            *(self.selector, self.ex_burst, self.optional, self.discard),
            *(self.selectors, self.recorder, self.feed),
        )
        self.bridge.block = self.bridge.synced = self.out = None  # somebody else's
        self.bridge = None
        resting.lazy, resting.alone = self.lazy, self.alone
        resting.quiet, resting.draws = self.quiet, self.draws
        return resting

    def lines(self, game: Game) -> list[str]:
        """The lines of the log that :attr:`log` does not have."""
        found: list[str] = []
        if self.bridge.asleep is None:
            state: GameState = game.state
            first = 0 if self.log is None else self.log.count - self.untold
            if not self.behind:
                return state.log[first:]
            found = state.log[first : self.bridge.logged]
        if pointer(self.bridge.block)[S_NLOG]:
            found += lines(self.bridge.block, self.bridge.printings, game.names)
        return found

    def wake(self, resting: Resting) -> None:
        """Go on with ``resting.game``. This player must be a new one."""
        bridge = self.bridge
        if resting.bridge is not None:  # its objects are up to date
            bridge = resting.bridge
            bridge.block, bridge.synced = self.bridge.block, self.bridge.synced
            self.bridge = bridge
        else:
            bridge.wake(resting)
            self.behind = True
        unpack(resting.numbers, resting.printed, bridge.block)
        S = pointer(bridge.block)
        if not self.behind:
            copy_block(pointer(bridge.synced), S)
        bridge.since, bridge.logged = S[S_TURN], 0
        self.lazy, self.alone = resting.lazy, resting.alone
        self.quiet = bridge.quiet = resting.quiet
        self.draws = resting.draws
        self.log, self.untold = resting.log, resting.log.count
        self.selector, self.ex_burst, self.optional, self.discard = resting.choosers[:4]
        self.selectors, self.recorder, self.feed = resting.choosers[4:]
        if type(resting.choices) is bytes:
            self.n = len(resting.choices) // 4
            self.out[: self.n] = array("i", resting.choices)
        else:
            self.listed = resting.choices
        self.current = True

    # ------------------------------------------------------------------
    # A move
    # ------------------------------------------------------------------
    def apply(self, game: Game, action: Any, trusted: bool = False) -> None:
        """``game.apply(action, game.decision_player, trusted)``.

        With ``trusted``, nothing but this method changes the game between two
        moves, so the block is still its state."""
        recorder = game.recorder
        if recorder is None or recorder.game is not game:
            self.apply_unrecorded(game, action, trusted)
            return
        self.refresh(game)
        with recorder.playing(self, action, game.decision_player):
            self.apply_unrecorded(game, action, trusted)
            self.refresh(game)

    def apply_unrecorded(self, game: Game, action: Any, trusted: bool) -> None:
        current, self.current = self.current and (trusted or self.alone), False
        if ACTIVATED_ABILITIES:
            self.apart(game, action, trusted)
            return
        if not current:
            self.refresh(game)
        if not trusted:
            self.refresh(game)
            if current and self.offers(game, action):
                trusted = True
            else:
                game._check_legal(action, game.decision_player)
        if isinstance(action, PlayCard) and not self.can_pay(game, action, trusted):
            self.apart(game, action, trusted)  # which raises
            return
        if not current:
            try:
                self.write(game, True)
            except NotFlat:
                self.play(game, action, -1, 0, 0, trusted)
                return
        elif not self.same_selectors(game):
            self.find_selectors(game)
        code, cards = self.numbers(game, action)
        if not trusted and code & ~CARD == DO_ABILITY:
            code = 0  # which checks it
        seat = decider(pointer(self.bridge.block))
        self.play(game, action, seat, code, cards, trusted)

    def offers(self, game: Game, action: Any) -> bool:
        """Whether ``action`` is certainly one of the legal ones, and its payment too.
        The objects are up to date."""
        if isinstance(action, (PlayCard, ActivateAbility)) and action.payment is None:
            return False
        out, seat = pointer(self.out), decider(pointer(self.bridge.block))
        for i in range(self.n):
            offered = self.action(seat, out[i])
            if type(offered) is not type(action):
                continue
            if isinstance(action, PlayCard):
                if offered.hand_index == action.hand_index:
                    return self.can_pay(game, action, False)
            elif isinstance(action, ActivateAbility):
                if (
                    offered.ability_id == action.ability_id
                    and offered.source == action.source
                    and offered.target == action.target
                ):
                    return game.can_pay_action(action, action.payment)
            elif offered == action:
                return True
        return False

    def numbers(self, game: Game, action: Any) -> tuple[int, int]:
        """``action`` as :meth:`move` takes it."""
        if isinstance(action, ActivateAbility):
            return self.write_payment(game, action), 0
        try:
            return encoded(game, action, self.bridge.printings)
        except NotFlat:
            return 0, 0

    def write_payment(self, game: Game, action: ActivateAbility) -> int:
        """The code of an ability, and how it is paid for in ``paid``. 0 if only the
        engine can use it."""
        payment, paid = action.payment, pointer(self.paid)
        try:
            code = encode(game, action, self.bridge.printings)[0]
            if payment is None or (
                payment.sacrifice_forward is not None
                or payment.dull_character is not None
                or len(payment.spent_cp) > CP_MAX
            ):
                return 0
            paid[PAY_BACKUPS] = bits(payment.backups, False)
            paid[PAY_DISCARDS] = bits(payment.discards, False)
        except NotFlat:
            return 0
        paid[PAY_SPECIAL] = number(payment.special_discard)
        paid[PAY_SACRIFICE] = number(payment.sacrifice_backup)
        paid[PAY_DISCARD] = number(payment.cost_discard)
        n = 0
        for element in payment.spent_cp:
            paid[PAY_CP + n] = ELEMENTS.index(element)
            n += 1
        paid[PAY_SPENT] = n
        return code

    def same_selectors(self, game: Game) -> bool:
        """Whether those that :meth:`find_selectors` found still choose."""
        return (
            game.ability_resolver.target_selector is self.selector
            and game.ex_burst_selector is self.ex_burst
            and game.optional_selector is self.optional
            and game.discard_selector is self.discard
        )

    def find_selectors(self, game: Game) -> None:
        """See who makes the choices of an effect, for each seat."""
        from ...envs.pettingzoo import SeededSelectors

        S, B = pointer(self.bridge.block), pointer(self.bridge.synced)
        resolver = game.ability_resolver
        self.selector = resolver.target_selector
        self.ex_burst = game.ex_burst_selector
        self.optional = game.optional_selector
        self.discard = game.discard_selector
        several, asks = resolver.multi_target_selector, 0
        choosers = [self.selector, self.ex_burst, self.optional, self.discard]
        self.recorder = game.recorder
        if self.recorder is not None:  # it listens to the real ones
            choosers = [getattr(it, "_asks", it) for it in choosers]
            several = getattr(several, "_asks", several)
            if self.recorder.game is game:
                asks |= NOTES_CHOICES
                if several is not None:  # which is one choice, not several
                    asks |= ASKS_SEVERAL
        self.feed = getattr(self.selector, "_replay_feed", None)
        self.selectors = found = getattr(choosers[0], "__self__", None)
        S[S_SELECTS] = S[S_SELECTS + 1] = OTHERWISE
        if self.feed is not None:
            feeds = [getattr(it, "_replay_feed", None) is self.feed for it in choosers]
            if all(feeds) and not self.feed.detached:
                S[S_SELECTS] = S[S_SELECTS + 1] = REPEATS
                if several is not None:
                    asks |= ASKS_SEVERAL
        elif type(found) is SeededSelectors and (
            choosers == [found.target, found.ex_burst, found.optional, found.discard]
        ):
            for seat in (0, 1):
                S[S_SELECTS + seat] = CHOICES.get(found.seat_modes[seat], OTHERWISE)
            if several is None:
                if found.uses_heuristic:
                    asks |= ASKS_SEVERAL
            elif several != found.multi_target:
                asks |= ASKS_SEVERAL
        elif choosers[0] == resolver._first_target and (
            several is None and names_of(choosers[1:]) == default_names()
        ):
            S[S_SELECTS] = S[S_SELECTS + 1] = TAKES_FIRST
            asks |= KEEPS_CARDS
        if game.search_choice_selector is not None:
            asks |= ASKS_SEARCH
        if game.mode_selector is not None:
            asks |= ASKS_MODE
        if game.trigger_order_selector is not None:
            asks |= ASKS_ORDER
        S[S_ASKS] = asks
        for place in (S_SELECTS, S_SELECTS + 1, S_ASKS):
            B[place] = S[place]

    def apart(self, game: Game, action: Any, trusted: bool) -> None:
        """Leave a whole move to the engine."""
        self.refresh(game)
        self.draws += 1
        game.apply(action, game.decision_player, trusted)
        self.n, self.listed = 0, game.take_settled_actions()

    def play(self, game: Game, action, seat, code, cards, trusted) -> None:
        """:meth:`move`, with ``game`` as ``Game.apply`` has it meanwhile."""
        self.game = game
        game._settled_actions = None
        game._in_apply = True  # triggers wait for the next priority
        game._trusted = trusted
        try:
            self.move(game, action, seat, code, cards)
        except BaseException:
            self.renew(self.bridge)  # its block may be in the middle of a step
            self.behind = False
            raise
        finally:
            self.game = None
            game._in_apply = False
            game._trusted = False

    @staticmethod
    def can_pay(game: Game, action: PlayCard, trusted: bool) -> bool:
        payment = action.payment
        if payment is None:
            return False
        if trusted:
            return True
        hand = game.state.players[game.decision_player].hand
        return game.can_pay(hand[action.hand_index], payment, action.hand_index)

    def move(self, game: Game, action: Any, seat: int, code: int, cards: int) -> None:
        """Play an action and everything up to the next decision. ``code`` and
        ``cards`` say what it is; the engine plays it as ``action`` where the code
        is 0 or the block cannot, and makes that of the code if it is None. A seat
        of -1 means that there is no block of the game."""
        written = False
        if seat < 0:
            seat = game.decision_player
        elif code:
            if not self.behind:
                self.bridge.begin(game)
            written = self.step(0, code, cards)
        else:
            self.bridge.read(game)
        if not written:
            if action is None:
                action = decoded(code, cards)
            elif type(action) is ActivateAbility and action.payment is None:
                action = replace(action, payment=self.sources(True))
            self.rewind(game)
            engine_act(game, action, seat)
            self.end_tape(game)
        self.settled(game, written)

    def rewind(self, game: Game) -> None:
        """The engine plays a step that the block had begun: it draws the same random
        numbers."""
        self.draws += 1
        if self.drawn:
            self.selectors.rng = Tape(self.drawn, self.selectors.rng)
        if self.shuffled:
            game.rng = Tape(self.shuffled, game.rng)

    def end_tape(self, game: Game) -> None:
        """After :meth:`rewind`: random numbers are drawn as usual again."""
        if self.drawn:
            self.selectors.rng = self.selectors.rng.end()
            self.drawn = []
        if self.shuffled:
            game.rng = game.rng.end()
            self.shuffled = []

    def settled(self, game: Game, written: bool) -> None:
        """``Game._run_priority``: settle, then hand out priority until somebody
        has a choice, and list the choices. ``written``: whether the block is up
        to date; the objects are where it is not."""
        S = pointer(self.bridge.block)
        settled = False
        self.n, self.listed = 0, None
        while True:
            if not written:
                try:
                    self.write(game, False)
                except NotFlat:
                    self.behind = False
                    self.draws += 1
                    game._run_priority()
                    self.listed = game.take_settled_actions()
                    return
                written = True
            T = pointer(self.bridge.printings.table)
            if is_over(S):
                break
            if settled or calm(S, T):
                self.count(1, DONE)
            else:
                if not self.step(1, 0, 0):
                    self.rewind(game)
                    game._settle_triggers()
                    self.end_tape(game)
                    settled, written = True, False
                    continue
                if is_over(S):
                    break
            if not has_priority_point(S):
                if S[S_STEP] != NONE and S[S_PHASE] == ATTACK:
                    self.list_choices(game, S[S_TURN_PLAYER])
                break
            seat = S[S_PRIORITY]
            if seat == NONE:
                seat = S[S_PRIORITY] = S[S_TURN_PLAYER]
            if S[S_INTENT] == NONE or S[S_NSTACK] or seat != S[S_TURN_PLAYER]:
                self.list_choices(game, seat)
                if not self.only_pass():
                    break
                self.n, self.listed = 0, None
            # Handing priority to the other player changes nothing that rule
            # processes read.
            settled = not S[S_PASSED] >> (1 - seat) & 1
            if settled:
                S[S_PASSED] |= 1 << seat
                S[S_PRIORITY] = 1 - seat
                self.count(2, DONE)
            elif not self.step(2, seat, 0):
                self.rewind(game)
                game._priority_pass(seat)
                self.end_tape(game)
                written = False
        self.behind = self.current = True
        if not self.lazy:
            self.refresh(game)

    def only_pass(self) -> bool:
        """Whether the only choice is to pass."""
        if self.listed is not None:
            return len(self.listed) == 1 and type(self.listed[0]) is Pass
        return self.n == 1 and pointer(self.out)[0] == DO_PASS

    def write(self, game: Game, renew: bool) -> None:
        try:
            self.bridge.write(game, renew)
        except NotFlat:
            self.renew(self.bridge)
            raise
        if not self.same_selectors(game):
            self.find_selectors(game)

    def step(self, what: int, a: int, b: int) -> bool:
        """Play a step (``STEPS``) on the block. If it is one for the engine, take
        it back, bring the objects up to date and return False."""
        S, T = pointer(self.bridge.block), pointer(self.bridge.printings.table)
        who = pointer(self.who)
        if S[S_NNOTES] > NOTES_MAX // 2 or S[S_NGONE] - S[S_TAKEN] > GONE_MAX // 2:
            self.behind = True  # no room for what this step does
            self.refresh(self.game)
        elif S[S_NLOG] > LOG_MAX // 2:
            self.bridge.empty_log(self.game)
        room = ROOM.pop() if ROOM else new_room()
        kept, D, R = pointer(room[0]), pointer(room[1]), pointer(room[2])
        copy_block(kept, S)
        R[0] = self.steady = self.repeated = 0
        if self.noted:
            self.noted = []
        answers(self)
        if what == 0:
            answer = act(S, D, T, R, a, b, pointer(self.paid), who)
        elif what == 1:
            answer = settle(S, D, T, R, who)
        else:
            answer = pass_priority(S, T, R, a, who)
        answer = self.checked(answer)
        if S[S_OVERFLOW]:
            answer = LEFT_OVERFLOW
        self.count(what, answer)
        if answer == DONE:
            if self.drawn:
                self.drawn = []
            if self.shuffled:
                self.shuffled = []
                self.draws += 1
            if self.noted:
                self.recorder.note(self.noted)
            if self.repeated:
                self.feed.drop(self.repeated)
            ROOM.append(room)
            return True
        copy_block(S, kept)
        ROOM.append(room)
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
    # Between two moves
    # ------------------------------------------------------------------
    def over(self, game: Game) -> bool:
        """``game.over``, wherever the game is up to date."""
        return is_over(pointer(self.bridge.block)) if self.behind else game.over

    def winner(self, game: Game) -> int | None:
        """``game.state.winner``, wherever the game is up to date."""
        if not self.behind:
            return game.state.winner
        seat = pointer(self.bridge.block)[S_WINNER]
        return None if seat == NONE else seat

    def decision_player(self, game: Game) -> int:
        """``game.decision_player``, wherever the game is up to date."""
        if self.behind:
            return decider(pointer(self.bridge.block))
        return game.decision_player

    def discarding(self, game: Game) -> bool:
        """Whether a player must discard down to the hand limit."""
        if self.behind:
            return pointer(self.bridge.block)[S_DISCARDING]
        return game.state.hand_discard_pending

    def hand_card(self, game: Game, seat: int, index: int) -> Card:
        """A card in hand, wherever the game is up to date."""
        if not self.behind:
            return game.state.players[seat].hand[index]
        if self.bridge.asleep is not None:
            self.bridge.open(game)
        S = pointer(self.bridge.block)
        code = S[S_PLAYERS + seat * P_SIZE + P_HAND + index]
        return self.bridge.cards[(code & CARD) // COPY]

    def hand_size(self, game: Game, seat: int) -> int:
        if not self.behind:
            return len(game.state.players[seat].hand)
        return pointer(self.bridge.block)[S_PLAYERS + seat * P_SIZE + P_NHAND]

    def players_text(self, game: Game) -> str | None:
        """What a state digest says of the players (``digest.game_text``), if the block
        is the state of the game."""
        if not self.current:
            return None
        self.refresh(game)
        printings = self.bridge.printings
        if self.texts is None or self.texts.printings is not printings:
            self.texts = Texts(printings)
        return self.texts.both(game, self.bridge)

    # ------------------------------------------------------------------
    # Random moves
    # ------------------------------------------------------------------
    def random_moves(
        self, game: Game, first: Any, second: Any, agent: Any, steps: int, limit: int
    ) -> int:
        """Play on like two ``RandomPolicy`` that draw from ``first`` and ``second``
        and an environment in which ``agent`` pays: the same draws, moves and steps
        (``steps`` so far, and at most ``limit``). Returns the steps so far.

        It stops early, before it draws anything, at a decision for which a policy
        has to look at the objects, or which is up to a seat without random numbers
        (None)."""
        if game.recorder is not None or ACTIVATED_ABILITIES:
            return steps
        while steps < limit and self.current:
            S = pointer(self.bridge.block)
            if is_over(S):
                break
            seat = decider(S)
            rng = second if seat else first
            if rng is None:
                break
            if S[S_DISCARDING]:
                played = self.random_discards(game, seat, rng, limit - steps)
            else:
                played = self.random_move(game, seat, rng, agent, limit - steps)
            if not played:
                break
            steps += played
        return steps

    def agent_moves(self, game: Game, agents: Any, limit: int) -> int:
        """Play on, ``limit`` moves at most, while the seat that decides belongs to a
        ``RandomAgent`` or ``HeuristicPaymentAgent``: what its ``choose`` would choose,
        with the same draws. Returns how many moves."""
        lazy, self.lazy = self.lazy, game.recorder is None
        moves = 0
        while moves < limit and self.current and not ACTIVATED_ABILITIES:
            S = pointer(self.bridge.block)
            if is_over(S):
                break
            seat = decider(S)
            agent = agents[seat]
            if type(agent) is not RandomAgent and (
                type(agent) is not HeuristicPaymentAgent
            ):
                break
            if not self.agent_move(game, seat, agent):
                break
            moves += 1
        self.lazy = lazy
        self.refresh(game)
        return moves

    def agent_move(self, game: Game, seat: int, agent: Any) -> bool:
        """One of :meth:`agent_moves`, or False if the agent has to make it itself."""
        S, out, n = pointer(self.bridge.block), pointer(self.out), self.n
        if S[S_DISCARDING]:
            hand = S[S_PLAYERS + seat * P_SIZE + P_NHAND]
            count = hand - S[S_HAND_LIMIT]
            if count < 1 or hand > HAND_BITS:
                return False
            chosen = pick(agent.rng, comb(hand, count))
            self.play_code(
                game, seat, DO_DISCARD, nth_choice(hand, count, chosen), agent
            )
            return True
        if not n:  # the engine listed the actions
            return False
        i = self.random_action(seat, agent.rng)
        if i == NONE:
            return False
        self.play_code(game, seat, out[i], 0, agent)
        return True

    def random_action(self, seat: int, rng: Any) -> int:
        """The place in ``out`` of the action that ``RandomAgent.choose`` draws, or NONE
        before any draw if it has to look at the objects."""
        S, out, n = pointer(self.bridge.block), pointer(self.out), self.n
        if last_chance(S, seat):
            blocks = 0
            if S[S_STEP] == BLOCKER_DECLARATION:
                blocks = count_kind(out, n, DO_BLOCK)
            elif monster_abilities(out, n):
                return NONE
            if blocks:
                return find_kind(out, n, DO_BLOCK, pick(rng, blocks))
        return pick(rng, n)

    def random_move(self, game: Game, seat: int, rng: Any, agent: Any, most: int):
        """One move of :meth:`random_moves`: how many steps it was, 0 for none."""
        out, n = pointer(self.out), self.n
        if not n or n > MANY:  # none: the engine listed the actions
            return 0
        steps = 1
        parties = count_kind(out, n, DO_PARTY)
        if parties:
            # The environment asks for a party in several steps: that there is
            # one, each member, and that it is complete.
            i = find_kind(out, n, DO_PARTY, 0)
            if most < FIELD_MAX + 2 or out[i + parties - 1] & ~CARD != DO_PARTY:
                return 0
            chosen = min(int(rng.random() * n), n - 1)
            if i <= chosen < i + parties:
                chosen = i + pick(rng, parties)
                steps = 2 + len(places(out[chosen] & CARD))
        else:
            chosen = self.random_action(seat, rng)
            if chosen == NONE:
                return 0
        self.play_code(game, seat, out[chosen], 0, agent)
        return steps

    def play_code(
        self, game: Game, seat: int, code: int, cards: int, agent: Any
    ) -> None:
        """Play one of the legal actions in ``out``, for which ``agent`` chooses the
        payment, or discard ``cards``."""
        if not self.same_selectors(game):
            self.find_selectors(game)
        action = None
        kind = code & ~CARD
        if kind == DO_PLAY:
            if self.choose_payment(game, seat, code, agent):
                paid = pointer(self.paid)
                code |= paid[PAY_BACKUPS] << 8
                cards = paid[PAY_DISCARDS]
            else:
                self.refresh(game)
                action = agent.choose_payment(game, PLAYS[code & CARD])
                code, cards = self.numbers(game, action)
        elif kind == DO_ABILITY:
            action = self.action(seat, code)  # not paid yet: ``paid`` says how
            if not self.choose_payment(game, seat, code, agent):
                self.refresh(game)
                action = agent.choose_payment(game, action)
                code = self.numbers(game, action)[0]
        recorder = game.recorder
        self.current = False
        if recorder is None or recorder.game is not game:
            self.play(game, action, seat, code, cards, True)
            return
        if action is None:
            action = decoded(code, cards)
            if kind == DO_PLAY:  # it says more about the payment
                action = replace(action, payment=self.sources(True))
        elif action.payment is None:
            action = replace(action, payment=self.sources(True))
        self.refresh(game)
        with recorder.playing(self, action, seat):
            self.play(game, action, seat, code, cards, True)
            self.refresh(game)

    def random_discards(self, game: Game, seat: int, rng: Any, most: int) -> int:
        """Discard down to the hand limit, one card at a time."""
        S = pointer(self.bridge.block)
        hand = S[S_PLAYERS + seat * P_SIZE + P_NHAND]
        count = hand - S[S_HAND_LIMIT]
        if count < 1 or count > most or hand > HAND_BITS:
            return 0
        cards = 0
        for i in range(count):
            left = pick(rng, hand - i)
            place = 0
            while cards >> place & 1 or left:
                if not cards >> place & 1:
                    left -= 1
                place += 1
            cards |= 1 << place
        self.play_code(game, seat, DO_DISCARD, cards, None)
        return count

    # ------------------------------------------------------------------
    # The choices as the environment has them: all parties are one, for which it then
    # asks in steps, and cards are discarded one at a time. ``picked``: the places in
    # hand of those that were chosen for that so far.
    # ------------------------------------------------------------------
    def choices(self, picked: list) -> int:
        """How many choices there are, or 0 if only the list of actions says that."""
        if not self.current:
            return 0
        S, out, n = pointer(self.bridge.block), pointer(self.out), self.n
        if S[S_DISCARDING]:
            hand = S[S_PLAYERS + decider(S) * P_SIZE + P_NHAND]
            return hand - len(picked) if hand <= HAND_BITS else 0
        if n > MANY:
            return 0
        parties = count_kind(out, n, DO_PARTY)
        return n - parties + 1 if parties else n

    def facts(self, game: Game, picked: list, seat: int, sees: int) -> array | None:
        """What there is to know about the :meth:`choices` (``facts.py``), or None if
        the objects have to say it. ``sees``: how much of the opponent's hand."""
        n = self.choices(picked)
        S, T = pointer(self.bridge.block), pointer(self.bridge.printings.table)
        if not n or S[S_PLAYERS + seat * P_SIZE + P_NHAND] > HAND_BITS:
            return None
        known = array("i", bytes(4 * (X_SIZE + n * W_SIZE)))
        X, out = pointer(known), pointer(self.out)
        self.game, self.steady = game, 1
        answers(self)
        describe_state(S, T, X, seat, sees)
        picks = bits(picked, False)
        found = describe_choices(S, T, X, seat, out, self.n, picks)
        self.game = None
        return known if self.checked(found) == 1 else None

    def position(self, game: Game, picked: list, seat: int) -> tuple | None:
        """The same for the network (``learning/encoder.py``): the choices, and what
        ``seat``, who has to choose, sees of the state."""
        n = self.choices(picked)
        S, T = pointer(self.bridge.block), pointer(self.bridge.printings.table)
        if not n or S[S_PLAYERS + seat * P_SIZE + P_NHAND] > HAND_BITS:
            return None
        if seat != decider(S):
            return None
        known = array("i", bytes(4 * (X_SIZE + n * W_SIZE)))
        seen = array("i", bytes(4 * position_size(S, seat)))
        self.game, self.steady = game, 1
        answers(self)
        found = describe_position(S, T, pointer(seen), seat, len(picked))
        if found:
            picks, out = bits(picked, False), pointer(self.out)
            found = describe_choices(S, T, pointer(known), seat, out, self.n, picks)
        self.game = None
        return (known, seen) if self.checked(found) == 1 else None

    def choice_codes(self, picked: list) -> list[int] | None:
        """For each of the :meth:`choices` a number that says which it is: the seat, the
        kind, and the printing of a card in hand, or the place on the field. The number of
        an ability also says whose it is. None if only the list of actions says that."""
        if not self.choices(picked):
            return None
        S, out, n = pointer(self.bridge.block), pointer(self.out), self.n
        seat = decider(S)
        hand, mark = S_PLAYERS + seat * P_SIZE + P_HAND, seat << 28
        codes: list[int] = []
        if S[S_DISCARDING]:
            chosen = bits(picked, False)
            for i in range(S[S_PLAYERS + seat * P_SIZE + P_NHAND]):
                if not chosen >> i & 1:
                    codes.append(mark | DO_DISCARD | S[hand + i] & PRINTING)
            return codes
        i = 0
        while i < n:
            kind, chosen = out[i] & ~CARD, out[i] & CARD
            i += 1
            if kind == DO_PLAY:
                chosen = S[hand + chosen] & PRINTING
            elif kind == DO_ABILITY:
                chosen = self.ability_key(seat, chosen)
            elif kind == DO_PARTY:
                while i < n and out[i] & ~CARD == DO_PARTY:
                    chosen |= out[i] & CARD
                    i += 1
            codes.append(mark | kind | chosen)
        return codes

    def ability_key(self, seat: int, chosen: int) -> int:
        """A number for the ability that is in play at ``chosen``."""
        S = pointer(self.bridge.block)
        z, i, j = chosen >> 16, chosen >> 8 & 255, chosen & 255
        printing = S[S_PLAYERS + seat * P_SIZE + P_FIELD + z * ZONE + i * F_SIZE]
        printing &= PRINTING
        return ((printing * 4 + z) * FIELD_MAX + i) * 2 * ABILITIES_MAX + 2 * j + seat

    def choose(self, game: Game, index: int, picked: list, agent: Any) -> int:
        """Play the choice at ``index``: 1. Or 0 if the environment has to ask for more
        or to play it itself: a party, or another card to discard, which ``picked`` has
        then. ``agent`` chooses the payment."""
        S, out, n = pointer(self.bridge.block), pointer(self.out), self.n
        seat = decider(S)
        if S[S_DISCARDING]:
            chosen = bits(picked, False)
            place = 0
            while chosen >> place & 1 or index:
                index -= not chosen >> place & 1
                place += 1
            picked.append(place)
            hand = S[S_PLAYERS + seat * P_SIZE + P_NHAND]
            if len(picked) < hand - S[S_HAND_LIMIT]:
                return 0
            self.play_code(game, seat, DO_DISCARD, chosen | 1 << place, agent)
            return 1
        parties = count_kind(out, n, DO_PARTY)
        if parties:
            first = find_kind(out, n, DO_PARTY, 0)
            if index == first:
                return 0
            if index > first:
                index += parties - 1
        self.play_code(game, seat, out[index], 0, agent)
        return 1

    # ------------------------------------------------------------------
    # Payments
    # ------------------------------------------------------------------
    def pay(self, game: Game, action: Any, agent: Any) -> Any:
        """``agent.choose_payment(game, action)`` while the block is the state of
        the game. The payment for a card only says which cards pay, enough to play
        it, unless the game is recorded."""
        if isinstance(action, PlayCard):
            seat = decider(pointer(self.bridge.block))
            if self.choose_payment(game, seat, DO_PLAY | action.hand_index, agent):
                return PlayCard(
                    action.hand_index, self.sources(game.recorder is not None)
                )
            self.refresh(game)
            return agent.choose_payment(game, action)
        self.refresh(game)
        try:
            code = encode(game, action, self.bridge.printings)[0]
        except NotFlat:  # an ability that another card gave it
            return agent.choose_payment(game, action)
        if not self.choose_payment(game, action.source.player, code, agent):
            return agent.choose_payment(game, action)
        payment = self.sources(not self.quiet)
        return ActivateAbility(action.ability_id, action.source, None, payment)

    def choose_payment(self, game: Game, seat: int, code: int, agent: Any) -> bool:
        """Write the payment that ``agent`` chooses for a card or an ability into
        ``paid``, with the same draw. Returns False, without one, if the agent has
        to choose it itself."""
        if type(agent) is SeatPayments:
            agent = agent.agents[seat]
        cheapest = type(agent) is HeuristicPaymentAgent
        if not cheapest and type(agent) is not RandomAgent:
            return False
        if self.payments(game, seat, code, cheapest, 0 if cheapest else NONE) < 1:
            return False
        paid = pointer(self.paid)
        if cheapest and paid[PAY_TIES] == 1:
            return True
        wanted = pick(agent.rng, paid[PAY_TIES if cheapest else PAY_COUNT])
        if wanted or not cheapest:  # number 0 is there already
            S, T = pointer(self.bridge.block), pointer(self.bridge.printings.table)
            paid[PAY_WANTED] = wanted
            payments(S, T, S_PLAYERS + seat * P_SIZE, paid, pointer(self.who))
        return True

    def payments(
        self, game: Game, seat: int, code: int, cheapest: bool, wanted: int
    ) -> int:
        """``core.payments`` for a card or an ability: how many there are."""
        S, T = pointer(self.bridge.block), pointer(self.bridge.printings.table)
        paid, who, chosen = pointer(self.paid), pointer(self.who), code & CARD
        paid[PAY_CHEAPEST], paid[PAY_WANTED], paid[PAY_BEST] = cheapest, wanted, 1 << 30
        p = S_PLAYERS + seat * P_SIZE
        self.game, self.steady = game, 1
        answers(self)
        if code & ~CARD == DO_PLAY:
            count = card_payments(S, T, p, chosen, paid, who)
        else:
            z, i = chosen >> 16, chosen >> 8 & 255
            count = ability_payments(S, T, p, z, i, chosen & 255, paid, who)
        self.game = None
        return self.checked(count)

    def sources(self, whole: bool) -> Payment:
        """The payment that :meth:`payments` was asked for. Unless ``whole``, it does
        not say which CP the cards make and which of it is spent."""
        paid = pointer(self.paid)
        backups, discards = places(paid[PAY_BACKUPS]), places(paid[PAY_DISCARDS])
        extras = [
            None if paid[i] == NONE else paid[i]
            for i in (PAY_SPECIAL, PAY_SACRIFICE, PAY_DISCARD)
        ]
        if not whole:
            return Payment(backups, discards, (), (), (), *extras)
        n = len(backups)
        made = [paid[PAY_CP + i] for i in range(n + 2 * len(discards))]
        return Payment(
            backups,
            discards,
            tuple([ELEMENTS[element & 7] for element in made[:n]]),
            tuple([ELEMENTS[element & 7] for element in made[n::2]]),
            tuple(sorted([ELEMENTS[element] for element in made if element < 8])),
            *extras,
        )

    # ------------------------------------------------------------------
    # Legal actions
    # ------------------------------------------------------------------
    def list_choices(self, game: Game, seat: int) -> None:
        """List the legal actions: ``n`` codes in ``out``, or ``listed``."""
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
            self.n, self.listed = 0, game.legal_actions()
        else:
            self.n = n

    def actions(self) -> list | None:
        """What ``Game.take_settled_actions`` returns after the last move."""
        if self.listed is None and self.n:
            seat, out = decider(pointer(self.bridge.block)), pointer(self.out)
            self.listed = [self.action(seat, out[i]) for i in range(self.n)]
        return self.listed

    def action(self, seat: int, code: int) -> Any:
        """The action that ``core.legal`` wrote as ``code``."""
        if code & ~CARD != DO_ABILITY:
            return decoded(code, NONE)
        chosen = code & CARD
        printings, key = self.bridge.printings, self.ability_key(seat, chosen)
        found = printings.actions.get(key)
        if found is None:
            z, i, j = chosen >> 16, chosen >> 8 & 255, chosen & 255
            name = printings.abilities[key // (8 * FIELD_MAX * ABILITIES_MAX)][j]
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
            if what >= ASK_TOLD:
                return self.recorded(what, a, b)
            if what >= ASK_PICK:
                return self.lot(what, a)
            if what == ASK_CONDITION:
                known = self.condition(a, b)
                if known != NONE:
                    return known
            if self.steady < 2:
                self.bridge.read(self.game)
                self.steady *= 2
            return self.told(self.game, what, a, b)
        except BaseException as error:
            self.error = error
            return 0

    def condition(self, f: int, j: int) -> int:
        """Whether an ability can be used, as ``effects.condition`` finds."""
        S, T = pointer(self.bridge.block), pointer(self.bridge.printings.table)
        room = ROOM.pop() if ROOM else new_room()
        R = pointer(room[2])
        R[0] = 0
        known = condition(S, T, R, f, j)
        ROOM.append(room)
        return known

    def recorded(self, what: int, a: int, b: int) -> int:
        """Note a choice for the record of the game: ``a`` of the targets, which is at
        ``b`` in the block, or the answer ``b`` to a question ``a``. Or tell the next
        choice of the record, about ``a`` and one of ``b``: -1 if it is another."""
        if what == ASK_TOLD:
            answer = self.feed.look(self.repeated, CHOICES_OF[a])
            if a == TARGET_CHOICE or a == DISCARD_CHOICE:
                if answer is None and a == DISCARD_CHOICE:
                    answer = NONE
                elif type(answer) is not int or not 0 <= answer < b:
                    return -1
            elif type(answer) is not bool:
                return -1
            self.repeated += 1
            return answer
        if what == ASK_NOTE_TARGET:
            seat = (b - S_PLAYERS) // P_SIZE
            place = b - S_PLAYERS - seat * P_SIZE - P_FIELD
            z = place // ZONE
            target = PermanentRef(seat, ZONES[z], (place - z * ZONE) // F_SIZE)
            self.noted.append(("target", a, target))
        elif a == DISCARD_CHOICE:
            self.noted.append(("discard", None if b == NONE else b, None))
        else:
            self.noted.append((CHOICES_OF[a], b == 1, None))
        return 0

    def lot(self, what: int, count: int) -> int:
        """A random number: one of ``count``, or whether a coin shows heads."""
        if what == ASK_COIN:
            chance = self.selectors.rng.random()
            self.drawn.append(chance)
            return 1 if chance < 0.5 else 0
        if what == ASK_PICK:
            rng, drawn = self.selectors.rng, self.drawn
        else:
            rng, drawn = self.bridge.numbers(self.game), self.shuffled
        size = count.bit_length()
        number_ = count
        while number_ >= count:
            number_ = rng.getrandbits(size)
            drawn.append(number_)
        return number_

    def told(self, game: Game, what: int, a: int, b: int) -> int:
        """``a`` is the place of a permanent or a player in the block, or 0."""
        if what == ASK_STATE_TRIGGER:
            return 1 if state_triggers(game) else 0
        if what == ASK_BREAK_RULE:
            return 1 if damage_breaks(game) else 0
        if what == ASK_MUST_ATTACK:
            return 1 if game._compulsory_attackers() else 0
        state: GameState = game.state
        S = pointer(self.bridge.block)
        seat = (a - S_PLAYERS) // P_SIZE
        if what == ASK_COST:
            return cost_of(game, seat, b)
        permanent: Permanent = self.bridge.permanents[S[a + F_UID]]
        if what == ASK_KEYWORD:
            return 1 if has_keyword(permanent, KEYWORDS[b], state.turn, game) else 0
        if what == ASK_POWER:
            return number(game.power_of(permanent))
        if what == ASK_ELEMENTS:
            return elements(game.elements_of(permanent))
        if what == ASK_ATTACK:
            return 1 if game._can_attack(permanent) else 0
        if what == ASK_JOB:
            names = self.bridge.printings.names_at(b)
            return 1 if any(game.has_job(permanent, name) for name in names) else 0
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


def shuffle_sorted(W, n: int, ranks, rng: Any) -> None:
    """Sort ``n`` cards by their codes and ``draws.shuffle`` them."""
    for i in range(1, n):
        card, at = W[i], i
        rank = ranks[card & PRINTING]
        while at > 0 and ranks[W[at - 1] & PRINTING] > rank:
            W[at] = W[at - 1]
            at -= 1
        W[at] = card
    for i in range(n - 1, 0, -1):
        other = pick(rng, i + 1)
        W[i], W[other] = W[other], W[i]


def names_of(functions: list) -> list:
    return [
        (getattr(it, "__module__", None), getattr(it, "__qualname__", None))
        for it in functions
    ]


@cache
def default_names() -> list:
    """The names of what chooses for the players of a game that was given nothing,
    apart from the targets of effects. In compiled rules they are not those of the
    sources."""
    game = Game(([], []))
    return names_of(
        [game.ex_burst_selector, game.optional_selector, game.discard_selector]
    )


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


def nth_choice(count: int, most: int, index: int) -> int:
    """The bits of the tuple at ``index`` of ``combinations(range(count), most)``."""
    found = place = 0
    while most:
        others = comb(count - place - 1, most - 1)  # that have ``place``
        if index < others:
            found |= 1 << place
            most -= 1
        else:
            index -= others
        place += 1
    return found


def places(chosen: int) -> tuple[int, ...]:
    """The other way round: the places whose bit is set."""
    return tuple([i for i in range(HAND_BITS) if chosen >> i & 1])


def encoded(game: Game, action: Any, printings: Any) -> tuple[int, int]:
    """An action, but for abilities, as the code and the cards of ``core.act``."""
    if isinstance(action, Pass):
        return DO_PASS, 0
    if isinstance(action, PlayCard):
        if action.hand_index >= HAND_BITS:
            return 0, 0
        paid = action.payment
        code = DO_PLAY | action.hand_index | bits(paid.backups, False) << 8
        return code, bits(paid.discards, True)
    if isinstance(action, EndTurn):
        return DO_END_TURN, 0
    if isinstance(action, Attack):
        return DO_ATTACK | action.forward_index, 0
    return encode(game, action, printings)


def decoded(code: int, cards: int) -> Any:
    """The action that :func:`encoded` wrote, or, if ``cards`` is ``NONE``, the one
    that ``core.legal`` wrote, not paid yet. Not an ability."""
    kind, chosen = code & ~CARD, code & CARD
    if kind == DO_PLAY:
        if cards == NONE:
            return PLAYS[chosen]
        return PlayCard(chosen & 255, Payment(places(chosen >> 8), places(cards)))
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
    return DiscardToHandLimit(places(cards))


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


def cost_of(game: Game, seat: int, index: int) -> int:
    """What ``board.cost_of`` answers, from the objects."""
    spec = game.card_payment_spec(game.state.players[seat].hand[index], index, seat)
    element, count, odd = need(spec.required_elements)
    if odd or count > spec.required_total or spec.cp_backup_element is not None:
        options = game.payment_options_for_spec(spec, limit=1, player_index=seat)
        return ODD_COST | (1 if options else 0)
    return spec.required_total | element << 8 | count << 12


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
