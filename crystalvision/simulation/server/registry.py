"""The games of one server process.

    registry = GameRegistry()
    game = registry.create([deck, other_deck], seed=7, seats=(None, "random"))
    while not game.over:
        if game.seat == 0:
            actions = registry.actions(game.id, 0)
            game = registry.act(game.id, 0, choose(actions), game.revision)
        else:
            game = registry.play(game.id)

A seat belongs to somebody outside (None), who calls :meth:`GameRegistry.act`, or to a
policy of this process, for which :meth:`GameRegistry.play` moves. Every move is played
exactly as in a game of its own: the same seeds and moves give the same game, whatever
the other games do meanwhile.

Between two moves a game takes a few KB (``FFTCGAECEnv.rest``). Only the ``awake`` games
that were used last keep their objects, so that a game that is played quickly does not
have to make them again and again. One that waits for ``sleep`` seconds takes even less,
and 0.1 ms more to go on.

Calls may come from several threads, but only one runs at a time: all games share the
runtime of the card scripts, which is not thread-safe. A move takes a fraction of a
millisecond. A policy that thinks for long belongs in another process (``shards.py``).

What a player has to choose while an effect resolves (targets, "you may") is up to the
sub-decision policy of its seat (``SeededSelectors``), for players outside too.
"""

from __future__ import annotations

import secrets
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import cache
from typing import Any

from ..engine.abilities import ActivateAbility
from ..engine.actions import Payment, PlayCard
from ..engine.cards import Card, deck_cards
from ..engine.flat.rest import again, drawn
from ..engine.rules import Game, GameRules
from ..envs.pettingzoo import FFTCGAECEnv, SeededSelectors
from ..learning.policies import RandomPolicy, play_out

FOREVER = 1 << 30
SLEEPERS = 4  # games at most that are put to sleep at a time


class GameServerError(Exception):
    """A request that was refused. Nothing has changed."""


class UnknownGame(GameServerError):
    """There is no such game (any more)."""


class ServerFull(GameServerError):
    """There are as many games as allowed."""


class StaleRevision(GameServerError):
    """The game has moved on since the caller looked at it."""


class NotYourTurn(GameServerError):
    """Somebody else has to decide, or the game is over."""


class IllegalChoice(GameServerError):
    """There is no such action, or it cannot be paid for like that."""


@dataclass(frozen=True)
class GameStatus:
    """What everybody may know about a game."""

    id: str
    revision: int  # how many choices were made
    seat: int | None  # who has to decide; None when the game is over
    over: bool
    winner: int | None


@dataclass(frozen=True)
class GameSpec:
    """How a game began. With the choices from outside, that is all of it: the policies
    of the server make the same choices again."""

    decks: tuple[tuple[str, ...], tuple[str, ...]]
    seed: int
    seats: tuple[str | None, str | None]
    sub_decisions: tuple[str, str]
    first_player: int
    rules: GameRules | None


class _Session:
    """One game of a registry."""

    __slots__ = ("spec", "env", "policies", "revision", "status", "choices", "used")

    def __init__(self, spec: GameSpec, env: FFTCGAECEnv, policies: list) -> None:
        self.spec = spec
        self.env = env
        self.policies = policies
        self.revision = 0
        self.status: GameStatus | None = None
        #: Those from outside: revision, index and payment
        self.choices: list[tuple[int, int, Payment | None]] = []
        self.used = 0.0

    def sleep(self) -> None:
        """Take as little memory as possible."""
        self.env.rest(deep=True)
        for seat, policy in enumerate(self.policies):
            if type(policy) is RandomPolicy and self.spec.seats[seat]:
                policy.rng = drawn(policy.rng, _policy_seed(self.spec.seed, seat))

    def wake(self) -> None:
        for policy in self.policies:
            if type(policy) is RandomPolicy:
                policy.rng = again(policy.rng)


def _policy_seed(seed: int, seat: int) -> int:
    return 2 * seed + seat


class _Paid:
    """Pays as somebody outside has said."""

    def __init__(self, payment: Payment) -> None:
        self.payment = payment

    def choose_payment(self, _game: Game, action: PlayCard | ActivateAbility):
        return replace(action, payment=self.payment)


def ladder_player(name: str):
    """The player of the benchmark ladder that is called ``name``."""
    from ..learning.ladder import REGISTRY  # which needs numpy

    if name not in REGISTRY:
        raise ValueError(f"Unknown policy {name!r}: random or one of {list(REGISTRY)}")
    return REGISTRY[name]


def make_policy(name: str, seed: int):
    """A policy for a seat: ``random``, or a player of the benchmark ladder."""
    if name == "random":
        return RandomPolicy(seed)
    from ..learning.ladder import make_policy as make

    return make(ladder_player(name), seed)


@cache
def _sub_decisions(name: str | None) -> str:
    """How the seat of such a player chooses while an effect resolves."""
    if name is None or name == "random":
        return "deterministic"
    return ladder_player(name).sub_decisions or "deterministic"


class GameRegistry:
    """Games that are played at the same time in this process.

    ``limit``: how many there may be. ``awake``: how many of them keep their objects.
    ``sleep``: seconds until one of the others takes as little memory as possible.
    ``idle``: seconds after which a game that nobody uses may be dropped, and only then,
    to make room for a new one. ``make``: makes the policy for a name and a seed.
    """

    def __init__(
        self,
        limit: int = 10_000,
        awake: int = 16,
        sleep: float = 2.0,
        idle: float = 3600.0,
        make: Callable[[str, int], Any] = make_policy,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.limit = limit
        self.awake = awake
        self.sleep = sleep
        self.idle = idle
        self._make = make
        self._clock = clock
        self._lock = threading.RLock()
        self._sessions: dict[str, _Session] = {}
        #: Those with objects, the one that was used last at the end
        self._awake: OrderedDict[str, _Session] = OrderedDict()
        #: Those at rest that do not sleep yet, in the same order
        self._resting: OrderedDict[str, _Session] = OrderedDict()
        self._decks: dict[tuple[str, ...], list[Card]] = {}  # for all games with it
        self._created = 0

    def __len__(self) -> int:
        return len(self._sessions)

    # ------------------------------------------------------------------
    # Games come and go
    # ------------------------------------------------------------------
    def create(
        self,
        decks: Sequence[Sequence[str | Card]],
        seed: int | None = None,
        seats: Sequence[Any] = (None, None),
        sub_decisions: Sequence[str | None] | Mapping[int, str] | None = None,
        first_player: int = 0,
        rules: GameRules | None = None,
        game_id: str | None = None,
    ) -> GameStatus:
        """Begin a game. No policy moves before :meth:`play`.

        ``seats``: for each None, the name of a policy, or a policy. A policy with a
        name gets a seed of its own from ``seed``. ``sub_decisions``: a key of
        ``SUB_DECISION_SPECS`` for each seat, by default that of its policy."""
        if len(decks) != 2 or len(seats) != 2:
            raise ValueError("A game has two decks and two seats")
        seed = secrets.randbits(48) if seed is None else seed
        names = [
            seat if seat is None or isinstance(seat, str) else "" for seat in seats
        ]
        given = (None, None) if sub_decisions is None else sub_decisions
        if isinstance(given, Mapping):
            given = given.get(0), given.get(1)
        chosen = [
            how or _sub_decisions(name or None) for how, name in zip(given, names)
        ]
        with self._lock:
            if game_id is not None and game_id in self._sessions:
                raise ValueError(f"There is a game {game_id!r} already")
            if len(self._sessions) >= self.limit:
                self.expire()
            if len(self._sessions) >= self.limit:
                raise ServerFull(f"There are {len(self._sessions)} games")
            played = [self._deck(deck) for deck in decks]
            env = FFTCGAECEnv(
                played,
                seed=seed,
                rules=rules,
                action_mode="base",
                selectors=SeededSelectors.from_spec(seed, chosen),
                first_player=first_player,
            )
            env.reset(seed=seed)
            env.play_trusted()  # nobody else changes it, and we check every choice
            env.logged = False
            policies = [
                (
                    self._make(seat, _policy_seed(seed, number))
                    if isinstance(seat, str)
                    else seat
                )
                for number, seat in enumerate(seats)
            ]
            codes = tuple([tuple([card.code for card in deck]) for deck in played])
            spec = GameSpec(
                codes, seed, tuple(names), tuple(chosen), first_player, rules
            )
            if game_id is None:
                self._created += 1
                game_id = f"{self._created:x}-{secrets.token_hex(4)}"
            session = self._sessions[game_id] = _Session(spec, env, policies)
            return self._moved(game_id, session)

    def _deck(self, deck: Sequence[str | Card]) -> list[Card]:
        """The cards of a deck, which all games with the same deck share."""
        cards = list(deck)
        if any(isinstance(card, str) for card in cards):
            cards = deck_cards(cards)
        codes = tuple([card.code for card in cards])
        known = self._decks.get(codes)
        if known is None or known != cards:
            known = self._decks[codes] = cards
        return known

    def close(self, game_id: str) -> None:
        """Forget a game."""
        with self._lock:
            self._session(game_id)
            del self._sessions[game_id]
            self._awake.pop(game_id, None)
            self._resting.pop(game_id, None)

    def expire(self, idle: float | None = None) -> list[str]:
        """Forget the games that nobody has used for ``idle`` seconds."""
        with self._lock:
            before = self._clock() - (self.idle if idle is None else idle)
            old = [key for key, game in self._sessions.items() if game.used <= before]
            for game_id in old:
                self.close(game_id)
            return old

    # ------------------------------------------------------------------
    # Looking at a game
    # ------------------------------------------------------------------
    def _session(self, game_id: str) -> _Session:
        session = self._sessions.get(game_id)
        if session is None:
            raise UnknownGame(f"There is no game {game_id!r}")
        return session

    def status(self, game_id: str) -> GameStatus:
        with self._lock:
            return self._session(game_id).status

    def games(self) -> list[GameStatus]:
        with self._lock:
            return [session.status for session in self._sessions.values()]

    def _turn(self, game_id: str, seat: int) -> _Session:
        """The game, if ``seat`` has to decide."""
        session = self._session(game_id)
        if session.status.seat != seat:
            raise NotYourTurn(f"Seat {seat} has nothing to decide in {game_id!r}")
        return session

    def actions(self, game_id: str, seat: int) -> list:
        """What ``seat`` can do now. Its choice is the index of one of them. Members of
        a party, and cards to discard, are chosen one after the other."""
        with self._lock:
            session = self._turn(game_id, seat)
            actions = session.env.legal_actions
            self._use(game_id, session)
            return actions

    def payments(self, game_id: str, seat: int, index: int) -> list[Payment]:
        """How ``seat`` can pay for the action at ``index``."""
        with self._lock:
            session = self._turn(game_id, seat)
            game, action = session.env.game, self._action(session, index)
            found: list[Payment] = []
            if isinstance(action, (PlayCard, ActivateAbility)):
                found = game.payment_options_for_spec(
                    game.payment_spec_for_action(action),
                    include_extra_sources=True,
                    limit=1024,
                    player_index=seat,
                )
            self._use(game_id, session)
            return list(found)

    def log(self, game_id: str, since: int = 0) -> list[str]:
        """The lines of the log from ``since`` on. They are for the server: some say
        what only one player may know."""
        with self.look(game_id) as game:
            return game.state.log[since:]

    @contextmanager
    def look(self, game_id: str):
        """The engine's own ``Game``, to be read and not changed, and only inside of the
        ``with`` block."""
        with self._lock:
            session = self._session(game_id)
            try:
                yield session.env.game
            finally:
                self._use(game_id, session)

    # ------------------------------------------------------------------
    # Playing
    # ------------------------------------------------------------------
    @staticmethod
    def _action(session: _Session, index: int) -> Any:
        actions = session.env.legal_actions
        if type(index) is not int or not 0 <= index < len(actions):
            raise IllegalChoice(f"No action {index!r}: there are {len(actions)}")
        return actions[index]

    def act(
        self,
        game_id: str,
        seat: int,
        index: int,
        revision: int,
        payment: Payment | None = None,
    ) -> GameStatus:
        """Make a choice for ``seat``: the action at ``index``, which was seen when the
        game was at ``revision``. Without a ``payment`` the environment chooses one."""
        with self._lock:
            session = self._session(game_id)
            if revision != session.revision:
                raise StaleRevision(f"{game_id!r} is at {session.revision} by now")
            self._turn(game_id, seat)
            if session.policies[seat] is not None:
                raise NotYourTurn(f"A policy plays seat {seat} of {game_id!r}")
            env = session.env
            if payment is None:
                if type(index) is not int or not 0 <= index < env.count_actions():
                    raise IllegalChoice(f"No action {index!r}")
                env.advance(index)
            else:
                self._pay(session, index, payment)
            session.choices.append((session.revision, index, payment))
            session.revision += 1
            return self._moved(game_id, session)

    def _pay(self, session: _Session, index: int, payment: Payment) -> None:
        """Play the action at ``index`` and pay for it like that."""
        env, action = session.env, self._action(session, index)
        if not isinstance(action, (PlayCard, ActivateAbility)):
            raise IllegalChoice(f"{action!r} costs nothing")
        if not isinstance(payment, Payment) or not env.game.can_pay_action(
            action, payment, session.status.seat
        ):
            raise IllegalChoice(f"{payment!r} does not pay for {action!r}")
        agent, env.payment_agent = env.payment_agent, _Paid(payment)
        try:
            env.advance(index)
        finally:
            env.payment_agent = agent

    def play(self, game_id: str, limit: int | None = None) -> GameStatus:
        """Let the policies move until somebody outside has to decide, or the game is
        over, or they have made ``limit`` choices."""
        with self._lock:
            session = self._session(game_id)
            seat = session.status.seat
            if seat is None or session.policies[seat] is None or limit == 0:
                return session.status
            most = FOREVER if limit is None else session.revision + limit
            session.wake()
            session.revision = play_out(
                session.env, session.policies, session.revision, most
            )
            return self._moved(game_id, session)

    # ------------------------------------------------------------------
    # After each use
    # ------------------------------------------------------------------
    def _moved(self, game_id: str, session: _Session) -> GameStatus:
        env = session.env
        over = bool(env.over)
        session.status = GameStatus(
            game_id,
            session.revision,
            None if over else env.decision_player,
            over,
            env.winner,
        )
        self._use(game_id, session)
        return session.status

    def _use(self, game_id: str, session: _Session) -> None:
        """``session`` was used just now. Others may have to rest."""
        if game_id not in self._sessions:  # closed by whoever looked at it
            return
        now = session.used = self._clock()
        self._awake[game_id] = session
        self._awake.move_to_end(game_id)
        self._resting.pop(game_id, None)
        while len(self._awake) > self.awake:
            other_id, other = self._awake.popitem(last=False)
            other.env.rest()
            self._resting[other_id] = other
        for _ in range(SLEEPERS):
            other_id = next(iter(self._resting), None)
            if other_id is None or self._resting[other_id].used > now - self.sleep:
                break
            self._resting.pop(other_id).sleep()

    # ------------------------------------------------------------------
    # Games as data
    # ------------------------------------------------------------------
    def export(self, game_id: str) -> dict:
        """All it takes to play the game again up to now: :meth:`restore`."""
        with self._lock:
            session = self._session(game_id)
            if "" in session.spec.seats:
                raise ValueError("The policy of a seat has no name")
            return {
                "spec": session.spec,
                "choices": list(session.choices),
                "revision": session.revision,
            }

    def restore(self, exported: dict, game_id: str | None = None) -> GameStatus:
        """Play a game of :meth:`export` again, up to where it was."""
        spec: GameSpec = exported["spec"]
        with self._lock:
            status = self.create(
                spec.decks,
                spec.seed,
                spec.seats,
                spec.sub_decisions,
                spec.first_player,
                spec.rules,
                game_id,
            )
            try:
                for revision, index, payment in exported["choices"]:
                    status = self.play(status.id, revision - status.revision)
                    status = self.act(status.id, status.seat, index, revision, payment)
                return self.play(status.id, exported["revision"] - status.revision)
            except GameServerError:
                self.close(status.id)
                raise
