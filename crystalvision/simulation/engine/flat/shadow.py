"""Plays real games twice, on the engine and on a block, and compares every move.

    python -m crystalvision.simulation.engine.flat.shadow --games 20
    python -m crystalvision.simulation.engine.flat.shadow --workloads any --games 200

The workloads are those of ``learning/bench.py``, whose decks only have cards of
Opus I, and ``any``: random moves with random decks from all sets.

Each environment that plays, a search's simulations included, plays on the engine
alone. A twin of it gets the same moves and plays them with ``play.py``. After every
move the two must be the same: state, log, random numbers, who has seen which card
and the next legal actions. The twin never starts again from the engine's game, so
one lost number is found sooner or later. Its block must also be what a new block
of its game would be. The first difference is an error.

At the end it says which steps the engine had to play for the block, and why. It
works with the Python and the compiled engine.
"""

from __future__ import annotations

import argparse
import collections
import random
import weakref
from contextlib import contextmanager

from ...envs.pettingzoo import FFTCGAECEnv, SeededSelectors
from .. import compiled
from ..actions import Payment, PlayCard
from ..cards import Card, load_card_database
from ..clone import clone
from ..replay import _game_summary, state_digest
from ..scripting import get_registry
from . import layout as at
from .blocks import differences
from .bridge import Bridge
from .play import STEPS, BlockPlay
from .printings import ELEMENTS, NotFlat

PAYMENTS = len(STEPS)
REASONS = {value: name for name, value in vars(at).items() if name.startswith("LEFT_")}


class Different(AssertionError):
    """The block played a move differently from the engine."""


class _Payments:
    """Remembers the action that a payment agent completed, for the twin."""

    def __init__(self, agent) -> None:
        self.agent = agent
        self.action = None

    def choose_payment(self, game, action):
        self.action = self.agent.choose_payment(game, action)
        return self.action


class _SamePayment:
    """The same choice for the twin; for a card only what ``BlockPlay.pay`` says."""

    def __init__(self, action) -> None:
        if isinstance(action, PlayCard):
            paid = action.payment
            action = PlayCard(action.hand_index, Payment(paid.backups, paid.discards))
        self.action = action

    def choose_payment(self, _game, _action):
        return self.action


class Shadow:
    """The twins of the environments that play, and what was counted."""

    def __init__(self) -> None:
        self.moves = 0
        #: ``(step, answer)`` -> how often; the answer is DONE or a ``LEFT_...``
        self.steps: collections.Counter = collections.Counter()
        self.failures: list[str] = []
        self.twins: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()

    def twin_of(self, env) -> FFTCGAECEnv:
        """The environment that repeats the moves of ``env``."""
        game, twin = self.twins.get(env, (None, None))
        if game is not env.game:  # a new environment, or it was reset
            twin = clone(env)
            twin.trusted = True
            twin._block_play = BlockPlay()
            twin._block_play.counts = self.steps
            self.twins[env] = env.game, twin
        return twin

    def compare(self, env, twin) -> None:
        """Raise :class:`Different` unless both environments are the same."""
        ours, theirs = twin.game, env.game
        found = []
        if state_digest(ours) != state_digest(theirs):
            a, b = _game_summary(ours, ""), _game_summary(theirs, "")
            found += [f"{x!r} != {y!r}" for x, y in zip(a, b) if x != y]
            found += [] if found else ["random numbers, or the log"]
        if ours.state.log != theirs.state.log:
            found.append(f"log: {ours.state.log[-5:]} != {theirs.state.log[-5:]}")
        if _seen(ours) != _seen(theirs):
            found.append(f"seen cards: {_seen(ours)} != {_seen(theirs)}")
        if twin._actions != env._actions:
            found.append(f"legal actions: {twin._actions} != {env._actions}")
        player = twin._block_play
        if player.current:
            try:
                new = Bridge(player.bridge).write(ours)
            except NotFlat as error:
                found.append(f"the block should not exist: {error}")
            else:
                found += differences(player.bridge.block, new)
            if not ours.over:  # the list is an old one then
                found += self.payments(ours, player, twin._actions)
        if found:
            raise Different("\n".join(found))

    def payments(self, game, player, actions) -> list[str]:
        """Differences in the payments for the cards that may be played."""
        found = []
        for action in actions:
            if not isinstance(action, PlayCard):
                continue
            seat, index = game.decision_player, action.hand_index
            count = player.payment(seat, index, -1)
            self.steps[PAYMENTS, min(count, at.DONE)] += 1
            if count < 0:
                continue
            ours = []
            for wanted in range(count):
                player.payment(seat, index, wanted)
                ours.append(player.sources())
            rows = game.payment_rows_for_action(PlayCard(index))
            theirs = [Payment(backups, discards) for backups, discards, *_ in rows]
            if ours != theirs:
                found.append(f"payments for {action}: {ours} != {theirs}")
        return found


def _seen(game) -> list[tuple[int, ...]]:
    """The places of the cards that each player knows, by zone."""
    return [
        tuple([i for i, card in enumerate(zone) if id(card) in zone.known_to(viewer)])
        for player in game.state.players
        for zone in (player.deck, player.hand)
        for viewer in (0, 1)
    ]


@contextmanager
def shadowed(shadow: Shadow):
    """Check every move that is played in an environment inside the block."""
    original = FFTCGAECEnv.advance
    busy = False

    def advance(env, index):
        nonlocal busy
        if busy:
            return original(env, index)
        busy = True
        env._block_play = None
        twin = shadow.twin_of(env)
        agent = env.payment_agent
        payments = env.payment_agent = _Payments(agent)
        try:
            action = env._actions[index]
            applied = original(env, index)
            twin.payment_agent = _SamePayment(payments.action)
            try:
                twin.advance(index)
                shadow.compare(env, twin)
            except Exception as error:
                # The game loop turns an exception into a crashed game.
                shadow.failures.append(f"{action!r}: {type(error).__name__}: {error}")
                raise
            shadow.moves += applied
            return applied
        finally:
            env.payment_agent = agent
            busy = False

    FFTCGAECEnv.advance = advance
    try:
        yield shadow
    finally:
        FFTCGAECEnv.advance = original


def any_deck(rng: random.Random) -> list[Card]:
    """50 cards of two Elements, Light and Dark: mostly ones with a script."""
    database = load_card_database()
    scripts = get_registry()
    elements = {*rng.sample(ELEMENTS[:6], 2), "Light", "Dark"}
    usable = [
        card
        for code, card in sorted(database.cards.items())
        if set(card.elements) <= elements
    ]
    scripted = [card for card in usable if card.code in scripts]
    backups = [card for card in scripted if card.card_type == "Backup"]
    deck: list[Card] = []
    for pool, count in ((backups, 15), (scripted, 25), (usable, 10)):
        deck += rng.choices(pool, k=count)
    return deck


def play_any(index: int) -> None:
    """A game between two decks of :func:`any_deck` with random moves."""
    from ...learning.policies import RandomPolicy

    rng = random.Random(index)
    env = FFTCGAECEnv(
        [any_deck(rng), any_deck(rng)],
        seed=index,
        reveal_all={0: "forget", 1: "forget"},
        action_mode="base",
        selectors=SeededSelectors(index),
        first_player=index % 2,
    )
    env.reset(seed=index)
    policies = [RandomPolicy(2 * index + 1), RandomPolicy(2 * index + 2)]
    while not env.game.over:
        seat = env.possible_agents.index(env.agent_selection)
        env.step(policies[seat].choose_index(env, seat))


def play(shadow: Shadow, workloads, games: int, first: int = 0) -> None:
    """Play ``games`` games per deck condition of each workload, checked."""
    from ...learning import bench

    with shadowed(shadow):
        for workload in workloads:
            if workload == "any":
                for index in range(first, first + games):
                    play_any(index)
                continue
            for task in bench.tasks_for(workload, games, first):
                bench.play(task)
                if shadow.failures:
                    raise Different(f"{task}: {shadow.failures[0]}")


def main() -> None:
    from ...learning import bench

    parser = argparse.ArgumentParser(description="Check the block on real games.")
    parser.add_argument("--workloads", nargs="+", default=["random", "snapshot"])
    parser.add_argument("--games", type=int, default=4, help="games per condition")
    parser.add_argument("--first", type=int, default=0, help="first game index")
    options = parser.parse_args()
    bench.warm_up()
    shadow = Shadow()
    play(shadow, options.workloads, options.games, options.first)
    print(
        f"{shadow.moves} moves on the engine and on the block: the same "
        f"({'compiled' if compiled.active() else 'in Python'})"
    )
    for step, name in enumerate((*STEPS, "payments")):
        counts = {a: n for (what, a), n in shadow.steps.items() if what == step}
        total = sum(counts.values())
        print(f"{name}: {total}, {counts.pop(at.DONE, 0) / total:.1%} on the block")
        for answer, count in sorted(counts.items(), key=lambda item: -item[1]):
            print(f"  {count:7} {count / total:6.1%} {REASONS[answer]}")


if __name__ == "__main__":
    main()
