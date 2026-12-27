"""Plays real games twice, on the engine and on a block, and compares every move.

    python -m crystalvision.simulation.engine.flat.shadow --games 20
    python -m crystalvision.simulation.engine.flat.shadow --workloads any --games 200
    python -m crystalvision.simulation.engine.flat.shadow --workloads records --games 50
    python -m crystalvision.simulation.engine.flat.shadow --workloads cards --games 1000

The workloads are those of ``learning/bench.py``, whose decks only have cards of
Opus I; ``any``: random moves with random decks from all sets; ``cards``: the scripted
cards one after the other, each on a board that suits it; and ``records``: games of
agents without an environment. Random games seldom bring together what a card needs, so
a change of the card scripts needs ``cards``.

Each environment that plays, a search's simulations included, plays on the engine
alone. A twin of it gets the same moves and plays them with ``play.py``. After every
move the two must have the same legal actions. After some, chosen at random, all else
must be the same too: state, log, random numbers and who has seen which card. The
twin's objects are only brought up to date then. After others it is only asked for the
number of its actions and for their features, and plays its next move by number. Before
some moves it rests (``rest.py``). It never starts again from the engine's game, so one
lost number is found sooner or later. Its block must also be what a new block of its game
would be. The first difference is an error.

Where two random policies play a game out, a second copy does so at once with
``BlockPlay.random_moves``. It must end after as many steps, with the same game and
the same random numbers.

The agents of ``records`` play each game five times: with the engine's own loop and with
``loop.py``, both also recorded, and once more from the record. All must end the same,
and the records must be equal to the letter.

At the end it says which steps the engine had to play for the block, and why. It
works with the Python and the compiled engine.
"""

from __future__ import annotations

import argparse
import collections
import copy
import random
import re
import weakref
from contextlib import contextmanager
from os.path import commonprefix

from ...envs.pettingzoo import FFTCGAECEnv, SeededSelectors
from .. import compiled, loop
from ..abilities import ActivateAbility
from ..actions import Attack, Payment, PlayCard
from ..agents import RandomAgent
from ..cards import Card, load_card_database
from ..clone import clone
from ..digest import game_text, permanent_text
from ..heuristics import HeuristicPaymentAgent
from ..replay import GameRecorder, Replay, state_digest
from ..rules import Game, IllegalAction
from ..scripting import get_registry
from ..state import Permanent, Phase
from . import layout as at
from .blocks import differences, encode
from .bridge import Bridge
from .play import STEPS, BlockPlay
from .printings import ELEMENTS, NotFlat

PAYMENTS = len(STEPS)
FIELD = {"Forward": "forwards", "Backup": "backups", "Monster": "monsters"}
COMPARED = 0.3  # of the moves are followed by a full comparison
COUNTED = 0.3  # by one that does not list the actions of the twin
RESTED = 0.3  # before so many moves the twin rests
MOVES_MAX = 5000  # in a game of ``records``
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
        #: Games that a copy has already played out: ``_Ahead`` by environment
        self.ahead: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
        self.played_out = 0
        self.rests = self.restless = 0  # how often a twin rested, or could not
        self.rng = random.Random(0)

    def twin_of(self, env) -> FFTCGAECEnv:
        """The environment that repeats the moves of ``env``."""
        game, twin = self.twins.get(env, (None, None))
        if game is not env.game:  # a new environment, or it was reset
            twin = _on_block(env)
            twin.play_trusted()
            twin._block_play.counts = self.steps
            self.twins[env] = env.game, twin
        return twin

    def rest(self, twin) -> None:
        """Let the twin rest, and wake it."""
        rested = twin.rest(deep=self.rng.random() < 0.5)
        self.rests += rested
        self.restless += not rested
        twin._block_play.counts = self.steps

    def compare(self, env, twin) -> None:
        """Raise :class:`Different` unless both environments are the same."""
        if twin.over != env.over or twin.decision_player != env.decision_player:
            raise Different("whose turn it is, or whether the game is over")
        kind = self.rng.random()
        if kind > COMPARED and not env.over:
            if kind < COMPARED + COUNTED:
                self.compare_numbers(env, twin)
            elif twin._actions != env._actions:
                raise Different(f"legal actions: {twin._actions} != {env._actions}")
            return
        ours, theirs = twin.game, env.game
        found = []
        if state_digest(ours) != state_digest(theirs):
            a, b = game_text(ours, "", ""), game_text(theirs, "", "")
            if a == b:
                found.append("random numbers, or the log")
            else:
                start = len(commonprefix([a, b]))
                start = max(start - 200, 0)
                found.append(f"{a[start:][:400]} != {b[start:][:400]}")
        if ours.state.log != theirs.state.log:
            found.append(f"log: {ours.state.log[-5:]} != {theirs.state.log[-5:]}")
        if _seen(ours) != _seen(theirs):
            found.append(f"seen cards: {_seen(ours)} != {_seen(theirs)}")
        if _spoken_of(ours) != _spoken_of(theirs):
            found.append(f"in play: {_spoken_of(ours)} != {_spoken_of(theirs)}")
        if not env.over and twin._actions != env._actions:  # else an old list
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

    def compare_numbers(self, env, twin) -> None:
        """The same for the number of actions and their features."""
        from ...learning.phase1_features import decision_phis

        if twin.count_actions() != len(env._actions):
            count = twin.count_actions()
            raise Different(f"{count} actions, not {len(env._actions)}: {env._actions}")
        seat = env.decision_player
        ours, theirs = decision_phis(twin, seat), decision_phis(env, seat)
        if ours.tobytes() != theirs.tobytes():
            found = (ours != theirs).nonzero()
            raise Different(f"features {found} of {env._actions}")

    def payments(self, game, player, actions) -> list[str]:
        """Differences in the payments for the current actions, and in the one that
        ``HeuristicPaymentAgent`` chooses."""
        found, seat = [], game.decision_player
        for action in actions:
            if not isinstance(action, (PlayCard, ActivateAbility)):
                continue
            try:
                code = encode(game, action, player.bridge.printings)[0]
            except NotFlat:  # an ability that another card gave it
                continue
            count = player.payments(game, seat, code, False, at.NONE)
            self.steps[PAYMENTS, min(count, at.DONE)] += 1
            if count < 0:
                continue
            ours = []
            for wanted in range(count):
                player.payments(game, seat, code, False, wanted)
                ours.append(player.sources(True))
            theirs = [Payment(*row) for row in game.payment_rows_for_action(action)]
            if ours != theirs:
                found.append(f"payments for {action}: {ours} != {theirs}")
            agents = [HeuristicPaymentAgent(self.moves) for _ in range(2)]
            if theirs and player.choose_payment(game, seat, code, agents[0]):
                cheapest = agents[1].choose_payment(game, action).payment
                if player.sources(True) != cheapest:
                    found.append(f"cheapest: {player.sources(True)} != {cheapest}")
                if agents[0].rng.random() != agents[1].rng.random():
                    found.append("cheapest: random numbers")
        return found


class _Ahead:
    """A copy of an environment in which ``RandomPolicy`` plays the game out."""

    def __init__(self, env, rngs, steps: int, limit: int, silent: bool) -> None:
        from ...learning.policies import RandomPolicy, play_out

        self.rngs, self.silent = rngs, silent
        self.env = _on_block(env)
        if silent:
            self.env.simulate()
        else:
            self.env.play_trusted()
        self.policies = [RandomPolicy(), RandomPolicy()]
        for policy, rng in zip(self.policies, rngs):
            policy.rng.setstate(rng.getstate())
        self.left = play_out(self.env, self.policies, steps, limit) - steps

    def compare(self, env) -> None:
        """Raise :class:`Different` unless ``env`` has come to the same end."""
        if env.over != self.env.over:
            raise Different(f"played out: over after {self.left} more steps")
        for policy, rng in zip(self.policies, self.rngs):
            if policy.rng.getstate() != rng.getstate():
                raise Different("played out: random numbers")
        digests = []
        for game in (self.env.game, env.game):
            log = game.state.log
            game.state.log = [] if self.silent else log
            digests.append(state_digest(game))
            game.state.log = log
        if digests[0] != digests[1]:
            raise Different("played out: the state, or the log")


def _on_block(env) -> FFTCGAECEnv:
    """A copy of an environment that is played on a block."""
    made = clone(env)
    made._block_play = BlockPlay()
    return made


def _seen(game) -> list[tuple[int, ...]]:
    """The places of the cards that each player knows, by zone."""
    return [
        tuple([i for i, card in enumerate(zone) if id(card) in zone.known_to(viewer)])
        for player in game.state.players
        for zone in (player.deck, player.hand)
        for viewer in (0, 1)
    ]


def _spoken_of(game) -> list[str]:
    """All about the permanents of the battle and the sources on the stack. A digest has
    only their cards, but effects can still change those that have left the field, and
    players and abilities still read them."""
    state = game.state
    found = [state.attacker, state.blocker, *state.party]
    found += [item.source for item in (*state.stack, *game.ability_resolver.stack)]
    for item in state.stack:
        found += item.targets
    for _turn, target, _seat, source, _code in game.delayed_break_watches:
        found += [target, source]
    return [permanent_text(item) for item in found if isinstance(item, Permanent)]


@contextmanager
def shadowed(shadow: Shadow):
    """Check every move that is played in an environment inside the block."""
    original, original_moves = FFTCGAECEnv.advance, FFTCGAECEnv.random_moves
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
                if shadow.rng.random() < RESTED:
                    shadow.rest(twin)
                twin.advance(index)
                shadow.compare(env, twin)
                ahead = shadow.ahead.get(env)
                if ahead is not None:
                    ahead.left -= 1
                    if ahead.left == 0 or env.over:
                        del shadow.ahead[env]
                        ahead.compare(env)
                        shadow.played_out += 1
            except Exception as error:
                # The game loop turns an exception into a crashed game.
                shadow.failures.append(f"{action!r}: {type(error).__name__}: {error}")
                raise
            shadow.moves += applied
            return applied
        finally:
            env.payment_agent = agent
            busy = False

    def random_moves(env, first, second, steps, limit):
        """A copy plays the game out, ``env`` itself one move at a time."""
        nonlocal busy
        if busy:
            return original_moves(env, first, second, steps, limit)
        if env not in shadow.ahead:
            busy = True
            env._block_play = None
            silent = shadow.rng.random() < 0.5
            try:
                ahead = _Ahead(env, (first, second), steps, limit, silent)
                shadow.ahead[env] = ahead
            except Exception as error:
                shadow.failures.append(f"played out: {type(error).__name__}: {error}")
                raise
            finally:
                busy = False
        return steps

    FFTCGAECEnv.advance, FFTCGAECEnv.random_moves = advance, random_moves
    try:
        yield shadow
    finally:
        FFTCGAECEnv.advance, FFTCGAECEnv.random_moves = original, original_moves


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


def any_env(index: int) -> FFTCGAECEnv:
    """A new game between two decks of :func:`any_deck`."""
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
    return env


def play_any(index: int) -> None:
    """Random moves in the game of :func:`any_env`."""
    from ...learning.policies import RandomPolicy, play_out

    env = any_env(index)
    env.play_trusted()
    play_out(env, [RandomPolicy(2 * index + 1), RandomPolicy(2 * index + 2)], 0, 5000)


class CardGames:
    """Short games in the middle of which there is a certain card with a script."""

    MOVES = 24

    def __init__(self) -> None:
        self.scripts = get_registry()
        cards = [card for _, card in sorted(load_card_database().cards.items())]
        self.cards = [card for card in cards if card.card_type in FIELD or _cast(card)]
        self.scripted = [card for card in self.cards if card.code in self.scripts]
        self.characters = [card for card in self.cards if not _cast(card)]
        self.summons = [card for card in self.cards if _cast(card)]
        self.payers = [
            card
            for card in self.cards
            if card.card_type == "Backup" and card.code not in self.scripts
        ]
        #: What a script can name -> the cards that have it
        self.having: dict[str, list[Card]] = collections.defaultdict(list)
        for card in self.cards:
            for word in {card.job, card.name, *card.categories, *card.elements}:
                self.having[word].append(card)

    def related(self, card: Card, rng: random.Random) -> Card:
        """A card that the script of ``card`` may be about."""
        words = re.findall(r'"([^"]+)"', self.scripts.get(card.code).source)
        words = [word for word in (*words, card.job, card.name) if word in self.having]
        pools = [self.having[word] for word in words] + [self.characters] * 2
        return rng.choice(rng.choice(pools))

    def env(self, card: Card, rng: random.Random) -> FFTCGAECEnv:
        """The first Main Phase of a player who has ``card`` in hand, or in play."""
        env = any_env(rng.randrange(10_000))
        state, seat = env.game.state, rng.randrange(2)
        state.turn, state.turn_player, state.phase = 9, seat, Phase.MAIN_1
        in_play = not _cast(card) and rng.random() < 0.5
        for index, player in enumerate(state.players):
            mine = index == seat
            field = [self.related(card, rng) for _ in range(rng.choice((1, 2, 3, 5)))]
            field = [each for each in field if each.card_type in ("Forward", "Monster")]
            field += [card] * (mine and in_play)
            paying = [each for each in self.payers if card.elements[0] in each.elements]
            field += rng.choices(paying or self.payers, k=3) + [rng.choice(self.payers)]
            for zone in FIELD.values():
                getattr(player, zone)[:] = []
            for each in field:
                getattr(player, FIELD[each.card_type]).append(
                    Permanent(
                        copy.copy(each),
                        entered_turn=3,
                        dull=not mine and rng.random() < 0.4,
                        damage=1000 if rng.random() < 0.2 else 0,
                    )
                )
            hand = [self.related(card, rng), *rng.choices(self.cards, k=2)]
            broken = [self.related(card, rng) for _ in range(rng.choice((2, 5, 9)))]
            damage = rng.choices(self.cards, k=rng.choice((0, 1, 2, 3, 4, 5, 5, 6)))
            deck = list(player.deck)
            deck[::3] = [self.related(card, rng) for _ in deck[::3]]
            if rng.random() < 0.5:
                deck[-1] = card  # an EX Burst, or a card to find
            for zone, cards in (
                (player.hand, hand + [card, card] * mine),
                (player.break_zone, broken + [rng.choice(self.summons)]),
                (player.damage_zone, damage),
                (player.deck, deck),
            ):
                zone[:] = [copy.copy(each) for each in cards]
        env._actions = env._decision_actions()
        env.agent_selection = env.possible_agents[env.game.decision_player]
        return env

    def play(self, index: int) -> None:
        """A game about the ``index``-th scripted card. Most moves use it, or attack."""
        card = self.scripted[index % len(self.scripted)]
        rng = random.Random(index)
        env = self.env(card, rng)
        env.play_trusted()
        for _ in range(self.MOVES):
            if env.over:
                return
            hand = env.game.state.players[env.decision_player].hand
            wanted = [
                number
                for number, action in enumerate(env._actions)
                if isinstance(action, Attack)
                or isinstance(action, PlayCard)
                and hand[action.hand_index].code == card.code
                or isinstance(action, ActivateAbility)
                and action.ability_id.startswith(card.code + ":")
            ]
            if not wanted or rng.random() < 0.25:
                wanted = range(len(env._actions))
            env.advance(rng.choice(wanted))


def _cast(card: Card) -> bool:
    return card.card_type == "Summon"


# ----------------------------------------------------------------------
# Games without an environment
# ----------------------------------------------------------------------
def agents_game(index: int) -> tuple[Game, list]:
    """A game and two agents, random ones or some that pay with a heuristic. The game
    has the selectors of ``Game`` or those of an environment."""
    rng = random.Random(index)
    game = Game([any_deck(rng), any_deck(rng)], seed=index, first_player=index % 2)
    spec = (None, "deterministic", "random", "heuristic")[index % 4]
    if spec is not None:
        SeededSelectors.from_spec(index, spec).install(game)
    kinds = RandomAgent, HeuristicPaymentAgent
    return game, [kinds[index // 4 % 2](index), kinds[index // 8 % 2](index + 1)]


def own_loop(game: Game, agents) -> int:
    steps = 0
    while not game.over and steps < MOVES_MAX:
        seat = game.decision_player
        action = agents[seat].choose(game, game.legal_actions())
        game.apply(action, player_index=seat)
        steps += 1
    return steps


def play_records(index: int) -> int:
    """Compare the ways to play one game; returns its number of moves."""
    ends, records = [], []
    for recorded in (False, True):
        for on_block in (False, True):
            game, agents = agents_game(index)
            recorder = GameRecorder.attach(game) if recorded else None
            error = steps = None
            try:
                if on_block:
                    steps = loop.play(game, agents, MOVES_MAX)
                else:
                    steps = own_loop(game, agents)
            except (IllegalAction, ValueError) as raised:  # the engine is not perfect
                error = repr(raised)
            rngs = [agent.rng.getstate() for agent in agents]
            ends.append((steps, error, state_digest(game), game.state.log, rngs))
            if recorder is not None:
                records.append(recorder.record())
    names = "moves", "error", "states", "logs", "random numbers of the agents"
    for how, end in zip(("loop.py", "recorded", "recorded with loop.py"), ends[1:]):
        found = [name for name, a, b in zip(names, ends[0], end) if a != b]
        if found:
            raise Different(f"game {index}, {how}: {', '.join(found)}")
    first, second = records
    for number, (a, b) in enumerate(zip(first.steps, second.steps)):
        if a != b:
            raise Different(f"record of game {index}, step {number}: {a} != {b}")
    if first.dumps() != second.dumps():
        raise Different(f"record of game {index}")
    replayed = Replay(first).run()  # which compares every state with the record
    if error is None and replayed.state.log != ends[0][3]:
        raise Different(f"replay of game {index}")
    return len(first.steps)


def play(shadow: Shadow, workloads, games: int, first: int = 0) -> None:
    """Play ``games`` games per deck condition of each workload, checked."""
    from ...learning import bench

    with shadowed(shadow):
        for workload in workloads:
            if workload == "any":
                for index in range(first, first + games):
                    play_any(index)
                continue
            if workload == "cards":
                card_games = CardGames()
                for index in range(first, first + games):
                    card_games.play(index)
                continue
            if workload == "records":
                for index in range(first, first + games):
                    shadow.moves += play_records(index)
                continue
            for task in bench.tasks_for(workload, games, first):
                bench.play(task)
                if shadow.failures:
                    raise Different(f"{task}: {shadow.failures[0]}")


def main() -> None:
    from ...learning import bench

    parser = argparse.ArgumentParser(description="Check the block on real games.")
    parser.add_argument("--workloads", nargs="+", default=["random", "snapshot"])
    parser.add_argument(
        "--games", type=int, default=4, help="games per condition, or in all"
    )
    parser.add_argument("--first", type=int, default=0, help="first game index")
    options = parser.parse_args()
    bench.warm_up()
    shadow = Shadow()
    play(shadow, options.workloads, options.games, options.first)
    print(
        f"{shadow.moves} moves on the engine and on the block, and {shadow.played_out} "
        "games played out at once: the same "
        f"({'compiled' if compiled.active() else 'in Python'})"
    )
    print(f"The games on the block rested {shadow.rests} times, not {shadow.restless}")
    for step, name in enumerate((*STEPS, "payments")):
        counts = {a: n for (what, a), n in shadow.steps.items() if what == step}
        total = sum(counts.values()) or 1
        print(f"{name}: {total}, {counts.pop(at.DONE, 0) / total:.1%} on the block")
        for answer, count in sorted(counts.items(), key=lambda item: -item[1]):
            print(f"  {count:7} {count / total:6.1%} {REASONS[answer]}")


if __name__ == "__main__":
    main()
