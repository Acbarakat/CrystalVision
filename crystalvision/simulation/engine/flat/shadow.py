"""Repeats every move of real games on a block and compares the result.

    python -m crystalvision.simulation.engine.flat.shadow --games 20

Before the engine plays a move, the state is written into a block and the core
plays the same action on it. Afterwards both have to say the same: every zone,
permanent, counter and log line. Moves that the core leaves to the engine are
counted by reason. The first difference is an error. The moves are taken from
the environment's steps, which works with the Python and the compiled engine.
"""

from __future__ import annotations

import argparse
import collections
from contextlib import contextmanager
from time import perf_counter

from ...envs.pettingzoo import DiscardOne, FFTCGAECEnv, PartyDeclare
from ..actions import DiscardToHandLimit, PartyAttack
from ..clone import clone
from . import layout as at
from .blocks import NotFlat, differences, encode, flatten
from .build import board
from .messages import lines
from .printings import Printings

REASONS = {value: name for name, value in vars(at).items() if name.startswith("LEFT_")}


class Different(AssertionError):
    """The core played a move differently from the engine."""


class Shadow:
    """Compares moves; ``results`` counts them by outcome."""

    def __init__(self, printings: Printings) -> None:
        self.printings = printings
        self.board, self.compiled = board()
        self.results: collections.Counter = collections.Counter()
        self.failures: list[str] = []
        #: seconds the engine took for the moves, by the same outcomes
        self.seconds: collections.Counter = collections.Counter()
        #: called with (game before, action, block before, code, cards, answer)
        self.keep = None

    def check(self, before, block, action, game) -> str:
        """Play ``action`` on ``block``; the engine made ``game`` of it. Returns
        the outcome: the reason why the core did not play it, or "the same".
        ``before`` is a copy of the game before the move, for ``keep``."""
        code, cards = encode(before, action, self.printings)
        ours = self.board(block[:], self.printings.table)
        answer = ours.play(code, cards)
        if self.keep is not None:
            self.keep(before, action, block, code, cards, answer)
        if answer != at.DONE:
            return REASONS[answer]
        found = differences(ours.block, flatten(game, self.printings))
        names = tuple(player.name for player in game.state.players)
        said = lines(ours.block, self.printings, names)
        log = game.state.log[len(before.state.log) :]
        if said != log:
            found.append(f"log: {said} != {log}")
        if ours.has_priority_point():
            found += self.choices(ours, game)
        if found:
            raise Different(f"{action!r}\n" + "\n".join(found))
        return "the same"

    def choices(self, ours, game) -> list[str]:
        """Differences in the legal actions of the next decision."""
        answer, listed = ours.legal()
        if answer in REASONS:
            return []
        legal = [encode(game, a, self.printings)[0] for a in game.legal_actions()]
        # Abilities whose condition only Lua knows may be too many.
        open_ = -answer // at.UNSURE if answer < 0 else 0
        extra = [action for action in listed if action not in legal]
        if [a for a in listed if a in legal] == legal and len(extra) <= open_:
            self.results["legal actions the same"] += 1
            return []
        return [f"legal actions: {listed} != {legal}"]


class _Payments:
    """Remembers the action the environment's payment agent completed."""

    def __init__(self, agent) -> None:
        self.agent = agent
        self.action = None

    def choose_payment(self, game, action):
        self.action = self.agent.choose_payment(game, action)
        return self.action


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
        agent = env.payment_agent
        payments = env.payment_agent = _Payments(agent)
        try:
            chosen, picked = env._actions[index], list(env._picked_discards)
            before = clone(env.game)
            start = perf_counter()
            applied = original(env, index)
            seconds = perf_counter() - start
            if isinstance(chosen, PartyDeclare):
                chosen = PartyAttack(chosen.forward_indices)
            elif isinstance(chosen, DiscardOne):
                chosen = DiscardToHandLimit(tuple(sorted([*picked, chosen.hand_index])))
            if applied:
                try:
                    block = flatten(before, shadow.printings)
                    outcome = shadow.check(
                        before, block, payments.action or chosen, env.game
                    )
                except NotFlat as error:
                    outcome = f"not flat: {str(error)[:60]}"
                except Exception as error:
                    # The game loop turns an exception into a crashed game.
                    shadow.failures.append(f"{type(error).__name__}: {error}")
                    raise
                shadow.results[outcome] += 1
                shadow.seconds[outcome] += seconds
            return applied
        finally:
            env.payment_agent = agent
            busy = False

    FFTCGAECEnv.advance = advance
    try:
        yield shadow
    finally:
        FFTCGAECEnv.advance = original


def play(shadow: Shadow, workloads, games: int, first: int = 0) -> None:
    """Play ``games`` games per deck condition of each workload, checked."""
    from ...learning import bench

    with shadowed(shadow):
        for workload in workloads:
            for task in bench.tasks_for(workload, games, first):
                bench.play(task)
                if shadow.failures:
                    raise Different(f"{task}: {shadow.failures[0]}")


def main() -> None:
    from ...learning import bench
    from ..scripting import get_registry

    parser = argparse.ArgumentParser(description="Check the flat core on real games.")
    parser.add_argument("--workloads", nargs="+", default=["random", "snapshot"])
    parser.add_argument("--games", type=int, default=4, help="games per condition")
    parser.add_argument("--first", type=int, default=0, help="first game index")
    options = parser.parse_args()
    bench.warm_up()
    shadow = Shadow(Printings(get_registry()))
    play(shadow, options.workloads, options.games, options.first)
    lists = shadow.results.pop("legal actions the same", 0)
    total = shadow.results.total()
    print(f"{total} moves, core {'compiled' if shadow.compiled else 'in Python'}")
    for name, count in shadow.results.most_common():
        time_share = shadow.seconds[name] / shadow.seconds.total()
        print(
            f"  {count:7} {100 * count / total:5.1f}% of the moves, "
            f"{100 * time_share:5.1f}% of the engine's time: {name}"
        )
    print(f"{lists} lists of legal actions afterwards: the same")


if __name__ == "__main__":
    main()
