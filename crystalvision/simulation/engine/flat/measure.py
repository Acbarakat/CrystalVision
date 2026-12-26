"""How much faster moves are on a block.

    python -m crystalvision.simulation.engine.flat.measure --games 4

Plays games on the engine and, for every move that ``core.py`` can play, times
the engine and the core on the same state, split into

* *applying*: the action itself, passes, combat, damage, turns and the log;
* *rules*: rule processes and state triggers before each priority;
* *legal actions*: listing them at each priority point.

Both are timed on copies, and the time of the copy is not counted. The engine's
parts are timed from outside by doing what ``Game._run_priority`` does.

A game that goes back to the objects for a move and on to the block afterwards
also pays for ``bridge.py``, which is timed on the same states.
"""

from __future__ import annotations

import argparse
import collections
import gc
import random
from time import perf_counter

from .. import compiled
from ..actions import (
    Attack,
    Block,
    DiscardToHandLimit,
    EndTurn,
    PartyAttack,
    Pass,
    PlayCard,
)
from ..clone import clone
from ..state import Step
from . import layout as at
from .board import ACT, COPY, LEGAL, PASS, PLAY, SETTLE
from .bridge import Bridge
from .shadow import Shadow, play

PARTS = ("applying", "rules", "legal actions")


def engine_parts(game, action) -> list[float]:
    """Play ``action`` on ``game``; seconds for each of ``PARTS``."""
    clock = perf_counter
    state, seat = game.state, game.decision_player
    game._settled_actions = None
    game._in_apply = game._trusted = True
    spent = [0.0, 0.0, 0.0]
    start = clock()
    # As in Game._apply
    if isinstance(action, PlayCard):
        state.intent = None
        game._play_card(action)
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
    elif isinstance(action, EndTurn):
        state.intent = ("end_turn",)
        game._priority_pass(seat)
    else:
        raise ValueError(f"Not timed: {action!r}")
    spent[0] += clock() - start
    # As in Game._run_priority
    settled = False
    while state.winner is None and not state.draw:
        if not settled:
            start = clock()
            game._settle_triggers()
            spent[1] += clock() - start
        if not game._has_priority_point():
            break
        if state.response_player is None:
            state.response_player = state.turn_player
        seat = state.response_player
        if not (state.intent and not state.stack and seat == state.turn_player):
            start = clock()
            actions = game.legal_actions()
            spent[2] += clock() - start
            if len(actions) != 1 or type(actions[0]) is not Pass:
                break
        settled = 1 - seat not in state.response_passed
        start = clock()
        game._priority_pass(seat)
        spent[0] += clock() - start
    game._in_apply = game._trusted = False
    return spent


def core_steps(board, code: int, cards: int) -> list[tuple]:
    """The steps ``core.play`` takes: (block before, what, a, b)."""
    steps = [(board.block[:], ACT, code, cards)]
    board.act(code, cards)
    settled = False
    while True:
        block = board.block
        if block[at.S_WINNER] != at.NONE or block[at.S_DRAWN]:
            return steps
        if not settled:
            steps.append((block[:], SETTLE, 0, 0))
            board.settle()
        if not board.has_priority_point():
            return steps
        if block[at.S_PRIORITY] == at.NONE:
            block[at.S_PRIORITY] = block[at.S_TURN_PLAYER]
        seat = block[at.S_PRIORITY]
        if (
            block[at.S_INTENT] == at.NONE
            or block[at.S_NSTACK]
            or seat != block[at.S_TURN_PLAYER]
        ):
            steps.append((block[:], LEGAL, 0, 0))
            answer, actions = board.legal()
            if answer != 1 or actions[0] != at.DO_PASS:
                return steps
        settled = not block[at.S_PASSED] >> (1 - seat) & 1
        steps.append((block[:], PASS, seat, 0))
        board.pass_priority(seat)


PART_OF = {ACT: 0, PASS: 0, SETTLE: 1, LEGAL: 2}


class Timings:
    """Collects the times of the moves a :class:`Shadow` checked."""

    def __init__(self, shadow: Shadow, share: float, repeats: int, times: int) -> None:
        self.shadow, self.share = shadow, share
        self.repeats, self.times = repeats, times
        self.rng = random.Random(1)
        self.moves = 0
        #: moves for :meth:`in_turn`, and the engine's first run of each
        self.kept: list[tuple] = []
        self.first_runs = 0.0
        #: states the bridge was timed on, seconds to write and to read them
        self.bridge = [0, 0.0, 0.0]
        #: kind of action -> [moves, engine parts, core parts, engine, core]
        self.kinds: dict[str, list] = collections.defaultdict(
            lambda: [0, [0.0] * 3, [0.0] * 3, 0.0, 0.0]
        )

    def __call__(self, before, action, block, code, cards, answer) -> None:
        self.moves += 1
        if self.rng.random() >= self.share:
            return
        self.cross(before)
        if answer != at.DONE:
            return
        row = self.kinds[type(action).__name__]
        row[0] += 1
        # The engine: the whole move, and its parts. The fastest of a few runs.
        whole, parts = float("inf"), [float("inf")] * 3
        for run in range(self.repeats):
            game = clone(before)
            start = perf_counter()
            game.apply(action, None, True)
            once = perf_counter() - start
            if run == 0:
                self.first_runs += once
            whole = min(whole, once)
            found = engine_parts(clone(before), action)
            parts = [min(a, b) for a, b in zip(parts, found)]
        row[3] += whole
        row[1] = [a + b for a, b in zip(row[1], parts)]
        self.kept.append((block[:], code, cards))
        # The core: each step many times, less the copy it starts from.
        table = self.shadow.printings.table

        def seconds(state, what, a, b) -> float:
            ours = self.shadow.board(state, table)
            runs = [ours.seconds(what, a, b, self.times) for _ in range(3)]
            copies = [ours.seconds(COPY, 0, 0, self.times) for _ in range(3)]
            return max(min(runs) - min(copies), 0.0) / self.times

        row[4] += seconds(block, PLAY, code, cards)
        for state, what, a, b in core_steps(
            self.shadow.board(block[:], table), code, cards
        ):
            row[2][PART_OF[what]] += seconds(state, what, a, b)

    def cross(self, game) -> None:
        """Time the way from the objects of ``game`` to a block and back."""
        bridge = Bridge()
        bridge.write(game)
        times = max(1, self.times // 20)
        self.bridge[0] += 1
        for place, step in ((1, bridge.write), (2, bridge.read)):
            runs = []
            for _ in range(3):
                start = perf_counter()
                for _ in range(times):
                    step(game)
                runs.append(perf_counter() - start)
            self.bridge[place] += min(runs) / times

    def crossing(self) -> str:
        """The bridge's times next to a move that is left to the engine."""
        states, write, read = self.bridge
        outcomes, seconds = self.shadow.results, self.shadow.seconds
        lists = outcomes["legal actions the same"]
        left = outcomes.total() - lists - outcomes["the same"]
        spent = seconds.total() - seconds["the same"]
        return (
            f"objects to block {1e6 * write / states:.1f} µs, "
            f"block to objects {1e6 * read / states:.1f} µs; "
            f"a move left to the engine {1e6 * spent / left:.0f} µs"
        )

    def in_turn(self) -> str:
        """Every move once per round, so that the processor cannot learn one
        move by heart, against the engine's first run of each."""
        kept = self.kept[:400]
        ours = self.shadow.board(kept[0][0], self.shadow.printings.table)
        times = max(1, 20 * self.times // len(kept))
        copies = min(ours.in_turn(kept, times, False) for _ in range(5))
        both = min(ours.in_turn(kept, times, True) for _ in range(5))
        block = (both - copies) / times / len(kept)
        engine = self.first_runs / len(self.kept)
        return (
            f"{len(kept)} moves in turn: engine {1e6 * engine:.1f} µs, "
            f"block {1e6 * block:.3f} µs, {engine / block:.0f}x; "
            f"a copy of the block {1e6 * copies / times / len(kept):.3f} µs"
        )

    def report(self) -> str:
        rows = [
            f"{'action':20}{'moves':>7}{'engine µs':>11}{'block µs':>10}{'gain':>7}   "
            + "   ".join(f"{part} (engine, block, gain)" for part in PARTS)
        ]
        total = [0, [0.0] * 3, [0.0] * 3, 0.0, 0.0]
        for kind, row in sorted(self.kinds.items(), key=lambda item: -item[1][3]):
            total[0] += row[0]
            total[1] = [a + b for a, b in zip(total[1], row[1])]
            total[2] = [a + b for a, b in zip(total[2], row[2])]
            total[3] += row[3]
            total[4] += row[4]
            rows.append(self._line(kind, row))
        rows.append(self._line("all", total))
        return "\n".join(rows)

    @staticmethod
    def _line(kind: str, row: list) -> str:
        n, engine, core, whole, whole_core = row

        def gain(a: float, b: float) -> str:
            return f"{a / b:5.0f}x" if b > 0 else "    -"

        parts = "   ".join(
            f"{1e6 * a / n:8.1f} {1e6 * b / n:7.3f} {gain(a, b)}"
            for a, b in zip(engine, core)
        )
        return (
            f"{kind:20}{n:7}{1e6 * whole / n:11.1f}{1e6 * whole_core / n:10.3f}"
            f"{gain(whole, whole_core):>7}   {parts}"
        )


def _share(outcomes) -> float:
    return outcomes["the same"] / (
        outcomes.total() - outcomes["legal actions the same"]
    )


def main() -> None:
    from ...learning import bench

    parser = argparse.ArgumentParser(description="Time moves on a block.")
    parser.add_argument("--workloads", nargs="+", default=["random", "snapshot"])
    parser.add_argument("--games", type=int, default=2, help="games per condition")
    parser.add_argument("--first", type=int, default=0, help="first game index")
    parser.add_argument("--share", type=float, default=0.25, help="of the moves")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--times", type=int, default=200)
    options = parser.parse_args()
    bench.warm_up()
    gc.freeze()
    for workload in options.workloads:
        shadow = Shadow()
        timings = Timings(shadow, options.share, options.repeats, options.times)
        shadow.keep = timings
        play(shadow, [workload], options.games, options.first)
        print(
            f"{workload}: {timings.moves} moves, "
            f"{shadow.results['the same']} played by both and the same; "
            f"both {'compiled' if compiled.active() else 'in Python'}"
        )
        print(timings.report())
        print(timings.in_turn())
        print(timings.crossing())
        print(
            f"the moves of the core are {_share(shadow.results):.0%} of the moves and "
            f"{_share(shadow.seconds):.0%} of the engine's time for moves"
        )


if __name__ == "__main__":
    main()
