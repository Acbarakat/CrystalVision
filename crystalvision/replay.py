"""Replay, inspect or export a saved game (``simulate.py --save FILE``).

Everything runs headless: the game is re-simulated from the seed in the file,
with the recorded actions and choices; no UI, agent or model is needed. The
state is verified against the recording at every revision.

    python -m crystalvision.replay FILE            # verify the whole game
    python -m crystalvision.replay FILE --to 12    # stop at revision 12
    python -m crystalvision.replay FILE --step     # forward/back, interactive
    python -m crystalvision.replay FILE --log OUT  # shareable text log
"""

from __future__ import annotations

import sys
from argparse import ArgumentParser

from crystalvision.simulation.engine.replay import (
    GameRecord,
    RecordError,
    Replay,
    export_log,
)


def build_parser() -> ArgumentParser:
    parser = ArgumentParser("Replay a saved FFTCG game headlessly")
    parser.add_argument("file", help="A game record written with --save")
    parser.add_argument(
        "--to",
        type=int,
        default=None,
        metavar="N",
        help="Stop after revision N (default: the end of the game)",
    )
    parser.add_argument(
        "--step",
        action="store_true",
        help=(
            "Step through the game on the terminal: Enter or n = forward, "
            "p = back (re-simulated from the seed), g N = go to revision N, "
            "q = quit"
        ),
    )
    parser.add_argument(
        "--log",
        nargs="?",
        const="-",
        default=None,
        metavar="OUT",
        help="Write the game log as text to OUT (default: standard output)",
    )
    parser.add_argument(
        "--reveal",
        choices=("forget", "persist", "all"),
        default="forget",
        help=(
            "Visibility of the --log export (default forget: safe to share; "
            "'all' is unfiltered and shows every recorded action)"
        ),
    )
    return parser


def _describe(replay: Replay) -> str:
    game = replay.game
    return f"[revision {replay.revision}/{replay.revisions}]\n{game.render()}"


def _step_through(replay: Replay, start: int) -> None:
    replay.goto(start)
    print(_describe(replay))
    shown = len(replay.game.state.log)
    while True:
        try:
            command = input("(Enter/n forward, p back, g N goto, q quit) ").split()
        except EOFError:
            return
        verb = command[0] if command else "n"
        try:
            if verb in ("q", "quit"):
                return
            if verb in ("n", "next", ""):
                replay.forward()
            elif verb in ("p", "prev", "back"):
                replay.back()
            elif verb in ("g", "goto") and len(command) == 2:
                replay.goto(int(command[1]))
            else:
                print("Unknown command")
                continue
        except (RecordError, ValueError) as err:
            print(err)
            continue
        log = replay.game.state.log
        for line in log[shown:] if len(log) >= shown else log:
            print(f"  {line}")
        shown = len(log)
        print(_describe(replay))


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        record = GameRecord.load(args.file)
        if args.log is not None:
            text = export_log(record, reveal_mode=args.reveal, revision=args.to)
            if args.log == "-":
                sys.stdout.write(text)
            else:
                with open(args.log, "w", encoding="utf-8") as out:
                    out.write(text)
                print(f"Wrote the game log to {args.log}")
            return 0
        replay = Replay(record)
        if args.step:
            _step_through(replay, 0 if args.to is None else args.to)
            return 0
        replay.goto(record.revisions if args.to is None else args.to)
    except RecordError as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    game = replay.game
    print(_describe(replay))
    print("Verified: every revision matches the recording.")
    if game.over:
        print(
            "Draw"
            if game.state.draw
            else f"Winner: {game.state.players[game.state.winner].name}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
