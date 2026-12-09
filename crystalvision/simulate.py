"""Play a basic 1v1 FFTCG game from the command line."""

from __future__ import annotations

import secrets
from argparse import ArgumentParser
from dataclasses import replace

from crystalvision.simulation.decks import load_deck
from crystalvision.simulation.engine.agents import HumanAgent, RandomAgent
from crystalvision.simulation.engine.cards import deck_cards, load_card_database
from crystalvision.simulation.engine.rules import Game, GameRules


def build_parser() -> ArgumentParser:
    parser = ArgumentParser("Play a basic 1v1 FFTCG game")
    parser.add_argument(
        "decks",
        nargs=2,
        metavar="DECK",
        help="Two deck names from crystalvision/simulation/decks (without .csv)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help=(
            "Random seed for a reproducible game (e.g. 42). Omitted: a fresh "
            "random seed each run, printed so the game can be replayed"
        ),
    )
    parser.add_argument(
        "--showdown",
        action="store_true",
        help="Start both players one damage below defeat",
    )
    parser.add_argument(
        "--human",
        action="store_true",
        help="Play player 1 yourself; player 2 stays random",
    )
    parser.add_argument(
        "--max-turns", type=int, default=100, help="Turn limit before a draw"
    )
    parser.add_argument(
        "--max-steps", type=int, default=5000, help="Action limit for the game loop"
    )
    parser.add_argument(
        "--verbose", action="store_true", help="Print every action and state"
    )
    parser.add_argument(
        "--pygame",
        action="store_true",
        help="Show the board in a pygame window (requires the simulation group)",
    )
    parser.add_argument(
        "--reveal",
        choices=("forget", "persist", "all"),
        default="forget",
        help=(
            "What the --pygame board shows (FFTCG CR 3.3 7.6-7.13): 'forget' "
            "(default) only what the viewer may see now; 'persist' also hand "
            "cards the viewer legally saw while they stay in that hand; 'all' "
            "both hands and the deck top (debug/hotseat only: leaks private "
            "information)"
        ),
    )
    parser.add_argument(
        "--viewer",
        type=int,
        choices=(1, 2),
        default=None,
        help=(
            "Player whose forget/persist view the --pygame board draws "
            "(default 1; --human is player 1). Ignored with --reveal=all"
        ),
    )
    return parser


def _viewer_seat(parser: ArgumentParser, args) -> int | None:
    """Validate the visibility flags; return the 0-based viewer seat.

    ``None`` under ``--reveal=all``, where ``--viewer`` is ignored.
    """
    if args.reveal == "all":
        return None
    seat = (args.viewer or 1) - 1
    if args.human and seat != 0:
        parser.error("--human plays player 1, so --viewer must be 1")
    return seat


def resolve_seed(seed: int | None) -> int:
    """``seed`` itself, or a fresh OS-entropy seed when it is omitted."""
    return secrets.randbits(32) if seed is None else seed


def _deal_showdown_damage(game: Game) -> None:
    """Deal each player to one below defeat."""
    # Showdown is a local variant: the damage that reaches the loss threshold
    # does not open EX Burst. Normal games retain the official default.
    game.rules = replace(game.rules, ex_burst_on_lethal_damage=False)
    for player in game.state.players:
        for _ in range(max(0, game.rules.damage_to_lose - 1)):
            player.take_damage()


def _start_showdown(game: Game) -> None:
    """Deal showdown damage, then begin the first turn."""
    _deal_showdown_damage(game)
    game.start()


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    viewer = _viewer_seat(parser, args)
    if args.seed is None:
        args.seed = resolve_seed(None)
        print(f"Seed: {args.seed} (pass --seed {args.seed} to replay)")

    database = load_card_database()
    decks = []
    for name in args.decks:
        try:
            deck = load_deck(name)
        except FileNotFoundError:
            parser.error(f"Unknown deck: {name}")
        try:
            decks.append(deck_cards(deck["code"].tolist(), database))
        except KeyError as err:
            parser.error(f"Deck {name} references an unknown card: {err}")

    agents = [RandomAgent(args.seed), RandomAgent(args.seed + 1)]
    if args.human and not args.pygame:
        agents[0] = HumanAgent()

    game = Game(
        decks,
        names=args.decks,
        seed=args.seed,
        rules=GameRules(max_turns=args.max_turns),
        # defer starting so mulligans can be offered before turn 1
        # Defer the first draw so showdown damage is dealt after the opening
        # hand but before the game begins, matching the legacy mode.
        auto_start=not ((args.pygame and args.human) or args.showdown),
    )

    if args.showdown:
        if not (args.pygame and args.human):
            _start_showdown(game)
        else:
            _deal_showdown_damage(game)

    if args.pygame and args.human:
        from crystalvision.simulation.engine.ui import PygameUI

        ui = PygameUI(
            game,
            human_player=0,
            ai_delay_ms=300,
            max_steps=args.max_steps,
            reveal_mode=args.reveal,
        )
        ui.start_with_mulligan()  # dialogue; game.start() inside
        ui.play()
        print(game.render())
        return 0 if game.over else 1

    renderer = None
    if args.pygame:
        from crystalvision.simulation.engine.render import PygameRenderer

        renderer = PygameRenderer(
            game,
            render_mode="human",
            reveal_mode=args.reveal,
            viewer=0 if viewer is None else viewer,
        )

    try:
        steps = 0
        while not game.over and steps < args.max_steps:
            actions = game.legal_actions()
            if not actions:
                break
            decision_player = game.decision_player
            action = agents[decision_player].choose(game, actions)
            game.apply(action, player_index=decision_player)
            steps += 1
            if args.verbose:
                print(game.render())
                print(action)
                print()
            if renderer is not None:
                if not renderer.handle_events():
                    break
                renderer.render()
                renderer.tick()

        if renderer is not None:
            renderer.render()
            renderer.tick()
    finally:
        if renderer is not None:
            renderer.close()

    print(game.render())
    if game.state.draw:
        print("Draw")
    elif game.state.winner is not None:
        print(f"{game.state.players[game.state.winner].name} wins")
    else:
        print("No winner")

    return 0 if game.over else 1


if __name__ == "__main__":
    raise SystemExit(main())
