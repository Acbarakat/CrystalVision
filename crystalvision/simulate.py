"""Play a basic 1v1 FFTCG game from the command line."""

from __future__ import annotations

from argparse import ArgumentParser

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
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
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
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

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
        auto_start=not (args.pygame and args.human),
    )

    if args.pygame and args.human:
        from crystalvision.simulation.engine.ui import PygameUI

        ui = PygameUI(
            game,
            human_player=0,
            ai_delay_ms=300,
            max_steps=args.max_steps,
        )
        ui.start_with_mulligan()  # dialogue; game.start() inside
        ui.play()
        print(game.render())
        return 0 if game.over else 1

    renderer = None
    if args.pygame:
        from crystalvision.simulation.engine.render import PygameRenderer

        renderer = PygameRenderer(game, render_mode="human")

    try:
        steps = 0
        while not game.over and steps < args.max_steps:
            actions = game.legal_actions()
            if not actions:
                break
            action = agents[game.state.turn_player].choose(game, actions)
            game.apply(action)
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
