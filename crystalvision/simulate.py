"""Play a basic 1v1 FFTCG game from the command line."""

from __future__ import annotations

import secrets
from argparse import ArgumentParser, BooleanOptionalAction
from dataclasses import replace

from crystalvision.simulation.decks import load_deck
from crystalvision.simulation.engine.agents import (
    HumanAgent,
    RandomAgent,
    mulligan_decider,
)
from crystalvision.simulation.engine.cards import deck_cards, load_card_database
from crystalvision.simulation.engine.rules import Game, GameRules
from crystalvision.simulation.llm.agent import (
    HISTORY_MAX_CHARS,
    HISTORY_MAX_DECISIONS,
    LLMChoiceError,
)
from crystalvision.simulation.llm.env import load_env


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
        "--mulligan",
        action=BooleanOptionalAction,
        default=None,
        help=(
            "Turn 0: offer each player its one mulligan before the first turn "
            "(the first player decides first; the --llm player's model decides "
            "for its seat, random players follow the engine's rule). Default: "
            "on with --llm, off otherwise so non-LLM games replay unchanged. "
            "With --human --pygame the window always offers it"
        ),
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
    parser.add_argument(
        "--llm",
        type=int,
        choices=(1, 2),
        default=None,
        metavar="SEAT",
        help=(
            "Seat that an LLM player controls (1 or 2) through a local Ollama "
            "server; the other seat stays random. An LLM failure stops the game "
            "with an error unless --llm-fallback is given"
        ),
    )
    parser.add_argument(
        "--llm-backend",
        choices=("ollama", "claude"),
        default="ollama",
        help=(
            "Chat backend for --llm: a local Ollama server (default) or the "
            "logged-in `claude` CLI"
        ),
    )
    parser.add_argument(
        "--llm-model",
        default=None,
        help=(
            "Model for --llm (default: the project's Qwen4 IQ4_XS build on "
            "Ollama, claude-haiku-5-5 on claude)"
        ),
    )
    parser.add_argument(
        "--ollama-host",
        default=None,
        help="Ollama server URL for --llm (default: OLLAMA_HOST or localhost:11434)",
    )
    parser.add_argument(
        "--ollama-num-gpu",
        type=int,
        default=None,
        help="GPU layers Ollama may use for --llm (lower it on CUDA out-of-memory)",
    )
    parser.add_argument(
        "--ollama-num-ctx",
        type=int,
        default=8192,
        help="Context window (options.num_ctx) for --llm (default: 8192)",
    )
    parser.add_argument(
        "--llm-fallback",
        action="store_true",
        help=(
            "Opt in: play a random legal move when the LLM fails (default: "
            "raise and stop so failures are visible)"
        ),
    )
    parser.add_argument(
        "--llm-max-calls",
        type=int,
        default=None,
        help="Stop asking the model after this many calls (random afterwards)",
    )
    parser.add_argument(
        "--llm-history",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Chat mode for --llm, on by default: the conversation (legal "
            "options and the model's replies) of every game turn so far is "
            "kept as message history. N keeps only the last N game turns (the "
            "current one included); 0 turns it off, so every call is a fresh "
            "single turn"
        ),
    )
    parser.add_argument(
        "--llm-history-state",
        action="store_true",
        help=(
            "Keep the full game state in past decisions of the history too "
            "(more tokens; default: a one-line note)"
        ),
    )
    parser.add_argument(
        "--llm-history-max-decisions",
        type=int,
        default=HISTORY_MAX_DECISIONS,
        metavar="N",
        help=(
            "Safety bound: keep at most N past decisions of the history, oldest "
            f"dropped first (default {HISTORY_MAX_DECISIONS}; 0 = no bound)"
        ),
    )
    parser.add_argument(
        "--llm-history-max-chars",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Safety bound: keep at most N characters of history, oldest "
            f"decisions dropped first (default {HISTORY_MAX_CHARS} on claude, "
            "twice --ollama-num-ctx on ollama; 0 = no bound)"
        ),
    )
    parser.add_argument(
        "--langfuse",
        action=BooleanOptionalAction,
        default=True,
        help=(
            "Trace the --llm player in Langfuse and fetch its prompts from "
            "Langfuse Prompts (default: on; use --no-langfuse to opt out). "
            "Needs LANGFUSE_PUBLIC_KEY/LANGFUSE_SECRET_KEY, LANGFUSE_HOST "
            "defaults to http://localhost:3000; when Langfuse is not "
            "configured or reachable the game runs untraced and says so"
        ),
    )
    return parser


def _history_max_chars(args) -> int | None:
    """The history character bound: explicit, or sized to the backend's context."""
    if args.llm_history_max_chars is not None:
        return args.llm_history_max_chars or None  # 0: no bound
    if args.llm_backend == "ollama":  # ~4 characters per token, half the window
        return min(HISTORY_MAX_CHARS, 2 * args.ollama_num_ctx)
    return HISTORY_MAX_CHARS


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


def _report_llm_failure(game: Game, llm_agent, err: LLMChoiceError) -> int:
    """Print how the LLM player failed (never hidden) and the exit code 2."""
    print(game.render())
    print(f"LLM stats: {dict(llm_agent.stats)}")
    if len(llm_agent.usage.summary()) > 1:
        print(f"LLM usage: {llm_agent.usage.summary()}")
    print(f"{err} (turn {game.state.turn}; use --llm-fallback to play on)")
    return 2


def main(argv: list[str] | None = None) -> int:
    load_env()  # a .env may hold LANGFUSE_* / OLLAMA_* (existing variables win)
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

    if args.llm_history is not None and args.llm_history < 0:
        parser.error("--llm-history must be >= 0")
    if args.llm_history_max_decisions < 0 or (args.llm_history_max_chars or 0) < 0:
        parser.error("--llm-history-max-decisions/-chars must be >= 0")
    if args.llm is None and (
        args.llm_history is not None
        or args.llm_history_state
        or args.llm_history_max_chars is not None
    ):
        parser.error("the --llm-history* options need --llm")
    if args.mulligan and args.human and not args.pygame:
        parser.error("--mulligan with --human needs --pygame (it shows the dialogue)")
    agents = [RandomAgent(args.seed), RandomAgent(args.seed + 1)]
    llm_agent = None
    if args.llm is not None:
        if args.human:
            parser.error("--llm cannot be combined with --human")
        from crystalvision.simulation.llm import (
            ChatClaudeCLI,
            LLMAgent,
            make_ollama,
        )

        if args.llm_backend == "claude":
            model = (
                ChatClaudeCLI(model=args.llm_model)
                if args.llm_model
                else ChatClaudeCLI()
            )
        else:
            model = make_ollama(
                args.llm_model,
                args.ollama_host,
                num_gpu=args.ollama_num_gpu,
                num_ctx=args.ollama_num_ctx,
            )
        tracer = False  # --no-langfuse
        if args.langfuse:
            from crystalvision.simulation.llm import default_tracer

            tracer = default_tracer()
            if not tracer.enabled:
                print(
                    "Langfuse tracing is not available (set LANGFUSE_PUBLIC_KEY "
                    "and LANGFUSE_SECRET_KEY and start the server, or pass "
                    "--no-langfuse); running untraced."
                )
            else:
                tracer.start_session(
                    seed=args.seed,
                    decks=" vs ".join(args.decks),
                    llm_seat=args.llm,
                    backend=args.llm_backend,
                )
        llm_agent = LLMAgent(
            model,
            seed=args.seed + args.llm,
            max_calls=args.llm_max_calls,
            fallback=args.llm_fallback,
            tracer=tracer,
            history_turns=args.llm_history,
            history_state=args.llm_history_state,
            history_max_decisions=args.llm_history_max_decisions or None,
            history_max_chars=_history_max_chars(args),
        )
        agents[args.llm - 1] = llm_agent
    if args.human and not args.pygame:
        agents[0] = HumanAgent()

    human_window = args.pygame and args.human  # its UI offers the mulligan itself
    mulligans = not human_window and (
        args.mulligan if args.mulligan is not None else llm_agent is not None
    )
    game = Game(
        decks,
        names=args.decks,
        seed=args.seed,
        rules=GameRules(max_turns=args.max_turns),
        # defer starting so mulligans can be offered before turn 1
        # Defer the first draw so showdown damage is dealt after the opening
        # hand but before the game begins, matching the legacy mode.
        auto_start=not (human_window or args.showdown or mulligans),
    )
    if llm_agent is not None:
        # In-resolution choices (targets, searches, ...) go to the model too.
        llm_agent.attach(game, args.llm - 1)

    if mulligans:  # turn 0: keep or replace the opening hand, first player first
        try:
            taken = game.play_mulligans(mulligan_decider(agents))
        except LLMChoiceError as err:
            llm_agent.tracer.flush()
            return _report_llm_failure(game, llm_agent, err)
        print(
            "Mulligan: "
            + ", ".join(
                f"{name} {'mulligans' if took else 'keeps'}"
                for name, took in zip(args.decks, taken)
            )
        )

    if args.showdown:
        if not human_window:
            _start_showdown(game)
        else:
            _deal_showdown_damage(game)
    elif mulligans:
        game.start()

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
    except LLMChoiceError as err:
        return _report_llm_failure(game, llm_agent, err)
    finally:
        if renderer is not None:
            renderer.close()
        if llm_agent is not None:
            llm_agent.tracer.flush()

    print(game.render())
    if llm_agent is not None:
        print(f"LLM stats: {dict(llm_agent.stats)} ({llm_agent.seconds:.1f}s in model)")
        usage = llm_agent.usage.summary()
        if len(usage) > 1:  # the backend reported tokens
            print(f"LLM usage: {usage}")
    if game.state.draw:
        print("Draw")
    elif game.state.winner is not None:
        print(f"{game.state.players[game.state.winner].name} wins")
    else:
        print("No winner")

    return 0 if game.over else 1


if __name__ == "__main__":
    raise SystemExit(main())
