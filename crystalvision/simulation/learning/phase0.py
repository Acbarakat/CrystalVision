"""Phase 0 end-to-end run: benchmark, train, evaluate, audit, report.

    PYTHONPATH=. SDL_VIDEODRIVER=dummy python -m crystalvision.simulation.learning.phase0 \
        --out runs/phase0

Writes ``summary.json``, ``weights.json`` and ``trajectories/`` to ``--out``.
"""

from __future__ import annotations

import json
import math
import random
import time
import traceback
from argparse import ArgumentParser
from pathlib import Path

from .decks import TRAINING_EXCLUDED, random_opus1_deck, starter_decks
from .harness import benchmark, evaluate, play_game, sub_decisions_record, train
from .linear_q import LinearQAgent
from .policies import RandomPolicy
from .trajectory import TrajectoryLogger, read_entries


def diversity_audit(learner, decks_count: int = 20, seed: int = 7) -> dict:
    """Random Opus I decks (full card-pool scope): no crash, finite Q."""
    rng = random.Random(seed)
    built = [random_opus1_deck(rng, exclude=False) for _ in range(decks_count)]
    learner.training = False
    games, failures, nonfinite = 0, [], 0
    for index, (elements, deck) in enumerate(built):
        other_elements, other = built[(index + 1) % len(built)]
        decks = {"a": deck, "b": other}
        for policies in (
            [learner, RandomPolicy(seed + index)],
            [RandomPolicy(seed + index), RandomPolicy(seed + index + 1)],
        ):
            games += 1
            try:
                play_game(decks, ("a", "b"), policies, seed=seed * 1000 + index)
            except FloatingPointError:
                nonfinite += 1
                failures.append({"deck": index, "error": traceback.format_exc(-1)})
            except Exception:  # noqa: BLE001 - the audit records every crash
                failures.append(
                    {
                        "deck": index,
                        "elements": [elements, other_elements],
                        "codes": sorted(
                            {c.code for c in deck} | {c.code for c in other}
                        ),
                        "error": traceback.format_exc(-3),
                    }
                )
    learner.training = True
    codes = sorted({c.code for _, deck in built for c in deck})
    return {
        "decks": decks_count,
        "games": games,
        "crashes": len(failures),
        "nonfinite_q": nonfinite,
        "distinct_codes": len(codes),
        "failures": failures,
    }


def main(argv=None) -> int:
    parser = ArgumentParser("Phase 0 linear-Q baseline")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-games", type=int, default=200)
    parser.add_argument(
        "--eval-games", type=int, default=100, help="per order per opponent seed"
    )
    parser.add_argument("--opponent-seeds", type=int, default=5)
    parser.add_argument("--benchmark-games", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    decks = starter_decks()
    summary: dict = {
        "decks": sorted(decks),
        "training_excluded": TRAINING_EXCLUDED,
        "reveal_mode": "forget",
        "selectors": "deterministic",
        "sub_decisions": sub_decisions_record(),
    }

    print("benchmark ...", flush=True)
    summary["benchmark"] = benchmark(decks, games=args.benchmark_games)
    print(summary["benchmark"], flush=True)

    logger = TrajectoryLogger(args.out / "trajectories", games_per_file=100)
    learner = LinearQAgent(seed=args.seed)
    seeds = tuple(range(args.opponent_seeds))

    print("untrained control eval ...", flush=True)
    control = evaluate(LinearQAgent(seed=args.seed), decks, 50, opponent_seeds=(0, 1))
    summary["untrained_control"] = control.summary()

    print(f"train {args.train_games} ...", flush=True)
    start = time.perf_counter()
    history = train(learner, decks, args.train_games, seed=args.seed, logger=logger)
    logger.close()
    summary["training"] = {
        "games": args.train_games,
        "seconds": time.perf_counter() - start,
        "win_rate_first_half": sum(h["won"] for h in history[: len(history) // 2])
        / max(1, len(history) // 2),
        "win_rate_second_half": sum(h["won"] for h in history[len(history) // 2 :])
        / max(1, len(history) - len(history) // 2),
        "epsilon": learner.epsilon,
        "alpha": learner.alpha,
        "gamma": learner.gamma,
    }
    learner.save(args.out / "weights.json")
    summary["weights"] = learner.weights_dict()
    if any(not math.isfinite(v) for v in summary["weights"].values()):
        raise FloatingPointError("non-finite weights")

    print(
        f"eval {args.eval_games} x 2 orders x {len(seeds)} opponent seeds ...",
        flush=True,
    )
    report = evaluate(learner, decks, args.eval_games, opponent_seeds=seeds)
    summary["eval"] = report.summary()
    print(json.dumps(summary["eval"], indent=1), flush=True)

    print("diversity audit ...", flush=True)
    summary["diversity_audit"] = diversity_audit(learner)

    first = logger.paths[0]
    summary["trajectories"] = {
        "files": [str(p) for p in logger.paths],
        "first_entries": read_entries(first, 10),
    }
    summary["pass_gate"] = bool(summary["eval"]["pass_gate"])
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print("pass gate:", summary["pass_gate"])
    return 0 if summary["pass_gate"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
