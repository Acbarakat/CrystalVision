"""Phase 1 pre-training: linear-Q with hand/deck features under reveal_all.

    PYTHONPATH=. SDL_VIDEODRIVER=dummy python -m crystalvision.simulation.learning.phase1 \
        --init ../phase0-runs/run3/stabilized500_wa/same_FFXIII-seed1.json \
        --out ../phase0-runs/phase1 --games 500 --seeds 1 2

Every job starts from the Phase 0 checkpoint's 21 weights (the new 219
weights start at 0), keeps Phase 0's stabilised settings (alpha 0.05,
gamma 0.995, epsilon 0.1, weight averaging with avg_beta 0.001, no alpha
decay), trains against RandomPolicy with both seats on ``reveal_mode``
("all" by default), and runs a greedy checkpoint eval every ``--block``
games plus a final eval over ``--opponent-seeds`` opponent seeds x both
seat orders. ``--arms`` adds the ``base21`` comparison: the same run with
only the Phase 0 features, to isolate what the card features add.
"""

from __future__ import annotations

import json
import time
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from . import extended as ext
from .features import FEATURE_NAMES
from .harness import wilson
from .linear_q import LinearQAgent
from .phase1_features import (
    PHASE1_FEATURE_SIZE,
    Phase1Featurizer,
    phase1_feature_names,
)
from .policies import RandomPolicy
from .trajectory import TrajectoryLogger

CONDITIONS = ("same_FFVII", "same_FFXIII", "same_FFX", "starter_mix", "random_opus1")
ARMS = ("cards", "base21")
TRAIN_SPACE, CHECK_SPACE, FINAL_SPACE = 0, 7_000_000, 9_000_000
BASELINE = 0.768  # Phase 0 pass-gate baseline named by the Phase 1 spec


class CardTrackingMixin:
    """Counts which card codes the learner plays / discards, per mode."""

    def _track(self, env, seat, index):
        action = env.legal_actions[index]
        kind = type(action).__name__
        if kind in ("PlayCard", "DiscardOne"):
            code = env.game.state.players[seat].hand[action.hand_index].code
            bucket = "train" if self.training else "eval"
            counts = self.card_log.setdefault(f"{bucket}_{kind}", {})
            counts[code] = counts.get(code, 0) + 1

    def choose_index(self, env, seat):
        if not hasattr(self, "card_log"):
            self.card_log = {}
        index = self._choose(env, seat)
        self._track(env, seat, index)
        return index


class Base21Agent(CardTrackingMixin, LinearQAgent):
    def _choose(self, env, seat):
        return LinearQAgent.choose_index(self, env, seat)


class Phase1LinearQAgent(CardTrackingMixin, LinearQAgent):
    """LinearQAgent over the 240-entry Phase 1 features."""

    name = "linear_q_phase1"

    def q_values(self, env, seat, avg_weights=None):
        feats = Phase1Featurizer(env.game, seat, env.reveal_modes[seat])
        phis = np.stack([feats.phi(a) for a in env.legal_actions])
        weights = avg_weights if avg_weights is not None else self.w
        return phis, phis @ weights

    def _choose(self, env, seat):
        if len(env.legal_actions) == 1:
            feats = Phase1Featurizer(env.game, seat, env.reveal_modes[seat])
            self.last_features = feats.phi(env.legal_actions[0])
            self.last_q = float(self.last_features @ self.w)
            return 0
        return LinearQAgent.choose_index(self, env, seat)

    def weights_dict(self):
        return {n: float(v) for n, v in zip(phase1_feature_names(), self.w)}

    def save(self, path):
        data = {
            "features": list(phase1_feature_names()),
            "weights": self.weights_dict(),
            "weights_avg": dict(zip(phase1_feature_names(), map(float, self.w_avg)))
            if self.w_avg is not None
            else None,
            "alpha": self.alpha,
            "gamma": self.gamma,
            "epsilon": self.epsilon,
            "alpha_decay": self.alpha_decay,
            "weight_average": self.weight_average,
            "avg_beta": self.avg_beta,
        }
        Path(path).write_text(json.dumps(data, indent=1))


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(f"not JSON serializable: {type(o).__name__}")


def load_phase0_weights(path: Path) -> np.ndarray:
    data = json.loads(Path(path).read_text())
    weights = data["weights"]
    return np.array([weights[n] for n in FEATURE_NAMES], dtype=np.float64)


def make_learner(arm, seed, phase0_w, args):
    kwargs = dict(
        seed=seed,
        alpha=args.alpha,
        gamma=args.gamma,
        epsilon=args.epsilon,
        alpha_decay=None,
        weight_average=True,
        avg_beta=args.avg_beta,
    )
    if arm == "base21":
        return Base21Agent(weights=phase0_w, **kwargs)
    w = np.zeros(PHASE1_FEATURE_SIZE)
    w[: len(phase0_w)] = phase0_w
    return Phase1LinearQAgent(weights=w, **kwargs)


def run_schedule(learner, condition, games, seed, space, reveal, logger=None, tag=""):
    results = []
    for g in range(games):
        game_seed = space + seed * 100003 + g
        learner_seat = g % 2
        first = (g // 2) % 2
        policies = [None, None]
        policies[learner_seat] = learner
        policies[1 - learner_seat] = RandomPolicy(game_seed)
        decks, pair, label = ext.game_decks(condition, game_seed, g // 2)
        result = ext.play_game(
            decks,
            pair,
            policies,
            seed=game_seed,
            first_player=first,
            reveal_mode=reveal,
            logger=logger,
            game_id=f"phase1-{condition}-{tag}-{seed}-{g}",
            label=label,
        )
        row = {"went_first": first == learner_seat, "deck": label}
        if result is None:
            row.update(won=False, draw=False, aborted=True, steps=0, turns=0)
        else:
            row.update(
                won=result.winner == learner_seat,
                draw=result.draw,
                steps=result.steps,
                turns=result.turns,
            )
        results.append(row)
    return results


def greedy_eval(learner, condition, games_per_order, opponent_seeds, space, reveal):
    was = learner.training
    learner.training = False
    rows = []
    for opp in opponent_seeds:
        for order in ("first", "second"):
            for g in range(games_per_order):
                game_seed = space + opp * 1_000_003 + g
                seat = 0 if order == "first" else 1
                policies = [None, None]
                policies[seat] = learner
                policies[1 - seat] = RandomPolicy(game_seed * 31 + opp)
                decks, pair, label = ext.game_decks(condition, game_seed, g)
                result = ext.play_game(
                    decks,
                    pair,
                    policies,
                    seed=game_seed,
                    reveal_mode=reveal,
                    label=label,
                )
                if result is None:
                    continue
                rows.append(
                    {
                        "opp": str(opp),
                        "order": order,
                        "won": result.winner == seat,
                        "draw": result.draw,
                        "steps": result.steps,
                        "turns": result.turns,
                    }
                )
    learner.training = was

    def stat(sub):
        w, k = sum(r["won"] for r in sub), len(sub)
        r, lo, hi = wilson(w, k)
        return {"games": k, "wins": w, "win_rate": r, "ci95": [lo, hi]}

    out = stat(rows)
    out["pass_gate"] = out["ci95"][0] > 0.5
    out["draw_rate"] = sum(r["draw"] for r in rows) / max(1, len(rows))
    out["avg_game_length_steps"] = (
        float(np.mean([r["steps"] for r in rows])) if rows else 0.0
    )
    out["avg_game_length_turns"] = (
        float(np.mean([r["turns"] for r in rows])) if rows else 0.0
    )
    out["seat_split"] = {
        o: stat([r for r in rows if r["order"] == o]) for o in ("first", "second")
    }
    out["by_opponent_seed"] = {
        o: stat([r for r in rows if r["opp"] == o])
        for o in sorted({r["opp"] for r in rows})
    }
    return out


def exit_verdict(train_results, checkpoints, final, block):
    """Spec exit conditions, evaluated on what the run produced."""
    done = [r for r in train_results if not r.get("aborted")]
    last100 = done[-100:]
    prev100 = done[-200:-100]
    rate = lambda rs: sum(r["won"] for r in rs) / max(1, len(rs))  # noqa: E731
    after300 = [c for c in checkpoints if c["after_games"] >= 300]
    late_ck = float(np.mean([c["win_rate"] for c in after300])) if after300 else None
    return {
        "final_above_baseline": final["win_rate"] > BASELINE,
        "final_ci_low_above_baseline": final["ci95"][0] > BASELINE,
        "pass_gate": final["pass_gate"],
        "train_last100_win_rate": rate(last100),
        "train_prev100_win_rate": rate(prev100),
        "last100_improving": rate(last100) >= rate(prev100),
        "checkpoint_mean_after_300": late_ck,
        "fail_below_70_after_300": late_ck is not None and late_ck < 0.70,
        "checkpoint_min_after_100": min(
            (c["win_rate"] for c in checkpoints if c["after_games"] >= 100),
            default=None,
        ),
    }


def job(condition, arm, seed, phase0_w, args_dict):
    class A:  # simple namespace that pickles via dict
        pass

    args = A()
    args.__dict__.update(args_dict)
    ext._setup()
    ext.OVERFLOWS.clear()
    ext.CRASHES.clear()
    start = time.perf_counter()
    learner = make_learner(arm, seed, np.asarray(phase0_w), args)
    logger = None
    if args.traj_dir and seed == args.seeds[0]:
        logger = TrajectoryLogger(
            Path(args.traj_dir) / f"{condition}-{arm}", games_per_file=100
        )
    reveal = args.reveal
    checkpoints = [
        {
            "after_games": 0,
            **greedy_eval(
                learner, condition, args.check_games, (0,), CHECK_SPACE, reveal
            ),
        }
    ]
    train_results = []
    for b in range(0, args.games, args.block):
        chunk = run_schedule(
            learner,
            condition,
            min(args.block, args.games - b),
            seed,
            TRAIN_SPACE + b,
            reveal,
            logger=logger,
            tag=arm,
        )
        train_results.extend(chunk)
        ev = greedy_eval(
            learner, condition, args.check_games, (0,), CHECK_SPACE, reveal
        )
        checkpoints.append({"after_games": b + len(chunk), **ev})
    if logger:
        logger.close()
    opp = tuple(range(args.opponent_seeds))
    final = greedy_eval(
        learner, condition, args.eval_games // (2 * len(opp)), opp, FINAL_SPACE, reveal
    )
    initial_final = None
    if args.initial_final_eval:
        fresh = make_learner(arm, seed, np.asarray(phase0_w), args)
        initial_final = greedy_eval(
            fresh,
            condition,
            args.eval_games // (2 * len(opp)),
            opp,
            FINAL_SPACE,
            reveal,
        )
    weights_path = Path(args.out) / f"{condition}-{arm}-seed{seed}.weights.json"
    if isinstance(learner, Phase1LinearQAgent):
        learner.save(weights_path)
    else:
        names = list(FEATURE_NAMES)
        weights_path.write_text(
            json.dumps(
                {
                    "features": names,
                    "weights": dict(zip(names, map(float, learner.w))),
                    "weights_avg": dict(zip(names, map(float, learner.w_avg))),
                },
                indent=1,
            )
        )
    done = [r for r in train_results if not r.get("aborted")]
    return {
        "condition": condition,
        "arm": arm,
        "seed": seed,
        "reveal": reveal,
        "seconds": time.perf_counter() - start,
        "train_blocks": ext.blocks(train_results, args.block),
        "train_win_rate": wilson(sum(r["won"] for r in done), len(done)),
        "train_draws": sum(r["draw"] for r in done),
        "train_avg_steps": float(np.mean([r["steps"] for r in done])) if done else 0,
        "train_seat": {
            k: wilson(
                sum(r["won"] for r in done if r["went_first"] == f),
                sum(1 for r in done if r["went_first"] == f),
            )
            for k, f in (("went_first", True), ("went_second", False))
        },
        "checkpoints": [
            {k: c[k] for k in ("after_games", "win_rate", "ci95", "games", "draw_rate")}
            for c in checkpoints
        ],
        "final_eval": final,
        "initial_final_eval": initial_final,
        "exit": exit_verdict(train_results, checkpoints, final, args.block),
        "aborted_overflow_games": len(ext.OVERFLOWS),
        "overflows": ext.OVERFLOWS[:10],
        "aborted_crash_games": len(ext.CRASHES),
        "crashes": ext.CRASHES[:10],
        "weights_file": str(weights_path),
        "card_log": getattr(learner, "card_log", {}),
        "trajectories": [str(p) for p in logger.paths] if logger else [],
    }


def main(argv=None) -> int:
    p = ArgumentParser("Phase 1 reveal_all pre-training")
    p.add_argument(
        "--init", type=Path, required=True, help="Phase 0 result/weights JSON"
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--games", type=int, default=500)
    p.add_argument("--block", type=int, default=50)
    p.add_argument("--check-games", type=int, default=50, help="per seat order")
    p.add_argument("--eval-games", type=int, default=500)
    p.add_argument("--opponent-seeds", type=int, default=5)
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    p.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    p.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
    p.add_argument("--reveal", default="all", choices=("all", "persist", "forget"))
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--epsilon", type=float, default=0.1)
    p.add_argument("--avg-beta", type=float, default=0.001)
    p.add_argument(
        "--initial-final-eval",
        action="store_true",
        help="also run the final eval on the untouched Phase 0 init",
    )
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--traj-dir", type=Path)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    phase0_w = load_phase0_weights(args.init).tolist()
    args_dict = {
        k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
    }
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {
            pool.submit(job, cond, arm, seed, phase0_w, args_dict): (cond, arm, seed)
            for cond in args.conditions
            for arm in args.arms
            for seed in args.seeds
            if not (
                args.resume and (args.out / f"{cond}-{arm}-seed{seed}.json").exists()
            )
        }
        for fut in as_completed(futures):
            cond, arm, seed = futures[fut]
            try:
                res = fut.result()
            except Exception as error:  # noqa: BLE001
                print(f"{cond} {arm} seed {seed}: FAILED {error!r}", flush=True)
                continue
            (args.out / f"{cond}-{arm}-seed{seed}.json").write_text(
                json.dumps(res, indent=1, default=_json_default)
            )
            fe = res["final_eval"]
            print(
                f"{cond} {arm} seed {seed}: final {fe['win_rate']:.3f} "
                f"[{fe['ci95'][0]:.3f},{fe['ci95'][1]:.3f}] ck "
                f"{[round(c['win_rate'], 2) for c in res['checkpoints']]} "
                f"({res['seconds']:.0f}s)",
                flush=True,
            )
    results = [
        json.loads(f.read_text()) for f in sorted(args.out.glob("*-seed*[0-9].json"))
    ]
    (args.out / "raw.json").write_text(json.dumps(results, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
