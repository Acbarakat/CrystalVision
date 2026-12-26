"""Phase 1 pre-training: linear-Q with hand/deck card features.

    PYTHONPATH=. SDL_VIDEODRIVER=dummy python -m crystalvision.simulation.learning.phase1 \
        --out ../phase0-runs/phase1-pretraining/all500 --reveal all \
        --checkpoint_select --checkpoint_ema 0.25 --initial-final-eval

Init: the 21 Phase 0 weights from ``--init`` (default: the committed
``weights/phase0_linear_q_w_avg.json``). ``--init-vector`` picks the
vector: ``weights_avg`` (default; the EMA that Phase 0's greedy evals
scored with) or ``weights`` (the raw ``w``, which the 2026-12-09 run used).
The learner's ``w`` and ``w_avg`` both start from it, and the 219 new card
weights start at 0.

Every job keeps Phase 0's stabilised settings (alpha 0.05, gamma 0.995,
epsilon 0.1, weight averaging with avg_beta 0.001, no alpha decay), trains
against RandomPolicy with both seats on ``--reveal`` ("all" by default),
and runs a greedy checkpoint eval every ``--block`` games plus a final eval
over ``--opponent-seeds`` opponent seeds x both seat orders. ``--arms``
adds the ``base21`` comparison: the same run with only the Phase 0
features, to isolate what the card features add.

Each checkpoint keeps both the raw ``w`` (``weights``) and the weights its
greedy eval scored with (``eval_weights``, i.e. ``w_avg``).
``--checkpoint_select`` and ``--checkpoint_ema RATE`` are Phase 0's opt-in
post-training remedies (:func:`extended.checkpoint_remedies`): they score
the best checkpoint, or an EMA across the checkpoints, on the held-out
final-eval games, leave training and ``final_eval`` unchanged, and save the
chosen weights next to the final ones.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from argparse import ArgumentParser
from concurrent.futures import as_completed
from pathlib import Path

import numpy as np

from ..envs.pettingzoo import opponent_hand_known
from . import extended as ext
from .features import FEATURE_NAMES
from .harness import sub_decisions_record, wilson
from .linear_q import LinearQAgent
from .phase1_features import (
    ATTACK_ACTIONS,
    PHASE1_FEATURE_SIZE,
    Phase1Featurizer,
    phase1_feature_names,
)
from .policies import RandomPolicy
from .pool import game_pool
from .trajectory import TrajectoryLogger

CONDITIONS = ("same_FFVII", "same_FFXIII", "same_FFX", "starter_mix", "random_opus1")
ARMS = ("cards", "base21")
REVEAL_MODES = ("all", "persist", "forget")
TRAIN_SPACE, CHECK_SPACE, FINAL_SPACE = 0, 7_000_000, 9_000_000
BASELINE = 0.768  # Phase 0 pass-gate baseline named by the Phase 1 spec
DEFAULT_INIT = Path(__file__).parent / "weights" / "phase0_linear_q_w_avg.json"
INIT_VECTORS = ("weights_avg", "weights")
_PROVENANCE_KEYS = ("source", "condition", "seed", "commit", "final_eval")
REVEAL_LOG_KEYS = (
    "decisions",
    "opp_hand_cards",
    "known_cards",
    "known_nonempty",
    "known_summons_nonzero",
    "reveal_feature_live",
)


class CardTrackingMixin:
    """Per bucket (train / eval): the card codes the learner plays or
    discards, and what its seat's reveal mode lets it see of the opponent
    Hand (``reveal_log``).

    ``reveal_feature_live`` counts decisions where the known opponent Hand
    holds a Summon and the legal actions mix attack-type and other actions:
    the only decisions where ``opp_hand_summons_x_attack`` can change the
    cards arm's choice. Logging reads the game only; it never draws from the
    learner's RNG.
    """

    def _track(self, env, seat, index):
        bucket = "train" if self.training else "eval"
        actions, game = env.legal_actions, env.game
        action, players = actions[index], game.state.players
        kind = type(action).__name__
        if kind in ("PlayCard", "DiscardOne"):
            code = players[seat].hand[action.hand_index].code
            counts = self.card_log.setdefault(f"{bucket}_{kind}", {})
            counts[code] = counts.get(code, 0) + 1
        known = opponent_hand_known(game, seat, env.reveal_modes[seat])
        log = self.reveal_log.get(bucket)
        if log is None:
            log = self.reveal_log[bucket] = dict.fromkeys(REVEAL_LOG_KEYS, 0)
        log["decisions"] += 1
        log["opp_hand_cards"] += len(players[1 - seat].hand)
        if not known:
            return
        log["known_cards"] += len(known)
        log["known_nonempty"] += 1
        if any(card.card_type == "Summon" for card in known):
            log["known_summons_nonzero"] += 1
            attack = [isinstance(a, ATTACK_ACTIONS) for a in actions]
            log["reveal_feature_live"] += any(attack) and not all(attack)

    def choose_index(self, env, seat):
        if not hasattr(self, "card_log"):
            self.card_log = {}
            self.reveal_log = {}
        index = self._choose(env, seat)
        self._track(env, seat, index)
        return index


class Base21Agent(CardTrackingMixin, LinearQAgent):
    def _choose(self, env, seat):
        return LinearQAgent.choose_index(self, env, seat)


class Phase1LinearQAgent(CardTrackingMixin, LinearQAgent):
    """LinearQAgent over the 240-entry Phase 1 features.

    ``save`` / ``load`` are LinearQAgent's, keyed by the Phase 1 feature
    names, so a saved file restores both ``w`` and ``w_avg``.
    """

    name = "linear_q_phase1"

    @classmethod
    def feature_names(cls) -> tuple[str, ...]:
        return phase1_feature_names()

    def q_values(self, env, seat, avg_weights=None):
        feats = Phase1Featurizer(env.game, seat, env.reveal_modes[seat])
        phis = feats.phis(env.legal_actions)
        weights = avg_weights if avg_weights is not None else self.w
        return phis, phis @ weights

    def _choose(self, env, seat):
        actions = env.legal_actions
        if len(actions) == 1:
            if not env.logged:
                self.last_features = self.last_q = None
                return 0
            feats = Phase1Featurizer(env.game, seat, env.reveal_modes[seat])
            self.last_features = feats.phi(actions[0])
            self.last_q = float(self.last_features @ self.w)
            return 0
        return LinearQAgent.choose_index(self, env, seat)


AGENTS = {"cards": Phase1LinearQAgent, "base21": Base21Agent}


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(f"not JSON serializable: {type(o).__name__}")


def load_phase0_init(path, vector: str = "weights_avg"):
    """``(21 weights, provenance)`` from a Phase 0 weights or result JSON.

    ``vector`` is ``"weights_avg"`` (the evaluated EMA) or ``"weights"``
    (raw ``w``). A file without the requested vector is an error rather
    than a silent fallback, so the run records the vector it really used.
    """
    if vector not in INIT_VECTORS:
        raise ValueError(f"vector must be one of {INIT_VECTORS}")
    data = json.loads(Path(path).read_text())
    if "features" in data and tuple(data["features"]) != FEATURE_NAMES:
        raise ValueError(f"{path} does not use the Phase 0 feature schema")
    named = data.get(vector)
    if named is None:
        raise ValueError(
            f"{path} has no {vector!r}; pass --init-vector weights to start "
            "from its raw w"
        )
    weights = np.array([named[n] for n in FEATURE_NAMES], dtype=np.float64)
    provenance = {"path": str(path), "vector": vector}
    provenance.update({k: data[k] for k in _PROVENANCE_KEYS if k in data})
    return weights, provenance


def make_learner(arm, seed, phase0_w, args):
    kwargs = dict(
        seed=seed,
        alpha=args.alpha,
        gamma=args.gamma,
        epsilon=args.epsilon,
        alpha_decay=None,
        weight_average=True,
        avg_beta=args.avg_beta,
        # The separate TD(lambda) track sets this; every other caller
        # (Phase 1/G/G2) gets the Monte Carlo learner unchanged.
        td_lambda=getattr(args, "td_lambda", None),
    )
    if arm == "base21":
        return Base21Agent(weights=phase0_w, **kwargs)
    w = np.zeros(PHASE1_FEATURE_SIZE)
    w[: len(phase0_w)] = phase0_w
    return Phase1LinearQAgent(weights=w, **kwargs)


def frozen(arm, weights, seed):
    """Greedy agent of the arm's class scoring with fixed ``weights``; a
    fresh tie-break RNG per call, as :func:`extended._frozen`."""
    agent = AGENTS[arm](seed=seed, weights=weights)
    agent.training = False
    return agent


def snapshot(arm, learner, w, w_avg):
    """An averaging learner of the arm's class holding ``w`` and ``w_avg``,
    with the learner's hyperparameters, for ``save``."""
    agent = AGENTS[arm](
        seed=0,
        weights=w,
        alpha=learner.alpha,
        gamma=learner.gamma,
        epsilon=learner.epsilon,
        alpha_decay=learner.alpha_decay,
        weight_average=True,
        avg_beta=learner.avg_beta,
        td_lambda=getattr(learner, "td_lambda", None),
    )
    agent.w_avg = np.asarray(w_avg, dtype=np.float64).copy()
    return agent


def save_weights(agent, path, **provenance):
    """``agent.save`` plus provenance fields (``load`` ignores them)."""
    agent.save(path)
    data = json.loads(Path(path).read_text())
    data.update(provenance)
    Path(path).write_text(json.dumps(data, indent=1, default=_json_default))


def ema(vectors, rate):
    """``ema = (1 - rate) * ema + rate * v`` over ``vectors``, from the first."""
    out = None
    for v in vectors:
        out = v.copy() if out is None else (1.0 - rate) * out + rate * v
    return out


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
    names = learner.feature_names()

    def named(weights):
        return {n: float(v) for n, v in zip(names, weights)}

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
    # What each checkpoint eval scored with (w_avg), and the raw w beside it.
    snapshots = [ext._eval_weights(learner)]
    raw_snapshots = [learner.w.copy()]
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
        snapshots.append(ext._eval_weights(learner))
        raw_snapshots.append(learner.w.copy())
    if logger:
        logger.close()
    opp = tuple(range(args.opponent_seeds))
    per_order = args.eval_games // (2 * len(opp))
    final = greedy_eval(learner, condition, per_order, opp, FINAL_SPACE, reveal)
    initial_final = None
    if args.initial_final_eval:
        fresh = make_learner(arm, seed, np.asarray(phase0_w), args)
        initial_final = greedy_eval(
            fresh, condition, per_order, opp, FINAL_SPACE, reveal
        )
    stem = Path(args.out) / f"{condition}-{arm}-seed{seed}"
    provenance = {
        "phase": 1,
        "arm": arm,
        "condition": condition,
        "seed": seed,
        "reveal": reveal,
        "games": args.games,
        "init": args.init_provenance,
        "commit": args.commit,
    }
    weights_path = stem.with_name(stem.name + ".weights.json")
    save_weights(
        learner,
        weights_path,
        **provenance,
        checkpoint="final",
        after_games=args.games,
        scored_with="weights_avg",
        final_eval=final,
    )
    done = [r for r in train_results if not r.get("aborted")]
    result = {
        "condition": condition,
        "arm": arm,
        "seed": seed,
        "reveal": reveal,
        "sub_decisions": sub_decisions_record(),
        "init": args.init_provenance,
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
            {
                **{
                    k: c[k]
                    for k in ("after_games", "win_rate", "ci95", "games", "draw_rate")
                },
                "eval_weights": named(w),
                "weights": named(raw),
            }
            for c, w, raw in zip(checkpoints, snapshots, raw_snapshots)
        ],
        "final_eval": final,
        "initial_final_eval": initial_final,
        "exit": exit_verdict(train_results, checkpoints, final, args.block),
        "aborted_overflow_games": len(ext.OVERFLOWS),
        "overflows": ext.OVERFLOWS[:10],
        "aborted_crash_games": len(ext.CRASHES),
        "crashes": ext.CRASHES[:10],
        "weights": learner.weights_dict(),
        "weights_avg": learner.weights_avg_dict(),
        "weights_file": str(weights_path),
        "card_log": getattr(learner, "card_log", {}),
        "reveal_log": getattr(learner, "reveal_log", {}),
        "trajectories": [str(p) for p in logger.paths] if logger else [],
    }
    select, ema_rate = args.checkpoint_select, args.checkpoint_ema
    if len(snapshots) < 2 or not (select or ema_rate is not None):
        return result
    remedy_start = time.perf_counter()
    aborted_before = len(ext.OVERFLOWS) + len(ext.CRASHES)
    remedies = ext.checkpoint_remedies(
        checkpoints,
        snapshots,
        check_eval=lambda w: greedy_eval(
            frozen(arm, w, seed), condition, args.check_games, (0,), CHECK_SPACE, reveal
        ),
        holdout_eval=lambda w: greedy_eval(
            frozen(arm, w, seed), condition, per_order, opp, FINAL_SPACE, reveal
        ),
        select=select,
        ema_rate=ema_rate,
        named=named,
    )
    after = [c["after_games"] for c in checkpoints]
    if "checkpoint_select" in remedies:
        sel = remedies["checkpoint_select"]
        k = after.index(sel["after_games"])
        path = stem.with_name(stem.name + ".select.weights.json")
        save_weights(
            snapshot(arm, learner, raw_snapshots[k], snapshots[k]),
            path,
            **provenance,
            checkpoint="select",
            after_games=sel["after_games"],
            selection_win_rate=sel["selection_win_rate"],
            scored_with="weights_avg",
            final_eval=sel["final_eval"],
        )
        sel["weights_file"] = str(path)
    if "checkpoint_ema" in remedies:
        cema = remedies["checkpoint_ema"]
        path = stem.with_name(stem.name + ".ema.weights.json")
        # Same formula and order as checkpoint_remedies, so weights_avg is
        # exactly the scored EMA (cema["weights"]).
        save_weights(
            snapshot(
                arm,
                learner,
                ema(raw_snapshots[1:], ema_rate),
                ema(snapshots[1:], ema_rate),
            ),
            path,
            **provenance,
            checkpoint="ema",
            ema_rate=ema_rate,
            after_games=args.games,
            scored_with="weights_avg",
            final_eval=cema["final_eval"],
            note="weights_avg is the checkpoint EMA of eval_weights (the scored "
            "policy); weights is the same EMA of the raw checkpoint w",
        )
        cema["weights_file"] = str(path)
    result.update(remedies)
    result["remedy_aborted_games"] = (
        len(ext.OVERFLOWS) + len(ext.CRASHES) - aborted_before
    )
    result["remedy_seconds"] = time.perf_counter() - remedy_start
    return result


def _git_commit() -> str | None:
    """HEAD, with ``-dirty`` when tracked files have uncommitted changes."""

    def git(*cmd):
        return subprocess.run(
            ["git", *cmd],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).parent,
        ).stdout.strip()

    try:
        head = git("rev-parse", "HEAD")
        dirty = git("status", "--porcelain", "--untracked-files=no")
    except (OSError, subprocess.CalledProcessError):
        return None
    return head + ("-dirty" if dirty else "")


def main(argv=None) -> int:
    p = ArgumentParser("Phase 1 pre-training")
    p.add_argument(
        "--init",
        type=Path,
        default=DEFAULT_INIT,
        help="Phase 0 weights/result JSON (default: the committed "
        "phase0_linear_q_w_avg.json)",
    )
    p.add_argument(
        "--init-vector",
        default="weights_avg",
        choices=INIT_VECTORS,
        help="which init vector to start from (default: the evaluated EMA)",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--games", type=int, default=500)
    p.add_argument("--block", type=int, default=50)
    p.add_argument("--check-games", type=int, default=50, help="per seat order")
    p.add_argument("--eval-games", type=int, default=500)
    p.add_argument("--opponent-seeds", type=int, default=5)
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    p.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
    p.add_argument("--reveal", default="all", choices=REVEAL_MODES)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--epsilon", type=float, default=0.1)
    p.add_argument("--avg-beta", type=float, default=0.001)
    p.add_argument(
        "--initial-final-eval",
        action="store_true",
        help="also run the final eval on the untouched Phase 0 init",
    )
    p.add_argument(
        "--checkpoint_select",
        action="store_true",
        help="also score the best checkpoint (by checkpoint eval) on the "
        "held-out final-eval games and save its weights",
    )
    p.add_argument(
        "--checkpoint_ema",
        type=float,
        default=None,
        help="also score an EMA across checkpoint weights with this rate and save it",
    )
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--traj-dir", type=Path)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    phase0_w, args.init_provenance = load_phase0_init(args.init, args.init_vector)
    args.commit = _git_commit()
    args_dict = {
        k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
    }
    meta = {
        "args": args_dict,
        "sub_decisions": sub_decisions_record(),
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (args.out / "run_meta.json").write_text(json.dumps(meta, indent=1))
    with game_pool(args.workers) as pool:
        futures = {
            pool.submit(job, cond, arm, seed, phase0_w.tolist(), args_dict): (
                cond,
                arm,
                seed,
            )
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
            extra = "".join(
                f" {key[11:]} {res[key]['final_eval']['win_rate']:.3f}"
                for key in ("checkpoint_select", "checkpoint_ema")
                if key in res
            )
            print(
                f"{cond} {arm} seed {seed}: final {fe['win_rate']:.3f} "
                f"[{fe['ci95'][0]:.3f},{fe['ci95'][1]:.3f}]{extra} ck "
                f"{[round(c['win_rate'], 2) for c in res['checkpoints']]} "
                f"({res['seconds']:.0f}s)",
                flush=True,
            )
    results = [
        json.loads(f.read_text()) for f in sorted(args.out.glob("*-seed*[0-9].json"))
    ]
    (args.out / "raw.json").write_text(json.dumps(results, indent=1))
    meta["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    (args.out / "run_meta.json").write_text(json.dumps(meta, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
