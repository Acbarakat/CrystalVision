"""Separate new learner: minimal TD(lambda) vs Monte Carlo.

    PYTHONPATH=. SDL_VIDEODRIVER=dummy PYTHONHASHSEED=0 \
        python -m crystalvision.simulation.learning.phase_td \
        --out /tmp/opencode/td-lambda-runs/protocol500

The protocol is pre-registered in ``docs/phase-td-lambda-protocol.md``
(written before any run): BD learner settings, ``checkpoint_select``
on, ``checkpoint_ema``/``alpha_decay`` absent, ``reveal=forget``,
fresh seeds 19-21, the five verified conditions, and the
``cards``/``base21`` arms. The only change from the verified linear-Q
learner is the episode target: ``mc`` keeps the Monte Carlo return and
``td_lambda`` uses offline lambda-return targets (lambda 0.8) over the
same recorded decisions (see ``LinearQAgent._lambda_return_targets``).

Cells cross algorithm {``mc``, ``td_lambda``} with training opponent
{``snapshot``, ``random``, ``mixed``} (the verified Option G/G2
schedules, seeded identically either way). The primary matchup is
training against the fixed committed snapshot
(``weights/phase1_cards_random_opus1_select.json``, ``weights_avg``);
delivered policies are checkpoint-selected ``w_avg`` weights, scored
held-out against that committed snapshot (primary yardstick) and
against random (secondary).
"""

from __future__ import annotations

import copy
import json
import os
import time
from argparse import ArgumentParser, BooleanOptionalAction
from concurrent.futures import as_completed
from pathlib import Path

from .lazy import np

from . import extended as ext
from . import phase1 as p1
from . import phase2g as g
from . import phase2g2 as g2
from ..envs.pettingzoo import SUB_DECISION_SPECS
from .harness import sub_decisions_record, wilson
from .pool import game_pool

CONDITIONS = g.CONDITIONS
ARMS = g.ARMS
ALGORITHMS = ("mc", "td_lambda")
TD_LAMBDA = 0.8
TRAIN_OPPONENTS = g2.TRAIN_OPPONENTS_G2
TRAIN_SPACE, CHECK_SPACE, FINAL_SPACE = g.TRAIN_SPACE, g.CHECK_SPACE, g.FINAL_SPACE
DEFAULT_INIT = g.DEFAULT_INIT
DEFAULT_SNAPSHOT = g.DEFAULT_SNAPSHOT
MATCHUP = "fixed_committed_snapshot"
TRAIN_MATCHUPS = {
    "snapshot": "fixed_committed_snapshot",
    "random": "random_policy_training",
    "mixed": g2.MATCHUP,
}

# The verified BD protocol (PR #87), fixed by
# docs/phase-td-lambda-protocol.md, plus the registered lambda.
PROTOCOL = {
    "alpha": 0.01,
    "avg_beta": 0.0001,
    "gamma": 0.995,
    "epsilon": 0.1,
    "alpha_decay": None,
    "weight_average": True,
    "checkpoint_select": True,
    "reveal": "forget",
    "td_lambda": TD_LAMBDA,
}


def algorithm_td_lambda(algorithm):
    """Registered lambda for an algorithm name (``None`` for Monte Carlo)."""
    if algorithm == "mc":
        return None
    if algorithm == "td_lambda":
        return TD_LAMBDA
    raise ValueError(f"algorithm must be one of {ALGORITHMS}")


def job(
    condition, arm, seed, phase0_w, snapshot_w, train_opponent, algorithm, args_dict
):
    if train_opponent not in TRAIN_OPPONENTS:
        raise ValueError(f"train_opponent must be one of {TRAIN_OPPONENTS}")
    td_value = algorithm_td_lambda(algorithm)
    # Opt-in sub-decision policy for both seats (issue #119; used by the #122
    # baseline). None keeps every verified result's defaults.
    sub = args_dict.get("sub_decisions")
    if args_dict.get("reveal") != "forget":
        raise ValueError("TD(lambda) track is registered for reveal=forget only")
    if args_dict.get("checkpoint_ema") is not None:
        raise ValueError("checkpoint_ema is not part of the TD(lambda) track")
    if args_dict.get("alpha_decay") is not None:
        raise ValueError("alpha_decay is not part of the TD(lambda) track")
    if args_dict.get("td_lambda", td_value) != td_value:
        raise ValueError("td_lambda must match the registered algorithm")
    if snapshot_w is None:
        raise ValueError("TD(lambda) jobs require the snapshot weights")

    class A:  # simple namespace that pickles via dict, as in phase1.job
        pass

    args = A()
    args.__dict__.update(args_dict)
    args.algorithm = algorithm
    args.td_lambda = td_value
    Path(args.out).mkdir(parents=True, exist_ok=True)
    ext._setup()
    ext.OVERFLOWS.clear()
    ext.CRASHES.clear()
    start = time.perf_counter()
    committed_snapshot_weights = np.asarray(snapshot_w, dtype=np.float64)
    committed_snapshot_provenance = getattr(args, "snapshot_provenance", {})
    selection_kind = g2.selection_opponent_for(train_opponent)
    learner = p1.make_learner(arm, seed, np.asarray(phase0_w), args)
    names = learner.feature_names()

    def named(weights):
        return {n: float(v) for n, v in zip(names, weights)}

    logger = None
    if getattr(args, "traj_dir", None) and seed == args.seeds[0]:
        from .trajectory import TrajectoryLogger

        logger = TrajectoryLogger(
            Path(args.traj_dir) / f"{condition}-{arm}-{train_opponent}-{algorithm}",
            games_per_file=100,
        )
    reveal = args.reveal
    checkpoints = [
        {
            "after_games": 0,
            **g.greedy_eval_g(
                learner,
                condition,
                args.check_games,
                (0,),
                CHECK_SPACE,
                reveal,
                selection_kind,
                committed_snapshot_weights,
                sub_decisions=sub,
            ),
        }
    ]
    snapshots = [ext._eval_weights(learner)]
    raw_snapshots = [learner.w.copy()]
    rng_states = [learner.rng.getstate()]
    train_results = []
    opponent_schedule = []
    snapshot_ordinal = 0
    for block_index, b in enumerate(range(0, args.games, args.block)):
        kind = g2.block_opponent_kind(train_opponent, block_index)
        block_games = min(args.block, args.games - b)
        block_snapshot_weights = committed_snapshot_weights
        block_snapshot_provenance = None
        if kind == "snapshot":
            best_weights = None
            best_info = None
            if train_opponent == "mixed" and snapshot_ordinal > 0 and arm == "cards":
                k = g2.best_checkpoint_index(checkpoints)
                if k is not None:
                    best_weights = snapshots[k]
                    best_info = {
                        "source_checkpoint_index": k,
                        "source_after_games": checkpoints[k]["after_games"],
                        "selection_win_rate": checkpoints[k]["win_rate"],
                        "selection_games": checkpoints[k]["games"],
                        "selection_opponent": selection_kind,
                        "condition": condition,
                        "seed": seed,
                        "commit": args.commit,
                    }
            block_snapshot_weights, block_snapshot_provenance = (
                g2.mixed_snapshot_for_block(
                    arm,
                    snapshot_ordinal,
                    committed_snapshot_weights,
                    committed_snapshot_provenance,
                    best_weights,
                    best_info,
                )
            )
            snapshot_ordinal += 1
        opponent_schedule.append(
            {
                "block_index": block_index,
                "after_games_before": b,
                "games": block_games,
                "opponent_kind": kind,
                "train_opponent": train_opponent,
                "snapshot": block_snapshot_provenance,
            }
        )
        chunk = g.run_schedule_g(
            learner,
            condition,
            block_games,
            seed,
            TRAIN_SPACE + b,
            reveal,
            kind,
            block_snapshot_weights,
            logger=logger,
            tag=f"{arm}-{train_opponent}-{algorithm}-b{block_index}",
            sub_decisions=sub,
        )
        train_results.extend(chunk)
        rng_states.append(learner.rng.getstate())
        ev = g.greedy_eval_g(
            learner,
            condition,
            args.check_games,
            (0,),
            CHECK_SPACE,
            reveal,
            selection_kind,
            committed_snapshot_weights,
            sub_decisions=sub,
        )
        checkpoints.append({"after_games": b + len(chunk), **ev})
        snapshots.append(ext._eval_weights(learner))
        raw_snapshots.append(learner.w.copy())
    if logger:
        logger.close()

    opp = tuple(range(args.opponent_seeds))
    per_order = args.eval_games // (2 * len(opp))

    def vs(kind):
        return g.greedy_eval_g(
            learner,
            condition,
            per_order,
            opp,
            FINAL_SPACE,
            reveal,
            kind,
            committed_snapshot_weights,
            sub_decisions=sub,
        )

    # Per-card / reveal counts for the last policy's final evals only:
    # diff the learner's cumulative logs around the two final evals.
    card_before = copy.deepcopy(getattr(learner, "card_log", {}))
    reveal_before = copy.deepcopy(getattr(learner, "reveal_log", {}))
    final_snapshot = vs("snapshot")
    final_random = vs("random")
    final_train = final_random if train_opponent == "random" else final_snapshot
    card_log_final = g._subtract_counts(card_before, getattr(learner, "card_log", {}))
    reveal_log_final = g._subtract_counts(
        reveal_before, getattr(learner, "reveal_log", {})
    )

    stem = Path(args.out) / f"{condition}-{arm}-{train_opponent}-{algorithm}-seed{seed}"
    matchup = TRAIN_MATCHUPS[train_opponent]
    provenance = {
        "track": "separate_td_lambda",
        "phase": 2,
        "algorithm": algorithm,
        "td_lambda": td_value,
        "matchup": matchup,
        "arm": arm,
        "condition": condition,
        "seed": seed,
        "reveal": reveal,
        "train_opponent": train_opponent,
        "selection_opponent": selection_kind,
        "games": args.games,
        "init": args.init_provenance,
        "snapshot": committed_snapshot_provenance,
        "opponent_schedule": opponent_schedule,
        "commit": args.commit,
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
    }
    if sub is not None:  # default runs keep their verified output exactly
        provenance["sub_decisions"] = sub_decisions_record(sub)
    weights_path = stem.with_name(stem.name + ".weights.json")
    p1.save_weights(
        learner,
        weights_path,
        **provenance,
        checkpoint="final",
        after_games=args.games,
        scored_with="weights_avg",
        final_eval=final_train,
        final_eval_vs_snapshot=final_snapshot,
        final_eval_vs_random=final_random,
    )
    done = [r for r in train_results if not r.get("aborted")]
    after100 = [c["win_rate"] for c in checkpoints if c["after_games"] >= 100]
    result = {
        "track": "separate_td_lambda",
        "algorithm": algorithm,
        "td_lambda": td_value,
        "condition": condition,
        "arm": arm,
        "seed": seed,
        "train_opponent": train_opponent,
        "matchup": matchup,
        "opponent": train_opponent,
        "selection_opponent": selection_kind,
        "opponent_schedule": opponent_schedule,
        "reveal": reveal,
        "init": args.init_provenance,
        "snapshot": committed_snapshot_provenance,
        "commit": args.commit,
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "eval_spec": args.eval_spec,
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
        "train_by_opponent_kind": {
            kind: {
                "games": sum(1 for r in done if r.get("opponent") == kind),
                "win_rate": wilson(
                    sum(r["won"] for r in done if r.get("opponent") == kind),
                    sum(1 for r in done if r.get("opponent") == kind),
                ),
            }
            for kind in ("random", "snapshot")
            if any(r.get("opponent") == kind for r in done)
        },
        "checkpoints": [
            {
                "after_games": c["after_games"],
                "win_rate": c["win_rate"],
                "ci95": c["ci95"],
                "games": c["games"],
                "wins": c["wins"],
                "draws": c["draws"],
                "truncated": c["truncated"],
                "draw_rate": c["draw_rate"],
                "mean_steps": c["mean_steps"],
                "max_steps": c["max_steps"],
                "mean_turns": c["mean_turns"],
                "max_turns": c["max_turns"],
                "opponent": c["opponent"],
                "eval_weights": named(w),
                "weights": named(raw),
            }
            for c, w, raw in zip(checkpoints, snapshots, raw_snapshots)
        ],
        "convergence": {
            "checkpoint_min_after_100": min(after100) if after100 else None,
            "checkpoint_mean_after_300": (
                float(
                    np.mean(
                        [c["win_rate"] for c in checkpoints if c["after_games"] >= 300]
                    )
                )
                if any(c["after_games"] >= 300 for c in checkpoints)
                else None
            ),
            "checkpoint_dips_le_030_after_100": sum(1 for v in after100 if v <= 0.30),
            "train_opponent": train_opponent,
            "selection_opponent": selection_kind,
            "algorithm": algorithm,
        },
        "final_eval": final_train,
        "final_eval_vs_snapshot": final_snapshot,
        "final_eval_vs_random": final_random,
        "aborted_overflow_games": len(ext.OVERFLOWS),
        "overflows": ext.OVERFLOWS[:10],
        "aborted_crash_games": len(ext.CRASHES),
        "crashes": ext.CRASHES[:10],
        "weights": learner.weights_dict(),
        "weights_avg": learner.weights_avg_dict(),
        "weights_file": str(weights_path),
        "card_log": getattr(learner, "card_log", {}),
        "card_log_final": card_log_final,
        "reveal_log": getattr(learner, "reveal_log", {}),
        "reveal_log_final": reveal_log_final,
        "trajectories": [str(p) for p in logger.paths] if logger else [],
    }
    if sub is not None:
        result["sub_decisions"] = sub_decisions_record(sub)
        result["sub_decisions_spec"] = sub
    if len(snapshots) < 2 or not args.checkpoint_select:
        return result
    remedy_start = time.perf_counter()
    aborted_before = len(ext.OVERFLOWS) + len(ext.CRASHES)
    remedies = ext.checkpoint_remedies(
        checkpoints,
        snapshots,
        check_eval=lambda w: g.greedy_eval_g(
            p1.frozen(arm, w, seed),
            condition,
            args.check_games,
            (0,),
            CHECK_SPACE,
            reveal,
            selection_kind,
            committed_snapshot_weights,
            sub_decisions=sub,
        ),
        holdout_eval=lambda w: g.greedy_eval_g(
            p1.frozen(arm, w, seed),
            condition,
            per_order,
            opp,
            FINAL_SPACE,
            reveal,
            "snapshot",
            committed_snapshot_weights,
            sub_decisions=sub,
        ),
        select=True,
        ema_rate=None,
        named=named,
        rng_states=rng_states,
        raw_snapshots=raw_snapshots,
        holdout_seed=seed,
    )
    sel = remedies["checkpoint_select"]
    k = sel["checkpoint_index"]
    sel_vs_random = g.greedy_eval_g(
        p1.frozen(arm, snapshots[k], seed),
        condition,
        per_order,
        opp,
        FINAL_SPACE,
        reveal,
        "random",
        committed_snapshot_weights,
        sub_decisions=sub,
    )
    sel["holdout_opponent"] = "snapshot"
    sel["selection_opponent"] = selection_kind
    sel["train_opponent"] = train_opponent
    sel["algorithm"] = algorithm
    sel["td_lambda"] = td_value
    sel["matchup"] = matchup
    sel["final_eval_vs_snapshot"] = sel["final_eval"]
    sel["final_eval_vs_random"] = sel_vs_random
    path = stem.with_name(stem.name + ".select.weights.json")
    p1.save_weights(
        p1.snapshot(arm, learner, raw_snapshots[k], snapshots[k]),
        path,
        **provenance,
        checkpoint="select",
        after_games=sel["after_games"],
        selection_win_rate=sel["selection_win_rate"],
        scored_with="weights_avg",
        final_eval=sel["final_eval"],
        final_eval_vs_snapshot=sel["final_eval"],
        final_eval_vs_random=sel_vs_random,
        final_eval_rng_state=ext._rng_state_json(rng_states[k]),
    )
    sel["weights_file"] = str(path)
    result.update(remedies)
    result["remedy_aborted_games"] = (
        len(ext.OVERFLOWS) + len(ext.CRASHES) - aborted_before
    )
    result["remedy_seconds"] = time.perf_counter() - remedy_start
    return result


def replay_selection(result, snapshot_weights=None):
    """Re-run the selected checkpoint's selection eval exactly.

    Selection opponent is the job's recorded ``selection_opponent``;
    ``snapshot_weights`` must be the committed snapshot vector. ``match``
    requires the replayed wins/games to equal the recorded selection
    score. The algorithm does not enter a greedy replay (weights are
    frozen), only the recorded selection weights and RNG state matter.
    """
    sel = result["checkpoint_select"]
    k = sel["checkpoint_index"]
    cp = result["checkpoints"][k]
    arm = result["arm"]
    weights = np.array(
        [sel["weights"][n] for n in p1.AGENTS[arm].feature_names()], dtype=np.float64
    )
    agent = p1.frozen(arm, weights, seed=None)
    agent.rng.setstate(ext._rng_state_from_json(sel["selection_rng_state"]))
    spec = result["eval_spec"]
    replay = g.greedy_eval_g(
        agent,
        result["condition"],
        spec["check_games_per_order"],
        tuple(spec["check_opponent_seeds"]),
        spec["check_space"],
        result["reveal"],
        sel.get("selection_opponent", result.get("selection_opponent")),
        snapshot_weights,
        sub_decisions=result.get("sub_decisions_spec"),
    )
    expected_wins = round(sel["selection_win_rate"] * sel["selection_games"])
    match = (replay["wins"], replay["games"]) == (
        expected_wins,
        sel["selection_games"],
    ) and cp["after_games"] == sel["after_games"]
    return {"selection": replay, "expected_wins": expected_wins, "match": match}


# ---------------------------------------------------------------------------
# Paired analysis (pure functions over job result dicts; see the protocol)


def selected_eval(result, opponent):
    """The checkpoint-selected policy's held-out eval vs ``opponent``."""
    return g.selected_eval(result, opponent)


def index_results(results):
    return {
        (
            r["algorithm"],
            r["train_opponent"],
            r["arm"],
            r["condition"],
            r["seed"],
        ): r
        for r in results
    }


def compare_results(results, a_key, b_key, eval_opponent="snapshot"):
    """Paired ``a_key`` minus ``b_key`` over matching (condition, seed).

    Keys are ``(algorithm, train_opponent, arm)`` triples.
    """
    idx = index_results(results)
    pairs = []
    for (algorithm, train_opp, arm, condition, seed), res in sorted(idx.items()):
        if (algorithm, train_opp, arm) != a_key:
            continue
        other = idx.get((b_key[0], b_key[1], b_key[2], condition, seed))
        if other is None:
            continue
        pairs.append(
            {
                "condition": condition,
                "seed": seed,
                "a": selected_eval(res, eval_opponent),
                "b": selected_eval(other, eval_opponent),
            }
        )
    return g.paired_analysis(pairs)


def pool_by_match(results):
    """Pooled ``by_match`` wins/games over the given jobs' selected
    snapshot evals (falls back to last-policy snapshot evals)."""
    return g.pool_by_match(results)


def build_parser() -> ArgumentParser:
    p = ArgumentParser("Separate new learner: minimal TD(lambda) vs Monte Carlo")
    p.add_argument(
        "--init",
        type=Path,
        default=DEFAULT_INIT,
        help="Phase 0 weights/result JSON (default: the committed BD "
        "checkpoint_select file phase0_linear_q_select.json)",
    )
    p.add_argument(
        "--init-vector",
        default="weights_avg",
        choices=g.INIT_VECTORS,
        help="which init vector to start from (default: weights_avg)",
    )
    p.add_argument(
        "--snapshot",
        type=Path,
        default=DEFAULT_SNAPSHOT,
        help="committed checkpoint_select cards file used as the frozen "
        "snapshot opponent/yardstick (default: "
        "phase1_cards_random_opus1_select.json)",
    )
    p.add_argument(
        "--snapshot-vector",
        default="weights_avg",
        choices=g.INIT_VECTORS,
        help="which snapshot vector the opponent scores with "
        "(default: weights_avg, the selected policy)",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--games", type=int, default=500)
    p.add_argument("--block", type=int, default=50)
    p.add_argument("--check-games", type=int, default=50, help="per seat order")
    p.add_argument("--eval-games", type=int, default=500)
    p.add_argument("--opponent-seeds", type=int, default=5)
    p.add_argument("--seeds", type=int, nargs="+", default=[19, 20, 21])
    p.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    p.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
    p.add_argument(
        "--algorithms",
        nargs="+",
        default=list(ALGORITHMS),
        choices=ALGORITHMS,
        help="episode targets (default: Monte Carlo and TD(lambda) at "
        "the registered lambda 0.8)",
    )
    p.add_argument(
        "--train-opponents",
        nargs="+",
        default=list(TRAIN_OPPONENTS),
        choices=TRAIN_OPPONENTS,
        help="training opponents (default: mixed self-play, the freshly "
        "paired RandomPolicy baseline, and the fixed committed snapshot)",
    )
    p.add_argument("--reveal", default="forget", choices=("forget",))
    p.add_argument(
        "--sub-decisions",
        default=None,
        choices=tuple(SUB_DECISION_SPECS),
        help="opt-in sub-decision policy for both seats in every game "
        "(issue #119; the #122 baseline uses heuristic). Default: the "
        "deterministic selectors and random payments of every verified run",
    )
    p.add_argument("--alpha", type=float, default=PROTOCOL["alpha"])
    p.add_argument("--gamma", type=float, default=PROTOCOL["gamma"])
    p.add_argument("--epsilon", type=float, default=PROTOCOL["epsilon"])
    p.add_argument("--avg-beta", type=float, default=PROTOCOL["avg_beta"])
    p.add_argument(
        "--checkpoint_select",
        action=BooleanOptionalAction,
        default=True,
        help="deliver the best checkpoint by checkpoint eval (on by default)",
    )
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--traj-dir", type=Path)
    p.add_argument("--resume", action="store_true")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    phase0_w, args.init_provenance = p1.load_phase0_init(args.init, args.init_vector)
    snapshot_w, args.snapshot_provenance = g.load_snapshot(
        args.snapshot, args.snapshot_vector, arm=g.SNAPSHOT_ARM
    )
    args.commit = g._git_commit()
    opp_seeds = tuple(range(args.opponent_seeds))
    per_order = args.eval_games // (2 * len(opp_seeds))
    args.eval_spec = {
        "track": "separate_td_lambda",
        "matchup": MATCHUP,
        "train_matchups": dict(TRAIN_MATCHUPS),
        "train_space": TRAIN_SPACE,
        "check_space": CHECK_SPACE,
        "holdout_space": FINAL_SPACE,
        "sub_decisions": sub_decisions_record(args.sub_decisions),
        "games": args.games,
        "block": args.block,
        "check_games_per_order": args.check_games,
        "check_opponent_seeds": [0],
        "holdout_games_per_order": per_order,
        "holdout_opponent_seeds": list(opp_seeds),
        "eval_games": args.eval_games,
        "opponent_seeds": args.opponent_seeds,
        "train_opponent_seed": "game_seed (training space + seed*100003 + g)",
        "eval_opponent_seed": "game_seed*31 + opp (fresh opponent per game)",
        "train_opponents": list(args.train_opponents),
        "algorithms": {
            "mc": {
                "td_lambda": None,
                "target": "Monte Carlo gamma-discounted terminal reward",
            },
            "td_lambda": {
                "td_lambda": TD_LAMBDA,
                "target": "offline lambda-return over the recorded decision "
                "sequence (LinearQAgent._lambda_return_targets), computed "
                "once at game end from the pre-update weights",
            },
        },
        "opponent_schedule": {
            "snapshot": "every block vs the fixed committed snapshot",
            "random": "every block vs RandomPolicy",
            "mixed": "even blocks RandomPolicy, odd blocks snapshot; "
            "snapshot immutable within a block",
            "snapshot_update": "cards arm only: block ordinal 0 uses the "
            "committed snapshot; later snapshot blocks use the learner's "
            "best-so-far checkpoint w_avg (best checkpoint eval after "
            "game 0, latest on ties). base21 always uses the committed "
            "snapshot. Selection and held-out yardstick always use the "
            "committed snapshot.",
            "selection_opponent": {
                "random": "random",
                "snapshot": "snapshot",
                "mixed": "snapshot",
            },
        },
        "snapshot": args.snapshot_provenance,
        "init": args.init_provenance,
        "learner": {
            "alpha": args.alpha,
            "avg_beta": args.avg_beta,
            "gamma": args.gamma,
            "epsilon": args.epsilon,
            "alpha_decay": None,
            "weight_average": True,
            "checkpoint_select": args.checkpoint_select,
            "checkpoint_ema": None,
            "td_lambda_by_algorithm": {"mc": None, "td_lambda": TD_LAMBDA},
        },
        "reveal": args.reveal,
        "conditions": list(args.conditions),
        "arms": list(args.arms),
        "algorithms_list": list(args.algorithms),
        "seeds": list(args.seeds),
        "commit": args.commit,
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
    }
    base_dict = {
        k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
    }
    meta = {
        "args": base_dict,
        "eval_spec": args.eval_spec,
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "commit": args.commit,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (args.out / "run_meta.json").write_text(json.dumps(meta, indent=1))
    with game_pool(args.workers) as pool:
        futures = {}
        for cond in args.conditions:
            for arm in args.arms:
                for train_opp in args.train_opponents:
                    for algorithm in args.algorithms:
                        for seed in args.seeds:
                            name = f"{cond}-{arm}-{train_opp}-{algorithm}-seed{seed}"
                            if args.resume and (args.out / f"{name}.json").exists():
                                continue
                            job_dict = dict(base_dict)
                            job_dict["algorithm"] = algorithm
                            job_dict["td_lambda"] = algorithm_td_lambda(algorithm)
                            futures[
                                pool.submit(
                                    job,
                                    cond,
                                    arm,
                                    seed,
                                    phase0_w.tolist(),
                                    snapshot_w.tolist(),
                                    train_opp,
                                    algorithm,
                                    job_dict,
                                )
                            ] = (name, cond, arm, train_opp, algorithm, seed)
        for fut in as_completed(futures):
            name, cond, arm, train_opp, algorithm, seed = futures.pop(fut)
            try:
                res = fut.result()
            except Exception as error:  # noqa: BLE001
                print(f"{name}: FAILED {error!r}", flush=True)
                continue
            (args.out / f"{name}.json").write_text(
                json.dumps(res, indent=1, default=p1._json_default)
            )
            sel = res.get("checkpoint_select")
            if sel is not None:
                fe = sel["final_eval_vs_snapshot"]
                print(
                    f"{cond} {arm} {train_opp} {algorithm} seed {seed}: "
                    f"selected-vs-snapshot {fe['win_rate']:.3f} "
                    f"[{fe['ci95'][0]:.3f},{fe['ci95'][1]:.3f}] "
                    f"after {sel['after_games']} ({res['seconds']:.0f}s)",
                    flush=True,
                )
            else:
                fe = res["final_eval_vs_snapshot"]
                print(
                    f"{cond} {arm} {train_opp} {algorithm} seed {seed}: "
                    f"vs-snapshot {fe['win_rate']:.3f} ({res['seconds']:.0f}s)",
                    flush=True,
                )
    results = [
        json.loads(f.read_text())
        for f in sorted(args.out.glob("*-seed*[0-9].json"))
        if ".select." not in f.name and ".weights." not in f.name
    ]
    (args.out / "raw.json").write_text(json.dumps(results, indent=1))
    meta["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    (args.out / "run_meta.json").write_text(json.dumps(meta, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
