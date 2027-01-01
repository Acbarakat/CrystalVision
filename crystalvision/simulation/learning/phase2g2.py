"""Phase 2 Option G2: mixed-opponent self-play.

    PYTHONPATH=. SDL_VIDEODRIVER=dummy PYTHONHASHSEED=0 \
        python -m crystalvision.simulation.learning.phase2g2 \
        --out /tmp/opencode/phase2g2-runs/protocol500

The protocol is pre-registered in ``docs/phase2-g2-protocol.md``
(committed before any G2 run): BD learner settings,
``checkpoint_select`` on, ``checkpoint_ema`` absent,
``reveal=forget``, fresh seeds 16-18, the five verified conditions,
and the ``cards``/``base21`` arms. Each cell trains against one of
``mixed`` (alternating ``RandomPolicy`` / snapshot blocks, with
periodic snapshot updates in the cards arm), ``random`` (fresh paired
baseline), or ``snapshot`` (committed frozen snapshot, the Option G
training opponent reproduced on fresh seeds).

Delivered policies are checkpoint-selected ``w_avg`` weights, scored
held-out against the committed snapshot (primary yardstick, identical
for every cell) and against random (secondary).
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

from ..engine.sha import sha256
from . import extended as ext
from . import phase1 as p1
from . import phase2g as g
from .harness import sub_decisions_record, wilson
from .pool import game_pool

CONDITIONS = g.CONDITIONS
ARMS = g.ARMS
TRAIN_OPPONENTS_G2 = ("mixed", "random", "snapshot")
TRAIN_SPACE, CHECK_SPACE, FINAL_SPACE = g.TRAIN_SPACE, g.CHECK_SPACE, g.FINAL_SPACE
DEFAULT_INIT = g.DEFAULT_INIT
DEFAULT_SNAPSHOT = g.DEFAULT_SNAPSHOT
MATCHUP = "mixed_opponent_self_play"
# Opponent seeds reserved for the snapshot-strength diagnostic; disjoint
# from the held-out final-eval opponent seeds (0-4) and checkpoint games.
DIAGNOSTIC_OPPONENT_SEEDS = (5, 6, 7, 8, 9)
DIAGNOSTIC_LEARNER_SEED = 3


def block_opponent_kind(train_opponent, block_index):
    """Opponent kind for one training block under the G2 schedules."""
    if train_opponent == "random":
        return "random"
    if train_opponent == "snapshot":
        return "snapshot"
    if train_opponent == "mixed":
        return "random" if block_index % 2 == 0 else "snapshot"
    raise ValueError(f"train_opponent must be one of {TRAIN_OPPONENTS_G2}")


def selection_opponent_for(train_opponent):
    """Fixed checkpoint-selection opponent kind for a training opponent.

    ``random`` cells select vs random (as in Option G); ``snapshot``
    and ``mixed`` cells select vs the committed snapshot (never a
    periodically updated training snapshot), so selection scores are
    comparable across checkpoints and replay from the committed file.
    """
    if train_opponent not in TRAIN_OPPONENTS_G2:
        raise ValueError(f"train_opponent must be one of {TRAIN_OPPONENTS_G2}")
    return "random" if train_opponent == "random" else "snapshot"


def weights_sha256(weights) -> str:
    return sha256(np.asarray(weights, dtype=np.float64).tobytes()).hexdigest()


def mixed_snapshot_for_block(
    arm,
    snapshot_ordinal,
    committed_weights,
    committed_provenance,
    best_weights=None,
    best_info=None,
):
    """``(weights, provenance)`` for one mixed snapshot block.

    Ordinal 0 (and every ``base21`` snapshot block) uses the immutable
    committed snapshot. Later ``cards`` snapshot blocks use a copy of
    the learner's best-so-far checkpoint ``w_avg`` (the periodic
    update), with its selection provenance. Returned weights are a
    copy; mutating the caller's arrays cannot leak in.
    """
    if snapshot_ordinal > 0 and arm == "cards" and best_weights is not None:
        weights = np.array(best_weights, dtype=np.float64, copy=True)
        provenance = {
            "kind": "learner_best_checkpoint_w_avg",
            "update_applied": True,
            "vector": "weights_avg",
            "arm": arm,
            "sha256": weights_sha256(weights),
            **(best_info or {}),
        }
        return weights, provenance
    weights = np.array(committed_weights, dtype=np.float64, copy=True)
    provenance = {
        "kind": "committed_snapshot",
        "update_applied": False,
        "vector": "weights_avg",
        **committed_provenance,
    }
    if snapshot_ordinal > 0 and arm != "cards":
        provenance["reason"] = (
            "base21 has no cards-schema checkpoint vector; committed "
            "snapshot reused in every snapshot block"
        )
    return weights, provenance


def best_checkpoint_index(checkpoints):
    """Index of the best checkpoint after game 0 (latest on ties)."""
    if len(checkpoints) < 2:
        return None
    return max(
        range(1, len(checkpoints)),
        key=lambda i: (checkpoints[i]["win_rate"], i),
    )


def _committed_snapshot_provenance(committed_provenance):
    return {
        "kind": "committed_snapshot",
        "update_applied": False,
        "vector": "weights_avg",
        **committed_provenance,
    }


def snapshot_strength_diagnostic(
    snapshot_weights,
    conditions=CONDITIONS,
    games_per_order=50,
    opponent_seeds=DIAGNOSTIC_OPPONENT_SEEDS,
    learner_seed=DIAGNOSTIC_LEARNER_SEED,
):
    """Fresh frozen snapshot (``cards``) vs ``RandomPolicy`` evaluation.

    Uses FINAL_SPACE opponent seeds 5-9 by default: disjoint from the
    held-out final-eval opponent seeds (0-4) and from the CHECK_SPACE
    checkpoint-selection games. ``pass_gate`` (pooled CI low > 0.5) is
    the pre-registered criterion for calling the snapshot stronger
    than random; see docs/phase2-g2-protocol.md §3.
    """
    ext._setup()
    per_condition = {}
    wins = games = 0
    for condition in conditions:
        learner = p1.frozen("cards", np.asarray(snapshot_weights), learner_seed)
        ev = g.greedy_eval_g(
            learner,
            condition,
            games_per_order,
            tuple(opponent_seeds),
            FINAL_SPACE,
            "forget",
            "random",
            snapshot_weights,
        )
        per_condition[condition] = ev
        wins += ev["wins"]
        games += ev["games"]
    rate, lo, hi = wilson(wins, games)
    return {
        "learner": "committed_snapshot_weights_avg",
        "learner_arm": "cards",
        "learner_seed": learner_seed,
        "opponent": "random",
        "reveal": "forget",
        "space": FINAL_SPACE,
        "opponent_seeds": list(opponent_seeds),
        "games_per_order": games_per_order,
        "per_condition": per_condition,
        "pooled": {"games": games, "wins": wins, "win_rate": rate, "ci95": [lo, hi]},
        "pass_gate": lo > 0.5,
    }


def job(condition, arm, seed, phase0_w, snapshot_w, train_opponent, args_dict):
    if train_opponent not in TRAIN_OPPONENTS_G2:
        raise ValueError(f"train_opponent must be one of {TRAIN_OPPONENTS_G2}")
    if args_dict.get("reveal") != "forget":
        raise ValueError("Option G2 is registered for reveal=forget only")
    if args_dict.get("checkpoint_ema") is not None:
        raise ValueError("checkpoint_ema is not part of Option G2")
    if args_dict.get("alpha_decay") is not None:
        raise ValueError("alpha_decay is not part of Option G2")
    if snapshot_w is None:
        raise ValueError("Option G2 jobs require the snapshot weights")

    class A:  # simple namespace that pickles via dict, as in phase1.job
        pass

    args = A()
    args.__dict__.update(args_dict)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    ext._setup()
    ext.OVERFLOWS.clear()
    ext.CRASHES.clear()
    start = time.perf_counter()
    committed_snapshot_weights = np.asarray(snapshot_w, dtype=np.float64)
    committed_snapshot_provenance = getattr(args, "snapshot_provenance", {})
    selection_kind = selection_opponent_for(train_opponent)
    learner = p1.make_learner(arm, seed, np.asarray(phase0_w), args)
    names = learner.feature_names()

    def named(weights):
        return {n: float(v) for n, v in zip(names, weights)}

    logger = None
    if getattr(args, "traj_dir", None) and seed == args.seeds[0]:
        from .trajectory import TrajectoryLogger

        logger = TrajectoryLogger(
            Path(args.traj_dir) / f"{condition}-{arm}-{train_opponent}",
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
        kind = block_opponent_kind(train_opponent, block_index)
        block_games = min(args.block, args.games - b)
        block_snapshot_weights = committed_snapshot_weights
        block_snapshot_provenance = None
        if kind == "snapshot":
            best_weights = None
            best_info = None
            if train_opponent == "mixed" and snapshot_ordinal > 0 and arm == "cards":
                k = best_checkpoint_index(checkpoints)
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
                mixed_snapshot_for_block(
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
            tag=f"{arm}-{train_opponent}-b{block_index}",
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

    stem = Path(args.out) / f"{condition}-{arm}-{train_opponent}-seed{seed}"
    provenance = {
        "phase": 2,
        "option": "G2",
        "matchup": MATCHUP,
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
        "condition": condition,
        "arm": arm,
        "seed": seed,
        "train_opponent": train_opponent,
        "matchup": MATCHUP,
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
    )
    sel["holdout_opponent"] = "snapshot"
    sel["selection_opponent"] = selection_kind
    sel["train_opponent"] = train_opponent
    sel["matchup"] = MATCHUP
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

    Selection opponent is the job's recorded ``selection_opponent``
    (the committed snapshot for snapshot/mixed cells, random for
    random cells); ``snapshot_weights`` must be the committed
    snapshot vector. ``match`` requires the replayed wins/games to
    equal the recorded selection score.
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
    )
    expected_wins = round(sel["selection_win_rate"] * sel["selection_games"])
    match = (replay["wins"], replay["games"]) == (
        expected_wins,
        sel["selection_games"],
    ) and cp["after_games"] == sel["after_games"]
    return {"selection": replay, "expected_wins": expected_wins, "match": match}


def build_parser() -> ArgumentParser:
    p = ArgumentParser("Phase 2 Option G2: mixed-opponent self-play")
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
    p.add_argument("--seeds", type=int, nargs="+", default=[16, 17, 18])
    p.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    p.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
    p.add_argument(
        "--train-opponents",
        nargs="+",
        default=list(TRAIN_OPPONENTS_G2),
        choices=TRAIN_OPPONENTS_G2,
        help="training opponents (default: mixed self-play, the freshly "
        "paired RandomPolicy baseline, and frozen snapshot)",
    )
    p.add_argument("--reveal", default="forget", choices=("forget",))
    p.add_argument("--alpha", type=float, default=g.PROTOCOL["alpha"])
    p.add_argument("--gamma", type=float, default=g.PROTOCOL["gamma"])
    p.add_argument("--epsilon", type=float, default=g.PROTOCOL["epsilon"])
    p.add_argument("--avg-beta", type=float, default=g.PROTOCOL["avg_beta"])
    p.add_argument(
        "--checkpoint_select",
        action=BooleanOptionalAction,
        default=True,
        help="deliver the best checkpoint by checkpoint eval (on by default)",
    )
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--traj-dir", type=Path)
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--skip-diagnostic",
        action="store_true",
        help="do not run the snapshot-strength diagnostic first",
    )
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
        "matchup": MATCHUP,
        "train_space": TRAIN_SPACE,
        "check_space": CHECK_SPACE,
        "holdout_space": FINAL_SPACE,
        "sub_decisions": sub_decisions_record(),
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
        "opponent_schedule": {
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
        "diagnostic": {
            "space": FINAL_SPACE,
            "opponent_seeds": list(DIAGNOSTIC_OPPONENT_SEEDS),
            "games_per_order": 50,
            "learner_seed": DIAGNOSTIC_LEARNER_SEED,
            "skipped": bool(args.skip_diagnostic),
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
        },
        "reveal": args.reveal,
        "conditions": list(args.conditions),
        "arms": list(args.arms),
        "seeds": list(args.seeds),
        "commit": args.commit,
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
    }
    args_dict = {
        k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
    }
    meta = {
        "args": args_dict,
        "eval_spec": args.eval_spec,
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "commit": args.commit,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (args.out / "run_meta.json").write_text(json.dumps(meta, indent=1))
    if not args.skip_diagnostic:
        diagnostic = snapshot_strength_diagnostic(
            snapshot_w, conditions=tuple(args.conditions)
        )
        diagnostic["commit"] = args.commit
        diagnostic["pythonhashseed"] = os.environ.get("PYTHONHASHSEED")
        diagnostic["snapshot"] = args.snapshot_provenance
        (args.out / "diagnostic.json").write_text(
            json.dumps(diagnostic, indent=1, default=p1._json_default)
        )
        pooled = diagnostic["pooled"]
        print(
            f"diagnostic snapshot-vs-random pooled {pooled['wins']}/"
            f"{pooled['games']} = {pooled['win_rate']:.3f} "
            f"[{pooled['ci95'][0]:.3f},{pooled['ci95'][1]:.3f}] "
            f"pass_gate={diagnostic['pass_gate']}",
            flush=True,
        )
    with game_pool(args.workers) as pool:
        futures = {
            pool.submit(
                job,
                cond,
                arm,
                seed,
                phase0_w.tolist(),
                snapshot_w.tolist(),
                train_opp,
                args_dict,
            ): (cond, arm, train_opp, seed)
            for cond in args.conditions
            for arm in args.arms
            for seed in args.seeds
            for train_opp in args.train_opponents
            if not (
                args.resume
                and (args.out / f"{cond}-{arm}-{train_opp}-seed{seed}.json").exists()
            )
        }
        for fut in as_completed(futures):
            cond, arm, train_opp, seed = futures.pop(fut)
            try:
                res = fut.result()
            except Exception as error:  # noqa: BLE001
                print(
                    f"{cond} {arm} {train_opp} seed {seed}: FAILED {error!r}",
                    flush=True,
                )
                continue
            (args.out / f"{cond}-{arm}-{train_opp}-seed{seed}.json").write_text(
                json.dumps(res, indent=1, default=p1._json_default)
            )
            sel = res.get("checkpoint_select")
            if sel is not None:
                fe = sel["final_eval_vs_snapshot"]
                print(
                    f"{cond} {arm} {train_opp} seed {seed}: "
                    f"selected-vs-snapshot {fe['win_rate']:.3f} "
                    f"[{fe['ci95'][0]:.3f},{fe['ci95'][1]:.3f}] "
                    f"after {sel['after_games']} ({res['seconds']:.0f}s)",
                    flush=True,
                )
            else:
                fe = res["final_eval_vs_snapshot"]
                print(
                    f"{cond} {arm} {train_opp} seed {seed}: "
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
