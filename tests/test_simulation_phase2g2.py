"""Phase 2 Option G2: mixed schedule, periodic update, replay, diagnostic."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pettingzoo")

from crystalvision.simulation.learning import phase1, phase2g, phase2g2


@pytest.fixture(scope="module")
def init_w():
    return phase1.load_phase0_init(phase2g2.DEFAULT_INIT)[0].tolist()


@pytest.fixture(scope="module")
def snapshot():
    return phase2g.load_snapshot(phase2g2.DEFAULT_SNAPSHOT)


def _args(tmp_path, **over):
    args = dict(
        games=8,
        block=2,
        check_games=1,
        eval_games=4,
        opponent_seeds=1,
        seeds=[1],
        traj_dir=None,
        reveal="forget",
        alpha=0.01,
        gamma=0.995,
        epsilon=0.1,
        avg_beta=0.0001,
        checkpoint_select=True,
        out=str(tmp_path),
        init_provenance={"vector": "weights_avg"},
        snapshot_provenance={"vector": "weights_avg"},
        commit="test",
        eval_spec={
            "check_games_per_order": 1,
            "check_opponent_seeds": [0],
            "check_space": phase2g2.CHECK_SPACE,
            "holdout_games_per_order": 2,
            "holdout_opponent_seeds": [0],
            "holdout_space": phase2g2.FINAL_SPACE,
        },
    )
    args.update(over)
    return args


def _job(tmp_path, init_w, snapshot, **kw):
    train_opponent = kw.pop("train_opponent", "mixed")
    condition = kw.pop("condition", "same_FFX")
    arm = kw.pop("arm", "cards")
    seed = kw.pop("seed", 1)
    args = _args(tmp_path, **kw)
    if "snapshot_provenance" not in kw:
        args["snapshot_provenance"] = snapshot[1]
    return phase2g2.job(
        condition, arm, seed, init_w, snapshot[0].tolist(), train_opponent, args
    )


def test_block_schedule_alternates_and_selection_yardstick_is_fixed():
    assert [phase2g2.block_opponent_kind("mixed", i) for i in range(5)] == [
        "random",
        "snapshot",
        "random",
        "snapshot",
        "random",
    ]
    assert phase2g2.block_opponent_kind("random", 3) == "random"
    assert phase2g2.block_opponent_kind("snapshot", 2) == "snapshot"
    assert phase2g2.selection_opponent_for("random") == "random"
    assert phase2g2.selection_opponent_for("snapshot") == "snapshot"
    assert phase2g2.selection_opponent_for("mixed") == "snapshot"
    with pytest.raises(ValueError, match="train_opponent must be"):
        phase2g2.block_opponent_kind("greedy", 0)


def test_cli_defaults_are_the_registered_g2_protocol():
    args = phase2g2.build_parser().parse_args(["--out", "x"])
    assert args.alpha == 0.01 and args.avg_beta == 0.0001
    assert args.gamma == 0.995 and args.epsilon == 0.1
    assert args.reveal == "forget" and args.checkpoint_select is True
    assert args.seeds == [16, 17, 18]
    assert args.train_opponents == ["mixed", "random", "snapshot"]
    assert args.games == 500 and args.block == 50
    assert args.check_games == 50 and args.eval_games == 500
    assert args.opponent_seeds == 5
    assert not hasattr(args, "checkpoint_ema")
    assert not hasattr(args, "alpha_decay")
    with pytest.raises(SystemExit):
        phase2g2.build_parser().parse_args(["--out", "x", "--reveal", "persist"])


def test_job_rejects_unregistered_settings(tmp_path, init_w, snapshot):
    for over in (
        {"reveal": "all"},
        {"reveal": "persist"},
        {"checkpoint_ema": 0.25},
        {"alpha_decay": 0.001},
    ):
        with pytest.raises(ValueError):
            _job(tmp_path, init_w, snapshot, **over)
    with pytest.raises(ValueError, match="train_opponent must be"):
        _job(tmp_path, init_w, snapshot, train_opponent="greedy")


def test_mixed_snapshot_update_helper_is_immutable(snapshot):
    weights, prov = snapshot
    best = np.array(weights, copy=True)
    best_info = {
        "source_checkpoint_index": 2,
        "source_after_games": 4,
        "selection_win_rate": 0.5,
        "selection_games": 2,
    }
    updated, u_prov = phase2g2.mixed_snapshot_for_block(
        "cards", 1, weights, prov, best, best_info
    )
    assert u_prov["kind"] == "learner_best_checkpoint_w_avg"
    assert u_prov["update_applied"] is True
    assert u_prov["source_after_games"] == 4
    assert u_prov["sha256"] == phase2g2.weights_sha256(best)
    updated[:] = 999.0  # mutating the return must not leak into the source
    assert np.array_equal(best, weights)
    committed, c_prov = phase2g2.mixed_snapshot_for_block(
        "cards", 0, weights, prov, best, best_info
    )
    assert c_prov["kind"] == "committed_snapshot" and c_prov["update_applied"] is False
    assert c_prov["sha256"] == prov["sha256"]
    base, b_prov = phase2g2.mixed_snapshot_for_block(
        "base21", 3, weights, prov, best, best_info
    )
    assert b_prov["kind"] == "committed_snapshot" and b_prov["update_applied"] is False
    assert "no cards-schema" in b_prov["reason"]
    assert np.array_equal(base, weights)


def test_tiny_mixed_cards_job_schedule_update_and_outputs(tmp_path, init_w, snapshot):
    res = _job(tmp_path, init_w, snapshot)
    assert (
        res["train_opponent"] == "mixed"
        and res["matchup"] == "mixed_opponent_self_play"
    )
    assert res["selection_opponent"] == "snapshot"
    kinds = [b["opponent_kind"] for b in res["opponent_schedule"]]
    assert kinds == ["random", "snapshot", "random", "snapshot"]
    first_snap = res["opponent_schedule"][1]["snapshot"]
    assert first_snap["kind"] == "committed_snapshot"
    assert first_snap["sha256"] == snapshot[1]["sha256"]
    updated = res["opponent_schedule"][3]["snapshot"]
    assert updated["kind"] == "learner_best_checkpoint_w_avg"
    assert updated["update_applied"] is True
    assert updated["selection_opponent"] == "snapshot"
    assert updated["source_after_games"] in (2, 4, 6)
    k = res["checkpoints"].index(
        next(
            c
            for c in res["checkpoints"]
            if c["after_games"] == updated["source_after_games"]
        )
    )
    names = phase1.AGENTS["cards"].feature_names()
    vec = np.array([res["checkpoints"][k]["eval_weights"][n] for n in names])
    assert updated["sha256"] == hashlib.sha256(vec.tobytes()).hexdigest()
    # Random blocks carry no snapshot; snapshot blocks never share a
    # mutable vector with the learner's later checkpoints.
    assert res["opponent_schedule"][0]["snapshot"] is None
    assert set(res["train_by_opponent_kind"]) == {"random", "snapshot"}
    # Held-out yardstick is the committed snapshot for every cell.
    assert res["checkpoint_select"]["final_eval"]["opponent"] == "snapshot"
    assert res["final_eval_vs_snapshot"]["opponent"] == "snapshot"
    assert res["final_eval_vs_random"]["opponent"] == "random"
    assert "checkpoint_ema" not in res
    for log in (res["reveal_log"]["train"], res["reveal_log"]["eval"]):
        assert log["known_cards"] == log["known_nonempty"] == 0
    assert res["card_log_final"].get("eval_PlayCard")


def test_tiny_mixed_base21_job_never_updates_snapshot(tmp_path, init_w, snapshot):
    res = _job(tmp_path, init_w, snapshot, arm="base21")
    snaps = [b["snapshot"] for b in res["opponent_schedule"] if b["snapshot"]]
    assert [s["kind"] for s in snaps] == ["committed_snapshot"] * 2
    assert all(s["sha256"] == snapshot[1]["sha256"] for s in snaps)
    assert all(s["update_applied"] is False for s in snaps)


def test_random_and_snapshot_cells_keep_g2_selection_mapping(
    tmp_path, init_w, snapshot
):
    rnd = _job(tmp_path, init_w, snapshot, train_opponent="random")
    assert rnd["selection_opponent"] == "random"
    assert [b["opponent_kind"] for b in rnd["opponent_schedule"]] == ["random"] * 4
    assert rnd["checkpoint_select"]["selection_opponent"] == "random"
    snap = _job(tmp_path, init_w, snapshot, train_opponent="snapshot")
    assert snap["selection_opponent"] == "snapshot"
    assert [b["opponent_kind"] for b in snap["opponent_schedule"]] == ["snapshot"] * 4
    assert all(
        b["snapshot"]["kind"] == "committed_snapshot" for b in snap["opponent_schedule"]
    )


def test_checkpoint_select_picks_best_and_replays_mixed(tmp_path, init_w, snapshot):
    res = _job(tmp_path, init_w, snapshot)
    best = max(res["checkpoints"][1:], key=lambda c: (c["win_rate"], c["after_games"]))
    sel = res["checkpoint_select"]
    assert sel["after_games"] == best["after_games"]
    assert sel["weights"] == best["eval_weights"]
    assert sel["selection_opponent"] == "snapshot"
    data = json.loads(Path(sel["weights_file"]).read_text())
    assert data["checkpoint"] == "select" and data["scored_with"] == "weights_avg"
    assert (
        data["train_opponent"] == "mixed"
        and data["matchup"] == "mixed_opponent_self_play"
    )
    assert data["snapshot"]["sha256"] == snapshot[1]["sha256"]
    replay = phase2g2.replay_selection(res, snapshot[0])
    assert replay["match"], replay


def test_same_seed_tiny_mixed_job_reproduces(tmp_path, init_w, snapshot):
    first = _job(tmp_path / "a", init_w, snapshot)
    second = _job(tmp_path / "b", init_w, snapshot)
    for key in (
        "checkpoints",
        "opponent_schedule",
        "final_eval_vs_snapshot",
        "final_eval_vs_random",
        "card_log_final",
        "reveal_log_final",
    ):
        assert first[key] == second[key], key


def test_snapshot_strength_diagnostic_tiny(snapshot):
    out = phase2g2.snapshot_strength_diagnostic(
        snapshot[0],
        conditions=("same_FFX",),
        games_per_order=1,
        opponent_seeds=(5,),
    )
    assert out["opponent"] == "random" and out["reveal"] == "forget"
    assert out["pooled"]["games"] == 2
    assert out["per_condition"]["same_FFX"]["games"] == 2
    assert out["space"] == phase2g2.FINAL_SPACE
    assert isinstance(out["pass_gate"], bool)


def test_paired_analysis_runs_over_g2_train_opponents():
    def stat(rate):
        games = 500
        wins = round(rate * games)
        return {"wins": wins, "games": games, "win_rate": wins / games}

    results = []
    for train_opp, base in (("mixed", 0.55), ("random", 0.45), ("snapshot", 0.50)):
        for i in range(15):
            results.append(
                {
                    "train_opponent": train_opp,
                    "arm": "cards",
                    "condition": f"c{i % 5}",
                    "seed": 16 + i // 5,
                    "final_eval_vs_snapshot": stat(base),
                    "final_eval_vs_random": stat(base),
                }
            )
    out = phase2g.compare_results(
        results, ("mixed", "cards"), ("random", "cards"), eval_opponent="snapshot"
    )
    assert out["pooled_diff"] == pytest.approx(0.10)
    assert out["pairs"] == 15 and out["pairs_a_ahead"] == 15
