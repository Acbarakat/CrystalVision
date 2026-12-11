"""Separate TD(lambda) track: lambda-return targets, runner, replay."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("pettingzoo")

from crystalvision.simulation.learning import phase1, phase2g, phase_td
from crystalvision.simulation.learning.features import FEATURE_SIZE
from crystalvision.simulation.learning.linear_q import LinearQAgent


@pytest.fixture(scope="module")
def init_w():
    return phase1.load_phase0_init(phase_td.DEFAULT_INIT)[0].tolist()


@pytest.fixture(scope="module")
def snapshot():
    return phase2g.load_snapshot(phase_td.DEFAULT_SNAPSHOT)


def _args(tmp_path, algorithm="td_lambda", **over):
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
        td_lambda=phase_td.algorithm_td_lambda(algorithm),
        out=str(tmp_path),
        init_provenance={"vector": "weights_avg"},
        snapshot_provenance={"vector": "weights_avg"},
        commit="test",
        eval_spec={
            "check_games_per_order": 1,
            "check_opponent_seeds": [0],
            "check_space": phase_td.CHECK_SPACE,
            "holdout_games_per_order": 2,
            "holdout_opponent_seeds": [0],
            "holdout_space": phase_td.FINAL_SPACE,
        },
    )
    args.update(over)
    return args


def _job(tmp_path, init_w, snapshot, algorithm="td_lambda", **kw):
    train_opponent = kw.pop("train_opponent", "snapshot")
    condition = kw.pop("condition", "same_FFX")
    arm = kw.pop("arm", "cards")
    seed = kw.pop("seed", 1)
    args = _args(tmp_path, algorithm, **kw)
    if "snapshot_provenance" not in kw:
        args["snapshot_provenance"] = snapshot[1]
    return phase_td.job(
        condition,
        arm,
        seed,
        init_w,
        snapshot[0].tolist(),
        train_opponent,
        algorithm,
        args,
    )


def test_lambda_return_targets_hand_computed_and_limits():
    q = [0.1, -0.2, 0.3]
    gamma, reward = 0.995, 1.0
    got = LinearQAgent._lambda_return_targets(q, reward, gamma, 0.8)
    assert got == pytest.approx([0.6413372, 0.8557, 1.0])
    # lambda=1 is exactly the Monte Carlo target; lambda=0 one-step TD.
    mc = [gamma ** (2 - k) * reward for k in range(3)]
    assert LinearQAgent._lambda_return_targets(q, reward, gamma, 1.0) == pytest.approx(
        mc
    )
    assert LinearQAgent._lambda_return_targets(q, reward, gamma, 0.0) == pytest.approx(
        [gamma * q[1], gamma * q[2], reward]
    )
    # Terminal-only episode: every lambda gives the reward itself.
    assert LinearQAgent._lambda_return_targets([0.4], -1.0, gamma, 0.8) == [-1.0]


def _episode_agent(td_lambda, reward_episode):
    agent = LinearQAgent(
        seed=3, alpha=0.05, weight_average=True, avg_beta=0.1, td_lambda=td_lambda
    )
    agent.w = np.linspace(-0.1, 0.1, FEATURE_SIZE)
    agent.w_avg = agent.w.copy()
    agent._episode = [phi.copy() for phi in reward_episode]
    return agent


def test_lambda_one_reproduces_monte_carlo_update_exactly():
    rng = np.random.default_rng(0)
    episode = [rng.normal(size=FEATURE_SIZE) for _ in range(5)]
    mc = _episode_agent(None, episode)
    err_mc = mc.observe_outcome(-1.0)
    one = _episode_agent(1.0, episode)
    err_one = one.observe_outcome(-1.0)
    assert np.array_equal(mc.w, one.w)
    assert np.array_equal(mc.w_avg, one.w_avg)
    assert err_mc == err_one
    td = _episode_agent(0.8, episode)
    td.observe_outcome(-1.0)
    assert not np.array_equal(mc.w, td.w)
    assert all(np.isfinite(td.w))


def test_td_lambda_update_uses_preupdate_targets_sequentially():
    agent = LinearQAgent(seed=0, alpha=0.05, gamma=0.995, td_lambda=0.8)
    agent.w = np.zeros(FEATURE_SIZE)
    agent.w[:3] = [0.1, -0.2, 0.3]
    for k in range(3):
        phi = np.zeros(FEATURE_SIZE)
        phi[k] = 1.0
        agent._episode.append(phi)
    agent.observe_outcome(1.0)
    targets = LinearQAgent._lambda_return_targets([0.1, -0.2, 0.3], 1.0, 0.995, 0.8)
    expected = np.array([0.1, -0.2, 0.3]) + 0.05 * (
        np.array(targets) - np.array([0.1, -0.2, 0.3])
    )
    assert agent.w[:3] == pytest.approx(expected)
    assert np.all(agent.w[3:] == 0)


def test_td_lambda_validation_and_save_load(tmp_path):
    with pytest.raises(ValueError):
        LinearQAgent(seed=0, td_lambda=1.5)
    with pytest.raises(ValueError):
        LinearQAgent(seed=0, td_lambda=-0.1)
    agent = LinearQAgent(seed=0, td_lambda=0.8)
    path = tmp_path / "w.json"
    agent.save(path)
    assert json.loads(path.read_text())["td_lambda"] == 0.8
    assert LinearQAgent.load(path).td_lambda == 0.8
    # Old files without the field load as Monte Carlo.
    data = json.loads(path.read_text())
    del data["td_lambda"]
    path.write_text(json.dumps(data))
    assert LinearQAgent.load(path).td_lambda is None


def test_make_learner_passes_td_lambda_only_when_set():
    base = SimpleNamespace(alpha=0.01, gamma=0.995, epsilon=0.1, avg_beta=0.0001)
    zeros = np.zeros(21)
    assert phase1.make_learner("base21", 1, zeros, base).td_lambda is None
    base.td_lambda = 0.8
    td = phase1.make_learner("cards", 1, zeros, base)
    assert td.td_lambda == 0.8 and td.weight_average and td.alpha_decay is None


def test_cli_defaults_are_the_registered_td_protocol():
    args = phase_td.build_parser().parse_args(["--out", "x"])
    assert args.alpha == 0.01 and args.avg_beta == 0.0001
    assert args.gamma == 0.995 and args.epsilon == 0.1
    assert args.reveal == "forget" and args.checkpoint_select is True
    assert args.seeds == [19, 20, 21]
    assert args.algorithms == ["mc", "td_lambda"]
    assert args.train_opponents == ["mixed", "random", "snapshot"]
    assert args.games == 500 and args.block == 50
    assert args.check_games == 50 and args.eval_games == 500
    assert args.opponent_seeds == 5
    assert phase_td.TD_LAMBDA == 0.8
    assert phase_td.MATCHUP == "fixed_committed_snapshot"
    assert not hasattr(args, "checkpoint_ema")
    assert not hasattr(args, "alpha_decay")
    assert not hasattr(args, "td_lambda")
    with pytest.raises(SystemExit):
        phase_td.build_parser().parse_args(["--out", "x", "--reveal", "persist"])


def test_job_rejects_unregistered_settings(tmp_path, init_w, snapshot):
    for over in (
        {"reveal": "all"},
        {"checkpoint_ema": 0.25},
        {"alpha_decay": 0.001},
        {"td_lambda": 0.5},
    ):
        with pytest.raises(ValueError):
            _job(tmp_path, init_w, snapshot, **over)
    with pytest.raises(ValueError, match="algorithm must be"):
        _job(tmp_path, init_w, snapshot, algorithm="ppo")
    with pytest.raises(ValueError, match="train_opponent must be"):
        _job(tmp_path, init_w, snapshot, train_opponent="greedy")


def test_tiny_td_snapshot_cards_job_and_replay(tmp_path, init_w, snapshot):
    res = _job(tmp_path, init_w, snapshot)
    assert res["algorithm"] == "td_lambda" and res["td_lambda"] == 0.8
    assert res["matchup"] == "fixed_committed_snapshot"
    assert res["selection_opponent"] == "snapshot"
    assert [b["opponent_kind"] for b in res["opponent_schedule"]] == ["snapshot"] * 4
    assert all(
        b["snapshot"]["kind"] == "committed_snapshot"
        and b["snapshot"]["sha256"] == snapshot[1]["sha256"]
        for b in res["opponent_schedule"]
    )
    assert "checkpoint_ema" not in res
    best = max(res["checkpoints"][1:], key=lambda c: (c["win_rate"], c["after_games"]))
    sel = res["checkpoint_select"]
    assert sel["after_games"] == best["after_games"]
    assert sel["weights"] == best["eval_weights"]
    assert sel["algorithm"] == "td_lambda" and sel["td_lambda"] == 0.8
    assert sel["final_eval"]["opponent"] == "snapshot"
    assert res["final_eval_vs_snapshot"]["opponent"] == "snapshot"
    assert res["final_eval_vs_random"]["opponent"] == "random"
    for log in (res["reveal_log"]["train"], res["reveal_log"]["eval"]):
        assert log["known_cards"] == log["known_nonempty"] == 0
    assert res["card_log_final"].get("eval_PlayCard")
    # The selected file restores as a TD(lambda) learner scoring with w_avg.
    data = json.loads(Path(sel["weights_file"]).read_text())
    assert data["checkpoint"] == "select" and data["scored_with"] == "weights_avg"
    assert data["algorithm"] == "td_lambda" and data["td_lambda"] == 0.8
    loaded = phase1.AGENTS["cards"].load(sel["weights_file"])
    names = phase1.AGENTS["cards"].feature_names()
    assert loaded.td_lambda == 0.8
    assert np.array_equal(loaded.w_avg, [sel["weights"][n] for n in names])
    replay = phase_td.replay_selection(res, snapshot[0])
    assert replay["match"], replay


def test_tiny_mc_snapshot_job_is_the_paired_baseline(tmp_path, init_w, snapshot):
    res = _job(tmp_path, init_w, snapshot, algorithm="mc")
    assert res["algorithm"] == "mc" and res["td_lambda"] is None
    data = json.loads(Path(res["checkpoint_select"]["weights_file"]).read_text())
    assert data["algorithm"] == "mc" and data["td_lambda"] is None
    loaded = phase1.AGENTS["cards"].load(res["checkpoint_select"]["weights_file"])
    assert loaded.td_lambda is None


def test_tiny_td_mixed_job_schedule(tmp_path, init_w, snapshot):
    res = _job(tmp_path, init_w, snapshot, train_opponent="mixed")
    assert res["matchup"] == "mixed_opponent_self_play"
    assert res["selection_opponent"] == "snapshot"
    assert [b["opponent_kind"] for b in res["opponent_schedule"]] == [
        "random",
        "snapshot",
        "random",
        "snapshot",
    ]
    assert set(res["train_by_opponent_kind"]) == {"random", "snapshot"}


def test_same_seed_tiny_td_job_reproduces(tmp_path, init_w, snapshot):
    first = _job(tmp_path / "a", init_w, snapshot)
    second = _job(tmp_path / "b", init_w, snapshot)
    for key in (
        "checkpoints",
        "opponent_schedule",
        "final_eval_vs_snapshot",
        "final_eval_vs_random",
        "card_log_final",
        "reveal_log_final",
        "weights",
        "weights_avg",
    ):
        assert first[key] == second[key], key


def test_paired_analysis_runs_over_td_algorithms():
    def stat(rate):
        games = 500
        wins = round(rate * games)
        return {"wins": wins, "games": games, "win_rate": wins / games}

    results = []
    for algorithm, base in (("td_lambda", 0.55), ("mc", 0.45)):
        for i in range(15):
            results.append(
                {
                    "algorithm": algorithm,
                    "train_opponent": "snapshot",
                    "arm": "cards",
                    "condition": f"c{i % 5}",
                    "seed": 19 + i // 5,
                    "final_eval_vs_snapshot": stat(base),
                    "final_eval_vs_random": stat(base),
                }
            )
    out = phase_td.compare_results(
        results,
        ("td_lambda", "snapshot", "cards"),
        ("mc", "snapshot", "cards"),
        eval_opponent="snapshot",
    )
    assert out["pooled_diff"] == pytest.approx(0.10)
    assert out["pairs"] == 15 and out["pairs_a_ahead"] == 15
    assert out["paired_ci95"][0] > 0
    assert out["conditions_a_ahead_2_of_3"] == 5
