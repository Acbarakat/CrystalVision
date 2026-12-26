"""Phase 2 Option G: frozen snapshot opponent, paired schedules, replay."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("pettingzoo")

from crystalvision.simulation.learning import phase1
from crystalvision.simulation.learning import phase2g
from crystalvision.simulation.learning.decks import starter_decks
from crystalvision.simulation.learning.features import FEATURE_NAMES
from crystalvision.simulation.learning.harness import play_game
from crystalvision.simulation.learning.phase1_features import phase1_feature_names
from crystalvision.simulation.learning.policies import RandomPolicy


@pytest.fixture(scope="module")
def init_w():
    return phase1.load_phase0_init(phase2g.DEFAULT_INIT)[0].tolist()


@pytest.fixture(scope="module")
def snapshot():
    weights, provenance = phase2g.load_snapshot(phase2g.DEFAULT_SNAPSHOT)
    return weights, provenance


def _args(tmp_path, **over):
    args = dict(
        games=4,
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
            "check_space": phase2g.CHECK_SPACE,
            "holdout_games_per_order": 2,
            "holdout_opponent_seeds": [0],
            "holdout_space": phase2g.FINAL_SPACE,
        },
    )
    args.update(over)
    return args


def _job(tmp_path, init_w, snapshot, **kw):
    train_opponent = kw.pop("train_opponent", "snapshot")
    condition = kw.pop("condition", "same_FFX")
    arm = kw.pop("arm", "cards")
    seed = kw.pop("seed", 1)
    args = _args(tmp_path, **kw)
    if "snapshot_provenance" not in kw:
        args["snapshot_provenance"] = snapshot[1]
    return phase2g.job(
        condition, arm, seed, init_w, snapshot[0].tolist(), train_opponent, args
    )


def test_snapshot_source_is_the_committed_selected_weights_avg(snapshot):
    weights, prov = snapshot
    data = json.loads(Path(phase2g.DEFAULT_SNAPSHOT).read_text())
    names = phase1_feature_names()
    assert list(weights) == [data["weights_avg"][n] for n in names]
    assert (
        prov["sha256"]
        == hashlib.sha256(Path(phase2g.DEFAULT_SNAPSHOT).read_bytes()).hexdigest()
    )
    assert prov["vector"] == "weights_avg" and prov["arm"] == "cards"
    assert prov["checkpoint"] == "select" and prov["scored_with"] == "weights_avg"
    assert prov["reveal"] == "forget"
    assert prov["final_eval"]["win_rate"] == pytest.approx(0.928)
    raw, raw_prov = phase2g.load_snapshot(phase2g.DEFAULT_SNAPSHOT, "weights")
    assert not np.array_equal(raw, weights) and raw_prov["vector"] == "weights"


def test_base21_snapshot_loads_the_bd_selected_checkpoint():
    weights, prov = phase2g.load_snapshot(phase2g.DEFAULT_INIT, arm="base21")
    data = json.loads(Path(phase2g.DEFAULT_INIT).read_text())
    assert list(weights) == [data["weights_avg"][n] for n in FEATURE_NAMES]
    assert prov["source"] == "checkpoint_select" and prov["arm"] == "base21"


def test_snapshot_without_the_chosen_vector_is_an_error(tmp_path):
    path = tmp_path / "old.json"
    path.write_text(
        json.dumps(
            {
                "features": list(phase1_feature_names()),
                "weights": dict.fromkeys(phase1_feature_names(), 0.5),
            }
        )
    )
    with pytest.raises(ValueError, match="no 'weights_avg'"):
        phase2g.load_snapshot(path)


def test_only_a_logged_game_values_forced_moves(snapshot):
    """And the logger does not change the game."""

    class Logger:
        def __init__(self):
            self.moves, self.end = [], None

        def decision(self, **told):
            self.moves.append((len(told["legal_actions"]), told["q"]))

        def game(self, **told):
            self.end = told

    decks = starter_decks()
    decks = {"a": decks["2016_FFX"], "b": decks["2016_FFXIII"]}
    results, logger = [], Logger()
    for told in (None, logger):
        policies = [phase2g.FrozenSnapshotPolicy(snapshot[0], seed) for seed in (5, 6)]
        results.append(play_game(decks, ("a", "b"), policies, 3, logger=told))
        assert not hasattr(policies[0].agent, "card_log")
    assert results[0] == results[1]
    assert len(logger.moves) == results[0].steps and logger.end is not None
    assert any(count == 1 for count, _ in logger.moves)
    assert all(isinstance(q, float) for _, q in logger.moves)


def test_frozen_snapshot_is_immutable_and_never_trains(snapshot):
    source_file_hash = hashlib.sha256(
        Path(phase2g.DEFAULT_SNAPSHOT).read_bytes()
    ).hexdigest()
    weights, _ = snapshot
    policy = phase2g.FrozenSnapshotPolicy(weights, seed=5)
    original = policy.weights.copy()
    weights[:] = 999.0  # mutating the caller's array must not leak in
    assert np.array_equal(policy.weights, original)
    assert not policy.agent.training and policy.training is False
    decks = starter_decks()
    game_decks = {"a": decks["2016_FFX"], "b": decks["2016_FFXIII"]}
    learner = RandomPolicy(1)
    result = play_game(
        game_decks, ("a", "b"), [policy, learner], 3, reveal_mode="forget"
    )
    assert result.winner in (0, 1, None)
    for reward in (1.0, -1.0, 0.0):
        policy.observe_outcome(reward)
    assert np.array_equal(policy.weights, original)
    assert np.array_equal(policy.agent.w, original)
    assert np.all(np.isfinite(policy.agent.w))
    assert (
        hashlib.sha256(Path(phase2g.DEFAULT_SNAPSHOT).read_bytes()).hexdigest()
        == source_file_hash
    )


def test_make_opponent_requires_weights_and_rejects_unknown_kinds():
    with pytest.raises(ValueError, match="requires snapshot weights"):
        phase2g.make_opponent("snapshot", 1)
    with pytest.raises(ValueError, match="opponent must be"):
        phase2g.make_opponent("greedy", 1)
    assert isinstance(phase2g.make_opponent("random", 1), RandomPolicy)


def test_paired_schedules_match_except_the_opponent(init_w, snapshot):
    decks = starter_decks()
    assert decks  # schedules use the repo deck machinery via ext.game_decks
    ns = SimpleNamespace(alpha=0.01, gamma=0.995, epsilon=0.1, avg_beta=0.0001)
    rows = {}
    for kind in ("random", "snapshot"):
        learner = phase1.make_learner("cards", 13, np.asarray(init_w), ns)
        rows[kind] = phase2g.run_schedule_g(
            learner,
            "starter_mix",
            6,
            13,
            phase2g.TRAIN_SPACE,
            "forget",
            kind,
            snapshot[0],
        )
    keys = ("game_seed", "learner_seat", "first_player", "deck", "match", "went_first")
    assert [{k: r[k] for k in keys} for r in rows["random"]] == [
        {k: r[k] for k in keys} for r in rows["snapshot"]
    ]
    assert {r["opponent"] for r in rows["random"]} == {"random"}
    assert {r["opponent"] for r in rows["snapshot"]} == {"snapshot"}


def test_cli_defaults_are_the_registered_bd_protocol():
    args = phase2g.build_parser().parse_args(["--out", "x"])
    assert args.alpha == 0.01 and args.avg_beta == 0.0001
    assert args.gamma == 0.995 and args.epsilon == 0.1
    assert args.reveal == "forget" and args.checkpoint_select is True
    assert args.seeds == [13, 14, 15]
    assert args.train_opponents == ["snapshot", "random"]
    assert not hasattr(args, "checkpoint_ema")
    assert not hasattr(args, "alpha_decay")
    with pytest.raises(SystemExit):
        phase2g.build_parser().parse_args(["--out", "x", "--reveal", "all"])


def test_job_rejects_unregistered_settings(tmp_path, init_w, snapshot):
    for over in (
        {"reveal": "all"},
        {"reveal": "persist"},
        {"checkpoint_ema": 0.25},
        {"alpha_decay": 0.001},
    ):
        with pytest.raises(ValueError):
            _job(tmp_path, init_w, snapshot, **over)


def test_tiny_snapshot_job_reports_match_card_and_safety_fields(
    tmp_path, init_w, snapshot
):
    res = _job(tmp_path, init_w, snapshot)
    assert res["train_opponent"] == "snapshot" and res["reveal"] == "forget"
    assert "checkpoint_ema" not in res
    assert res["eval_spec"]["check_space"] == phase2g.CHECK_SPACE
    assert res["snapshot"]["sha256"] == snapshot[1]["sha256"]
    assert res["aborted_overflow_games"] == 0 and res["aborted_crash_games"] == 0
    assert res["remedy_aborted_games"] == 0
    assert all(np.isfinite(v) for v in res["weights_avg"].values())
    for ev in (
        res["final_eval"],
        res["final_eval_vs_snapshot"],
        res["final_eval_vs_random"],
        res["checkpoint_select"]["final_eval"],
    ):
        assert ev["games"] == 4
        assert ev["draws"] + ev["wins"] <= ev["games"]
        assert 0 < ev["mean_steps"] <= ev["max_steps"]
        assert ev["mean_turns"] > 0 and ev["max_turns"] >= ev["mean_turns"]
        assert set(ev["seat_split"]) == {"first", "second"}
        assert set(ev["by_opponent_seed"]) == {"0"}
        assert sum(m["games"] for m in ev["by_match"].values()) == ev["games"]
    # reveal=forget: nothing of the opponent Hand is known to the learner.
    for log in (res["reveal_log"]["train"], res["reveal_log"]["eval"]):
        assert log["known_cards"] == log["known_nonempty"] == 0
        assert log["known_summons_nonzero"] == 0
    assert res["reveal_log_final"]["eval"]["known_cards"] == 0
    # Per-card final-eval counts and the selected card weights are present.
    final_cards = res["card_log_final"]
    assert final_cards.get("eval_PlayCard")
    assert sum(sum(v.values()) for v in final_cards.values()) > 0
    sel_weights = res["checkpoint_select"]["weights"]
    assert sum(1 for n in sel_weights if n.startswith("hand_1-")) == 216


def test_checkpoint_select_picks_best_and_replays(tmp_path, init_w, snapshot):
    res = _job(tmp_path, init_w, snapshot)
    cps = res["checkpoints"]
    best = max(cps[1:], key=lambda c: (c["win_rate"], c["after_games"]))
    sel = res["checkpoint_select"]
    assert sel["after_games"] == best["after_games"]
    assert sel["weights"] == best["eval_weights"]
    assert sel["holdout_opponent"] == "snapshot"
    assert sel["selection_opponent"] == "snapshot"
    loaded = phase1.Phase1LinearQAgent.load(sel["weights_file"])
    assert loaded.weights_avg_dict() == sel["weights"]
    data = json.loads(Path(sel["weights_file"]).read_text())
    assert data["checkpoint"] == "select" and data["scored_with"] == "weights_avg"
    assert data["train_opponent"] == "snapshot"
    assert data["snapshot"]["sha256"] == snapshot[1]["sha256"]
    replay = phase2g.replay_selection(res, snapshot[0])
    assert replay["match"], replay


def test_same_seed_tiny_job_reproduces(tmp_path, init_w, snapshot):
    first = _job(tmp_path / "a", init_w, snapshot)
    second = _job(tmp_path / "b", init_w, snapshot)
    for key in (
        "checkpoints",
        "final_eval_vs_snapshot",
        "final_eval_vs_random",
        "card_log_final",
        "reveal_log_final",
    ):
        assert first[key] == second[key], key
    assert (
        first["checkpoint_select"]["final_eval"]
        == second["checkpoint_select"]["final_eval"]
    )


def test_random_baseline_job_is_paired_and_scores_vs_snapshot(
    tmp_path, init_w, snapshot
):
    res = _job(tmp_path, init_w, snapshot, train_opponent="random")
    assert res["final_eval"] == res["final_eval_vs_random"]
    assert res["checkpoint_select"]["selection_opponent"] == "random"
    assert res["checkpoint_select"]["final_eval"]["opponent"] == "snapshot"
    # Same held-out schedule sizes as the snapshot-trained cell.
    assert res["checkpoint_select"]["final_eval"]["games"] == 4
    assert res["final_eval_vs_snapshot"]["games"] == 4


def test_paired_analysis_statistics():
    def stat(rate):
        games = 500
        wins = round(rate * games)
        return {"wins": wins, "games": games, "win_rate": wins / games}

    pairs = [
        {"condition": f"c{i % 5}", "seed": 13 + i // 5, "a": stat(0.5), "b": stat(0.4)}
        for i in range(15)
    ]
    out = phase2g.paired_analysis(pairs)
    assert out["pooled_diff"] == pytest.approx(0.1)
    assert out["paired_ci95"] == pytest.approx([0.1, 0.1])
    assert out["pairs_a_ahead"] == 15
    assert out["conditions_a_ahead_2_of_3"] == 5
    mixed = [
        {"condition": "c", "seed": s, "a": stat(0.5), "b": stat(0.5)} for s in range(3)
    ]
    out2 = phase2g.paired_analysis(mixed)
    assert out2["paired_ci95"] == pytest.approx([0.0, 0.0])
    assert out2["pairs_a_ahead"] == 0
