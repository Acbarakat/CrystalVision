"""Phase 0 harness: info-set observation, selectors, base actions, learner."""

import json
import random
from collections import Counter

import numpy as np
import pytest

pytest.importorskip("pettingzoo")

from crystalvision.simulation.engine.actions import DiscardToHandLimit, EndTurn
from crystalvision.simulation.engine.agents import RandomAgent
from crystalvision.simulation.engine.cards import load_card_database
from crystalvision.simulation.engine.rules import Game
from crystalvision.simulation.envs.pettingzoo import (
    INFO_SET_FEATURES,
    INFO_SET_SIZE,
    MAX_ACTIONS,
    DiscardOne,
    FFTCGAECEnv,
    SeededSelectors,
    first_player_of,
    info_set_observation,
)
from crystalvision.simulation.learning.decks import (
    DECK_SIZE,
    MAX_COPIES,
    random_mono_deck,
    random_opus1_deck,
    starter_decks,
)
from crystalvision.simulation.learning.features import (
    FEATURE_NAMES,
    FEATURE_SIZE,
    action_features,
)
from crystalvision.simulation.learning.harness import evaluate, play_game, wilson
from crystalvision.simulation.learning.linear_q import LinearQAgent
from crystalvision.simulation.learning.policies import RandomPolicy
from crystalvision.simulation.learning.trajectory import (
    DECISION_FIELDS,
    TrajectoryLogger,
    read_entries,
)

from .test_simulation_ui import make_card, make_deck


@pytest.fixture(scope="module")
def decks():
    return starter_decks()


def _feature(obs, name):
    return obs[INFO_SET_FEATURES.index(name)]


def test_info_set_observation_hides_unseen_opponent_hand():
    game = Game([make_deck("A"), make_deck("B")], seed=3)
    before = info_set_observation(game, 0)
    assert before.shape == (INFO_SET_SIZE,)
    # Swapping the opponent's hidden cards (same count) changes nothing.
    theirs = game.state.players[1]
    theirs.hand = [make_card(f"X-{i:03}") for i in range(len(theirs.hand))]
    theirs.deck = [make_card(f"Y-{i:03}") for i in range(len(theirs.deck))]
    assert np.array_equal(before, info_set_observation(game, 0))
    # It is a pure function: repeated calls do not change the game.
    assert np.array_equal(before, info_set_observation(game, 0))


def test_info_set_observation_reads_engine_knowledge_by_mode():
    game = Game([make_deck("A"), make_deck("B")], seed=3)
    game.look_at_hand(0, 1)
    hand = len(game.state.players[1].hand)
    assert _feature(info_set_observation(game, 0, "forget"), "opp_hand_known") == 0
    assert _feature(info_set_observation(game, 0, "persist"), "opp_hand_known") == hand
    assert _feature(info_set_observation(game, 1, "persist"), "opp_hand_known") == 0
    assert _feature(info_set_observation(game, 1, "all"), "opp_hand_known") == len(
        game.state.players[0].hand
    )


def test_went_first_and_is_my_turn_are_separate():
    game = Game([make_deck("A"), make_deck("B")], seed=3, first_player=1)
    assert first_player_of(game) == 1
    obs = info_set_observation(game, 1)
    assert _feature(obs, "went_first") == 1 and _feature(obs, "is_my_turn") == 1
    game.state.players[1].hand = game.state.players[1].hand[:5]
    game.apply(EndTurn())
    obs = info_set_observation(game, 1)
    assert _feature(obs, "went_first") == 1 and _feature(obs, "is_my_turn") == 0
    assert first_player_of(game) == 1


def test_deterministic_selectors_match_engine_defaults():
    selectors = SeededSelectors(5)
    refs = ("a", "b", "c")
    assert selectors.target(None, 0, None, refs) == "a"
    assert selectors.ex_burst(None, 0, None) is True
    assert selectors.optional(None, 0, None) is True
    assert selectors.discard(None, 0, ("x", "y")) == 0
    assert selectors.target(None, 0, None, ()) is None


def test_random_selectors_are_seeded():
    picks = []
    for _ in range(2):
        selectors = SeededSelectors(9, mode="random")
        picks.append(
            [selectors.target(None, 0, None, tuple(range(10))) for _ in range(20)]
            + [selectors.ex_burst(None, 0, None) for _ in range(10)]
        )
    assert picks[0] == picks[1]
    with pytest.raises(ValueError):
        SeededSelectors(1, mode="greedy")


def test_env_wires_selectors_into_game():
    selectors = SeededSelectors(1)
    aec = FFTCGAECEnv([make_deck("A"), make_deck("B")], seed=1, selectors=selectors)
    aec.reset(seed=1)
    assert aec.game.ex_burst_selector == selectors.ex_burst
    assert aec.game.ability_resolver.target_selector == selectors.target
    assert aec.game.optional_selector == selectors.optional
    assert aec.game.discard_selector == selectors.discard


def test_info_set_observation_space(decks):
    aec = FFTCGAECEnv(
        [decks["2016_FFVII"], decks["2016_FFX"]], seed=2, observation="info_set"
    )
    aec.reset(seed=2)
    obs = aec.observe(aec.agent_selection)
    assert obs["observation"].shape == (INFO_SET_SIZE,)
    assert aec.observation_space(aec.agent_selection).contains(obs)


def test_base_mode_exposes_unpaid_actions_and_pays_on_step(decks):
    aec = FFTCGAECEnv(
        [decks["2016_FFVII"], decks["2016_FFX"]], seed=4, action_mode="base"
    )
    aec.reset(seed=4)
    assert aec.legal_actions == aec.game.legal_actions()
    steps = 0
    rng = random.Random(0)
    while not aec.game.over and steps < 3000:
        actions = aec.legal_actions
        assert 0 < len(actions) <= MAX_ACTIONS
        aec.step(rng.randrange(len(actions)))
        steps += 1
    assert aec.game.over


def test_first_player_option():
    aec = FFTCGAECEnv([make_deck("A"), make_deck("B")], seed=1, first_player=1)
    aec.reset(seed=1)
    assert aec.agent_selection == "player_1"
    assert first_player_of(aec.game) == 1


def test_sequential_hand_limit_discard_collapses_combinations():
    aec = FFTCGAECEnv([make_deck("A"), make_deck("B")], seed=1, action_mode="base")
    aec.reset(seed=1)
    hand = aec.game.state.players[0].hand
    hand.extend(aec.game.state.players[0].deck[:12])
    del aec.game.state.players[0].deck[:12]
    end = next(i for i, a in enumerate(aec.legal_actions) if isinstance(a, EndTurn))
    aec.step(end)
    assert aec.game.state.hand_discard_pending
    # 18 cards, 13 to discard: C(18, 13) = 8568 > MAX_ACTIONS combinations.
    assert len(aec.legal_actions) == 18
    assert all(isinstance(a, DiscardOne) for a in aec.legal_actions)
    picked = []
    while aec.game.state.hand_discard_pending:
        action = aec.legal_actions[-1]
        picked.append(hand[action.hand_index])
        aec.step(len(aec.legal_actions) - 1)
    assert len(picked) == 13
    assert aec.game.state.turn == 2
    assert all(card in aec.game.state.players[0].break_zone for card in picked)


def test_payment_mode_keeps_combinatorial_discard_when_disabled():
    aec = FFTCGAECEnv(
        [make_deck("A"), make_deck("B")], seed=1, sequential_discards=False
    )
    aec.reset(seed=1)
    aec.game.state.players[0].hand.append(aec.game.state.players[0].deck.pop())
    end = next(i for i, a in enumerate(aec.legal_actions) if isinstance(a, EndTurn))
    aec.step(end)
    assert all(isinstance(a, DiscardToHandLimit) for a in aec.legal_actions)


def test_random_policy_matches_random_agent_choice_rule(decks):
    game_decks = {"a": decks["2016_FFVII"], "b": decks["2016_FFX"]}
    result = play_game(game_decks, ("a", "b"), [RandomPolicy(1), RandomPolicy(2)], 3)
    again = play_game(game_decks, ("a", "b"), [RandomPolicy(1), RandomPolicy(2)], 3)
    assert result == again
    assert result.winner in (0, 1, None)


def test_action_features_are_finite_and_sized(decks):
    aec = FFTCGAECEnv(
        [decks["2016_FFVII"], decks["2016_FFX"]], seed=4, action_mode="base"
    )
    aec.reset(seed=4)
    for action in aec.legal_actions:
        phi = action_features(aec.game, 0, action)
        assert phi.shape == (FEATURE_SIZE,) and np.all(np.isfinite(phi))


def test_linear_q_learns_and_logs(decks, tmp_path):
    learner = LinearQAgent(seed=0)
    logger = TrajectoryLogger(tmp_path, games_per_file=1)
    game_decks = {"a": decks["2016_FFVII"], "b": decks["2016_FFX"]}
    for seed in range(2):
        play_game(
            game_decks,
            ("a", "b"),
            [learner, RandomPolicy(seed)],
            seed,
            logger=logger,
            game_id=f"g{seed}",
        )
    logger.close()
    assert np.any(learner.w != 0) and np.all(np.isfinite(learner.w))
    assert len(logger.paths) == 2  # rotated every game
    entries = read_entries(logger.paths[0], 10)
    assert len(entries) == 10
    assert set(entries[0]) == set(DECISION_FIELDS)
    games = [e for e in read_entries(logger.paths[0]) if e["kind"] == "game"]
    assert len(games) == 1 and games[0]["game_length"] > 0

    path = tmp_path / "w.json"
    learner.save(path)
    assert np.array_equal(LinearQAgent.load(path).w, learner.w)


def test_evaluate_reports_seat_split(decks):
    report = evaluate(LinearQAgent(seed=0), decks, 1, opponent_seeds=(0, 1))
    summary = report.summary()
    assert summary["games"] == 4
    assert set(summary["seat_split"]) == {"first", "second"}
    assert set(summary["by_opponent_seed"]) == {"0", "1"}


def test_wilson_interval():
    rate, low, high = wilson(768, 1000)
    assert rate == 0.768 and 0.74 < low < 0.742 and 0.792 < high < 0.794
    assert wilson(0, 0) == (0.0, 0.0, 1.0)


def test_random_opus1_deck_is_legal():
    database = load_card_database()
    elements, deck = random_opus1_deck(random.Random(3), database)
    assert len(deck) == DECK_SIZE
    assert all(card.code.startswith("1-") for card in deck)
    assert all(set(card.elements) <= set(elements) for card in deck)
    counts = {}
    for card in deck:
        counts[card.code] = counts.get(card.code, 0) + 1
    assert max(counts.values()) <= MAX_COPIES


@pytest.mark.parametrize(
    "element", ["Fire", "Ice", "Wind", "Earth", "Lightning", "Water"]
)
def test_random_mono_deck_is_starter_shaped(element):
    database = load_card_database()
    rng = random.Random(7)
    for _ in range(5):
        got, deck = random_mono_deck(rng, element, database)
        assert got == element and len(deck) == DECK_SIZE
        assert all(card.code.startswith("1-") for card in deck)
        assert all(tuple(card.elements) == (element,) for card in deck)
        types = Counter(card.card_type for card in deck)
        assert 18 <= types["Backup"] <= 20
        assert 4 <= types["Summon"] <= 7
        assert max(Counter(card.code for card in deck).values()) <= MAX_COPIES


def test_random_agent_payment_is_delegated_in_base_mode(decks):
    aec = FFTCGAECEnv(
        [decks["2016_FFVII"], decks["2016_FFX"]],
        seed=4,
        action_mode="base",
        payment_agent=RandomAgent(0),
    )
    aec.reset(seed=4)
    assert isinstance(aec.payment_agent, RandomAgent)


@pytest.mark.parametrize("condition", ["same_FFX", "random_mono"])
def test_extended_job_reports_trend_blocks(condition):
    from crystalvision.simulation.learning.extended import job

    res = job(condition, 1, 4, 2, 1, 4, (0,), None)
    assert [b["games"] for b in res["train_blocks"]] == ["1-2", "3-4"]
    assert [c["after_games"] for c in res["checkpoints"]] == [0, 2, 4]
    assert len(res["control_blocks"]) == 2
    assert res["final_eval"]["games"] == 4
    assert set(res["final_eval"]["seat_split"]) == {"first", "second"}
    fe = res["final_eval"]
    assert fe["draws"] + fe["wins"] <= fe["games"] and fe["truncated"] == 0
    assert 0 < fe["mean_steps"] <= fe["max_steps"] and fe["mean_turns"] > 0
    assert res["train_mean_steps"] > 0


def test_extended_overflow_aborts_only_that_game(monkeypatch):
    from crystalvision.simulation.learning import extended

    def boom(*_args, **_kwargs):
        raise extended.ActionOverflow({"error": "too many", "action_types": {}})

    monkeypatch.setattr(extended, "_play_game", boom)
    extended.OVERFLOWS.clear()
    learner = extended.LinearQAgent(seed=1)
    results = extended.run_schedule(learner, "same_FFX", 2, 1, 0)
    assert all(r["aborted"] for r in results)
    assert len(extended.OVERFLOWS) == 2
    assert extended.blocks(results, 2)[0]["completed"] == 0


def test_same_seed_replays_identically_after_other_games(decks, tmp_path):
    """No state carries across games in one process: the same seed and
    weights give the same game before and after unrelated games."""
    weights = np.linspace(-0.5, 0.5, FEATURE_SIZE)
    game_decks = {"a": decks["2016_FFXIII"], "b": decks["2016_FFX"]}

    def replay(name):
        # Fresh agent: its tie-break RNG is per agent, not per game.
        learner = LinearQAgent(seed=3, weights=weights)
        learner.training = False
        logger = TrajectoryLogger(tmp_path / name, games_per_file=10)
        result = play_game(
            game_decks, ("a", "b"), [learner, RandomPolicy(5)], 11, logger=logger
        )
        logger.close()
        steps = [
            (e["action"], e["action_index"])
            for e in read_entries(logger.paths[0])
            if e["kind"] == "decision"
        ]
        return result, steps

    first = replay("first")
    for seed in range(4):
        play_game(
            {"a": decks["2016_FFVII"], "b": decks["2016_FFXIII"]},
            ("a", "b"),
            [RandomPolicy(seed), RandomPolicy(seed + 1)],
            seed,
        )
    assert replay("again") == first
    assert first[1]


def _averaged_learner():
    learner = LinearQAgent(seed=0, weight_average=True, avg_beta=0.1)
    learner.w = np.linspace(-0.5, 0.5, FEATURE_SIZE)
    learner.w_avg = np.linspace(0.25, -0.25, FEATURE_SIZE)
    return learner


def test_save_load_roundtrips_raw_and_averaged_weights(tmp_path):
    learner = _averaged_learner()
    path = tmp_path / "w.json"
    learner.save(path)
    data = json.loads(path.read_text())
    assert data["features"] == list(FEATURE_NAMES)
    assert set(data["weights"]) == set(data["weights_avg"]) == set(FEATURE_NAMES)
    assert data["weight_average"] is True and data["avg_beta"] == 0.1

    loaded = LinearQAgent.load(path)
    assert loaded.weight_average and loaded.avg_beta == 0.1
    assert np.array_equal(loaded.w, learner.w)
    assert np.array_equal(loaded.w_avg, learner.w_avg)
    assert not np.array_equal(loaded.w, loaded.w_avg)


def test_loaded_averaged_checkpoint_scores_with_saved_average(tmp_path):
    """Evaluation reads w_avg, so a reload must score with the saved EMA."""
    learner = _averaged_learner()
    path = tmp_path / "w.json"
    learner.save(path)
    loaded = LinearQAgent.load(path)
    loaded.training = False
    phi = np.linspace(-1.0, 1.0, FEATURE_SIZE)
    assert loaded.w_avg @ phi == pytest.approx(learner.w_avg @ phi)
    assert loaded.w_avg @ phi != pytest.approx(loaded.w @ phi)


def test_weights_avg_is_null_without_weight_average(tmp_path):
    learner = LinearQAgent(seed=0)
    assert learner.weights_avg_dict() is None
    path = tmp_path / "w.json"
    learner.save(path)
    data = json.loads(path.read_text())
    assert "weights_avg" in data and data["weights_avg"] is None
    assert LinearQAgent.load(path).w_avg is None


def test_load_old_checkpoint_without_weights_avg(tmp_path):
    learner = _averaged_learner()
    path = tmp_path / "w.json"
    learner.save(path)
    data = json.loads(path.read_text())
    del data["weights_avg"]
    path.write_text(json.dumps(data))
    loaded = LinearQAgent.load(path)
    assert loaded.weight_average
    assert np.array_equal(loaded.w, learner.w)
    assert np.array_equal(loaded.w_avg, learner.w)  # old behaviour


def test_load_kwarg_can_override_weight_average(tmp_path):
    learner = _averaged_learner()
    path = tmp_path / "w.json"
    learner.save(path)
    assert LinearQAgent.load(path, weight_average=False).w_avg is None
    # Saved without averaging, caller turns it on: EMA starts at raw w.
    plain = LinearQAgent(seed=0)
    plain.w = np.linspace(-0.5, 0.5, FEATURE_SIZE)
    plain.save(path)
    on = LinearQAgent.load(path, weight_average=True)
    assert np.array_equal(on.w_avg, plain.w)


def test_extended_job_reports_weights_avg():
    from crystalvision.simulation.learning.extended import job

    plain = job("same_FFX", 1, 2, 2, 1, 2, (0,), None)
    assert plain["weights_avg"] is None
    assert set(plain["weights"]) == set(FEATURE_NAMES)

    res = job("same_FFX", 1, 2, 2, 1, 2, (0,), None, weight_average=True, avg_beta=0.5)
    assert set(res["weights"]) == set(res["weights_avg"]) == set(FEATURE_NAMES)
    assert all(np.isfinite(v) for v in res["weights_avg"].values())
    assert res["weights_avg"] != res["weights"]


def test_extended_checkpoint_remedies_leave_the_training_run_unchanged():
    from crystalvision.simulation.learning.extended import job

    args = ("same_FFX", 1, 4, 2, 1, 4, (0,), None)
    kwargs = {"weight_average": True, "avg_beta": 0.5}
    plain = job(*args, **kwargs, checkpoint_select=False)
    res = job(*args, **kwargs, checkpoint_select=True, checkpoint_ema=0.25)
    assert "checkpoint_select" not in plain and "checkpoint_ema" not in plain
    remedy_keys = {"checkpoint_select", "checkpoint_ema", "remedy_aborted_games"}
    remedy_keys |= {"remedy_seconds", "seconds"}
    assert {k: v for k, v in res.items() if k not in remedy_keys} == {
        k: v for k, v in plain.items() if k != "seconds"
    }

    cps = res["checkpoints"]
    assert all(set(c["eval_weights"]) == set(FEATURE_NAMES) for c in cps)
    assert not any(cps[0]["eval_weights"].values())
    assert cps[-1]["eval_weights"] == res["weights_avg"]

    sel = res["checkpoint_select"]
    best = max(cps[1:], key=lambda c: (c["win_rate"], c["after_games"]))
    assert sel["after_games"] == best["after_games"]
    assert sel["selection_win_rate"] == best["win_rate"]
    assert sel["weights"] == best["eval_weights"]
    assert sel["final_eval"]["games"] == 4

    ema = res["checkpoint_ema"]
    assert [c["after_games"] for c in ema["checkpoints"]] == [2, 4]
    w1, w2 = (np.array([c["eval_weights"][n] for n in FEATURE_NAMES]) for c in cps[1:])
    expected = 0.75 * w1 + 0.25 * w2
    assert np.allclose([ema["weights"][n] for n in FEATURE_NAMES], expected)
    assert ema["final_eval"]["games"] == 4


def test_committed_w_avg_checkpoint_loads_both_weight_sets():
    """The committed phase0_linear_q_w_avg.json restores w and the evaluated EMA."""
    from pathlib import Path

    import crystalvision.simulation.learning as learning

    weights_dir = Path(learning.__file__).parent / "weights"
    path = weights_dir / "phase0_linear_q_w_avg.json"
    data = json.loads(path.read_text())
    assert tuple(data["features"]) == FEATURE_NAMES
    assert data["weight_average"] is True and data["alpha_decay"] is None
    assert data["avg_beta"] == 0.001
    assert {"source", "condition", "seed", "commit", "final_eval"} <= set(data)
    agent = LinearQAgent.load(path)
    assert agent.weight_average
    assert np.array_equal(agent.w, [data["weights"][n] for n in FEATURE_NAMES])
    assert np.array_equal(agent.w_avg, [data["weights_avg"][n] for n in FEATURE_NAMES])
    assert not np.array_equal(agent.w, agent.w_avg)
    # The original raw-only checkpoint still loads, with no EMA of its own.
    old = LinearQAgent.load(weights_dir / "phase0_linear_q.json")
    assert old.w_avg is None and not old.weight_average


def test_epsilon_schedule_is_linear_then_flat():
    agent = LinearQAgent(seed=0, epsilon=0.1, epsilon_final=0.02, epsilon_decay_games=4)
    seen = []
    for games in range(6):
        agent.update_count = games
        seen.append(agent.current_epsilon())
    assert seen == pytest.approx([0.1, 0.08, 0.06, 0.04, 0.02, 0.02])
    # No schedule: always the fixed epsilon.
    plain = LinearQAgent(seed=0, epsilon=0.1)
    plain.update_count = 1000
    assert plain.current_epsilon() == 0.1


def test_epsilon_schedule_off_keeps_the_original_learner(decks):
    """Default arguments replay the pre-schedule learner bit for bit."""
    game_decks = {"a": decks["2016_FFX"], "b": decks["2016_FFVII"]}

    def run(**kwargs):
        learner = LinearQAgent(seed=7, weight_average=True, **kwargs)
        for g in range(3):
            play_game(game_decks, ("a", "b"), [learner, RandomPolicy(g)], g)
        return learner.w.copy(), learner.rng.getstate()

    w0, rng0 = run()
    w1, rng1 = run(epsilon_final=None, epsilon_decay_games=0)
    assert np.array_equal(w0, w1) and rng0 == rng1
    w2, _ = run(epsilon_final=0.0, epsilon_decay_games=1)
    assert not np.array_equal(w0, w2)


def test_save_load_roundtrips_epsilon_schedule(tmp_path):
    agent = LinearQAgent(seed=0, epsilon_final=0.02, epsilon_decay_games=400)
    path = tmp_path / "w.json"
    agent.save(path)
    loaded = LinearQAgent.load(path)
    assert (loaded.epsilon_final, loaded.epsilon_decay_games) == (0.02, 400)
    data = json.loads(path.read_text())
    del data["epsilon_final"], data["epsilon_decay_games"]
    path.write_text(json.dumps(data))
    old = LinearQAgent.load(path)
    assert old.epsilon_final is None and old.current_epsilon() == old.epsilon


def test_extended_job_selects_by_default_and_records_learner():
    from crystalvision.simulation.learning.extended import job

    res = job("same_FFX", 1, 4, 2, 1, 4, (0,), None, weight_average=True, alpha=0.01)
    assert "checkpoint_select" in res and "checkpoint_ema" not in res
    assert res["learner"]["alpha"] == 0.01 and res["learner"]["epsilon"] == 0.1
    assert {"commit", "dirty", "pythonhashseed"} <= set(res["provenance"])
    cps = res["checkpoints"]
    assert cps[-1]["weights"] == res["weights"]
    assert cps[-1]["eval_weights"] == res["weights_avg"]
    sel = res["checkpoint_select"]
    k = sel["checkpoint_index"]
    assert sel["after_games"] == cps[k]["after_games"]
    assert sel["raw_weights"] == cps[k]["weights"]
    assert sel["weights"] == cps[k]["eval_weights"]


def test_checkpoint_select_file_replays_both_scores(tmp_path):
    """The saved selected checkpoint reproduces its checkpoint score and its
    held-out score exactly, tie-breaks included."""
    from crystalvision.simulation.learning.extended import (
        job,
        replay_checkpoint_select,
        save_checkpoint_select,
    )

    res = job("starter_mix", 2, 4, 2, 4, 8, (0, 1), None, weight_average=True)
    path = tmp_path / "select.json"
    data = save_checkpoint_select(res, path)
    assert data["source"] == "checkpoint_select"
    assert (data["condition"], data["seed"]) == ("starter_mix", 2)
    assert data["checkpoint"]["after_games"] == res["checkpoint_select"]["after_games"]
    loaded = LinearQAgent.load(path)
    assert np.array_equal(loaded.w_avg, [data["weights_avg"][n] for n in FEATURE_NAMES])
    replay = replay_checkpoint_select(path)
    assert replay["match"], replay
    assert replay["holdout"] == res["checkpoint_select"]["final_eval"]


def test_final_eval_rng_state_replays_the_last_policy():
    from crystalvision.simulation.learning import extended

    res = extended.job("same_FFXIII", 3, 4, 2, 1, 8, (0, 1), None, weight_average=True)
    agent = LinearQAgent(seed=None, weight_average=True)
    agent.w = np.array([res["weights"][n] for n in FEATURE_NAMES])
    agent.w_avg = np.array([res["weights_avg"][n] for n in FEATURE_NAMES])
    agent.rng.setstate(extended._rng_state_from_json(res["final_eval_rng_state"]))
    spec = res["eval_spec"]
    replay = extended.greedy_eval(
        agent,
        "same_FFXIII",
        spec["holdout_games_per_order"],
        tuple(spec["holdout_opponent_seeds"]),
        spec["holdout_space"],
    )
    assert replay == res["final_eval"]


def test_extended_cli_defaults_are_the_item46_protocol():
    from crystalvision.simulation.learning.extended import PROTOCOL, build_parser

    args = build_parser().parse_args(["--out", "x"])
    assert args.weight_average is True and args.avg_beta == 0.0001
    assert args.alpha == 0.01 and args.epsilon == 0.1
    assert args.alpha_decay is None and args.epsilon_final is None
    assert args.checkpoint_select is True and args.checkpoint_ema is None
    assert {k: getattr(args, k) for k in PROTOCOL} == PROTOCOL
    # The item 42 learner and the old plain output stay one flag away.
    old = build_parser().parse_args(
        ["--out", "x", "--alpha", "0.05", "--avg_beta", "0.001"]
        + ["--no-checkpoint_select", "--no-weight_average"]
    )
    assert (old.alpha, old.avg_beta) == (0.05, 0.001)
    assert not old.checkpoint_select and not old.weight_average


def test_load_restores_saved_alpha_gamma_epsilon(tmp_path):
    agent = LinearQAgent(seed=0, alpha=0.01, gamma=0.99, epsilon=0.2)
    path = tmp_path / "w.json"
    agent.save(path)
    loaded = LinearQAgent.load(path)
    assert (loaded.alpha, loaded.gamma, loaded.epsilon) == (0.01, 0.99, 0.2)
    assert LinearQAgent.load(path, alpha=0.05).alpha == 0.05


def test_committed_protocol_checkpoint_is_the_selected_policy():
    """phase0_linear_q_select.json: the item 46 protocol's delivered policy."""
    from pathlib import Path

    import crystalvision.simulation.learning as learning

    path = Path(learning.__file__).parent / "weights" / "phase0_linear_q_select.json"
    data = json.loads(path.read_text())
    assert data["source"] == "checkpoint_select"
    assert (data["condition"], data["seed"]) == ("starter_mix", 2)
    assert (data["alpha"], data["avg_beta"], data["weight_average"]) == (
        0.01,
        0.0001,
        True,
    )
    assert data["alpha_decay"] is None and data["epsilon"] == 0.1
    cp = data["checkpoint"]
    assert {"index", "after_games", "selection_win_rate", "selection_rng_state"} <= set(
        cp
    )
    assert len(cp["selection_rng_state"][1]) == 625
    assert data["final_eval"]["ci95"][0] > 0.768
    agent = LinearQAgent.load(path)
    assert agent.alpha == 0.01 and agent.avg_beta == 0.0001 and agent.weight_average
    assert np.array_equal(agent.w_avg, [data["weights_avg"][n] for n in FEATURE_NAMES])
    assert not np.array_equal(agent.w, agent.w_avg)
