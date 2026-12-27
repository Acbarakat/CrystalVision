"""Separate ISMCTS track: safe game cloning, determinization, search, runner."""

import copy
import json
import random
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("pettingzoo")
pytest.importorskip("lupa")

from crystalvision.simulation.engine.clone import clone, fingerprint  # noqa: E402
from crystalvision.simulation.engine.scripting import get_registry  # noqa: E402
from crystalvision.simulation.envs.pettingzoo import (  # noqa: E402
    FFTCGAECEnv,
    SeededSelectors,
)
from crystalvision.simulation.learning import extended as ext  # noqa: E402
from crystalvision.simulation.learning import ismcts  # noqa: E402
from crystalvision.simulation.learning import phase1, phase2g, phase_td  # noqa: E402
from crystalvision.simulation.learning import phase_ismcts as pi  # noqa: E402
from crystalvision.simulation.learning.policies import RandomPolicy  # noqa: E402

TEST_SPACE = 41_000_000  # outside every protocol seed space


def _env(condition, seed, first=0):
    decks, pair, _label = ext.game_decks(condition, seed, seed)
    env = FFTCGAECEnv(
        [decks[pair[0]], decks[pair[1]]],
        seed=seed,
        reveal_all={0: "forget", 1: "forget"},
        action_mode="base",
        selectors=SeededSelectors(seed),
        first_player=first,
    )
    env.reset(seed=seed)
    return env, [RandomPolicy(seed * 2 + 1), RandomPolicy(seed * 2 + 2)]


def _run(env, policies, stop_at=None, until=None, limit=5000):
    steps = 0
    while not env.game.over and steps < limit:
        if stop_at is not None and steps == stop_at:
            break
        if until is not None and until(env):
            break
        seat = env.possible_agents.index(env.agent_selection)
        env.step(policies[seat].choose_index(env, seat))
        steps += 1
    return steps


def _signature(env):
    state = env.game.state
    return (state.winner, state.draw, state.turn, tuple(state.log))


def _decision(condition, seed, stop_at, min_actions=2):
    """A live mid-game env whose current decision has ``min_actions``+."""
    env, policies = _env(condition, seed, seed % 2)
    _run(env, policies, stop_at=stop_at)
    _run(env, policies, until=lambda e: len(e.legal_actions) >= min_actions)
    assert not env.game.over
    return env, env.possible_agents.index(env.agent_selection)


def _codes(zone):
    return [card.code for card in zone]


def _public(game):
    return [
        (
            [p.card.code for p in player.forwards],
            [p.card.code for p in player.backups],
            [p.card.code for p in player.monsters],
            _codes(player.break_zone),
            _codes(player.damage_zone),
            _codes(player.removed_from_game),
        )
        for player in game.state.players
    ]


# ----------------------------------------------------------------------
# Cloning
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    ("condition", "seed"),
    [("same_FFVII", 1000), ("starter_mix", 1003), ("random_opus1", 1004)],
)
def test_clone_continues_identically_and_never_touches_the_original(condition, seed):
    reference, ref_policies = _env(condition, seed, seed % 2)
    _run(reference, ref_policies)
    expected = _signature(reference)
    for stop_at in (5, 33):
        env, policies = _env(condition, seed, seed % 2)
        _run(env, policies, stop_at=stop_at)
        before = fingerprint(env.game)
        env2, policies2 = clone((env, policies))
        assert env2.game is not env.game
        for item in env2.game.state.stack:
            assert item.resolve.arguments[0] is env2.game
        _run(env2, policies2)  # the copy first: it must not write into env
        assert fingerprint(env.game) == before
        _run(env, policies)
        assert _signature(env) == expected
        assert _signature(env2) == expected


def test_clone_with_a_pending_stack_object_resolves_against_the_copy():
    for seed in range(1000, 1040):
        env, policies = _env("same_FFVII", seed, seed % 2)
        _run(env, policies, until=lambda e: bool(e.game.state.stack))
        if env.game.over:
            continue
        reference, ref_policies = _env("same_FFVII", seed, seed % 2)
        _run(reference, ref_policies)
        before = fingerprint(env.game)
        env2, policies2 = clone((env, policies))
        _run(env2, policies2)
        assert fingerprint(env.game) == before
        _run(env, policies)
        assert _signature(env) == _signature(env2) == _signature(reference)
        return
    pytest.fail("no game with a non-empty stack in the scanned seeds")


@pytest.mark.python_engine
def test_naive_deepcopy_keeps_closures_bound_to_the_original_game():
    env, policies = _env("same_FFVII", 1000, 0)
    _run(env, policies, stop_at=20)
    game = env.game
    game.optional_selector = lambda *_args: game.over
    # The documented hazard: the copy's selector reads the original.
    naive = copy.deepcopy(game)
    assert naive.optional_selector.__closure__[0].cell_contents is game
    safe = clone(game)
    assert safe.optional_selector.__closure__[0].cell_contents is safe


def test_clone_rebinds_python_upvalues_of_lua_closures():
    runtime = get_registry()._runtime
    make = runtime.eval("function(obj) return function() return obj end end")
    plain = runtime.eval("function() return 1 end")
    table = runtime.eval("{1, 2}")
    holder = {"obj": SimpleNamespace(value=1), "fn": None}
    holder["fn"] = make(holder["obj"])
    copied = clone({"holder": holder, "plain": plain, "table": table})
    assert copied["holder"]["obj"] is not holder["obj"]
    assert copied["holder"]["fn"]() is copied["holder"]["obj"]
    assert holder["fn"]() is holder["obj"]
    assert copied["plain"] is plain  # no Python upvalue: shared
    assert copied["table"] is table  # Lua tables are shared


def test_fingerprint_is_stable_and_sees_hidden_order():
    env, policies = _env("same_FFX", 1002, 0)
    _run(env, policies, stop_at=12)
    first = fingerprint(env.game)
    assert fingerprint(env.game) == first
    deck = env.game.state.players[0].deck
    deck[:] = list(reversed(list(deck)))
    assert fingerprint(env.game) != first


# ----------------------------------------------------------------------
# Determinization
# ----------------------------------------------------------------------
def test_determinize_forget_keeps_everything_visible_and_resamples_hidden():
    env, seat = _decision("starter_mix", 2001, 30)
    sim = clone(env)
    me, them = sim.game.state.players[seat], sim.game.state.players[1 - seat]
    public = _public(sim.game)
    hand = list(me.hand)
    my_deck = Counter(_codes(me.deck))
    hidden = Counter(_codes(them.hand) + _codes(them.deck))
    sizes = (len(me.deck), len(them.hand), len(them.deck))
    kept = ismcts.determinize(sim.game, seat, random.Random(5), "forget")
    assert kept == 0
    assert _public(sim.game) == public
    assert list(me.hand) == hand  # same card objects, same order
    assert Counter(_codes(me.deck)) == my_deck
    assert Counter(_codes(them.hand) + _codes(them.deck)) == hidden
    assert (len(me.deck), len(them.hand), len(them.deck)) == sizes


def test_determinize_persist_keeps_legally_seen_cards_in_place():
    env, seat = _decision("same_FFXIII", 2002, 30)
    sim = clone(env)
    them = sim.game.state.players[1 - seat]
    if not len(them.hand):
        pytest.skip("opponent hand is empty at this point")
    seen = them.hand[0]
    them.hand.reveal_to(seat, [seen])
    kept = ismcts.determinize(sim.game, seat, random.Random(9), "persist")
    assert kept == 1
    assert them.hand[0] is seen
    sim2 = clone(env)
    assert ismcts.determinize(sim2.game, seat, random.Random(9), "forget") == 0


def test_determinize_depends_only_on_the_hidden_multiset():
    env, seat = _decision("random_opus1", 2003, 25)
    results = []
    for variant in range(3):
        sim = clone(env)
        me, them = sim.game.state.players[seat], sim.game.state.players[1 - seat]
        if variant:
            shuffle = random.Random(100 + variant)
            pool = list(them.hand) + list(them.deck)
            shuffle.shuffle(pool)
            n = len(them.hand)
            them.hand[:] = pool[:n]
            them.deck[:] = pool[n:]
            deck = list(me.deck)
            shuffle.shuffle(deck)
            me.deck[:] = deck
        ismcts.determinize(sim.game, seat, random.Random(77), "forget")
        results.append((_codes(me.deck), _codes(them.hand), _codes(them.deck)))
    assert results[0] == results[1] == results[2]


def test_determinize_rejects_unknown_reveal_mode():
    env, seat = _decision("same_FFVII", 2004, 10)
    with pytest.raises(ValueError):
        ismcts.determinize(clone(env).game, seat, random.Random(1), "all")


# ----------------------------------------------------------------------
# Search
# ----------------------------------------------------------------------
def test_search_decision_is_invariant_to_the_true_hidden_arrangement():
    """No leak: permuting what the searcher cannot see changes nothing."""
    env, seat = _decision("starter_mix", 2005, 40)
    outcomes = []
    for variant in range(3):
        sim = clone(env)
        if variant:
            me, them = sim.game.state.players[seat], sim.game.state.players[1 - seat]
            shuffle = random.Random(200 + variant)
            pool = list(them.hand) + list(them.deck)
            shuffle.shuffle(pool)
            n = len(them.hand)
            them.hand[:] = pool[:n]
            them.deck[:] = pool[n:]
            deck = list(me.deck)
            shuffle.shuffle(deck)
            me.deck[:] = deck
        policy = ismcts.ISMCTSPolicy(iterations=12, seed=77)
        index = policy.choose_index(sim, seat)
        outcomes.append((index, policy.last_root, policy.stats["sim_steps"]))
    assert outcomes[0] == outcomes[1] == outcomes[2]


def test_search_is_reproducible_legal_verified_and_leaves_the_game_alone():
    env, seat = _decision("same_FFVII", 2006, 35)
    before = fingerprint(env.game)
    picks = []
    for _ in range(2):
        policy = ismcts.ISMCTSPolicy(iterations=10, seed=3, verify=True)
        index = policy.choose_index(env, seat)
        assert 0 <= index < len(env.legal_actions)
        assert policy.stats["verified_searches"] == policy.stats["searches"] == 1
        assert policy.stats["contamination"] == 0
        assert policy.stats["known_opponent_cards_kept"] == 0
        assert policy.stats["iterations"] == 10
        assert sum(v for v, _ in policy.last_root.values()) == 10
        picks.append((index, policy.last_root))
    assert picks[0] == picks[1]
    assert fingerprint(env.game) == before


def _play_codes(env):
    seat = env.possible_agents.index(env.agent_selection)
    hand = env.game.state.players[seat].hand
    return [
        hand[a.hand_index].code
        for a in env.legal_actions
        if type(a).__name__ == "PlayCard"
    ]


def test_action_keys_share_nodes_for_copies_of_one_card():
    env, policies = _env("same_FFX", 2000, 0)
    _run(env, policies, until=lambda e: len(set(_play_codes(e))) < len(_play_codes(e)))
    assert not env.game.over
    seat = env.possible_agents.index(env.agent_selection)
    actions = env.legal_actions
    numbers = ismcts.key_numbers(env)
    assert [ismcts.KEYS[n] for n in numbers] == [
        ismcts.action_key(env, action) for action in actions
    ]
    keys = {ismcts.KEYS[n]: i for n, i in ismcts._first_indices(numbers).items()}
    codes = _play_codes(env)
    assert len(set(codes)) < len(codes)  # two copies of one card in Hand
    assert len(keys) < len(actions)
    assert {k for k in keys if len(k) == 3} == {(seat, "PlayCard", c) for c in codes}
    for key, index in keys.items():
        assert ismcts.action_key(env, actions[index]) == key
        assert index == min(
            i for i, a in enumerate(actions) if ismcts.action_key(env, a) == key
        )


def test_single_action_shortcut_never_trains_and_needs_a_headless_env():
    stub = SimpleNamespace(
        render_mode=None,
        count_actions=lambda: 1,
        look_at_actions=lambda: ["only"],
        possible_agents=["player_0", "player_1"],
        agent_selection="player_0",
        game=SimpleNamespace(decision_player=0),
    )
    policy = ismcts.ISMCTSPolicy(iterations=5, seed=1)
    assert policy.choose_index(stub, 0) == 0
    assert policy.stats["single_action"] == 1
    assert policy.stats["searches"] == 0
    assert policy.training is False
    policy.training = False
    with pytest.raises(ValueError):
        policy.training = True
    stub.render_mode = "human"
    with pytest.raises(ValueError):
        policy.choose_index(stub, 0)
    with pytest.raises(ValueError):
        ismcts.ISMCTSPolicy(iterations=0)
    with pytest.raises(ValueError):
        ismcts.ISMCTSPolicy(reveal_mode="all")


@pytest.fixture(scope="module")
def snapshot_w():
    return phase2g.load_snapshot(pi.DEFAULT_SNAPSHOT)[0]


def _settings(**over):
    settings = {
        "iterations": 3,
        "exploration": pi.PROTOCOL["exploration"],
        "rollout": "random",
        "max_sim_steps": pi.PROTOCOL["max_sim_steps"],
        "reveal": "forget",
        "verify": True,
    }
    settings.update(over)
    return settings


def test_full_tiny_game_vs_the_committed_snapshot(snapshot_w):
    task = {
        "condition": "random_opus1",
        "seed": 901,
        "opponent": "snapshot",
        "opp": 0,
        "order": "second",
        "g": 0,
        "game_seed": TEST_SPACE,
    }
    record = pi.play_ismcts_game(task, snapshot_w, _settings())
    assert record["seat"] == 1
    assert not record["aborted"] and record["crash"] is None
    assert record["steps"] > 0 and isinstance(record["won"], bool)
    search = record["search"]
    assert search["searches"] > 0
    assert search["verified_searches"] == search["searches"]
    assert search["contamination"] == search["known_opponent_cards_kept"] == 0
    assert search["decisions"] == search["searches"] + search["single_action"]
    assert sum(record["card_log"]["PlayCard"].values()) >= 0
    assert pi.play_ismcts_game(task, snapshot_w, _settings())["won"] == record["won"]


# ----------------------------------------------------------------------
# Runner
# ----------------------------------------------------------------------
def test_cli_defaults_are_the_registered_ismcts_protocol():
    args = pi.build_parser().parse_args(["--out", "x"])
    assert args.iterations == 50 and ismcts.ITERATIONS == 50
    assert args.exploration == 0.7 and args.max_sim_steps == 5000
    assert args.reveal == "forget" and args.verify is True
    assert args.seeds == [22, 23, 24]
    assert args.conditions == list(phase1.CONDITIONS)
    assert args.opponent_seeds == 5
    assert args.snapshot_games_per_order == 50
    assert args.random_games_per_order == 5
    assert args.baseline_games == 500 and args.baseline_check_games == 50
    assert args.stages == list(pi.STAGES)
    assert pi.PRIMARY_BASELINE == ("td_lambda", "random", "cards")
    assert len(pi.BASELINE_CELLS) == 12
    assert set(pi.FROZEN_POLICIES) == {"init", "snapshot_mirror", "random_policy"}
    with pytest.raises(SystemExit):
        pi.build_parser().parse_args(["--out", "x", "--reveal", "persist"])


def test_baselines_are_the_registered_td_track_cells():
    args = pi.build_parser().parse_args(["--out", "/tmp/x"])
    td_args = phase_td.build_parser().parse_args(pi.baseline_argv(args))
    assert td_args.games == 500 and td_args.block == 50
    assert td_args.check_games == 50 and td_args.eval_games == 500
    assert td_args.opponent_seeds == 5 and td_args.seeds == [22, 23, 24]
    assert td_args.arms == ["cards", "base21"]
    assert td_args.algorithms == ["mc", "td_lambda"]
    assert td_args.train_opponents == ["random", "snapshot", "mixed"]
    assert td_args.reveal == "forget" and td_args.checkpoint_select is True
    for name in ("alpha", "gamma", "epsilon", "avg_beta"):
        assert getattr(td_args, name) == phase_td.PROTOCOL[name]
    assert td_args.resume is True
    assert not hasattr(td_args, "checkpoint_ema")
    assert not hasattr(td_args, "alpha_decay")


def test_unregistered_settings_are_rejected():
    with pytest.raises(ValueError):
        pi.check_settings(_settings(reveal="persist"))
    with pytest.raises(ValueError):
        pi.check_settings(_settings(rollout="greedy"))
    with pytest.raises(ValueError):
        pi.check_settings(_settings(checkpoint_ema=0.1))
    with pytest.raises(ValueError):
        pi.check_settings(_settings(alpha_decay=0.5))
    pi.check_settings(_settings())


def test_schedule_is_the_held_out_greedy_eval_schedule():
    tasks = pi.game_schedule("same_FFX", 22, "snapshot", 5, 50)
    assert len(tasks) == 500
    assert tasks[0]["game_seed"] == pi.FINAL_SPACE
    assert tasks[50]["order"] == "second" and tasks[50]["g"] == 0
    assert tasks[100]["game_seed"] == pi.FINAL_SPACE + 1_000_003
    assert len({pi.task_key(t) for t in tasks}) == 500
    args = pi.build_parser().parse_args(["--out", "x"])
    every = pi.ismcts_tasks(args)
    assert len(every) == 15 * (500 + 50)
    assert len({(t["condition"], t["seed"], *pi.task_key(t)) for t in every}) == len(
        every
    )
    assert pi.search_seed(22, pi.FINAL_SPACE, 0) != pi.search_seed(
        23, pi.FINAL_SPACE, 0
    )


def test_records_resume_after_a_cut_write(tmp_path):
    path = tmp_path / "x.games.jsonl"
    pi._append(path, {"a": 1})
    with path.open("a") as handle:
        handle.write('{"a": 2, "cut')
    pi._append(path, {"a": 3})
    assert pi.load_records(path) == [{"a": 1}, {"a": 3}]


def test_gate_and_replay_evidence_rules():
    good = {"paired_ci95": [0.01, 0.2], "pooled_diff": 0.1}
    good["conditions_a_ahead_2_of_3"] = 3
    assert pi.gate(good, True, True)["pass"]
    assert not pi.gate(good, False, True)["pass"]
    assert not pi.gate(good, True, False)["pass"]
    assert not pi.gate({**good, "paired_ci95": [-0.01, 0.2]}, True, True)["pass"]
    assert not pi.gate({**good, "conditions_a_ahead_2_of_3": 2}, True, True)["pass"]
    assert pi.gate({**good, "conditions_a_ahead_2_of_3": 2}, True, True, 2)["pass"]
    one = {"pythonhashseed": "0", "all_match": True}
    one.update(ismcts_games=[{}], baseline_selections=[{}])
    two = {**one, "pythonhashseed": "2"}
    assert not pi.replay_evidence([one])["pass"]
    assert pi.replay_evidence([one, two])["pass"]
    assert not pi.replay_evidence([one, {**two, "all_match": False}])["pass"]


def _tiny_baselines(out, init_w, snapshot_w, condition, seed):
    """Real tiny ``phase_td`` jobs for every baseline cell, written as
    ``phase_td.main`` names them."""
    root = out / "baselines"
    root.mkdir(parents=True)
    for algorithm, train_opponent, arm in pi.BASELINE_CELLS:
        args = dict(
            games=2,
            block=2,
            check_games=1,
            eval_games=2,
            opponent_seeds=1,
            seeds=[seed],
            traj_dir=None,
            reveal="forget",
            alpha=0.01,
            gamma=0.995,
            epsilon=0.1,
            avg_beta=0.0001,
            checkpoint_select=True,
            td_lambda=phase_td.algorithm_td_lambda(algorithm),
            out=str(root),
            init_provenance={"vector": "weights_avg"},
            snapshot_provenance={"vector": "weights_avg"},
            commit="test",
            eval_spec={
                "check_games_per_order": 1,
                "check_opponent_seeds": [0],
                "check_space": phase_td.CHECK_SPACE,
                "holdout_games_per_order": 1,
                "holdout_opponent_seeds": [0],
                "holdout_space": phase_td.FINAL_SPACE,
            },
        )
        result = phase_td.job(
            condition, arm, seed, init_w, snapshot_w, train_opponent, algorithm, args
        )
        name = f"{condition}-{arm}-{train_opponent}-{algorithm}-seed{seed}.json"
        (root / name).write_text(json.dumps(result, default=phase1._json_default))


def test_tiny_runner_end_to_end(tmp_path, monkeypatch, snapshot_w):
    monkeypatch.setattr(pi, "FINAL_SPACE", TEST_SPACE)
    monkeypatch.setattr(phase_td, "FINAL_SPACE", TEST_SPACE)
    init_w = phase1.load_phase0_init(pi.DEFAULT_INIT)[0].tolist()
    _tiny_baselines(tmp_path, init_w, snapshot_w.tolist(), "same_FFVII", 901)
    argv = [
        "--out",
        str(tmp_path),
        "--seeds",
        "901",
        "--conditions",
        "same_FFVII",
        "--opponent-seeds",
        "1",
        "--snapshot-games-per-order",
        "1",
        "--random-games-per-order",
        "1",
        "--iterations",
        "2",
        "--workers",
        "0",
    ]
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    assert pi.main([*argv, "--stages", "frozen", "ismcts", "replay"]) == 0
    records = pi.load_records(pi.games_path(tmp_path, "same_FFVII", 901))
    assert len(records) == 4
    assert {r["game_seed"] for r in records} == {TEST_SPACE}
    # A second ISMCTS stage resumes: nothing left to play.
    assert pi.main([*argv, "--stages", "ismcts"]) == 0
    assert len(pi.load_records(pi.games_path(tmp_path, "same_FFVII", 901))) == 4
    monkeypatch.setenv("PYTHONHASHSEED", "2")
    assert pi.main([*argv, "--stages", "replay", "analyze"]) == 0
    analysis = json.loads((tmp_path / "analysis.json").read_text())
    assert analysis["replay"]["pass"] is True
    assert analysis["replay"]["baseline_selections_checked"] == 24
    safety = analysis["safety"]
    assert safety["ismcts_games"] == safety["ismcts_games_expected"] == 4
    assert safety["baseline_jobs"] == safety["baseline_jobs_expected"] == 12
    assert safety["contamination"] == safety["known_opponent_cards_kept"] == 0
    assert safety["verified_searches"] == safety["searches"]
    primary = analysis["primary"]
    assert primary["comparison"] == "ismcts - td_lambda_random_cards"
    assert primary["pairs"] == 1 and primary["a_games"] == 2
    assert set(primary["gate"]) >= {"safety", "evidence", "pass"}
    secondary = analysis["secondary"]
    assert "ismcts - oracle_best_learner" in secondary["paired_vs_snapshot"]
    assert "ismcts - init" in secondary["paired_vs_snapshot"]
    assert "ismcts - random_policy" in secondary["paired_vs_snapshot"]
    assert secondary["mirror_conditions_primary"]["gate"]["min_conditions"] == 2
    assert set(secondary["frozen_controls"]) == set(pi.FROZEN_POLICIES)
    assert len(secondary["paired_vs_random_subset"]) == 12
    assert analysis["per_match_vs_snapshot"]["ismcts"]
    job = json.loads((tmp_path / "ismcts" / "same_FFVII-seed901.json").read_text())
    assert job["final_eval_vs_snapshot"]["games"] == 2
    assert job["final_eval_vs_random_subset"]["games"] == 2
    assert job["information_model"] == pi.INFORMATION_MODEL
    assert np.isfinite(analysis["throughput"]["seconds_per_search"])
