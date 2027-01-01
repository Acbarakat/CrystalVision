"""ISMCTS v2 (issue #121): informed and truncated rollouts, the leaf
evaluator, the protocol runner and the ladder rows."""

import hashlib
import json
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pettingzoo")
pytest.importorskip("lupa")

from crystalvision.simulation.engine.clone import clone, fingerprint  # noqa: E402
from crystalvision.simulation.envs.pettingzoo import (  # noqa: E402
    FFTCGAECEnv,
    SeededSelectors,
)
from crystalvision.simulation.learning import extended as ext  # noqa: E402
from crystalvision.simulation.learning import ismcts  # noqa: E402
from crystalvision.simulation.learning import ismcts_v2 as v2  # noqa: E402
from crystalvision.simulation.learning import ladder  # noqa: E402
from crystalvision.simulation.learning import leaf_value as lv  # noqa: E402
from crystalvision.simulation.learning import phase2g  # noqa: E402
from crystalvision.simulation.learning import phase_ismcts as pi  # noqa: E402
from crystalvision.simulation.learning import phase_ismcts_v2 as pv2  # noqa: E402
from crystalvision.simulation.learning.phase1_features import (  # noqa: E402
    Phase1Featurizer,
)
from crystalvision.simulation.learning.policies import RandomPolicy  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
TEST_SPACE = 43_500_000  # outside every protocol seed space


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


def _decision(condition, seed, stop_at, min_actions=2):
    env, policies = _env(condition, seed, seed % 2)
    _run(env, policies, stop_at=stop_at)
    _run(env, policies, until=lambda e: len(e.legal_actions) >= min_actions)
    assert not env.game.over
    return env, env.possible_agents.index(env.agent_selection)


@pytest.fixture(scope="module")
def snapshot_w():
    return phase2g.load_snapshot(pv2.DEFAULT_SNAPSHOT)[0]


@pytest.fixture(scope="module")
def evaluator():
    return v2.load_leaf_evaluator(sha256=pv2.LEAF_SHA256)


# ----------------------------------------------------------------------
# The #94 search path is unchanged
# ----------------------------------------------------------------------
# Searches recorded with the ismcts.py of f987977 (before #121) at 40
# iterations, seed 11, verify on: (chosen index, iterations, simulated steps,
# root (visits, reward) in key-repr order).
GOLDEN = {
    "same_FFVII|2006|35|default": (1, 40, 3067, [(4, 1.0), (36, 31.0)]),
    "same_FFVII|2006|35|heuristic": (1, 40, 2761, [(19, 17.0), (21, 19.0)]),
    "random_opus1|2011|20|default": (
        0,
        40,
        4139,
        [(14, 6.0), (3, 0.0), (5, 1.0), (5, 1.0), (13, 5.0)],
    ),
    "random_opus1|2011|20|heuristic": (
        1,
        40,
        4459,
        [(4, 0.0), (13, 5.0), (4, 0.0), (6, 1.0), (13, 5.0)],
    ),
    "starter_mix|2014|50|default": (0, 40, 2303, [(29, 5.0), (11, 0.0)]),
    "starter_mix|2014|50|heuristic": (0, 40, 1864, [(20, 0.0), (20, 0.0)]),
}


def _golden_of(policy, env, seat):
    index = policy.choose_index(env, seat)
    root = [value for _key, value in sorted(policy.last_root.items())]
    return (index, policy.stats["iterations"], policy.stats["sim_steps"], root)


@pytest.mark.parametrize("name", sorted(GOLDEN))
def test_default_search_is_byte_identical_to_the_pre_121_code(name):
    cond, seed, stop, mode = name.split("|")
    env, seat = _decision(cond, int(seed), int(stop))
    kwargs = {"sim_sub_decisions": "heuristic"} if mode == "heuristic" else {}
    plain = ismcts.ISMCTSPolicy(iterations=40, seed=11, verify=True, **kwargs)
    assert _golden_of(plain, env, seat) == GOLDEN[name]
    # The v2 policy at the default rollout is the same search.
    same = v2.ISMCTSv2Policy(iterations=40, seed=11, verify=True, **kwargs)
    assert _golden_of(same, env, seat) == GOLDEN[name]
    assert same.stats["leaf_evaluations"] == 0


@pytest.mark.parametrize("name", sorted(GOLDEN))
def test_reused_simulation_copies_keep_the_search_choosers(name, monkeypatch):
    """The golden searches on a live game in trusted block play, where the search
    reuses its simulation copies. A reused copy gets the live game's block, and
    with it who makes the choices: the simulations' own must be installed again."""
    monkeypatch.setenv("CRYSTALVISION_BLOCK_PLAY", "on")
    cond, seed, stop, mode = name.split("|")
    env, seat = _decision(cond, int(seed), int(stop))
    env.play_trusted()
    assert env.copy_to_simulate().has_no_objects()  # the search can reuse copies
    kwargs = {"sim_sub_decisions": "heuristic"} if mode == "heuristic" else {}
    policy = ismcts.ISMCTSPolicy(iterations=40, seed=11, verify=True, **kwargs)
    assert _golden_of(policy, env, seat) == GOLDEN[name]


# ----------------------------------------------------------------------
# Rollout policy (A2)
# ----------------------------------------------------------------------
def test_epsilon_greedy_policy_plays_the_snapshot_argmax_or_uniform(snapshot_w):
    env, seat = _decision("same_FFX", 2020, 30, min_actions=3)
    feats = Phase1Featurizer(env.game, seat, env.reveal_modes[seat])
    q = np.stack([feats.phi(a) for a in env.legal_actions]) @ snapshot_w
    best = set(np.flatnonzero(q >= q.max() - 1e-12).tolist())
    greedy = v2.EpsilonGreedyLinearPolicy(snapshot_w, 0.0, seed=1)
    assert {greedy.choose_index(env, seat) for _ in range(20)} <= best
    uniform = v2.EpsilonGreedyLinearPolicy(snapshot_w, 1.0, seed=1)
    picks = {uniform.choose_index(env, seat) for _ in range(200)}
    assert picks == set(range(len(env.legal_actions)))
    assert greedy.training is False
    with pytest.raises(ValueError):
        v2.EpsilonGreedyLinearPolicy(snapshot_w, 1.5)


def test_snapshot_rollouts_are_reproducible_verified_and_legal(snapshot_w):
    env, seat = _decision("random_opus1", 2031, 25)
    before = fingerprint(env.game)
    picks = []
    for _ in range(2):
        policy = v2.ISMCTSv2Policy(
            iterations=8,
            seed=5,
            verify=True,
            sim_sub_decisions="heuristic",
            rollout="snapshot",
            rollout_weights=snapshot_w,
            rollout_epsilon=0.1,
        )
        index = policy.choose_index(env, seat)
        assert 0 <= index < len(env.legal_actions)
        assert policy.stats["verified_searches"] == policy.stats["searches"] == 1
        assert policy.stats["contamination"] == 0
        assert policy.stats["leaf_evaluations"] == 0
        picks.append((index, policy.last_root, policy.stats["sim_steps"]))
    assert picks[0] == picks[1]
    assert fingerprint(env.game) == before


# ----------------------------------------------------------------------
# Truncated rollouts and the leaf evaluator (A3)
# ----------------------------------------------------------------------
def test_horizon_cuts_every_rollout_and_scores_the_cut(evaluator):
    env, seat = _decision("same_FFXIII", 2040, 20)
    policy = v2.ISMCTSv2Policy(
        iterations=12,
        seed=2,
        verify=True,
        sim_sub_decisions="heuristic",
        horizon=5,
        leaf_evaluator=evaluator,
    )
    policy.choose_index(env, seat)
    stats = policy.stats
    assert stats["rollout_steps"] <= 5 * stats["iterations"]
    assert stats["leaf_evaluations"] >= 1
    assert stats["rollout_truncations"] == 0
    assert stats["verified_searches"] == stats["searches"] == 1
    total = sum(v for v, _ in policy.last_root.values())
    assert total == stats["iterations"] == 12
    for visits, reward in policy.last_root.values():
        assert 0.0 <= reward <= visits


def test_unreachable_horizon_is_the_plain_search(evaluator):
    env, seat = _decision("same_FFVII", 2006, 35)
    plain = ismcts.ISMCTSPolicy(
        iterations=15, seed=4, verify=True, sim_sub_decisions="heuristic"
    )
    far = v2.ISMCTSv2Policy(
        iterations=15,
        seed=4,
        verify=True,
        sim_sub_decisions="heuristic",
        horizon=5000,
        leaf_evaluator=evaluator,
    )
    assert _golden_of(plain, env, seat) == _golden_of(far, env, seat)
    assert far.stats["leaf_evaluations"] == 0


def test_horizon_and_evaluator_come_together(evaluator, snapshot_w):
    with pytest.raises(ValueError):
        v2.ISMCTSv2Policy(horizon=5)
    with pytest.raises(ValueError):
        v2.ISMCTSv2Policy(leaf_evaluator=evaluator)
    with pytest.raises(ValueError):
        v2.ISMCTSv2Policy(rollout="snapshot")
    with pytest.raises(ValueError):
        v2.ISMCTSv2Policy(rollout="greedy", rollout_weights=snapshot_w)
    with pytest.raises(ValueError):
        v2.ISMCTSv2Policy(horizon=-1, leaf_evaluator=evaluator)


@pytest.mark.parametrize("arm", ["A2", "A3"])
def test_v2_search_is_invariant_to_the_true_hidden_arrangement(
    arm, snapshot_w, evaluator
):
    """Permuting the opponent's Hand/Deck and the searcher's own Deck leaves
    the search unchanged: no hidden card's location is read."""
    env, seat = _decision("starter_mix", 2050, 30)
    settings = pv2.arm_settings(arm)
    settings["iterations"] = 6
    outcomes = []
    for shuffle in (None, 1, 2):
        copy = clone(env)
        if shuffle is not None:
            rng = random.Random(shuffle)
            mine = copy.game.state.players[seat]
            theirs = copy.game.state.players[1 - seat]
            pool = list(theirs.hand) + list(theirs.deck)
            rng.shuffle(pool)
            size = len(theirs.hand)
            theirs.hand[:] = pool[:size]
            theirs.deck[:] = pool[size:]
            deck = list(mine.deck)
            rng.shuffle(deck)
            mine.deck[:] = deck
        policy = pv2.make_arm_policy(settings, 9, snapshot_w, evaluator)
        index = policy.choose_index(copy, seat)
        outcomes.append((index, policy.last_root, policy.stats["sim_steps"]))
    assert outcomes[0] == outcomes[1] == outcomes[2]


def test_leaf_features_are_public_and_the_value_is_symmetric(evaluator):
    env, seat = _decision("random_opus1", 2060, 40)
    game = env.game
    feats = v2.leaf_features(game, 0)
    assert set(feats) == set(v2.ALL_LEAF_FEATURES)
    # Hidden-card redeals do not move any feature.
    for k in range(3):
        copy = clone(env)
        ismcts.determinize(copy.game, seat, random.Random(k))
        for s in (0, 1):
            assert v2.leaf_features(copy.game, s) == v2.leaf_features(game, s)
    value = evaluator.value(game)
    assert 0.0 < value < 1.0
    p0 = evaluator.seat_probability(game, 0)
    p1 = evaluator.seat_probability(game, 1)
    assert value == pytest.approx(0.5 * (p0 + 1.0 - p1))


def test_leaf_evaluator_file_round_trip_and_hash_guard(tmp_path, evaluator):
    data = evaluator.to_json()
    again = v2.LeafEvaluator.from_json(json.loads(json.dumps(data)))
    assert again.features == evaluator.features
    assert np.array_equal(again.weights, evaluator.weights)
    path = tmp_path / "leaf.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        v2.load_leaf_evaluator(path, sha256="0" * 64)
    assert v2.load_leaf_evaluator(path, sha256=v2.leaf_value_sha256(path))
    with pytest.raises(ValueError):
        v2.LeafEvaluator(("hidden_card",), [1.0], 0.0)
    with pytest.raises(ValueError):
        v2.LeafEvaluator(("turn",), [float("nan")], 0.0)
    with pytest.raises(ValueError):
        v2.LeafEvaluator.from_json({"kind": "network"})


def test_committed_leaf_evaluator_is_the_registered_fit():
    path = v2.WEIGHTS / v2.LEAF_VALUE_FILE
    assert hashlib.sha256(path.read_bytes()).hexdigest() == pv2.LEAF_SHA256
    data = json.loads(path.read_text())
    fit = data["fit"]
    assert fit["data"]["space"] == lv.LEAF_SPACE
    assert fit["data"]["games_per_condition"] == lv.DEFAULT_GAMES
    assert fit["games"]["aborted"] == fit["games"]["no_winner"] == 0
    assert fit["feature_set"] in v2.LEAF_FEATURES
    assert tuple(data["features"]) == v2.LEAF_FEATURES[fit["feature_set"]]
    assert fit["test"]["log_loss"] < fit["test_constant"]["log_loss"]
    assert fit["test"]["ece"] < 0.02


# ----------------------------------------------------------------------
# Fitting (leaf_value)
# ----------------------------------------------------------------------
def test_fit_logistic_recovers_known_weights():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(20000, 2))
    z = 0.3 + x @ np.array([1.5, -2.0])
    y = (rng.random(20000) < 1 / (1 + np.exp(-z))).astype(float)
    weights, bias = lv.fit_logistic(x, y, l2=0.0)
    assert weights == pytest.approx([1.5, -2.0], abs=0.08)
    assert bias == pytest.approx(0.3, abs=0.05)


def test_metrics_reliability_and_ece():
    p = np.array([0.05, 0.05, 0.95, 0.95])
    y = np.array([0.0, 0.0, 1.0, 1.0])
    m = lv.metrics(p, y)
    assert m["accuracy"] == 1.0 and m["ece"] == pytest.approx(0.05)
    assert m["reliability"][0]["rows"] == 2 and m["reliability"][9]["rows"] == 2
    assert m["log_loss"] == pytest.approx(-np.log(0.95))


def test_leaf_space_and_tiny_generation(snapshot_w):
    assert lv.game_seed("same_FFXIII", 1999) < pv2.PILOT_SPACE
    assert lv.game_seed("starter_mix", 0) == lv.LEAF_SPACE
    assert [lv.split_of(k) for k in range(5)] == [
        "train",
        "train",
        "train",
        "val",
        "test",
    ]
    records = lv.generate(1, snapshot_w, workers=0)
    assert len(records) == 5 and all(not r["aborted"] for r in records)
    first = lv.play_logged_game("same_FFX", 0, snapshot_w)
    assert first["rows"] == records[3]["rows"] and first["steps"] == len(first["rows"])
    data = lv.dataset(records)
    assert data["train"]["x0"].shape[1] == len(v2.ALL_LEAF_FEATURES)
    assert len(data["train"]["y"]) == sum(len(r["rows"]) for r in records)


# ----------------------------------------------------------------------
# Runner
# ----------------------------------------------------------------------
def test_registered_protocol_constants():
    assert pv2.SEEDS == (34, 35, 36)
    assert pv2.ITERATIONS == 50 and pv2.EXPLORATION == 0.7
    assert pv2.EPSILON == 0.1 and pv2.HORIZON == 20
    assert pv2.MAX_SIM_STEPS == 5000
    assert pv2.GAMES_PER_ORDER == 50 and pv2.SUBSET_PER_ORDER == 10
    assert pv2.OPPONENT_SEEDS == 5 and pv2.TIME_TOLERANCE == 1.10
    assert pv2.PRIMARY == (("A1", "A0"), ("A2", "A1"), ("A3", "A1"))
    assert pv2.TIME_ITERATIONS == {"A2_time": 73, "A3_time": 159}  # §11.3
    assert (
        pv2.SNAPSHOT_SHA256 == phase2g.load_snapshot(pv2.DEFAULT_SNAPSHOT)[1]["sha256"]
    )
    args = pv2.build_parser().parse_args(["--out", "x"])
    assert args.arms == list(pv2.ARMS) and args.seeds == [34, 35, 36]
    assert args.games_per_order == 50 and args.stages == list(pv2.DEFAULT_STAGES)


def test_arm_settings_match_the_issue():
    a0 = pv2.arm_settings("A0")
    # A0 is the #94 player (pi.PROTOCOL) plus the exact early stop.
    assert a0["iterations"] == pi.PROTOCOL["iterations"]
    assert a0["exploration"] == pi.PROTOCOL["exploration"]
    assert a0["max_sim_steps"] == pi.PROTOCOL["max_sim_steps"]
    assert a0["rollout"] == "random" and a0["horizon"] is None
    assert a0["sim_sub_decisions"] is None
    assert a0["searcher_sub_decisions"] == "deterministic"
    a1 = pv2.arm_settings("A1")
    assert a1["searcher_sub_decisions"] == a1["sim_sub_decisions"] == "heuristic"
    assert {k: v for k, v in a1.items() if "sub_decisions" not in k} == {
        k: v for k, v in a0.items() if "sub_decisions" not in k
    }
    a2 = pv2.arm_settings("A2")
    assert a2["rollout"] == "snapshot" and a2["rollout_epsilon"] == 0.1
    assert {k: a2[k] for k in a1 if k not in ("rollout", "rollout_epsilon")} == {
        k: a1[k] for k in a1 if k not in ("rollout", "rollout_epsilon")
    }
    a3 = pv2.arm_settings("A3")
    assert a3["horizon"] == 20 and a3["leaf_evaluator"] == v2.LEAF_VALUE_FILE
    assert a3["rollout"] == "random"
    for arm, budget in (("A4_10", 10), ("A4_25", 25), ("A4_100", 100)):
        s = pv2.arm_settings(arm)
        assert s["iterations"] == budget and s["schedule"] == "subset"
        assert {k: v for k, v in s.items() if k not in ("iterations", "schedule")} == {
            k: v for k, v in a0.items() if k not in ("iterations", "schedule")
        }
    for arm, base in (("A2_time", "A2"), ("A3_time", "A3")):
        s, b = pv2.arm_settings(arm), pv2.arm_settings(base)
        assert s["iterations"] == pv2.TIME_ITERATIONS[arm]
        assert {k: v for k, v in s.items() if k != "iterations"} == {
            k: v for k, v in b.items() if k != "iterations"
        }
    with pytest.raises(ValueError):
        pv2.arm_settings("A5")


def test_seed_spaces_are_disjoint_from_every_recorded_space():
    top = pv2.holdout_seed(36, pv2.OPPONENT_SEEDS - 1, pv2.GAMES_PER_ORDER - 1)
    low = pv2.holdout_seed(34, 0, 0)
    assert low == 634_000_000 and top < 637_000_000
    assert pv2.GAMES_PER_ORDER <= pv2.OPP_STRIDE
    assert pv2.OPPONENT_SEEDS * pv2.OPP_STRIDE <= pv2.SEED_STRIDE
    spaces = [
        (0, 7_000_000),
        (7_000_000, 7_100_000),
        (9_000_000, 9_000_000 + 5 * 1_000_003),
        (31_000_000, 65_000_000),
        (90_000_000, 96_000_000),
        (ladder.LADDER_SPACE, ladder.LADDER_SPACE + 100 * ladder.BLOCK_STRIDE),
        (300_000_000, 330_000_000),  # distillation
        (400_000_000, 400_000_000 + 5 * 1_000_003),  # #122 Stage 3
        (lv.LEAF_SPACE, lv.LEAF_SPACE + 5 * lv.CONDITION_STRIDE),
        (pv2.PILOT_SPACE, pv2.PILOT_SPACE + 1_000_000),
    ]
    for lo, hi in spaces:
        assert top < lo or low >= hi, (lo, hi)
    assert lv.LEAF_SPACE + 5 * lv.CONDITION_STRIDE <= pv2.PILOT_SPACE


def test_schedule_pairs_seats_and_separates_seeds():
    tasks = pv2.game_schedule("same_FFX", 35, 3, opponent_seeds=2)
    assert len(tasks) == 2 * 2 * 3
    by_key = {pv2.task_key(t): t["game_seed"] for t in tasks}
    for opp in range(2):
        for game in range(3):
            assert by_key[(opp, "first", game)] == by_key[(opp, "second", game)]
            assert by_key[(opp, "first", game)] == pv2.holdout_seed(35, opp, game)
    other = {t["game_seed"] for t in pv2.game_schedule("same_FFX", 34, 3, 2)}
    assert other.isdisjoint(by_key.values())
    assert pv2.search_seed(34, 1000, 2) == 34 * 1_000_000_007 + 1000 * 31 + 2


def test_all_tasks_interleave_arms_and_honour_the_subset():
    args = pv2.build_parser().parse_args(
        [
            "--out",
            "x",
            "--conditions",
            "same_FFX",
            "--seeds",
            "34",
            "--games-per-order",
            "12",
            "--arms",
            "A0",
            "A4_10",
        ]
    )
    tasks = pv2.all_tasks(args)
    a0 = [t for t in tasks if t["arm"] == "A0"]
    a4 = [t for t in tasks if t["arm"] == "A4_10"]
    control = [t for t in tasks if t["arm"] == pv2.CONTROL]
    assert len(a0) == len(control) == 5 * 2 * 12
    assert len(a4) == 5 * 2 * 10 and all(t["g"] < 10 for t in a4)
    assert [t["arm"] for t in tasks[:3]] == ["A0", "A4_10", pv2.CONTROL]
    assert tasks[0]["game_seed"] == tasks[1]["game_seed"] == tasks[2]["game_seed"]


def test_verdict_and_safety_rules():
    strong = {
        "paired_ci95_low_gt_0_and_pooled_diff_gt_0": True,
        "conditions_ahead_2_of_3": True,
    }
    weak = dict(strong, conditions_ahead_2_of_3=False)
    assert pv2.verdict(strong, "ok", "ok") == "PASS"
    assert pv2.verdict(strong, "missing", "ok") == "PARTIAL"
    assert pv2.verdict(strong, "ok", "missing") == "PARTIAL"
    assert pv2.verdict(strong, "failed", "ok") == "FAIL"
    assert pv2.verdict(strong, "ok", "failed") == "FAIL"
    assert pv2.verdict(weak, "ok", "ok") == "FAIL"
    assert pv2.combine("ok", "missing", "failed") == "failed"
    record = {
        "condition": "same_FFX",
        "seed": 34,
        "opp": 0,
        "order": "first",
        "g": 0,
        "aborted": False,
        "crash": None,
        "overflow": None,
        "draw": False,
        "truncated": False,
        "search": {"searches": 3, "verified_searches": 3, "contamination": 0},
    }
    assert pv2.arm_safety([record], 1)["status"] == "ok"
    assert pv2.arm_safety([record], 2)["status"] == "missing"
    assert pv2.arm_safety([dict(record, draw=True)], 1)["status"] == "failed"
    unverified = dict(record, search={"searches": 3, "verified_searches": 2})
    assert pv2.arm_safety([unverified], 1)["status"] == "failed"
    assert pv2.arm_safety([dict(record, search={})], 1, control=True)["ok"]


def test_replay_evidence_needs_two_hash_seeds_and_every_arm():
    def file(seed, match=True, arms=("A0", "A1")):
        games = [{"arm": a, "match": match} for a in arms]
        return {"pythonhashseed": seed, "games": games}

    ok = pv2.arm_replay_evidence([file("0"), file("2")], {"A0", "A1"})
    assert ok["status"] == "ok" and ok["pass"]
    one = pv2.arm_replay_evidence([file("0")], {"A0", "A1"})
    assert one["status"] == "missing"
    absent = pv2.arm_replay_evidence([file("0", arms=("A0",)), file("2")], {"A1"})
    assert absent["status"] == "missing"  # no A1 replay under hash seed 0
    lacking = pv2.arm_replay_evidence(
        [file("0", arms=("A0",)), file("2", arms=("A0",))], {"A0", "A1"}
    )
    assert lacking["status"] == "missing"
    bad = pv2.arm_replay_evidence([file("0"), file("2", match=False)], {"A0"})
    assert bad["status"] == "failed" and not bad["pass"]


def test_tiny_runner_end_to_end(tmp_path, monkeypatch, snapshot_w):
    """Every stage on a tiny schedule (two games per arm, two iterations)."""
    for arm in ("A0", "A1", "A3"):
        monkeypatch.setitem(pv2.ARMS, arm, dict(pv2.ARMS[arm], iterations=2))
    monkeypatch.setattr(pv2, "OPPONENT_SEEDS", 1)
    out = tmp_path / "run"
    base = [
        "--out",
        str(out),
        "--conditions",
        "same_FFVII",
        "--seeds",
        "34",
        "--games-per-order",
        "1",
        "--arms",
        "A0",
        "A1",
        "A3",
        "--workers",
        "0",
    ]
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    assert pv2.main([*base, "--stages", "games", "replay"]) == 0
    first = (out / "games" / "A1" / "same_FFVII-seed34.games.jsonl").read_text()
    assert len(first.splitlines()) == 2
    # Resume: nothing is replayed or rewritten.
    assert pv2.main([*base, "--stages", "games"]) == 0
    assert (out / "games" / "A1" / "same_FFVII-seed34.games.jsonl").read_text() == first
    monkeypatch.setenv("PYTHONHASHSEED", "2")
    assert pv2.main([*base, "--stages", "replay", "analyze"]) == 0
    analysis = json.loads((out / "analysis.json").read_text())
    assert set(analysis["primary"]) == {"A1 - A0", "A3 - A1"}
    for arm in ("A0", "A1", "A3", pv2.CONTROL):
        safety = analysis["safety"][arm]
        assert safety["games"] == safety["expected"] == 2, arm
        assert safety["status"] == "ok", arm
    assert analysis["replay"]["status"] == "ok"
    assert analysis["replay"]["pythonhashseeds"] == ["0", "2"]
    for result in analysis["primary"].values():
        assert result["pairs"] == 1
        assert result["verdict"] in ("PASS", "PARTIAL", "FAIL")
        assert result["replay"]["status"] == "ok"
    assert analysis["cost"]["A3"]["leaf_evaluations_per_iteration"] >= 0
    records = [
        json.loads(line)
        for line in (out / "games" / "A1" / "same_FFVII-seed34.games.jsonl")
        .read_text()
        .splitlines()
    ]
    for r in records:
        assert r["sub_decisions"]["targets"][r["seat"]] == "heuristic"
        assert r["sub_decisions"]["targets"][1 - r["seat"]] == "deterministic"
    a0 = (out / "games" / "A0" / "same_FFVII-seed34.games.jsonl").read_text()
    for line in a0.splitlines():
        r = json.loads(line)
        assert set(r["sub_decisions"]["targets"]) == {"deterministic"}


# ----------------------------------------------------------------------
# Ladder rows
# ----------------------------------------------------------------------
def _version_without_v2(player) -> str:
    """The version formula before the ismcts_v2 kind existed."""
    body = {
        "schema": ladder.LADDER_SCHEMA,
        "player": {k: v for k, v in asdict(player).items() if k not in ladder.IGNORED},
        "weights_sha256": player.weights_sha256,
    }
    if player.kind == "ismcts":
        body["search"] = {"verify": True, "early_stop": True, "reveal": "forget"}
    elif player.kind == "guided":
        body["search"] = ladder._guided_search_settings()
    raw = json.dumps(body, sort_keys=True).encode()
    return hashlib.sha256(raw).hexdigest()[:12]


def test_v2_kind_leaves_every_recorded_ladder_version_unchanged():
    table = json.loads(
        (REPO / "docs/benchmark-ladder-results/heldout-table.json").read_text()
    )
    players = table["players"]
    for entry in players.values() if isinstance(players, dict) else players:
        assert ladder.REGISTRY[entry["id"]].version == entry["version"], entry["id"]
    for player in ladder.REGISTRY.values():
        if player.kind != "ismcts_v2":
            assert player.version == _version_without_v2(player), player.id


def test_v2_ladder_rows_are_the_protocol_arms():
    for arm in ("A1", "A2", "A3"):
        player = ladder.REGISTRY[f"ismcts50_v2_{arm.lower()}"]
        assert player.kind == "ismcts_v2" and player.arm == arm
        assert player.iterations == 50 and player.sub_decisions == "heuristic"
        assert player.searching and player.costly
        assert player.id not in ladder.DEFAULT_PLAYERS
    versions = {ladder.REGISTRY[f"ismcts50_v2_a{i}"].version for i in (1, 2, 3)}
    assert len(versions) == 3
    with pytest.raises(ValueError):
        ladder.Player("x", "ismcts_v2", sub_decisions="heuristic", iterations=5)
    with pytest.raises(ValueError):
        ladder.Player("x", "ismcts_v2", arm="A0", sub_decisions="heuristic")
    with pytest.raises(ValueError):
        ladder.Player("x", "ismcts_v2", arm="A1", iterations=5)


def test_v2_ladder_player_plays_verified_and_reproducible(monkeypatch):
    player = ladder.Player(
        "a3_tiny", "ismcts_v2", sub_decisions="heuristic", arm="A3", iterations=2
    )
    a, b = ladder.canonical(player, ladder.REGISTRY["random_heur"])
    first = ladder.play_one(a, b, "same_FFX", "dev", 0)
    again = ladder.play_one(a, b, "same_FFX", "dev", 0)
    for key in ("a_won", "b_won", "draw", "steps", "turns", "seed", "a_seat"):
        assert first[key] == again[key]
    side = "a" if a is player else "b"
    stats = first[f"{side}_search"]
    assert stats["verified_searches"] == stats["searches"] > 0
    assert stats["contamination"] == 0
