"""#122 Stage 3 (Expert Iteration + DAgger): guided teacher, roll-in, runner."""

import hashlib
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pettingzoo")
pytest.importorskip("lupa")

from crystalvision.simulation.learning import distill  # noqa: E402
from crystalvision.simulation.learning import encoder as enc  # noqa: E402
from crystalvision.simulation.learning import extended as ext  # noqa: E402
from crystalvision.simulation.learning import ladder, phase2g  # noqa: E402
from crystalvision.simulation.learning import phase_distill as pd  # noqa: E402
from crystalvision.simulation.learning import phase_distill3 as p3  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
STAGE1_TASK_KEYS = {
    "id",
    "block",
    "condition",
    "kind",
    "k",
    "game_seed",
    "deck_index",
    "first_player",
    "teacher_seats",
    "sub_decisions",
    "teacher",
}


# ----------------------------------------------------------------------
# Schedule and registration
# ----------------------------------------------------------------------
def test_stage1_tasks_are_unchanged_and_rollin_is_opt_in():
    task = distill.make_task(1, "same_FFX", "vs_snapshot", 3)
    assert set(task) == STAGE1_TASK_KEYS
    assert task["teacher"] == distill.TEACHER
    spec = {"network": "x.pt", "network_sha256": "0" * 64}
    dagger = distill.make_task(11, "same_FFX", "vs_snapshot", 3, rollin=spec)
    assert set(dagger) == STAGE1_TASK_KEYS | {"rollin"}
    assert dagger["rollin"] == spec and dagger["rollin"] is not spec
    tasks = distill.tasks_for(11, {"selfplay": 1}, ("same_FFX",), rollin=spec)
    assert [t["rollin"] for t in tasks] == [spec]
    assert distill.GUIDED_TEACHER["kind"] == "guided"
    assert distill.GUIDED_TEACHER["iterations"] == 50
    assert distill.GUIDED_TEACHER["verify"] is True
    assert distill.GUIDED_TEACHER["root"] == "gumbel"


def test_stage3_seeds_are_fresh_and_disjoint_from_every_recorded_space():
    used_before = (0, 1, 7, pd.CALIBRATION_SPACE_BLOCK, 9)
    stage3_blocks = [
        b
        for spec in p3.ITERATIONS.values()
        for b in (spec["exit_block"], spec["dagger_block"])
    ]
    assert len(set(stage3_blocks)) == len(stage3_blocks) == 4
    assert not set(stage3_blocks) & set(used_before)
    assert not set(p3.PILOT_BLOCKS) & (set(used_before) | set(stage3_blocks))

    def block_seeds(block):
        return {
            distill.game_seed(block, c, kind, k)
            for c in distill.CONDITIONS
            for kind in distill.KINDS
            for k in (0, distill.KIND_STRIDE - 1)
        }

    old = set().union(*(block_seeds(b) for b in used_before))
    new = set().union(*(block_seeds(b) for b in (*stage3_blocks, *p3.PILOT_BLOCKS)))
    assert not old & new
    holdout = {
        game["game_seed"]
        for c in distill.CONDITIONS
        for game in pd.holdout_games(
            c, "snapshot", 5, p3.PROTOCOL["games_per_order"], space=p3.STAGE3_SPACE
        )
    }
    stage1_holdout = {
        game["game_seed"] for game in pd.holdout_games("same_FFX", "snapshot", 5, 50)
    }
    assert min(holdout) == p3.STAGE3_SPACE and not holdout & stage1_holdout
    spaces = list(ladder.RECORDED_SPACES) + [
        (ladder.LADDER_SPACE, ladder.LADDER_SPACE + 10 * ladder.BLOCK_STRIDE),
        (distill.DISTILL_SPACE, distill.DISTILL_SPACE + 100 * distill.BLOCK_STRIDE),
    ]
    for seed in holdout:
        assert not any(low <= seed < high for low, high in spaces)
    assert max(new) < p3.STAGE3_SPACE


def test_iterations_use_fresh_seeds_and_the_previous_network_as_expert():
    one, two = p3.ITERATIONS[1], p3.ITERATIONS[2]
    assert one["previous"] == tuple(sorted(p3.NET0)) == pd.SEEDS
    assert min(one["seeds"]) >= 28 and min(two["seeds"]) > max(one["seeds"])
    assert two["previous"] == one["seeds"]
    assert two["train_blocks"] == (*one["train_blocks"], 12, 13)
    assert p3.block_plan(10) == {"expert_seed": 25, "dagger": False}
    assert p3.block_plan(11) == {"expert_seed": 25, "dagger": True}
    assert p3.block_plan(13) == {"expert_seed": 28, "dagger": True}
    assert p3.block_plan(p3.PILOT_BLOCKS[1])["dagger"]
    with pytest.raises(ValueError):
        p3.block_plan(1)
    assert p3.SEARCH_SEED == one["seeds"][0]
    assert p3.NET0[25] == ladder.REGISTRY["network_heur"].weights_sha256


def test_cli_defaults_are_the_registered_stage3_protocol():
    args = p3.build_parser().parse_args(["--out", "x"])
    assert args.iteration == 1 and not args.pilot
    assert args.selfplay_games == args.snapshot_games == 96
    assert args.opponent_seeds == 5 and args.games_per_order == 50
    assert args.search_games_per_order == 10
    assert args.stages == list(p3.STAGES)
    assert p3.VALUE_TARGET == "chosen_q"  # the registered pilot rule's choice
    assert p3.training_settings() == {**pd.TRAINING, "value_target": "chosen_q"}
    assert p3.PILOT_TIE == 0.002 and p3.PILOT_VALUE_TARGETS == ("root", "chosen_q")


def test_gates_stop_rule_and_ladder_gain(tmp_path):
    paired = {
        "games": 10,
        "paired_ci95": [0.01, 0.2],
        "per_condition": {c: {"mean_diff": 0.1} for c in "abc"}
        | {"d": {"mean_diff": 0}},
    }
    assert p3.expert_gate(paired)["pass"]
    assert not p3.expert_gate({**paired, "paired_ci95": [-0.01, 0.2]})["pass"]
    assert not p3.expert_gate(paired, min_conditions=4)["pass"]
    assert p3.iteration_allowed(tmp_path, 1)
    assert not p3.iteration_allowed(tmp_path, 2)
    (tmp_path / "analysis-iter1.json").write_text(json.dumps({"gate": {"pass": False}}))
    assert not p3.iteration_allowed(tmp_path, 2)
    (tmp_path / "analysis-iter1.json").write_text(json.dumps({"gate": {"pass": True}}))
    assert p3.iteration_allowed(tmp_path, 2)
    table = {
        "block": "heldout",
        "matrix": [
            {"a": "x", "b": "y", "win_rate": 0.4, "ci95": [0.35, 0.45], "games": 500}
        ],
    }
    gain = p3.ladder_gain(table, "y", "x")
    assert gain["score"] == pytest.approx(0.6) and gain["ci95"] == pytest.approx(
        [0.55, 0.65]
    )
    assert gain["pass"] and not p3.ladder_gain(table, "x", "y")["pass"]
    with pytest.raises(KeyError):
        p3.ladder_gain(table, "x", "z")


def test_dagger_agreement_counts_label_matches_by_key():
    records = [
        {
            "decisions": [
                {"keys": ["a", "b", "b"], "chosen": 1, "played": 2},
                {"keys": ["a", "b"], "chosen": 0, "played": 1},
                {"keys": ["a", "b"], "chosen": 0},  # an ExIt decision
            ]
        }
    ]
    assert p3.dagger_agreement(records) == {"decisions": 2, "agree": 1, "rate": 0.5}


# ----------------------------------------------------------------------
# Guided teacher and DAgger roll-in (torch)
# ----------------------------------------------------------------------
@pytest.fixture(scope="module")
def tiny_nets(tmp_path_factory):
    torch = pytest.importorskip("torch")
    from crystalvision.simulation.learning import network as net

    net.cpu_inference_mode(1)
    out = tmp_path_factory.mktemp("stage3-nets")
    shas = {}
    for seed in (25, 26, 27):
        torch.manual_seed(seed)
        model = net.DistillNet(net.NetConfig(d_model=32, layers=1, heads=2, ff=64))
        side = net.save_checkpoint(
            model.eval(), out / f"net-seed{seed}", enc.CardTable(["1-001H"])
        )
        shas[seed] = side["weights_sha256"]
    return out, shas


@pytest.fixture(scope="module")
def snapshot_w():
    return phase2g.load_snapshot(phase2g.DEFAULT_SNAPSHOT)[0]


def _spec(nets, seed):
    out, shas = nets
    return {"network": str(out / f"net-seed{seed}.pt"), "network_sha256": shas[seed]}


def test_guided_teacher_and_dagger_rollin_label_without_touching_the_game(
    tiny_nets, snapshot_w, tmp_path
):
    from crystalvision.simulation.learning import network as net

    spec = _spec(tiny_nets, 25)
    teacher = {**distill.GUIDED_TEACHER, **spec, "iterations": 4}
    for rollin in (None, spec):
        task = distill.make_task(9, "same_FFVII", "vs_snapshot", 1, teacher, rollin)
        record = distill.play_task(task, snapshot_w, games_dir=tmp_path)
        assert not record["aborted"] and record["decisions"]
        stats = record["search"][str(task["teacher_seats"][0])]
        assert (
            stats["verified_searches"] == stats["searches"] == len(record["decisions"])
        )
        assert stats["contamination"] == stats["known_opponent_cards_kept"] == 0
        for decision in record["decisions"]:
            unique = dict(zip(decision["keys"], decision["visits"]))
            assert sum(unique.values()) == 4  # Gumbel halving spends the budget
            assert ("played" in decision) == (rollin is not None)
            if rollin:
                assert record["actions"][decision["step"]] == decision["played"]
        assert distill.verify_game_record(record, tmp_path)
        assert len(distill.replay_encode(record)) == len(record["decisions"])
        again = distill.play_task(task, snapshot_w)
        for field in ("winner", "steps", "actions", "decisions", "record_digest"):
            assert again[field] == record[field]
        if rollin:
            assert "rollin_stats" in record
            # The played moves are the roll-in network's argmax.
            policy = net.NetworkPolicy(
                None, evaluator=distill.network_evaluator(spec["network"])
            )
            decks, pair, _ = ext.game_decks(task["condition"], task["game_seed"], 1)
            env = distill.make_env(task, decks, pair)
            steps = {x["step"]: x for x in record["decisions"]}
            for step, index in enumerate(record["actions"]):
                if step in steps:
                    seat = env.possible_agents.index(env.agent_selection)
                    assert policy.choose_index(env, seat) == steps[step]["played"]
                env.step(index)
        else:
            assert "rollin_stats" not in record
    with pytest.raises(ValueError):
        distill.network_evaluator(spec["network"], "0" * 64)


def test_chosen_q_target_is_the_chosen_moves_mean_reward(tiny_nets, snapshot_w):
    spec = _spec(tiny_nets, 26)
    teacher = {**distill.GUIDED_TEACHER, **spec, "iterations": 6}
    task = distill.make_task(9, "same_FFX", "vs_snapshot", 2, teacher)
    record = distill.play_task(task, snapshot_w)
    data = distill.build_dataset([record])
    batch = distill.dense(data, np.arange(len(data["outcome"])))
    for row, decision in enumerate(record["decisions"]):
        c = decision["chosen"]
        expected = decision["rewards"][c] / decision["visits"][c]
        assert batch["chosen_value"][row] == pytest.approx(expected, rel=1e-5)
    assert np.array_equal(
        distill.value_targets(batch, "chosen_q"), batch["chosen_value"]
    )
    assert "chosen_q" in distill.VALUE_TARGETS


def test_stage3_runner_end_to_end(tiny_nets, tmp_path, monkeypatch):
    nets_dir, shas = tiny_nets
    monkeypatch.setattr(p3, "NET0", dict(shas))
    monkeypatch.setattr(p3, "VALUE_TARGET", "chosen_q")
    monkeypatch.setitem(pd.TRAINING, "epochs", 2)
    monkeypatch.setitem(pd.TRAINING, "value_epochs", 2)
    monkeypatch.setitem(distill.GUIDED_TEACHER, "iterations", 2)
    out = tmp_path / "run"
    common = [
        "--out",
        str(out),
        "--net0-dir",
        str(nets_dir),
        "--conditions",
        "same_FFX",
        "--selfplay-games",
        "1",
        "--snapshot-games",
        "1",
        "--pilot-games",
        "1",
        "--opponent-seeds",
        "1",
        "--games-per-order",
        "1",
        "--search-games-per-order",
        "1",
        "--workers",
        "0",
    ]
    assert p3.main(common + ["--pilot"]) == 0
    pilot = json.loads((out / "pilot.json").read_text())
    assert pilot["value_target"] in p3.PILOT_VALUE_TARGETS
    assert (
        pilot["data"]["aborted"] == 0 and pilot["data"]["dagger_agreement"]["decisions"]
    )
    assert pilot["replay"]["all_match"]
    assert p3.main(common) == 0
    analysis = json.loads((out / "analysis-iter1.json").read_text())
    assert analysis["primary"]["pairs"] == 3
    safety = analysis["safety"]
    assert safety["eval_games"] == safety["expected_eval_games"] == 7 * 2
    assert safety["search_games"] == safety["expected_search_games"] == 2 * 2
    assert safety["data"]["verified_searches"] == safety["data"]["searches"] > 0
    assert safety["record_replays_failed"] == 0
    assert analysis["dataset"]["decisions"] > 0
    assert set(analysis["dataset"]["sources"]) == {"b10", "b11"}
    replay = json.loads(next(out.glob("replay-iter1-*.json")).read_text())
    assert replay["all_match"], replay
    assert len(replay["data_games"]) == 4 and len(replay["checkpoints"]) == 6
    assert analysis["secondary"]["expert_improvement"]["games"] == 2
    # A sidecar records the dataset and the registered value target.
    side = json.loads((out / "networks" / "net-seed28.json").read_text())
    assert side["training"]["settings"]["value_target"] == "chosen_q"
    assert side["iteration"] == 1
    # The stop rule: iteration 2 needs iteration 1's primary to pass.
    if not analysis["gate"]["pass"]:
        with pytest.raises(SystemExit):
            p3.main(common + ["--iteration", "2"])
    # A tampered Stage 1 network is refused.
    bad = tmp_path / "bad"
    monkeypatch.setitem(p3.NET0, 26, "0" * 64)
    with pytest.raises(ValueError):
        p3.install_net0(bad, nets_dir)


def test_value_target_must_be_fixed_before_training(monkeypatch):
    monkeypatch.setattr(p3, "VALUE_TARGET", None)
    with pytest.raises(RuntimeError):
        p3.training_settings()


# ----------------------------------------------------------------------
# Ladder: the guided-search player kind
# ----------------------------------------------------------------------
def _version_before_guided(player) -> str:
    """The version formula before the guided kind existed."""
    body = {
        "schema": ladder.LADDER_SCHEMA,
        "player": {k: v for k, v in asdict(player).items() if k not in ladder.IGNORED},
        "weights_sha256": player.weights_sha256,
    }
    if player.kind == "ismcts":
        body["search"] = {"verify": True, "early_stop": True, "reveal": "forget"}
    raw = json.dumps(body, sort_keys=True).encode()
    return hashlib.sha256(raw).hexdigest()[:12]


def test_guided_kind_leaves_every_other_players_version_unchanged():
    for player in ladder.REGISTRY.values():
        if player.kind not in ("guided", "ismcts_v2"):  # ismcts_v2: #121
            assert player.version == _version_before_guided(player), player.id
    guided = ladder.REGISTRY["guided50_heur"]
    assert guided.searching and guided.costly and guided.iterations == 50
    assert guided.weights == ladder.DISTILL_NET and guided.sub_decisions == "heuristic"
    assert guided.id not in ladder.DEFAULT_PLAYERS
    assert guided.version != _version_before_guided(guided)
    with pytest.raises(ValueError):
        ladder.Player("g", "guided", weights=ladder.DISTILL_NET)
    with pytest.raises(ValueError):
        ladder.Player("g", "guided", iterations=5)


@pytest.mark.parametrize(
    "player_id, weights, seed, iteration",
    [
        ("network3_heur", "DISTILL_NET3", 28, 1),
        ("network3_it2_heur", "DISTILL_NET3_IT2", 31, 2),
    ],
)
def test_registered_stage3_networks_are_the_committed_checkpoints(
    player_id, weights, seed, iteration
):
    net = pytest.importorskip("crystalvision.simulation.learning.network")
    pytest.importorskip("torch")
    player = ladder.REGISTRY[player_id]
    assert player.kind == "network" and player.sub_decisions == "heuristic"
    assert player.weights == getattr(ladder, weights)
    assert player.id not in ladder.DEFAULT_PLAYERS
    _model, sidecar = net.load_checkpoint(ladder.WEIGHTS / player.weights)
    assert sidecar["seed"] == seed and sidecar["iteration"] == iteration
    assert sidecar["track"] == p3.TRACK
    assert sidecar["training"]["settings"]["value_target"] == "chosen_q"
    assert sidecar["weights_sha256"] == player.weights_sha256
    results = REPO / "docs" / "phase-distill3-results"
    analysis = json.loads((results / f"analysis-iter{iteration}.json").read_text())
    side = analysis["networks"][str(seed)]
    assert side["weights_sha256"] == player.weights_sha256
    assert side["dataset_sha256"] == sidecar["dataset"]["sha256"]
    assert analysis["dataset"]["sha256"] == sidecar["dataset"]["sha256"]


def test_guided_ladder_player_plays_verified_and_reproducible(tiny_nets, monkeypatch):
    nets_dir, _shas = tiny_nets
    monkeypatch.setattr(ladder, "WEIGHTS", nets_dir)
    ladder._network_evaluator.cache_clear()
    player = ladder.Player(
        "g2", "guided", sub_decisions="heuristic", weights="net-seed25.pt", iterations=2
    )
    a, b = ladder.canonical(player, ladder.REGISTRY["random_heur"])
    first = ladder.play_one(a, b, "same_FFVII", "dev", 0)
    again = ladder.play_one(a, b, "same_FFVII", "dev", 0)
    for key in ("a_won", "b_won", "draw", "steps", "turns", "seed", "a_seat"):
        assert first[key] == again[key]
    side = "a" if a is player else "b"
    stats = first[f"{side}_search"]
    assert stats["verified_searches"] == stats["searches"] > 0
    assert stats["contamination"] == 0 and stats["network_calls"] > 0
    ladder._network_evaluator.cache_clear()


def test_stage3_modules_import_without_torch():
    code = (
        "import sys; sys.modules['torch'] = None\n"
        "from crystalvision.simulation.learning import phase_distill3, ladder\n"
        "print(ladder.REGISTRY['guided50_heur'].version)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO,
        capture_output=True,
        text=True,
        env={
            "PYTHONPATH": str(REPO),
            "SDL_VIDEODRIVER": "dummy",
            "PATH": "/usr/bin:/bin",
        },
    )
    assert result.returncode == 0, result.stderr
