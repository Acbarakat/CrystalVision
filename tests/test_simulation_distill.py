"""Search distillation (#122): seat-safe encoder, network, data, guided search,
runner. Tests that need torch skip cleanly when it is not installed."""

import gzip
import json
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pettingzoo")
pytest.importorskip("lupa")

from crystalvision.simulation.engine.actions import (
    Attack,
    Block,
    PlayCard,
)  # noqa: E402
from crystalvision.simulation.engine.clone import clone, fingerprint  # noqa: E402
from crystalvision.simulation.envs.pettingzoo import (  # noqa: E402
    FFTCGAECEnv,
    SeededSelectors,
)
from crystalvision.simulation.learning import distill  # noqa: E402
from crystalvision.simulation.learning import encoder as enc  # noqa: E402
from crystalvision.simulation.learning import extended as ext  # noqa: E402
from crystalvision.simulation.learning import ismcts, ladder, phase2g  # noqa: E402
from crystalvision.simulation.learning import phase_distill as pd  # noqa: E402
from crystalvision.simulation.learning import phase_ismcts as pi  # noqa: E402
from crystalvision.simulation.learning.policies import RandomPolicy  # noqa: E402

TEST_SPACE = 41_500_000  # outside every protocol seed space
REPO = Path(__file__).resolve().parents[1]


def _env(condition, seed, first=0, sub="heuristic"):
    decks, pair, _label = ext.game_decks(condition, seed, seed)
    env = FFTCGAECEnv(
        [decks[pair[0]], decks[pair[1]]],
        seed=seed,
        reveal_all={0: "forget", 1: "forget"},
        action_mode="base",
        selectors=SeededSelectors.from_spec(seed, sub),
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


def _permute_hidden(env, seat, rng):
    """Redeal what ``seat`` cannot see: the opponent's Hand and Deck together
    (sizes kept) and ``seat``'s own Deck order."""
    me, them = env.game.state.players[seat], env.game.state.players[1 - seat]
    pool = list(them.hand) + list(them.deck)
    rng.shuffle(pool)
    n = len(them.hand)
    them.hand[:] = pool[:n]
    them.deck[:] = pool[n:]
    deck = list(me.deck)
    rng.shuffle(deck)
    me.deck[:] = deck


def _decisions(limit=60):
    """Mid-game decisions of both seats over the five conditions."""
    out = []
    for i, condition in enumerate(pd.CONDITIONS):
        for stop_at in (8, 30, 55):
            env, seat = _decision(condition, TEST_SPACE + 10 * i + stop_at, stop_at)
            out.append((env, seat))
    return out[:limit]


# ----------------------------------------------------------------------
# Encoder
# ----------------------------------------------------------------------
def test_encoder_layout_and_spec_hash_are_consistent():
    assert enc.CARD_SIZE == len(enc.CARD_FEATURE_NAMES)
    assert enc.SCALAR_SIZE == len(enc.SCALAR_NAMES)
    assert enc.DYN_SIZE == len(enc.DYN_NAMES)
    assert enc.ACTION_SIZE == len(enc.ACTION_FEATURE_NAMES)
    assert enc.spec()["reveal"] == "forget"
    assert enc.spec_hash() == enc.spec_hash()
    assert len(enc.spec_hash()) == 64


def test_card_features_come_from_the_card_database_not_an_id():
    from crystalvision.simulation.engine.cards import load_card_database

    db = load_card_database()
    auron = db.get("1-001H")  # 6-cost Fire Forward, 9000, Guardian / X
    phi = enc.card_features(auron)
    named = dict(zip(enc.CARD_FEATURE_NAMES, phi))
    assert named["type_forward"] == 1.0 and named["type_backup"] == 0.0
    assert named["cost"] == pytest.approx(0.6)
    assert named["power"] == pytest.approx(0.9)
    assert named["element_fire"] == 1.0 and named["element_ice"] == 0.0
    assert (
        named["tag_damage_opponent"] == 1.0
    )  # "When Auron deals damage to your opponent"
    assert not phi.flags.writeable
    # Two different cards with identical printed data encode identically; an
    # Opus III card (never in any Opus I training pool) gets real features.
    opus3 = next(card for card in db if card.code.startswith("3-"))
    assert enc.card_features(opus3).sum() > 0
    # Stable buckets: crc32, not Python's per-process hash().
    assert enc._bucket("Guardian", 16) == enc._bucket("guardian ", 16)


def test_encoder_only_supports_reveal_forget():
    env, seat = _decision("same_FFVII", TEST_SPACE + 1, 10)
    with pytest.raises(ValueError):
        enc.encode_decision(env, seat, reveal_mode="persist")


def test_encoding_is_invariant_to_every_hidden_card():
    """No leak: redealing the opponent's Hand and Deck (counts kept) and
    reshuffling the decider's own Deck never changes the encoding."""
    checked = 0
    for env, seat in _decisions():
        base = enc.comparable(enc.encode_decision(env, seat))
        for k in range(3):
            sim = clone(env)
            if k % 2:
                ismcts.determinize(sim.game, seat, random.Random(k), "forget")
            else:
                _permute_hidden(sim, seat, random.Random(k))
            assert enc.comparable(enc.encode_decision(sim, seat)) == base
            checked += 1
    assert checked >= 30


def _with_hand(min_cards):
    """The first sample decision whose decider holds ``min_cards`` cards."""
    for env, seat in _decisions():
        if len(env.game.state.players[seat].hand) >= min_cards:
            return env, seat
    raise AssertionError("no sample decision with enough Hand cards")


def test_encoding_changes_when_something_visible_changes():
    env, seat = _with_hand(2)
    base = enc.comparable(enc.encode_decision(env, seat))
    sim = clone(env)
    me = sim.game.state.players[seat]
    other = sim.game.state.players[1 - seat]
    swap = next(card for card in other.deck if card.code != me.hand[0].code)
    me.hand[0] = swap  # a visible (own Hand) change
    assert enc.comparable(enc.encode_decision(sim, seat)) != base


def test_action_pointers_name_the_card_or_permanent_used():
    seen = Counter()
    for env, seat in _decisions():
        actions = env.legal_actions
        x = enc.encode_decision(env, seat, actions)
        assert len(x["act_type"]) == len(actions)
        state = env.game.state
        for i, action in enumerate(actions):
            assert enc.ACTION_TYPES[x["act_type"][i]] in (
                type(action).__name__,
                "Other",
            )
            src = int(x["act_src"][i])
            if isinstance(action, PlayCard):
                assert enc.ENTITY_ZONES[x["zones"][src]] == "own_hand"
                assert (
                    x["codes"][src] == state.players[seat].hand[action.hand_index].code
                )
                seen["play"] += 1
            elif isinstance(action, (Attack, Block)):
                assert enc.ENTITY_ZONES[x["zones"][src]] == "own_forward"
                forward = state.players[seat].forwards[action.forward_index]
                assert x["codes"][src] == forward.card.code
                seen["combat"] += 1
            if src >= 0:
                assert x["dyn"][src][enc.DYN_NAMES.index("has_legal_action")] == 1.0
    assert seen["play"] and seen["combat"]


def test_copies_of_one_card_encode_identically():
    for env, seat in _decisions():
        x = enc.encode_decision(env, seat)
        hand = [
            i for i, z in enumerate(x["zones"]) if enc.ENTITY_ZONES[z] == "own_hand"
        ]
        by_code = {}
        for i in hand:
            by_code.setdefault(x["codes"][i], []).append(i)
        for rows in by_code.values():
            for i in rows[1:]:
                assert (x["dyn"][i] == x["dyn"][rows[0]]).all()


def test_card_table_rows_are_stable():
    table = enc.CardTable(["1-001H", "1-002R"])
    assert table.add_code("1-001H") == 0
    assert table.rows_for(["1-002R", "1-001H"]).tolist() == [1, 0]
    assert table.matrix().shape == (2, enc.CARD_SIZE)


# ----------------------------------------------------------------------
# Data generation and datasets
# ----------------------------------------------------------------------
def test_data_seed_space_is_disjoint_from_every_recorded_space():
    seeds = []
    for block in (0, 1, pd.CALIBRATION_SPACE_BLOCK):
        for condition in distill.CONDITIONS:
            for kind in distill.KINDS:
                for k in (0, distill.KIND_STRIDE - 1):
                    seeds.append(distill.game_seed(block, condition, kind, k))
    assert len(set(seeds)) == len(seeds)
    spaces = list(ladder.RECORDED_SPACES) + [
        (ladder.LADDER_SPACE, ladder.LADDER_SPACE + 10 * ladder.BLOCK_STRIDE)
    ]
    for seed in seeds:
        for low, high in spaces:
            assert not low <= seed < high
    with pytest.raises(ValueError):
        distill.game_seed(0, "same_FFX", "selfplay", distill.KIND_STRIDE)


def test_generation_schedule_balances_seats_and_first_player():
    tasks = distill.tasks_for(0, {"selfplay": 4, "vs_snapshot": 4}, ("same_FFX",))
    selfplay = [t for t in tasks if t["kind"] == "selfplay"]
    versus = [t for t in tasks if t["kind"] == "vs_snapshot"]
    assert all(t["teacher_seats"] == [0, 1] for t in selfplay)
    assert Counter(t["first_player"] for t in selfplay) == {0: 2, 1: 2}
    combos = Counter((t["teacher_seats"][0], t["first_player"]) for t in versus)
    assert combos == {(0, 0): 1, (1, 0): 1, (0, 1): 1, (1, 1): 1}
    assert all(t["sub_decisions"] == "heuristic" for t in tasks)
    assert tasks[0]["teacher"] == distill.TEACHER
    assert distill.TEACHER["early_stop"] is False and distill.TEACHER["verify"] is True


@pytest.fixture(scope="module")
def snapshot_w():
    return phase2g.load_snapshot(phase2g.DEFAULT_SNAPSHOT)[0]


@pytest.fixture(scope="module")
def tiny_games(tmp_path_factory, snapshot_w):
    teacher = dict(distill.TEACHER, iterations=3)
    out = tmp_path_factory.mktemp("distill-games")
    tasks = distill.tasks_for(
        9, {"selfplay": 1, "vs_snapshot": 2}, ("same_FFVII",), teacher=teacher
    )
    records = [distill.play_task(t, snapshot_w, games_dir=out) for t in tasks]
    return records, out


def test_teacher_records_visit_counts_for_its_own_decisions(tiny_games):
    records, _out = tiny_games
    for record in records:
        assert not record["aborted"] and record["crash"] is None
        assert record["decisions"]
        for decision in record["decisions"]:
            assert decision["seat"] in record["teacher_seats"]
            assert len(decision["keys"]) >= 2
            # Every iteration adds one root visit; copies of a card share one.
            unique = dict(zip(decision["keys"], decision["visits"]))
            assert sum(unique.values()) == record["teacher"]["iterations"]
            best = max(unique.values())
            chosen_key = decision["keys"][decision["chosen"]]
            assert unique[chosen_key] == best
        stats = record["search"]
        for seat in record["teacher_seats"]:
            s = stats[str(seat)]
            assert s["verified_searches"] == s["searches"] > 0
            assert s["contamination"] == s["known_opponent_cards_kept"] == 0


def test_game_records_replay_and_generation_is_reproducible(tiny_games, snapshot_w):
    records, out = tiny_games
    for record in records:
        assert distill.verify_game_record(record, out)
        assert (out / f"{record['id']}.record.json.gz").exists()
    task = {k: records[1][k] for k in distill.make_task(0, "same_FFX", "selfplay", 0)}
    again = distill.play_task(task, snapshot_w)
    for field in ("actions", "decisions", "winner", "record_digest"):
        assert again[field] == records[1][field]


def test_replay_encode_checks_keys_and_attaches_outcomes(tiny_games):
    records, _out = tiny_games
    items = distill.replay_encode(records[0])
    assert len(items) == len(records[0]["decisions"])
    for item in items:
        assert item["outcome"] == distill.outcome_for(records[0], item["seat"])
        assert len(item["group"]) == len(item["visits"])
    broken = json.loads(json.dumps(records[0]))
    broken["decisions"][0]["keys"] = list(reversed(broken["decisions"][0]["keys"]))
    with pytest.raises(RuntimeError):
        distill.replay_encode(broken)


def test_dataset_round_trip_is_hashed(tiny_games, tmp_path):
    records, _out = tiny_games
    data = distill.build_dataset(records)
    n = sum(len(r["decisions"]) for r in records)
    assert len(data["outcome"]) == n
    assert data["ent_offsets"][-1] == len(data["ent_rows"])
    assert data["act_offsets"][-1] == len(data["act_type"])
    manifest = distill.save_dataset(data, tmp_path / "ds", meta={"note": "t"})
    loaded, man = distill.load_dataset(tmp_path / "ds")
    assert man["sha256"] == manifest["sha256"] and man["decisions"] == n
    assert (loaded["act_visits"] == data["act_visits"]).all()
    dense = distill.dense(loaded, np.arange(n))
    assert np.allclose(dense["target"].sum(-1), 1.0)
    (tmp_path / "ds.npz").write_bytes((tmp_path / "ds.npz").read_bytes() + b"x")
    with pytest.raises(ValueError):
        distill.load_dataset(tmp_path / "ds")


def test_validation_split_is_by_whole_game():
    ids = [f"b1-same_FFX-selfplay-{k}" for k in range(2000)]
    flags = [distill.is_validation(i) for i in ids]
    assert flags == [distill.is_validation(i) for i in ids]
    assert 0.07 < sum(flags) / len(flags) < 0.13


# ----------------------------------------------------------------------
# Network (torch)
# ----------------------------------------------------------------------
@pytest.fixture(scope="module")
def torch_net():
    torch = pytest.importorskip("torch")
    from crystalvision.simulation.learning import network as net

    net.cpu_inference_mode(1)
    torch.manual_seed(0)
    model = net.DistillNet(net.NetConfig(d_model=32, layers=1, heads=2, ff=64)).eval()
    return net, model


def test_network_scores_identical_actions_identically_and_is_deterministic(torch_net):
    net, model = torch_net
    evaluator = net.NetworkEvaluator(model)
    for env, seat in _decisions(12):
        x = enc.encode_decision(env, seat)
        logits, value = evaluator.evaluate(x)
        again, value2 = net.NetworkEvaluator(model).evaluate(x)
        assert logits.tobytes() == again.tobytes() and value == value2
        assert 0.0 < value < 1.0
        keys = [ismcts.action_key(env, a) for a in env.legal_actions]
        for i, key in enumerate(keys):
            for j in range(i):
                if keys[j] == key:
                    assert logits[i] == logits[j]


def test_network_is_permutation_equivariant_over_the_hand(torch_net):
    net, model = torch_net
    env, seat = _with_hand(2)
    x = enc.encode_decision(env, seat)
    hand = [i for i, z in enumerate(x["zones"]) if enc.ENTITY_ZONES[z] == "own_hand"]
    perm = list(range(len(x["codes"])))
    perm[hand[0]], perm[hand[1]] = perm[hand[1]], perm[hand[0]]
    inverse = np.argsort(perm)
    y = dict(x)
    y["codes"] = [x["codes"][p] for p in perm]
    y["zones"] = x["zones"][perm]
    y["dyn"] = x["dyn"][perm]
    y["act_src"] = np.where(x["act_src"] >= 0, inverse[x["act_src"]], -1).astype(
        np.int16
    )
    y["act_tgt"] = np.where(x["act_tgt"] >= 0, inverse[x["act_tgt"]], -1).astype(
        np.int16
    )
    evaluator = net.NetworkEvaluator(model)
    a, va = evaluator.evaluate(x)
    b, vb = evaluator.evaluate(y)
    assert np.allclose(a, b, atol=1e-5) and abs(va - vb) < 1e-5


def test_group_log_probs_sum_copies_of_one_card(torch_net):
    import torch

    net, _model = torch_net
    logits = torch.tensor([[0.0, 0.0, 1.0, net.NEG_INF]])
    group = torch.tensor([[0, 0, 1, 0]])
    mask = torch.tensor([[True, True, True, False]])
    logp = net.group_log_probs(logits, group, mask, 4)
    p = torch.softmax(logits[:, :3], -1)[0]
    assert torch.allclose(logp[0, 0].exp(), p[0] + p[1])
    assert torch.allclose(logp[0, 1].exp(), p[2])


def test_network_policy_plays_only_legal_actions_and_never_trains(
    torch_net, snapshot_w
):
    net, model = torch_net
    policy = net.NetworkPolicy(model, seed=0)
    with pytest.raises(ValueError):
        policy.training = True
    policy.training = False
    env, policies = _env("same_FFX", TEST_SPACE + 4, 0)
    policies[0] = policy
    steps = 0
    while not env.game.over and steps < 400:
        seat = env.possible_agents.index(env.agent_selection)
        actions = env.legal_actions
        index = policies[seat].choose_index(env, seat)
        assert 0 <= index < len(actions)
        if seat == 0 and len(actions) == 1:
            assert policy.last_logits is None
        env.step(index)
        steps += 1
    assert policy.stats["network_calls"] > 0
    assert (
        policy.stats["decisions"]
        == policy.stats["network_calls"] + policy.stats["single_action"]
    )


def test_checkpoint_round_trip_and_tamper_checks(torch_net, tmp_path):
    net, model = torch_net
    table = enc.CardTable(["1-001H", "1-002R"])
    side = net.save_checkpoint(model, tmp_path / "net", table, meta={"seed": 7})
    assert side["seed"] == 7 and side["encoder"]["spec_sha256"] == enc.spec_hash()
    assert side["card_vocabulary"] == ["1-001H", "1-002R"]
    loaded, sidecar = net.load_checkpoint(tmp_path / "net")
    env, seat = _decision("same_FFVII", TEST_SPACE + 5, 12)
    x = enc.encode_decision(env, seat)
    a, va = net.NetworkEvaluator(model).evaluate(x)
    b, vb = net.NetworkEvaluator(loaded).evaluate(x)
    assert a.tobytes() == b.tobytes() and va == vb
    data = json.loads((tmp_path / "net.json").read_text())
    data["encoder"]["spec_sha256"] = "0" * 64
    (tmp_path / "net.json").write_text(json.dumps(data))
    with pytest.raises(ValueError):
        net.load_checkpoint(tmp_path / "net")
    net.save_checkpoint(model, tmp_path / "net", table)
    (tmp_path / "net.pt").write_bytes((tmp_path / "net.pt").read_bytes() + b"x")
    with pytest.raises(ValueError):
        net.load_checkpoint(tmp_path / "net")


def test_ladder_network_player_builds_and_plays(torch_net, tmp_path, monkeypatch):
    net, model = torch_net
    table = enc.CardTable(["1-001H"])
    net.save_checkpoint(model, tmp_path / "ladder_net", table)
    monkeypatch.setattr(ladder, "WEIGHTS", tmp_path)
    ladder._network_evaluator.cache_clear()
    with pytest.raises(ValueError):
        ladder.Player("net_x", "network")
    player = ladder.Player(
        "net_x", "network", sub_decisions="heuristic", weights="ladder_net.pt"
    )
    assert not player.searching
    policy = ladder.make_policy(player, 3)
    assert isinstance(policy, net.NetworkPolicy) and not policy.training
    a, b = ladder.canonical(player, ladder.REGISTRY["random_heur"])
    first = ladder.play_one(a, b, "same_FFVII", "dev", 0)
    again = ladder.play_one(a, b, "same_FFVII", "dev", 0)
    for key in ("a_won", "b_won", "draw", "steps", "turns", "seed", "a_seat"):
        assert first[key] == again[key]
    ladder._network_evaluator.cache_clear()


def test_registered_network_player_uses_the_committed_checkpoint(torch_net):
    net, _model = torch_net
    player = ladder.REGISTRY["network_heur"]
    assert player.kind == "network" and player.sub_decisions == "heuristic"
    assert player.weights == ladder.DISTILL_NET
    assert player.id not in ladder.DEFAULT_PLAYERS
    _model, sidecar = net.load_checkpoint(ladder.WEIGHTS / player.weights)
    assert sidecar["seed"] == 25 and sidecar["sub_decisions"] == "heuristic"
    assert sidecar["weights_sha256"] == player.weights_sha256
    ladder._network_evaluator.cache_clear()
    policy = ladder.make_policy(player, 1)
    env, seat = _decision("same_FFXIII", TEST_SPACE + 6, 20)
    assert 0 <= policy.choose_index(env, seat) < len(env.legal_actions)
    ladder._network_evaluator.cache_clear()


def test_training_lowers_the_loss_on_a_tiny_dataset(torch_net, tiny_games):
    net, _model = torch_net
    records, _out = tiny_games
    data = distill.build_dataset(records)
    model, metrics = distill.train_network(
        data,
        seed=3,
        config=net.NetConfig(d_model=32, layers=1, heads=2, ff=64),
        epochs=8,
        batch_size=16,
        lr=3e-3,
        val_fraction=0.0,
        patience=8,
        device="cpu",
        log=None,
    )
    history = metrics["history"]
    assert history[-1]["train_loss"] < history[0]["train_loss"]
    assert metrics["best_epoch"] >= 1 and not model.training
    _again, chosen = distill.train_network(
        data,
        seed=3,
        config=net.NetConfig(d_model=32, layers=1, heads=2, ff=64),
        epochs=2,
        batch_size=16,
        val_fraction=0.5,
        select="val_policy_ce",
        target="chosen",
        value_target="root",
        value_refit=True,
        value_epochs=3,
        device="cpu",
        log=None,
    )
    best = min(r["val_policy_ce"] for r in chosen["history"])
    assert chosen["best"]["val_policy_ce"] == best
    assert chosen["settings"]["target"] == "chosen"
    refit = chosen["value_refit"]
    assert refit["best_val_value_bce"] <= refit["joint_val_value_bce"]
    assert refit["best_val_value_bce"] == min(
        [refit["joint_val_value_bce"]] + [r["val_value_bce"] for r in refit["history"]]
    )
    with pytest.raises(ValueError):
        distill.train_network(data, seed=3, select="nonsense", log=None)
    with pytest.raises(ValueError):
        distill.train_network(data, seed=3, target="sharpen0", log=None)
    with pytest.raises(ValueError):
        distill.train_network(data, seed=3, value_target="nonsense", log=None)


def test_value_targets_use_the_root_value_of_the_deciding_seat(tiny_games):
    records, _out = tiny_games
    data = distill.build_dataset(records)
    batch = distill.dense(data, np.arange(len(data["outcome"])))
    i = 0
    for record in records:
        for decision in record["decisions"]:
            # Root value = summed rewards / summed visits over distinct keys
            # (copies of one card share a key and its node).
            keys = decision["keys"]
            visits = sum(dict(zip(keys, decision["visits"])).values())
            rewards = sum(dict(zip(keys, decision["rewards"])).values())
            assert batch["root_value"][i] == pytest.approx(rewards / visits, abs=1e-6)
            i += 1
    assert i == len(batch["root_value"])
    assert ((0 <= batch["root_value"]) & (batch["root_value"] <= 1)).all()
    mix = distill.value_targets(batch, "mix")
    assert np.allclose(mix, (batch["outcome"] + batch["root_value"]) / 2)
    assert distill.value_targets(batch, "outcome") is batch["outcome"]
    with pytest.raises(ValueError):
        distill.value_targets(batch, "nonsense")


def test_policy_targets():
    share = np.array([[0.5, 0.3, 0.2, 0.0], [0.25, 0.75, 0.0, 0.0]], np.float32)
    chosen = np.array([1, 1])
    assert distill.policy_target(share, chosen, "visits") is share
    one_hot = distill.policy_target(share, chosen, "chosen")
    assert one_hot.tolist() == [[0, 1, 0, 0], [0, 1, 0, 0]]
    sharp = distill.policy_target(share, chosen, "sharpen0.5")
    assert np.allclose(sharp.sum(1), 1.0) and sharp[0, 3] == 0.0
    assert np.allclose(sharp[0, :3], np.array([25, 9, 4]) / 38)
    with pytest.raises(ValueError):
        distill.policy_target(share, chosen, "argmax")


def test_module_imports_and_tests_skip_without_torch():
    code = (
        "import sys; sys.modules['torch'] = None\n"
        "from crystalvision.simulation.learning import network as net, encoder, distill\n"
        "assert not net.TORCH_AVAILABLE\n"
        "try:\n"
        "    net.NetworkPolicy(None)\n"
        "except net.TorchUnavailable:\n"
        "    print('ok')\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO,
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(REPO), "PATH": "/usr/bin:/bin"},
        check=True,
    )
    assert out.stdout.strip() == "ok"
    skipped = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.modules['torch'] = None; import pytest; "
            "sys.exit(pytest.main(['-q', '-p', 'no:cacheprovider', '-n0', "
            "'tests/test_simulation_distill.py', '-k', 'torch_free_probe or "
            "network_policy_plays_only_legal']))",
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
        env={
            "PYTHONPATH": str(REPO),
            "PATH": "/usr/bin:/bin",
            "SDL_VIDEODRIVER": "dummy",
        },
    )
    assert skipped.returncode == 0, skipped.stdout[-2000:]
    assert "skipped" in skipped.stdout


# ----------------------------------------------------------------------
# Guided search (Stage 2)
# ----------------------------------------------------------------------
def test_guided_search_is_legal_verified_reproducible_and_leak_free(torch_net):
    from crystalvision.simulation.learning import guided

    net, model = torch_net
    evaluator = net.NetworkEvaluator(model)
    env, seat = _decision("starter_mix", TEST_SPACE + 6, 40)
    before = fingerprint(env.game)
    outcomes = []
    for variant in range(3):
        sim = clone(env)
        if variant:
            _permute_hidden(sim, seat, random.Random(300 + variant))
        policy = guided.GuidedISMCTSPolicy(
            evaluator, iterations=12, seed=11, verify=True
        )
        index = policy.choose_index(sim, seat)
        assert 0 <= index < len(sim.legal_actions)
        assert policy.stats["verified_searches"] == policy.stats["searches"] == 1
        assert policy.stats["contamination"] == 0
        root_visits = sum(v for v, _r in policy.last_root.values())
        assert root_visits == 12  # Gumbel halving spends exactly the budget
        outcomes.append((index, policy.last_root))
    assert outcomes[0] == outcomes[1] == outcomes[2]
    assert fingerprint(env.game) == before
    puct = guided.GuidedISMCTSPolicy(evaluator, iterations=8, seed=1, root="puct")
    assert 0 <= puct.choose_index(clone(env), seat) < len(env.legal_actions)
    with pytest.raises(ValueError):
        guided.GuidedISMCTSPolicy(evaluator, root="other")


# ----------------------------------------------------------------------
# Runner
# ----------------------------------------------------------------------
def test_cli_defaults_are_the_registered_protocol():
    args = pd.build_parser().parse_args(["--out", "x"])
    assert args.seeds == [25, 26, 27]
    assert args.data_blocks == pd.PROTOCOL["data_blocks"] == [0, 1]
    assert pd.block_games(args, 0) == {"selfplay": 32, "vs_snapshot": 32}
    assert pd.block_games(args, 1) == {"selfplay": 64, "vs_snapshot": 64}
    assert len(pd.data_tasks(args)) == 5 * (32 + 32 + 64 + 64)
    one = pd.build_parser().parse_args(["--out", "x", "--selfplay-games", "2"])
    assert pd.block_games(one, 1)["selfplay"] == 2
    pd.check_settings(one)
    for bad in (["--selfplay-games", "1", "2", "3"], ["--data-blocks", "1", "1"]):
        with pytest.raises(ValueError):
            pd.check_settings(pd.build_parser().parse_args(["--out", "x", *bad]))
    assert pd.TRAINING["target"] == "chosen" and pd.TRAINING["value_refit"] is True
    assert pd.TRAINING["select"] == "val_policy_ce"
    assert pd.TRAINING["value_target"] == "root"
    assert args.iterations == ismcts.ITERATIONS == 50
    assert args.exploration == ismcts.EXPLORATION
    assert args.snapshot_games_per_order == 50 and args.opponent_seeds == 5
    assert args.search_games_per_order == pd.PROTOCOL["search_games_per_order"]
    assert pd.SUB_DECISIONS == "heuristic"
    assert args.stages == list(pd.STAGES)


def test_baseline_is_td_lambda_random_cards_under_heuristic_sub_decisions():
    from crystalvision.simulation.learning import phase_td

    args = pd.build_parser().parse_args(["--out", "x"])
    argv = pd.baseline_argv(args)
    parsed = phase_td.build_parser().parse_args(argv)
    assert parsed.algorithms == ["td_lambda"] and parsed.train_opponents == ["random"]
    assert parsed.arms == ["cards"] and parsed.sub_decisions == "heuristic"
    assert parsed.seeds == [25, 26, 27] and parsed.games == 500
    assert parsed.eval_games == 500 and parsed.opponent_seeds == 5
    default = phase_td.build_parser().parse_args(["--out", "x"])
    assert default.sub_decisions is None  # verified runs keep their defaults


def test_holdout_schedule_is_the_greedy_eval_schedule():
    ours = pd.holdout_games("same_FFX", "snapshot", 5, 50)
    theirs = pi.game_schedule("same_FFX", 25, "snapshot", 5, 50)
    keys = ("opp", "order", "g", "game_seed")
    assert [tuple(o[k] for k in keys) for o in ours] == [
        tuple(t[k] for k in keys) for t in theirs
    ]


def test_per_game_eval_matches_greedy_eval_g_under_heuristic(snapshot_w):
    from crystalvision.simulation.learning import phase1 as p1

    pd._init_worker(snapshot_w)
    task = {"policy": "snapshot_mirror", "seed": 25, "sub_decisions": "heuristic"}
    games = pd.holdout_games("starter_mix", "snapshot", 1, 3)
    records = [pd.play_eval_game(task, game) for game in games]
    expected = phase2g.greedy_eval_g(
        p1.frozen(phase2g.SNAPSHOT_ARM, snapshot_w, 25),
        "starter_mix",
        3,
        (0,),
        pd.FINAL_SPACE,
        "forget",
        "snapshot",
        snapshot_w,
        sub_decisions="heuristic",
    )
    summary = pd.summarize(records)
    assert (summary["wins"], summary["games"]) == (expected["wins"], expected["games"])
    assert summary["mean_steps"] == expected["mean_steps"]


def test_sub_decisions_reach_the_game_only_when_asked(snapshot_w):
    decks, pair, label = ext.game_decks("same_FFX", TEST_SPACE + 7, 0)
    policies = [RandomPolicy(1), RandomPolicy(2)]
    plain = ext.play_game(decks, pair, policies, seed=TEST_SPACE + 7, label=label)
    assert plain.sub_decisions["targets"] == ["deterministic", "deterministic"]
    policies = [RandomPolicy(1), RandomPolicy(2)]
    heur = ext.play_game(
        decks,
        pair,
        policies,
        seed=TEST_SPACE + 7,
        label=label,
        sub_decisions="heuristic",
    )
    assert heur.sub_decisions["targets"] == ["heuristic", "heuristic"]


def test_gate_and_replay_evidence_rules(tmp_path):
    analysis = {
        "paired_ci95": [0.01, 0.05],
        "pooled_diff": 0.03,
        "conditions_a_ahead_2_of_3": 3,
    }
    assert pd.gate(analysis, True, True)["pass"]
    assert not pd.gate(analysis, False, True)["pass"]
    assert not pd.gate({**analysis, "paired_ci95": [-0.01, 0.05]}, True, True)["pass"]
    assert not pd.gate({**analysis, "conditions_a_ahead_2_of_3": 2}, True, True)["pass"]
    groups = (
        "eval_games",
        "search_games",
        "baseline_selections",
        "data_games",
        "checkpoints",
    )
    for seed in ("0", "2"):
        body = {
            "pythonhashseed": seed,
            "all_match": True,
            **{k: [{"match": True}] for k in groups},
        }
        (tmp_path / f"replay-pythonhashseed{seed}.json").write_text(json.dumps(body))
    assert pd.replay_evidence(tmp_path)["pass"]
    (tmp_path / "replay-pythonhashseed2.json").unlink()
    assert not pd.replay_evidence(tmp_path)["pass"]


def test_game_paired_difference():
    def game(k, won):
        return {
            "condition": "c",
            "opponent": "snapshot",
            "opp": 0,
            "order": "first",
            "g": k,
            "won": won,
            "aborted": False,
        }

    a = [game(0, True), game(1, True), game(2, False)]
    b = [game(0, False), game(1, True), game(2, False), game(3, True)]
    out = pd.game_paired(a, b)
    assert out["games"] == 3 and out["a_only_wins"] == 1 and out["b_only_wins"] == 0
    assert out["mean_diff"] == pytest.approx(1 / 3)


def test_tiny_runner_end_to_end(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setitem(pd.TRAINING, "epochs", 2)
    monkeypatch.setattr(pd, "CALIBRATION_GAMES", 1)
    out = tmp_path / "run"
    common = [
        "--out",
        str(out),
        "--data-blocks",
        "9",
        "--selfplay-games",
        "1",
        "--snapshot-games",
        "1",
        "--conditions",
        "same_FFX",
        "--iterations",
        "2",
        "--seeds",
        "25",
        "--opponent-seeds",
        "1",
        "--snapshot-games-per-order",
        "1",
        "--random-games-per-order",
        "1",
        "--search-games-per-order",
        "1",
        "--baseline-games",
        "10",
        "--baseline-check-games",
        "1",
        "--workers",
        "0",
    ]
    stages = ["data", "encode", "train", "eval", "search", "replay", "analyze"]
    assert pd.main(common + ["--stages", *stages]) == 0
    analysis = json.loads((out / "analysis.json").read_text())
    assert analysis["safety"]["data_aborted"] == 0
    assert (
        analysis["safety"]["search_verified"] == analysis["safety"]["search_searches"]
    )
    assert analysis["dataset"]["decisions"] > 0
    assert analysis["stage2"]["guided_iter"]["games"] == 2
    replay = (
        json.loads((out / "replay-pythonhashseedNone.json").read_text())
        if (out / "replay-pythonhashseedNone.json").exists()
        else json.loads(next(out.glob("replay-*.json")).read_text())
    )
    assert replay["eval_games_all_match"] and replay["search_games_all_match"]
    assert replay["data_games_all_match"] and replay["checkpoints_all_match"]
    with gzip.open(next((out / "data" / "records").glob("*.gz")), "rt") as handle:
        assert json.loads(handle.read())["format"] == "crystalvision.game-record"
