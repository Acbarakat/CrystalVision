"""Phase 1 pre-training: card features, reveal modes, init, checkpoints."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("pettingzoo")

from crystalvision.simulation.engine.actions import Attack, EndTurn, PlayCard
from crystalvision.simulation.engine.cards import load_card_database
from crystalvision.simulation.engine.rules import Game
from crystalvision.simulation.engine.state import Permanent
from crystalvision.simulation.envs.pettingzoo import DiscardOne
from crystalvision.simulation.learning import phase1
from crystalvision.simulation.learning.decks import DECK_SIZE
from crystalvision.simulation.learning.features import (
    FEATURE_NAMES,
    FEATURE_SIZE,
    action_features,
)
from crystalvision.simulation.learning.linear_q import LinearQAgent
from crystalvision.simulation.learning.phase1_features import (
    DECK_FEATURES,
    DECK_START,
    HAND_SIZE,
    HAND_START,
    PHASE1_FEATURE_SIZE,
    Phase1Featurizer,
    opus1_codes,
    phase1_feature_names,
)

from .test_simulation_ui import make_deck

SUMMONS_X_ATTACK = DECK_START + 2


@pytest.fixture(scope="module")
def opus():
    cards = [c for c in load_card_database() if c.code.startswith("1-")]
    return {
        kind: [c for c in cards if c.card_type == kind]
        for kind in ("Forward", "Backup", "Summon")
    }


def _game(opus, opp_summons=2):
    """Seat 0 holds Forward, Forward, Backup and has a Forward on the field;
    seat 1 holds ``opp_summons`` Summons and one Backup."""
    game = Game([make_deck("A"), make_deck("B")], seed=3)
    me, them = game.state.players
    fwd, bkp, smn = opus["Forward"], opus["Backup"], opus["Summon"]
    me.hand = [fwd[0], fwd[0], bkp[0]]
    me.forwards = [Permanent(fwd[1], entered_turn=0)]
    them.hand = list(smn[:opp_summons]) + [bkp[1]]
    return game


def test_feature_layout_extends_phase0():
    names = phase1_feature_names()
    assert len(names) == PHASE1_FEATURE_SIZE == FEATURE_SIZE + HAND_SIZE + 3 == 240
    assert names[:FEATURE_SIZE] == FEATURE_NAMES
    assert names[HAND_START:DECK_START] == tuple(f"hand_{c}" for c in opus1_codes())
    assert (
        names[DECK_START:]
        == DECK_FEATURES
        == (
            "my_deck_frac",
            "opp_deck_frac",
            "opp_hand_summons_x_attack",
        )
    )
    assert len(set(names)) == len(names)


def test_phi_keeps_phase0_block_and_removes_the_played_card(opus):
    game = _game(opus)
    feats = Phase1Featurizer(game, 0, "forget")
    index = {c: i for i, c in enumerate(opus1_codes())}
    fwd, bkp = opus["Forward"][0].code, opus["Backup"][0].code
    for action in (PlayCard(0), PlayCard(2), DiscardOne(1), EndTurn(), Attack(0)):
        phi = feats.phi(action)
        assert phi.shape == (PHASE1_FEATURE_SIZE,) and np.all(np.isfinite(phi))
        assert np.allclose(phi[:FEATURE_SIZE], action_features(game, 0, action))
        me, them = game.state.players
        assert phi[DECK_START] == len(me.deck) / DECK_SIZE
        assert phi[DECK_START + 1] == len(them.deck) / DECK_SIZE
    hand = lambda a: feats.phi(a)[HAND_START:DECK_START]  # noqa: E731
    full = np.zeros(HAND_SIZE)
    full[index[fwd]], full[index[bkp]] = 2 / 3, 1 / 3
    assert np.allclose(hand(EndTurn()), full)
    played_fwd = full.copy()
    played_fwd[index[fwd]] = 1 / 3
    assert np.allclose(hand(PlayCard(0)), played_fwd)
    assert np.allclose(hand(DiscardOne(1)), played_fwd)
    played_bkp = full.copy()
    played_bkp[index[bkp]] = 0
    assert np.allclose(hand(PlayCard(2)), played_bkp)


def test_summons_feature_follows_the_reveal_mode(opus):
    game = _game(opus, opp_summons=2)
    them = game.state.players[1]

    def value(mode, action=Attack(0)):
        return Phase1Featurizer(game, 0, mode).phi(action)[SUMMONS_X_ATTACK]

    assert value("all") == pytest.approx(2 / 5)
    assert value("all", EndTurn()) == 0  # only attack-type actions carry it
    assert value("forget") == 0
    assert value("persist") == 0  # nothing legally seen yet
    game.reveal_cards(1, "hand", (0,), [them.hand[0]])
    assert value("persist") == pytest.approx(1 / 5)
    assert value("forget") == 0
    game.look_at_hand(0, 1)
    assert value("persist") == pytest.approx(2 / 5)
    # Seat 1 has seen nothing of seat 0's hand.
    assert Phase1Featurizer(game, 1, "persist").summons == 0
    # A known card that leaves the hand is forgotten (CR 7.4).
    them.hand.pop(0)
    assert value("persist") == pytest.approx(1 / 5)


def test_learner_feature_names_drive_save_and_load(tmp_path):
    assert LinearQAgent.feature_names() == FEATURE_NAMES
    assert phase1.Phase1LinearQAgent.feature_names() == phase1_feature_names()
    agent = phase1.Phase1LinearQAgent(
        seed=0,
        weights=np.linspace(-0.5, 0.5, PHASE1_FEATURE_SIZE),
        weight_average=True,
        avg_beta=0.1,
    )
    agent.w_avg = np.linspace(0.25, -0.25, PHASE1_FEATURE_SIZE)
    path = tmp_path / "p1.json"
    agent.save(path)
    data = json.loads(path.read_text())
    assert data["features"] == list(phase1_feature_names())
    loaded = phase1.Phase1LinearQAgent.load(path)
    assert np.array_equal(loaded.w, agent.w)
    assert np.array_equal(loaded.w_avg, agent.w_avg)
    with pytest.raises(ValueError, match="feature schema"):
        LinearQAgent.load(path)
    base = tmp_path / "base.json"
    LinearQAgent(seed=0, weight_average=True).save(base)
    with pytest.raises(ValueError, match="feature schema"):
        phase1.Phase1LinearQAgent.load(base)


def test_default_init_is_the_committed_weights_avg():
    data = json.loads(phase1.DEFAULT_INIT.read_text())
    w, prov = phase1.load_phase0_init(phase1.DEFAULT_INIT)
    assert np.array_equal(w, [data["weights_avg"][n] for n in FEATURE_NAMES])
    assert prov["vector"] == "weights_avg"
    assert prov["commit"] == data["commit"] and prov["condition"] == "starter_mix"
    assert prov["final_eval"]["scored_with"] == "weights_avg"
    raw, prov = phase1.load_phase0_init(phase1.DEFAULT_INIT, "weights")
    assert np.array_equal(raw, [data["weights"][n] for n in FEATURE_NAMES])
    assert prov["vector"] == "weights" and not np.array_equal(raw, w)


def test_init_without_weights_avg_is_an_error_not_a_fallback(tmp_path):
    # A Phase 0 result file from before weights_avg was saved.
    path = tmp_path / "old.json"
    path.write_text(json.dumps({"weights": dict.fromkeys(FEATURE_NAMES, 0.5)}))
    with pytest.raises(ValueError, match="no 'weights_avg'"):
        phase1.load_phase0_init(path)
    w, prov = phase1.load_phase0_init(path, "weights")
    assert np.all(w == 0.5) and prov == {"path": str(path), "vector": "weights"}
    path.write_text(json.dumps({"features": ["x"], "weights_avg": {"x": 1.0}}))
    with pytest.raises(ValueError, match="feature schema"):
        phase1.load_phase0_init(path)


def _args(tmp_path, **over):
    args = dict(
        games=4,
        block=2,
        check_games=1,
        eval_games=4,
        opponent_seeds=1,
        seeds=[1],
        traj_dir=None,
        reveal="all",
        alpha=0.05,
        gamma=0.995,
        epsilon=0.1,
        avg_beta=0.001,
        initial_final_eval=False,
        checkpoint_select=False,
        checkpoint_ema=None,
        out=str(tmp_path),
        init_provenance={"vector": "weights_avg"},
        commit="test",
    )
    args.update(over)
    return args


@pytest.fixture(scope="module")
def init_w():
    return phase1.load_phase0_init(phase1.DEFAULT_INIT)[0].tolist()


def test_make_learner_starts_both_vectors_from_the_init(init_w):
    args = SimpleNamespace(**_args(None))
    cards = phase1.make_learner("cards", 1, np.asarray(init_w), args)
    assert np.array_equal(cards.w[:FEATURE_SIZE], init_w)
    assert not cards.w[FEATURE_SIZE:].any()
    assert np.array_equal(cards.w_avg, cards.w)
    assert cards.weight_average and cards.alpha_decay is None
    base = phase1.make_learner("base21", 1, np.asarray(init_w), args)
    assert np.array_equal(base.w, init_w) and np.array_equal(base.w_avg, init_w)


def test_job_checkpoints_keep_raw_and_eval_weights(tmp_path, init_w):
    res = phase1.job("same_FFX", "cards", 1, init_w, _args(tmp_path))
    names = list(phase1_feature_names())
    cps = res["checkpoints"]
    assert [c["after_games"] for c in cps] == [0, 2, 4]
    assert all(list(c["eval_weights"]) == list(c["weights"]) == names for c in cps)
    start = [cps[0]["weights"][n] for n in names]
    assert cps[0]["eval_weights"] == cps[0]["weights"]
    assert start[:FEATURE_SIZE] == init_w and not any(start[FEATURE_SIZE:])
    assert cps[-1]["eval_weights"] == res["weights_avg"]
    assert cps[-1]["weights"] == res["weights"]
    assert res["weights_avg"] != res["weights"]
    assert res["init"] == {"vector": "weights_avg"}

    saved = json.loads((tmp_path / "same_FFX-cards-seed1.weights.json").read_text())
    assert saved["checkpoint"] == "final" and saved["scored_with"] == "weights_avg"
    assert saved["final_eval"] == res["final_eval"] and saved["reveal"] == "all"
    loaded = phase1.Phase1LinearQAgent.load(res["weights_file"])
    assert loaded.weights_avg_dict() == res["weights_avg"]
    assert loaded.weights_dict() == res["weights"]


def test_checkpoint_remedies_leave_the_training_run_unchanged(tmp_path, init_w):
    plain = phase1.job("same_FFX", "cards", 1, init_w, _args(tmp_path))
    res = phase1.job(
        "same_FFX",
        "cards",
        1,
        init_w,
        _args(tmp_path, checkpoint_select=True, checkpoint_ema=0.25),
    )
    remedy_keys = {"checkpoint_select", "checkpoint_ema", "remedy_aborted_games"}
    remedy_keys |= {"remedy_seconds", "seconds"}
    assert "checkpoint_select" not in plain and "checkpoint_ema" not in plain
    assert {k: v for k, v in res.items() if k not in remedy_keys} == {
        k: v for k, v in plain.items() if k != "seconds"
    }
    names = phase1_feature_names()
    cps = res["checkpoints"]

    sel = res["checkpoint_select"]
    best = max(cps[1:], key=lambda c: (c["win_rate"], c["after_games"]))
    assert sel["after_games"] == best["after_games"]
    assert sel["weights"] == best["eval_weights"]
    assert sel["final_eval"]["games"] == 4
    loaded = phase1.Phase1LinearQAgent.load(sel["weights_file"])
    assert loaded.weights_avg_dict() == best["eval_weights"]
    assert loaded.weights_dict() == best["weights"]
    data = json.loads(open(sel["weights_file"]).read())
    assert data["checkpoint"] == "select"
    assert data["after_games"] == sel["after_games"]
    assert data["final_eval"] == sel["final_eval"]

    cema = res["checkpoint_ema"]
    assert cema["rate"] == 0.25
    assert [c["after_games"] for c in cema["checkpoints"]] == [2, 4]

    def vec(d):
        return np.array([d[n] for n in names])

    e1, e2 = (vec(c["eval_weights"]) for c in cps[1:])
    r1, r2 = (vec(c["weights"]) for c in cps[1:])
    assert np.allclose(vec(cema["weights"]), 0.75 * e1 + 0.25 * e2)
    loaded = phase1.Phase1LinearQAgent.load(cema["weights_file"])
    assert loaded.weights_avg_dict() == cema["weights"]  # exactly what was scored
    assert np.allclose(loaded.w, 0.75 * r1 + 0.25 * r2)
    data = json.loads(open(cema["weights_file"]).read())
    assert data["checkpoint"] == "ema" and data["ema_rate"] == 0.25
    assert data["final_eval"] == cema["final_eval"]


def test_base21_ignores_the_reveal_mode(tmp_path, init_w):
    """base21 has no opponent-Hand feature and RandomPolicy reads no hidden
    information, so its games must not depend on the reveal mode."""
    runs = {
        mode: phase1.job(
            "same_FFXIII", "base21", 2, init_w, _args(tmp_path, reveal=mode)
        )
        for mode in ("all", "forget")
    }
    skip = {"reveal", "reveal_log", "seconds"}
    assert {k: v for k, v in runs["all"].items() if k not in skip} == {
        k: v for k, v in runs["forget"].items() if k not in skip
    }


def test_reveal_log_measures_what_each_mode_shows(tmp_path, init_w):
    logs = {
        mode: phase1.job("same_FFX", "cards", 1, init_w, _args(tmp_path, reveal=mode))[
            "reveal_log"
        ]
        for mode in ("all", "persist", "forget")
    }
    for mode, log in logs.items():
        assert set(log) == {"train", "eval"}
        for bucket in log.values():
            assert set(bucket) == set(phase1.REVEAL_LOG_KEYS)
            assert bucket["decisions"] > 0
            assert bucket["known_cards"] <= bucket["opp_hand_cards"]
            assert bucket["reveal_feature_live"] <= bucket["known_summons_nonzero"]
            if mode == "forget":
                assert bucket["known_cards"] == bucket["known_nonempty"] == 0
                assert bucket["known_summons_nonzero"] == 0
            if mode == "all":
                assert bucket["known_cards"] == bucket["opp_hand_cards"] > 0


def test_cards_arm_starts_as_the_phase0_policy(tmp_path, init_w):
    """The 219 card weights start at 0, so before training the cards arm
    plays exactly the Phase 0 policy (same games as base21)."""
    args = _args(tmp_path, games=0, initial_final_eval=True)
    cards = phase1.job("same_FFVII", "cards", 3, init_w, args)
    base = phase1.job("same_FFVII", "base21", 3, init_w, args)
    assert cards["initial_final_eval"] == base["initial_final_eval"]
    assert cards["final_eval"] == base["final_eval"]


def test_committed_phase1_checkpoint_loads_both_weight_sets():
    """weights/phase1_cards_random_opus1_select.json restores w and the scored
    w_avg, with its provenance."""
    path = phase1.DEFAULT_INIT.with_name("phase1_cards_random_opus1_select.json")
    data = json.loads(path.read_text())
    assert data["features"] == list(phase1_feature_names())
    assert data["checkpoint"] == "select" and data["scored_with"] == "weights_avg"
    assert data["reveal"] == "forget" and data["condition"] == "random_opus1"
    assert data["init"]["vector"] == "weights_avg"
    assert {"source", "commit", "after_games", "final_eval"} <= set(data)
    agent = phase1.Phase1LinearQAgent.load(path)
    assert agent.weight_average
    assert agent.weights_avg_dict() == data["weights_avg"]
    assert agent.weights_dict() == data["weights"]
    assert not np.array_equal(agent.w, agent.w_avg)
