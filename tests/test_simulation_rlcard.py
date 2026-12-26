"""The RLCard FFTCG env, driven only through RLCard's own API (issue #88)."""

import ast
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pettingzoo")
pytest.importorskip("rlcard")

import rlcard
from rlcard.agents import RandomAgent

from crystalvision.simulation.decks import load_deck_codes
from crystalvision.simulation.engine.abilities import ActivateAbility, PermanentRef
from crystalvision.simulation.engine.actions import (
    Attack,
    Block,
    EndTurn,
    Pass,
    PlayCard,
)
from crystalvision.simulation.engine.replay import state_digest
from crystalvision.simulation.engine.rules import GameRules
from crystalvision.simulation.engine.state import Permanent
from crystalvision.simulation.envs import rlcard as fftcg
from crystalvision.simulation.envs.pettingzoo import (
    INFO_SET_SIZE,
    DiscardOne,
    FFTCGAECEnv,
    PartyAdd,
    PartyDeclare,
    PartyStart,
)
from crystalvision.simulation.learning import ismcts

from .test_simulation_ui import make_card

DECKS = ["2016_FFVII", "2016_FFX"]
PACKAGE = Path(__file__).parents[1] / "crystalvision"


def make(seed=5, **config):
    return rlcard.make("fftcg", {"seed": seed, "game_decks": DECKS, **config})


def play(env, seed=0, until=None):
    """Random legal ids; yields ``(state, player, id)`` before every step."""
    rng = random.Random(seed)
    state, player = env.reset()
    while not env.is_over():
        action = rng.choice(list(state["legal_actions"]))
        yield state, player, action
        state, player = env.step(action)


def assert_same_state(a, b):
    np.testing.assert_array_equal(a["obs"], b["obs"])
    assert a["legal_actions"] == b["legal_actions"]
    assert a["raw_legal_actions"] == b["raw_legal_actions"]
    assert a["action_record"] == b["action_record"]
    skip = {"encoding", "features"}
    assert {k: v for k, v in a["raw_obs"].items() if k not in skip} == {
        k: v for k, v in b["raw_obs"].items() if k not in skip
    }


# ----------------------------------------------------------------------
# Construction and reset
# ----------------------------------------------------------------------
def test_make_and_reset():
    env = make()
    state, player = env.reset()

    assert (env.num_players, env.num_actions) == (2, fftcg.NUM_ACTIONS)
    assert env.state_shape == [[fftcg.OBS_SIZE]] * 2
    assert player == env.get_player_id() == state["raw_obs"]["turn_player"]
    assert len(state["raw_obs"]["hand"]) == 6  # five, and the first turn's draw
    assert state["obs"].shape == (fftcg.OBS_SIZE,)
    assert state["obs"].dtype == np.float32
    assert state["action_record"] == []


@pytest.mark.parametrize(
    "config, message",
    [
        ({"game_decks": None}, "two decks"),
        ({"game_decks": ["2016_FFVII"]}, "two decks"),
        ({"game_decks": [["1-001H"] * 49, "2016_FFX"]}, "50 cards"),
        ({"game_decks": [[], "2016_FFX"]}, "50 cards"),
        ({"game_decks": [None, "2016_FFX"]}, "a deck is"),
        ({"game_num_players": 3}, "2 players"),
        ({"game_first_player": 2}, "game_first_player"),
        ({"game_observation": "zeros"}, "game_observation"),
        ({"game_reveal": "all"}, "get_perfect_information"),
        ({"game_reveal": "persist"}, "info_set"),
        ({"game_deck": DECKS}, "unknown config"),
    ],
)
def test_bad_config_is_rejected(config, message):
    with pytest.raises(ValueError, match=message):
        make(**config)


def test_limit_break_cards_are_rejected():
    from crystalvision.simulation.engine.cards import load_card_database

    card = next(card for card in load_card_database() if card.limit_break)
    with pytest.raises(ValueError, match="Limit Break"):
        fftcg.resolve_deck([card.code] + ["1-001H"] * 49)


def test_decks_by_name_codes_or_cards_are_the_same():
    codes = load_deck_codes(DECKS[0])
    by_name = fftcg.resolve_deck(DECKS[0])
    assert fftcg.resolve_deck(codes) == by_name == fftcg.resolve_deck(by_name)


def test_same_seed_same_games_and_new_game_on_every_reset():
    runs = []
    for _ in range(2):
        env = make(seed=11)
        games = []
        for _game in range(2):
            trace = [
                (player, action, state["obs"].tobytes())
                for state, player, action in play(env, seed=3)
            ]
            end = state_digest(env.game.engine)
            games.append((trace, end, env.get_payoffs().tolist()))
        runs.append(games)
    assert runs[0] == runs[1]
    assert runs[0][0][0][0][2] != runs[0][1][0][0][2]


def test_first_player():
    seen = set()
    env = make(seed=1)
    for _ in range(12):
        seen.add(env.reset()[1])
    assert seen == {0, 1}
    env = make(seed=1, game_first_player=1)
    assert {env.reset()[1] for _ in range(5)} == {1}


def test_mulligan_agent_is_asked():
    class Mulligans:
        asked = []

        def choose_mulligan(self, game, seat):
            self.asked.append(seat)
            return seat == 1

    env = make(game_mulligan_agent=Mulligans(), game_first_player=0)
    env.reset()
    assert Mulligans.asked == [0, 1]


# ----------------------------------------------------------------------
# Action ids
# ----------------------------------------------------------------------
def test_every_id_has_one_meaning():
    described = [fftcg.describe_action_id(i) for i in range(fftcg.NUM_ACTIONS)]
    assert len(set(described)) == fftcg.NUM_ACTIONS
    assert {d[0] for d in described} == {
        "Pass",
        "EndTurn",
        "PartyStart",
        "PartyDeclare",
        "PlayCard",
        "DiscardOne",
        "Attack",
        "Block",
        "PartyAdd",
        "ActivateAbility",
    }
    for bad in (-1, fftcg.NUM_ACTIONS):
        with pytest.raises(ValueError):
            fftcg.describe_action_id(bad)


def test_ids_name_slots_not_list_positions():
    def ability(number, zone="backups", index=2, prefix="1-001H:"):
        return ActivateAbility(
            f"{prefix}lua-activated{number}", PermanentRef(0, zone, index), None
        )

    cases = {
        Pass(): ("Pass",),
        EndTurn(): ("EndTurn",),
        PlayCard(3): ("PlayCard", 3),
        DiscardOne(4): ("DiscardOne", 4),
        Attack(1): ("Attack", 1),
        Block(2): ("Block", 2),
        PartyStart((0, 1)): ("PartyStart",),
        PartyAdd(5, (0, 5)): ("PartyAdd", 5),
        PartyDeclare((0, 5)): ("PartyDeclare",),
        ability(""): ("ActivateAbility", "backups", 2, 0),
        ability(3, "forwards", 0): ("ActivateAbility", "forwards", 0, 2),
        # Granted abilities never take the slot of the card's own ones.
        ability("", prefix="granted:9-999H:"): ("ActivateAbility", "backups", 2, 7),
    }
    for action, meaning in cases.items():  # alone ...
        assert fftcg.describe_action_id(fftcg.action_ids([action])[0]) == meaning
    ids = fftcg.action_ids(list(cases))  # ... and together
    assert [fftcg.describe_action_id(i) for i in ids] == list(cases.values())


def test_a_slot_outside_the_action_space_is_an_error():
    with pytest.raises(RuntimeError, match="does not fit"):
        fftcg.action_ids([PlayCard(fftcg.HAND_SLOTS)])


def test_illegal_actions_change_nothing():
    env = make()
    state, _player = env.reset()
    before = state_digest(env.game.engine)
    illegal = next(i for i in range(env.num_actions) if i not in state["legal_actions"])

    for action, raw in ((illegal, False), (env.num_actions, False), (Block(0), True)):
        with pytest.raises(ValueError):
            env.step(action, raw_action=raw)
    with pytest.raises(TypeError):
        env.step(1.0)

    assert state_digest(env.game.engine) == before
    assert env.action_recorder == [] and env.timestep == 0


# ----------------------------------------------------------------------
# Whole games
# ----------------------------------------------------------------------
def test_full_games_cover_the_rules_and_stay_consistent():
    kinds, winners, phases, deciders = Counter(), Counter(), set(), set()
    for seed in range(12):
        env = make(seed=seed)
        for state, player, action in play(env, seed=seed):
            legal = state["legal_actions"]
            actions = state["raw_legal_actions"]
            assert legal and len(legal) == len(actions)
            assert list(legal) == fftcg.action_ids(actions)
            assert list(env._get_legal_actions()) == list(legal)
            assert [env._decode_action(i) for i in legal] == actions
            assert env.game.aec.legal_actions == actions
            assert env.get_payoffs().tolist() == [0, 0]
            assert np.isfinite(state["obs"]).all()
            # The other seat gets no hint of what can be played.
            waiting = env.get_state(1 - player)
            assert not waiting["legal_actions"] and not waiting["raw_legal_actions"]

            view = state["raw_obs"]
            assert view["player"] == view["current_player"] == player
            phases.add((view["phase"], view["step"]))
            deciders.add((view["turn_player"] == player, view["phase"]))
            kinds[fftcg.describe_action_id(action)[0]] += 1

        winner = env.game.engine.state.winner
        winners[winner] += 1
        payoffs = env.get_payoffs().tolist()
        assert payoffs == (
            [0, 0] if winner is None else [1 - 2 * winner, 2 * winner - 1]
        )
        for seat in range(2):
            assert not env.get_state(seat)["legal_actions"]
        with pytest.raises(ValueError, match="over"):
            env.step(0)

    assert winners[0] and winners[1]
    for kind in ("PlayCard", "Attack", "Block", "ActivateAbility", "Pass", "EndTurn"):
        assert kinds[kind], kind
    assert kinds["PartyStart"] and kinds["PartyAdd"] and kinds["PartyDeclare"]
    assert kinds["DiscardOne"]
    assert {"main_1", "main_2"} <= {phase for phase, _step in phases}
    assert "blocker_declaration" in {step for _phase, step in phases}
    # Both the turn player and the other seat get to decide.
    assert {mine for mine, _phase in deciders} == {True, False}


def test_rlcard_run_with_random_agents():
    env = make(seed=2)
    np.random.seed(0)
    env.set_agents([RandomAgent(env.num_actions) for _ in range(2)])
    for is_training in (False, True):
        trajectories, payoffs = env.run(is_training=is_training)
        assert sorted(payoffs.tolist()) in ([-1, 1], [0, 0])
        transitions = rlcard.utils.reorganize(trajectories, payoffs)
        assert all(transitions)
        for seat in range(2):
            assert transitions[seat][-1][2] == payoffs[seat]


def test_turn_limit_is_a_draw_and_step_limit_a_truncation():
    env = make(game_rules=GameRules(max_turns=1))
    list(play(env))
    assert env.game.engine.state.draw and not env.game.truncated
    assert env.get_payoffs().tolist() == [0, 0]

    env = make(game_max_steps=7)
    assert len(list(play(env))) == 7
    assert env.is_over() and env.game.truncated
    assert env.get_payoffs().tolist() == [0, 0]
    env.reset()
    assert not env.is_over()


def test_dqn_agent_can_train():
    pytest.importorskip("torch")
    from rlcard.agents.dqn_agent import DQNAgent

    env = make(seed=3, game_observation="info_set", game_max_steps=60)
    agent = DQNAgent(
        num_actions=env.num_actions,
        state_shape=env.state_shape[0],
        mlp_layers=[16],
        replay_memory_init_size=20,
        batch_size=8,
        device="cpu",
    )
    env.set_agents([agent, RandomAgent(env.num_actions)])
    trajectories, payoffs = env.run(is_training=True)
    for transition in rlcard.utils.reorganize(trajectories, payoffs)[0]:
        agent.feed(transition)
    assert agent.train_t > 0
    env.run(is_training=False)


def test_human_style_agents_can_pass_action_objects():
    env = make()
    state, player = env.reset()
    action = state["raw_legal_actions"][0]
    env.step(action, raw_action=True)
    assert env.action_recorder == [(player, action)]


# ----------------------------------------------------------------------
# Hidden information
# ----------------------------------------------------------------------
@pytest.mark.parametrize("observation", fftcg.OBSERVATIONS)
def test_redealing_hidden_cards_never_changes_a_state(observation):
    env = make(seed=4, game_observation=observation)
    checked = 0
    for n, _step in enumerate(play(env, seed=4)):
        if n % 9:
            continue
        for seat in range(2):
            before = env.get_state(seat)
            game = env.game.engine
            players = game.state.players
            saved = [(list(p.hand), list(p.deck)) for p in players]
            ismcts.determinize(game, seat, random.Random(n), "forget")
            after = env.get_state(seat)
            assert_same_state(before, after)
            for player, (hand, deck) in zip(players, saved):
                player.hand[:] = hand
                player.deck[:] = deck
            checked += 1
    assert checked > 10


def test_action_record_hides_the_opponents_hand_slots():
    env = make(seed=6)
    for _step in play(env, seed=6):
        pass
    full = env.action_recorder
    kinds = {type(action) for _player, action in full}
    assert {PlayCard, DiscardOne} <= kinds
    for seat in range(2):
        record = env.get_state(seat)["action_record"]
        assert [r for r in record if r[0] == seat] == [r for r in full if r[0] == seat]
        for _player, action in (r for r in record if r[0] != seat):
            assert not isinstance(action, (PlayCard, DiscardOne, PartyStart, PartyAdd))
        assert (1 - seat, "PlayCard") in record


def test_a_party_being_formed_is_hidden_from_the_opponent():
    env = make(game_first_player=0)
    env.reset()
    game = env.game.engine
    game.state.players[0].forwards = [
        Permanent(make_card(f"F{i}", element="Fire", power=5000), 0) for i in range(3)
    ]
    env.game.aec._actions = env.game.aec._decision_actions()
    env.game._list_actions()
    before = env.get_state(1)
    start = next(a for a in env.game.actions if isinstance(a, PartyStart))
    env.step(start, raw_action=True)
    env.step(next(a for a in env.game.actions if isinstance(a, PartyAdd)), True)
    assert_same_state(before, env.get_state(1))
    assert len(env.game.aec.party_picked) == 1


def test_persist_lists_only_legally_seen_cards():
    env = make(game_observation="info_set", game_reveal={0: "persist"})
    env.reset()
    game = env.game.engine
    assert env.get_state(0)["obs"].shape == (INFO_SET_SIZE,)
    assert env.get_state(0)["raw_obs"]["opponent_hand_known"] == []
    seen = game.state.players[1].hand[2]
    game.reveal_cards(1, "hand", (0,), [seen])
    assert env.get_state(0)["raw_obs"]["opponent_hand_known"] == [seen.code]
    game.reveal_cards(0, "hand", (1,))
    assert env.get_state(1)["raw_obs"]["opponent_hand_known"] == []


def test_perfect_information_has_everything():
    env = make()
    env.reset()
    info = env.get_perfect_information()
    players = env.game.engine.state.players
    assert info["hands"] == [[c.code for c in p.hand] for p in players]
    assert info["decks"] == [[c.code for c in p.deck] for p in players]
    assert info["legal_actions"] == env.game.actions
    assert not {"target", "played_cards", "hand_cards"} & info.keys()


# ----------------------------------------------------------------------
# Observation layout
# ----------------------------------------------------------------------
def test_observation_rows_match_the_zones():
    env = make(seed=3)
    head = fftcg.enc.SCALAR_SIZE + fftcg.enc.POOL_COUNT * fftcg.enc.POOL_SIZE
    for state, _player, _action in play(env, seed=3):
        rows = state["obs"][head:].reshape(-1, fftcg.OBS_ROW_SIZE)
        view = state["raw_obs"]
        own, opponent = view["own"], view["opponent"]
        sizes = [len(view["hand"])]
        for side in (own, opponent):
            sizes += [len(side[z]) for z in ("forwards", "backups", "monsters")]
        sizes.append(len(view["stack"]))
        at = 0
        for size, (_zones, count) in zip(sizes, fftcg.OBS_ROWS):
            present = rows[at : at + count, 0]
            assert present.tolist() == [1.0] * min(size, count) + [0.0] * max(
                0, count - size
            )
            at += count
        if view["stack"]:
            top = view["stack"][-1]
            assert rows[at - 5, 1] == (top["controller"] == view["player"])


# ----------------------------------------------------------------------
# step_back
# ----------------------------------------------------------------------
def test_step_back_restores_the_whole_game():
    env = make(seed=8, allow_step_back=True)
    states, prints = [], []
    for n, (state, _player, _action) in enumerate(play(env, seed=8)):
        if n == 60:
            break
        states.append(state)
        prints.append(state_digest(env.game.engine))
    actions = [action for _player, action in env.action_recorder]
    end = state_digest(env.game.engine)

    # All the way back, then the same actions again: the RNGs came back too.
    for state, before in zip(reversed(states), reversed(prints)):
        restored, player = env.step_back()
        assert player == state["raw_obs"]["player"]
        assert_same_state(restored, state)
        assert state_digest(env.game.engine) == before
    assert env.step_back() is False
    assert env.timestep == 0 and env.action_recorder == []
    for action in actions:
        env.step(action, raw_action=True)
    assert state_digest(env.game.engine) == end


def test_step_back_is_off_by_default():
    env = make()
    env.reset()
    with pytest.raises(RuntimeError, match="allow_step_back"):
        env.step_back()


# ----------------------------------------------------------------------
# Rendering
# ----------------------------------------------------------------------
def test_render_follows_the_current_game(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pytest.importorskip("pygame")
    env = make(seed=1, allow_step_back=True, game_viewer=0)
    env.reset()
    first = env.render()
    assert first.dtype == np.uint8 and first.shape == (1200, 2160, 3)
    env.step(next(iter(env._get_legal_actions())))
    assert (env.render() != first).any()
    env.step_back()
    np.testing.assert_array_equal(env.render(), first)
    env.reset()
    assert (env.render() != first).any()
    env.close()
    env.close()


def test_pettingzoo_wrapper_renders_the_game_after_a_second_reset(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pytest.importorskip("pygame")
    decks = [fftcg.resolve_deck(name) for name in DECKS]

    def frame(*seeds):
        aec = FFTCGAECEnv(decks, render_mode="rgb_array")
        for seed in seeds:
            aec.reset(seed=seed)
            image = aec.render()
        aec.close()
        return image

    np.testing.assert_array_equal(frame(1, 2), frame(2))


# ----------------------------------------------------------------------
# No UNO left
# ----------------------------------------------------------------------
def test_no_uno_and_no_rlcard_in_the_engine():
    banned = ("rlcard.games", "termcolor", "jsondata", "UnoCard", "UnoJudger")
    for path in (PACKAGE / "simulation").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert not [word for word in banned if word in text], path
    for path in (PACKAGE / "simulation" / "engine").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = (
                [alias.name for alias in node.names]
                if isinstance(node, ast.Import)
                else [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            )
            assert not [n for n in names if n.split(".")[0] == "rlcard"], path
            assert not [n for n in names if n.endswith("envs.rlcard")], path
