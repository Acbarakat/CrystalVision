"""Features, game loops, records and replays from the block (#128, phase 5)."""

import copy
import itertools

import numpy as np
import pytest

pytest.importorskip("pettingzoo")
pytest.importorskip("lupa")

from crystalvision.simulation.engine import digest, loop  # noqa: E402
from crystalvision.simulation.engine.abilities import ActivateAbility  # noqa: E402
from crystalvision.simulation.engine.actions import (  # noqa: E402
    Block,
    EndTurn,
    PartyAttack,
    Pass,
    PlayCard,
)
from crystalvision.simulation.engine.agents import RandomAgent  # noqa: E402
from crystalvision.simulation.engine.cards import load_card_database  # noqa: E402
from crystalvision.simulation.engine.clone import clone  # noqa: E402
from crystalvision.simulation.engine.flat import layout as at  # noqa: E402
from crystalvision.simulation.engine.flat import play, shadow  # noqa: E402
from crystalvision.simulation.engine.replay import (  # noqa: E402
    GameRecorder,
    Replay,
    ReplayError,
    state_digest,
)
from crystalvision.simulation.engine.rules import Game, IllegalAction  # noqa: E402
from crystalvision.simulation.engine.state import Permanent  # noqa: E402
from crystalvision.simulation.envs.pettingzoo import (  # noqa: E402
    DiscardOne,
    PartyStart,
    SeededSelectors,
)
from crystalvision.simulation.learning import bench, features, ismcts  # noqa: E402
from crystalvision.simulation.learning.phase1_features import (  # noqa: E402
    Phase1Featurizer,
    decision_phis,
)


@pytest.fixture(autouse=True)
def on(monkeypatch):
    bench.warm_up()
    monkeypatch.setenv(play.SWITCH, "on")


@pytest.fixture
def off(monkeypatch):
    """Switches the block off."""
    return lambda: monkeypatch.setenv(play.SWITCH, "off")


# ----------------------------------------------------------------------
# Features and actions by number
# ----------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["forget", "persist", "all"])
def test_features_and_moves_by_number(mode):
    """One environment is only asked for numbers, its twin for objects."""
    seen = set()
    for index in range(3):
        env = shadow.any_env(index)
        env.play_trusted()
        twin = clone(env)
        env.reveal_modes = twin.reveal_modes = {0: mode, 1: mode}
        env.legal_actions  # so far there is no block
        env.advance(0)
        twin.advance(0)
        rng = np.random.default_rng(index)
        while not twin.over:
            seat, actions = twin.decision_player, twin.legal_actions
            assert env.facts(seat) is not None or len(actions) > 64
            assert env.count_actions() == len(actions)
            theirs = Phase1Featurizer(twin.game, seat, mode).phis(actions)
            assert decision_phis(env, seat).tobytes() == theirs.tobytes()
            rows = np.array(features.action_rows(twin.game, seat, actions))
            assert features.decision_features(env, seat).tobytes() == rows.tobytes()
            seen.update(map(type, actions))
            choice = int(rng.integers(len(actions)))
            assert env.advance(choice) == twin.advance(choice)
        assert env.over
        assert state_digest(env.game) == state_digest(twin.game)
        assert env.game.state.log == twin.game.state.log
    assert {DiscardOne, PartyStart, ActivateAbility, PlayCard} <= seen


def test_an_index_that_is_too_high():
    env = shadow.any_env(1)
    env.play_trusted()
    env.advance(0)
    before = state_digest(env.game)
    for index in (env.count_actions(), -1 - env.count_actions()):
        with pytest.raises((ValueError, IndexError)):
            env.advance(index)
    assert state_digest(env.game) == before


def test_whoever_asked_for_the_list_gets_no_numbers():
    env = shadow.any_env(2)
    env.play_trusted()
    env.advance(0)
    assert env.facts(0) is not None
    env.legal_actions
    assert env.facts(0) is None
    assert env.count_actions() == len(env.legal_actions)


@pytest.mark.parametrize("count", range(6))
def test_choices_in_the_order_of_combinations(count):
    for most in range(count + 1):
        for index, chosen in enumerate(itertools.combinations(range(count), most)):
            assert play.places(play.nth_choice(count, most, index)) == chosen


# ----------------------------------------------------------------------
# Loops and records
# ----------------------------------------------------------------------
@pytest.mark.parametrize("index", range(8))
def test_a_game_is_the_same_in_every_loop(index):
    """With and without a record, and replayed; see ``shadow.play_records``."""
    assert shadow.play_records(index) > 10


def _ended(index, recorded=False):
    game, agents = shadow.agents_game(index)
    recorder = GameRecorder.attach(game) if recorded else None
    loop.play(game, agents, 5000)
    return game, recorder


def test_the_block_makes_the_choices_of_records_and_replays():
    """Of every selector that random decks need, and as the engine has them."""
    kinds, declined = set(), 0
    for index in (0, 2, 4, 6):
        _game, recorder = _ended(index, True)
        for step in recorder.steps:
            for choice in step["choices"]:
                kinds.add(choice["kind"])
                declined += choice == {"kind": "discard", "value": None}
    assert {"target", "ex_burst", "optional", "discard"} <= kinds
    assert declined


def test_the_default_selectors_are_known():
    """In compiled rules they have other names."""
    for selectors, how in ((None, at.TAKES_FIRST), ("random", at.DRAWS_LOTS)):
        game, agents = shadow.agents_game(0)
        if selectors:
            SeededSelectors.from_spec(1, selectors).install(game)
        running = loop.Loop(game)
        for _ in range(3):
            action = agents[game.decision_player].choose(game, running.legal_actions())
            running.apply(action)
        block = running.player.bridge.block
        assert block[at.S_SELECTS] == block[at.S_SELECTS + 1] == how
        # and it is noticed that another one was installed
        game.optional_selector = lambda _game, _player, _source: False
        action = agents[game.decision_player].choose(game, running.legal_actions())
        running.apply(action)
        block = running.player.bridge.block
        assert block[at.S_SELECTS] == at.OTHERWISE


def test_what_follows_a_move_and_when_a_loop_ends():
    game, agents = shadow.agents_game(3)
    played = []
    assert loop.play(game, agents, 7, after=played.append) == len(played) == 7
    stop = iter([False, False, True])
    assert loop.play(game, agents, 7, after=lambda _action: next(stop)) == 3
    twin, agents = shadow.agents_game(3)
    assert loop.play(twin, agents, 10) == 10
    assert state_digest(game) == state_digest(twin)


@pytest.mark.parametrize("switch", ["on", "off"])
def test_a_loop_checks_what_others_choose(switch, monkeypatch):
    monkeypatch.setenv(play.SWITCH, switch)
    game, agents = shadow.agents_game(5)
    running = loop.Loop(game)
    for _ in range(4):
        seat = game.decision_player
        running.apply(agents[seat].choose(game, running.legal_actions()), seat)
    before = state_digest(game)
    seat, actions = game.decision_player, running.legal_actions()
    assert actions == game.legal_actions()
    for wrong in (PlayCard(40, None), PlayCard(0, None), "nothing"):
        with pytest.raises((IllegalAction, ValueError, TypeError, AttributeError)):
            running.apply(wrong, seat)
    with pytest.raises(IllegalAction):
        running.apply(actions[0], 1 - seat)
    assert state_digest(game) == before
    end = next((a for a in actions if isinstance(a, EndTurn)), actions[-1])
    twin = clone(game)
    running.apply(end, seat)
    twin.apply(end)
    assert state_digest(game) == state_digest(twin)


def _changed(record, change):
    """``record`` with ``change`` made to the first step with a choice of a target
    among several, or None if there is none."""
    record = copy.deepcopy(record)
    for step in record.steps:
        if [choice["kind"] for choice in step["choices"]] == ["target"]:
            change(step["choices"])
            return record
    raise AssertionError("no such step")


@pytest.mark.parametrize(
    "change",
    [
        lambda choices: choices.clear(),
        lambda choices: choices.append({"kind": "optional", "value": True}),
        lambda choices: choices[0].update(kind="optional", value=True),
        lambda choices: choices[0].update(pick=40),
        lambda choices: choices[0].update(pick=None),
        lambda choices: choices[0].update(pick="0"),
        lambda choices: choices[0].pop("pick"),
    ],
    ids="missing surplus other high none text empty".split(),
)
def test_an_altered_choice_is_reported_as_by_the_engine(change, off):
    record = _changed(_ended(0, True)[1].record(), change)
    said = []
    for _ in range(2):
        with pytest.raises(ReplayError) as error:
            Replay(record).run()
        said.append(str(error.value))
        off()
    assert said[0] == said[1]


def test_a_recorded_game_can_be_searched(off):
    """The copies of a search have selectors of their own, also where a recorder
    listens to those of the game."""
    ends = []
    for _ in range(2):
        env = shadow.any_env(4)  # which draws lots
        env.play_trusted()
        recorder = GameRecorder.attach(env.game)
        policies = [ismcts.ISMCTSPolicy(seed=seat, iterations=6) for seat in (0, 1)]
        for _ in range(25):
            if env.over:
                break
            seat = env.decision_player
            env.agent_selection = env.possible_agents[seat]
            env.advance(policies[seat].choose_index(env, seat))
        rng = env.selectors.rng.getstate()
        ends.append((state_digest(env.game), recorder.record().dumps(), rng))
        off()
    assert ends[0] == ends[1]


def test_a_copied_function_has_copied_attributes():
    selectors = SeededSelectors(1, "random")

    def asks(*args):
        return selectors.target(*args)

    asks.of = selectors.target
    new = clone(asks)
    assert new.of.__self__ is new.__closure__[0].cell_contents is not selectors


# ----------------------------------------------------------------------
# Effects that end in the middle
# ----------------------------------------------------------------------
def _least(game, _controller, _source, refs):
    """A selector of nobody that the block knows."""
    return min(refs, key=lambda ref: game.resolve_permanent(ref).card.cost)


def test_a_choice_inside_an_effect_is_left_to_the_engine_with_the_effect():
    """Seymour breaks a Forward. Rygdea waited for that and dulls another, but only
    the engine can ask which: it has to play all of it."""
    cards = load_card_database()
    ends = []
    for on_block in (True, False):
        env = shadow.any_env(6)
        game = env.game
        me, other = game.decision_player, 1 - game.decision_player
        for player in game.state.players:
            for zone in (player.forwards, player.backups, player.monsters):
                zone[:] = []
            player.hand[:] = []
        rygdea = Permanent(cards.get("1-211S"), entered_turn=0)
        knight = Permanent(cards.get("1-050C"), entered_turn=0)
        game.state.players[me].forwards.append(rygdea)
        game.state.players[other].forwards.append(knight)
        game.register_break_watch(rygdea, me, rygdea, "1-211S")
        seymour = [copy.copy(cards.get("1-137R")) for _ in range(5)]
        game.state.players[me].hand[:] = seymour
        game.ability_resolver.target_selector = _least
        action = RandomAgent(1).choose_payment(game, PlayCard(0, None))
        if on_block:
            env._block_play.apply(game, action)
        else:
            game.apply(action)
        assert knight.dull
        ends.append((state_digest(game), game.state.log))
    assert ends[0] == ends[1]


def test_an_attacker_that_left_still_gets_what_effects_do_to_it(off):
    """Cloud gives +1000 to each member of a party, but Tifa breaks the first before
    that. The opponent can block the others, and still looks at the power of the first.
    """
    cards, ends = load_card_database(), []
    for on_block in (True, False):
        if not on_block:
            off()
        env = shadow.any_env(6)
        env.selectors.seat_modes = ("deterministic", "deterministic")
        state = env.game.state
        me, other = env.decision_player, 1 - env.decision_player
        for player in state.players:
            player.forwards[:] = player.hand[:] = []
        squire, tifa, cloud, red = [
            Permanent(cards.get(code), entered_turn=0)
            for code in ("1-025C", "1-189S", "1-187S", "1-191S")
        ]
        state.players[me].forwards[:] = [squire, tifa, cloud]
        state.players[other].forwards.append(red)
        state.players[me].hand[:] = [copy.copy(tifa.card) for _ in range(2)]
        state.turn = 3  # nobody attacks in the first
        env._actions = env.game.legal_actions()
        env.play_trusted()
        env.advance(env.legal_actions.index(PartyAttack((0, 1))))
        kinds = [type(action) for action in env.legal_actions]
        env.advance(kinds.index(ActivateAbility))
        while env.decision_player == me:
            env.advance(env.legal_actions.index(Pass()))
        assert env.legal_actions == [Block(0), Pass()]
        assert (env._block_play is not None) == on_block
        phis = decision_phis(env, other).tobytes()
        state = env.game.state
        assert [each.card.code for each in state.players[me].forwards] == [
            "1-189S",
            "1-187S",
        ]
        assert state.attacker.card.code == "1-025C"
        assert state.attacker.power_bonus == 1000
        ends.append((phis, digest.permanent_text(state.attacker)))
    assert ends[0] == ends[1]


# ----------------------------------------------------------------------
# The text of a digest
# ----------------------------------------------------------------------
def test_the_text_of_the_players_is_the_one_from_the_objects():
    """Also after a script made a number a float, and where a list has grown."""
    game, agents = shadow.agents_game(7)
    running = loop.Loop(game)
    whole = 0
    for move in range(400):
        actions = running.legal_actions()
        if game.over or not actions:
            break
        running.apply(agents[game.decision_player].choose(game, actions))
        text = running.player.players_text(game)
        players = [digest.player_text(player) for player in game.state.players]
        assert text is None or text == digest.tuple_text(players), move
        whole += text is not None
        if move % 40 == 20 and text is not None:
            for player in game.state.players:
                for permanent in player.forwards[:1]:
                    permanent.power_bonus = float(permanent.power_bonus)
    assert whole > 50


def test_the_writer_of_a_text_sees_values_of_another_type():
    permanent = Permanent(load_card_database().get("1-050C"))
    writer = digest.PermanentText()
    for bonus in (0, 0.0, False, 1000, 1000.0, 0, None):
        permanent.power_bonus = bonus
        for used in ({}, {"a": 1}, {}):
            permanent.once_per_turn_used = used
            text = writer.of(permanent)
            assert text == digest.permanent_text(permanent)
            assert f"('power_bonus', {bonus!r})" in text


def test_the_game_without_cards_that_names_the_selectors():
    assert len(play.default_names()) == 3
    assert Game(([], [])).state.turn >= 0
