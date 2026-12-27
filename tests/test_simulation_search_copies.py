"""What network players and searches read from the block of a game (#128): positions,
choices and copies are the same as those that are made with the objects."""

import random
import zlib

import numpy as np
import pytest

pytest.importorskip("pettingzoo")
pytest.importorskip("lupa")

from crystalvision.simulation.engine.agents import RandomAgent  # noqa: E402
from crystalvision.simulation.engine.clone import clone  # noqa: E402
from crystalvision.simulation.engine.digest import text_of  # noqa: E402
from crystalvision.simulation.engine.flat import layout as at  # noqa: E402
from crystalvision.simulation.engine.flat import play, shadow  # noqa: E402
from crystalvision.simulation.engine.replay import state_digest  # noqa: E402
from crystalvision.simulation.envs.pettingzoo import SeededSelectors  # noqa: E402
from crystalvision.simulation.learning import encoder as enc  # noqa: E402
from crystalvision.simulation.learning import guided, ismcts  # noqa: E402
from crystalvision.simulation.learning.policies import RandomPolicy  # noqa: E402


@pytest.fixture(autouse=True)
def on(monkeypatch):
    monkeypatch.setenv(play.SWITCH, "on")


def _moments(games, every=1, limit=400):
    """``(env, seat)`` for decisions in random games with cards of all sets."""
    for index in games:
        env = shadow.any_env(index)
        env.play_trusted()
        policies = [RandomPolicy(index), RandomPolicy(-index)]
        for step in range(limit):
            if env.over:
                break
            seat = env.decision_player
            if step % every == 0:
                yield env, seat
            env.advance(policies[seat].choose_index(env, seat))


def _all_of(game):
    """The game but for its log, and which hidden cards are known to whom."""
    return state_digest(game), shadow._seen(game)


def _play_some(sim, rng, moves):
    """Random moves that no object has to be made for (a ``RandomPolicy`` looks at the
    game)."""
    for _ in range(moves):
        if sim.over:
            break
        sim.advance(rng.randrange(sim.count_actions()))


def _reseen(game, rng):
    """Some hidden cards are known, as after a search or a look at a Hand."""
    for player in game.state.players:
        for zone in (player.hand, player.deck):
            for viewer in range(2):
                zone.reveal_to(viewer, [c for c in zone if rng.random() < 0.3])


def test_positions_are_encoded_as_from_the_objects():
    from_block = 0
    for env, seat in _moments(range(6)):
        if env.count_actions() < 2 or env.position(seat) is None:
            continue
        ours = enc.encode_decision(env, seat)
        theirs = enc.encode_decision(env, seat, env.look_at_actions())
        assert enc.comparable(ours) == enc.comparable(theirs)
        for key in enc.ARRAY_KEYS:
            assert ours[key].dtype == theirs[key].dtype
            assert ours[key].tobytes() == theirs[key].tobytes(), key
        from_block += 1
    assert from_block > 300


def test_a_position_without_cards_is_encoded_as_from_the_objects():
    """No Hand and nothing on the field: an empty array has no memory to point to."""
    empty = 0
    for env, seat in _moments([34], limit=20):
        ours = enc.encode_decision(env, seat)
        if type(ours) is enc.Position and not ours["codes"]:
            theirs = enc.encode_decision(env, seat, env.look_at_actions())
            assert enc.comparable(ours) == enc.comparable(theirs)
            empty += 1
    assert empty


def test_a_position_can_be_read_like_a_dict():
    table, plain, compared = enc.CardTable(), enc.CardTable(), 0
    for env, seat in _moments(range(2), every=5):
        x = enc.encode_decision(env, seat)
        if type(x) is not enc.Position:
            continue
        copy = enc.as_position(dict(x))
        assert enc.as_position(x) is x and copy is not x
        for name in ("entities", "actions", "values", "small", "about"):
            assert getattr(copy, name) == getattr(x, name)
        assert enc.comparable(dict(x)) == enc.comparable(x) == enc.comparable(copy)
        assert set(x["cards"]) == set(x["codes"]) and x.get("nothing", 5) == 5
        rows = table.rows_of(x)
        assert rows.tolist() == plain.rows_for(x["codes"], x["cards"]).tolist()
        assert rows == table.rows_of(copy)
        compared += 1
    assert table.codes == plain.codes and compared > 30


@pytest.mark.parametrize("key", enc.ARRAY_KEYS)
def test_arrays_of_other_shapes_make_no_position(key):
    env, seat = next(_moments([0]))
    x = dict(enc.encode_decision(env, seat))
    with pytest.raises(ValueError):
        enc.as_position(x | {key: x[key][:-1]})


def test_probabilities_are_those_of_numpy():
    rng = np.random.default_rng(3)
    for n in range(1, 140):
        logits = (0.2 * n * rng.standard_normal(n)).astype(np.float32)
        z = logits.astype(np.float64) - float(logits.max())
        wanted = np.exp(z) / np.exp(z).sum()
        prior, _value = guided.GuidedISMCTSPolicy._priors((logits, 0.5), list(range(n)))
        assert list(prior.values()) == wanted.tolist()


def test_keys_of_actions_do_not_depend_on_the_block():
    numbered = 0
    for env, _seat in _moments(range(6)):
        numbered += env.choice_codes() is not None
        numbers = ismcts.key_numbers(env)
        assert [ismcts.KEYS[number] for number in numbers] == [
            ismcts.action_key(env, action) for action in env.look_at_actions()
        ]
        assert ismcts.key_numbers(env) == numbers
    assert numbered > 300


def test_copies_get_the_objects_of_the_game():
    without = 0
    for env, _seat in _moments(range(4), every=7):
        copy = env.copy_to_simulate()
        bridge = copy._block_play.bridge if copy._block_play else None
        without += bridge is not None and bridge.original is not None
        whole = clone(env, env.replaced_in_simulations())
        assert copy.legal_actions == env.look_at_actions()
        assert _all_of(copy.game) == _all_of(whole.game)
        if bridge is not None:
            assert bridge.original is None
        # Objects of its own
        for ours, theirs in zip(copy.game.state.players, env.game.state.players):
            assert not {*map(id, ours.forwards)} & {*map(id, theirs.forwards)}
    assert without > 30


@pytest.mark.parametrize("late", [0, 3, 12])
def test_simulations_are_those_of_whole_copies(late):
    """Also if the objects of the copy are made after some moves."""
    for env, _seat in _moments(range(4), every=11):
        copy = env.copy_to_simulate()
        whole = clone(env, env.replaced_in_simulations())
        whole.simulate()
        ends = []
        for sim in (copy, whole):
            sim.choose_with(5, SeededSelectors(6), RandomAgent(7))
            rng = random.Random(3)
            _play_some(sim, rng, late)
            _all_of(sim.game)
            _play_some(sim, rng, 40)
            ends.append((sim.over, _all_of(sim.game)))
        assert ends[0] == ends[1]


def test_a_copy_can_be_used_again():
    """Wherever it was played to, it then is as a new one."""
    again = 0
    for env, seat in _moments(range(6), every=5):
        used, rng = env.copy_to_simulate(), random.Random(8)
        used.redeal(seat, rng, "forget")
        used.choose_with(9, SeededSelectors(9), RandomAgent(9))
        _play_some(used, rng, 4)
        if not used.start_again(env):
            assert not used.has_no_objects()
            continue
        again += 1
        ends = []
        for sim in (used, env.copy_to_simulate()):
            assert sim.legal_actions == env.look_at_actions()
            assert sim.start_again(env)
            sim.choose_with(5, SeededSelectors(6), RandomAgent(7))
            _play_some(sim, random.Random(3), again % 20)
            ends.append((sim.over, _all_of(sim.game)))
        assert ends[0] == ends[1]
    assert again > 60
    assert not used.start_again(clone(env))  # a copy of another game


def test_a_game_waits_for_its_copies():
    for env, seat in _moments([1], every=20):
        copy = env.copy_to_simulate()
        if copy._block_play.bridge.original is None:
            continue
        state = env._block_play.bridge.block
        before = state.tobytes()
        while state.tobytes() == before:
            env.advance(RandomPolicy(1).choose_index(env, env.decision_player))
        with pytest.raises(RuntimeError, match="before its copy"):
            copy.game
        break
    else:
        pytest.fail("no copy of a block")


@pytest.mark.parametrize("mode", ["forget", "persist"])
def test_hidden_cards_are_dealt_as_by_determinize(mode):
    known, dealt = random.Random(4), 0
    for env, seat in _moments(range(6), every=9):
        _reseen(env.game, known)
        env._block_play.forget()
        env.advance(RandomPolicy(dealt).choose_index(env, seat))
        copies = [env.copy_to_simulate() for _ in range(2)]
        rngs = [random.Random(6), random.Random(6)]
        kept = copies[0].redeal(seat, rngs[0], mode)
        if kept is None:
            continue
        assert kept == ismcts.determinize(copies[1].game, seat, rngs[1], mode)
        assert rngs[0].getstate() == rngs[1].getstate()
        assert _all_of(copies[0].game) == _all_of(copies[1].game)
        dealt += 1
    assert dealt > 20


def test_copies_have_every_break_watch():
    """What a block has is copied up to its own count of each kind."""
    for env, _seat in _moments([0, 1, 2], every=5):
        game = env.game
        targets = [p for player in game.state.players for p in player.forwards]
        if len(targets) < 2:
            continue
        for target in targets[:2]:
            game.register_break_watch(target, 0, targets[-1], targets[-1].card.code)
        env._block_play.forget()
        env.advance(0)  # and from here on, the block knows of them
        copy = env.copy_to_simulate()
        if env.over or copy._block_play.bridge.original is None:
            continue
        block = copy._block_play.bridge.block
        if block[at.S_NWATCHES] < 2:
            continue
        ours, theirs = copy.game, env.game
        assert len(ours.delayed_break_watches) == len(theirs.delayed_break_watches)
        assert text_of(ours.delayed_break_watches) == text_of(
            theirs.delayed_break_watches
        )
        return
    pytest.fail("no game with two watches")


class _Opinions:
    """Stands in for a network: any numbers, but the same ones for a position."""

    def __init__(self):
        self.asked = []

    def evaluate(self, encoding):
        rng = np.random.default_rng(zlib.crc32(repr(enc.comparable(encoding)).encode()))
        logits = rng.standard_normal(len(encoding["act_type"])).astype(np.float32)
        return logits, float(rng.random())

    def evaluate_many(self, encodings):
        self.asked.append(len(encodings))
        return [self.evaluate(encoding) for encoding in encodings]


class _OneByOne(guided.GuidedISMCTSPolicy):
    """An iteration begins when the one before it has ended."""

    def _visit(self, env, seat, root, order):
        for key in order:
            seeds = [self.rng.getrandbits(64)]
            self._take_turns([self._iterations(env, seat, root, seeds, key)])


def test_root_candidates_that_take_turns_change_nothing():
    searches, opinions = 0, _Opinions()
    for env, seat in _moments(range(3), every=13):
        if env.count_actions() < 2:
            continue
        found = []
        for policy in (guided.GuidedISMCTSPolicy, _OneByOne):
            search = policy(opinions, iterations=20, seed=searches, verify=True)
            choices = [search.choose_index(env, seat) for _ in range(2)]
            calls = search.stats["network_calls"], search.stats["sim_steps"]
            found.append((choices, search.last_root, calls, search.rng.getstate()))
            assert not search._copies
        assert found[0] == found[1]
        searches += 1
    assert searches > 5 and max(opinions.asked) > 3
