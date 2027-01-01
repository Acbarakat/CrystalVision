"""The fast paths of issue #128 against the code they replaced.

Each one must give exactly what the slow code gives: payability without
listing payments, the per-player field index, party attacks, trusted actions,
state digests, encoder and network evaluation, rendered frames, deck loading
and the shared worker pool. ``bench trace`` / ``bench compare`` check whole
games against another checkout; these tests need only this one.
"""

import copy
import dataclasses
import gc
import hashlib
import itertools
import json
import pickle
import random
from enum import Enum
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("pettingzoo")
pytest.importorskip("lupa")

from crystalvision.simulation.decks import (  # noqa: E402
    DECKS_DIR,
    load_deck,
    load_deck_codes,
)
from crystalvision.simulation.engine import clone as clone_module  # noqa: E402
from crystalvision.simulation.engine import digest, memory, replay, rules  # noqa: E402
from crystalvision.simulation.engine.actions import PartyAttack, Payment  # noqa: E402
from crystalvision.simulation.engine.cards import (  # noqa: E402
    Card,
    card_info,
    load_card_database,
)
from crystalvision.simulation.engine.clone import (  # noqa: E402
    clone,
    discard,
    fingerprint,
)
from crystalvision.simulation.engine.rules import Phase  # noqa: E402
from crystalvision.simulation.engine.scripting import get_registry  # noqa: E402
from crystalvision.simulation.engine.state import (  # noqa: E402
    AppliedEffect,
    FieldIndex,
    Permanent,
    field_index,
    invalidate_field_indexes,
)
from crystalvision.simulation.envs.pettingzoo import (  # noqa: E402
    FFTCGAECEnv,
    SeededSelectors,
)
from crystalvision.simulation.learning import bench, encoder, pool  # noqa: E402
from crystalvision.simulation.learning import extended as ext  # noqa: E402
from crystalvision.simulation.learning.policies import RandomPolicy  # noqa: E402

TEST_SPACE = 44_000_000  # outside every protocol seed space
CONDITIONS = ("starter_mix", "random_opus1")


def _env(seed, condition="starter_mix"):
    decks, pair, _label = ext.game_decks(condition, seed, seed)
    env = FFTCGAECEnv(
        [decks[pair[0]], decks[pair[1]]],
        seed=seed,
        action_mode="base",
        selectors=SeededSelectors(seed),
    )
    env.reset(seed=seed)
    return env, [RandomPolicy(seed * 2 + 1), RandomPolicy(seed * 2 + 2)]


def _play(env, policies, each_step=None, limit=5000):
    for _ in range(limit):
        if env.game.over:
            break
        if each_step is not None:
            each_step(env)
        seat = env.possible_agents.index(env.agent_selection)
        env.step(policies[seat].choose_index(env, seat))
    return env.game


# ----------------------------------------------------------------------
# Payability without listing payments
# ----------------------------------------------------------------------
def _enumerated(monkeypatch, question):
    """The answer when every cost goes through the payment enumerator."""
    with monkeypatch.context() as patch:
        patch.setattr(rules, "_single_element_need", lambda _required: None)
        return question()


def test_legal_actions_match_the_payment_enumerator_in_real_games(monkeypatch):
    asked = 0

    def check(env):
        nonlocal asked
        for seat in (0, 1):
            fast = env.game._hand_play_actions(seat)
            assert fast == _enumerated(
                monkeypatch, lambda: env.game._hand_play_actions(seat)
            )
            asked += len(env.game.state.players[seat].hand)
        legal = env.game.legal_actions()
        assert legal == _enumerated(monkeypatch, env.game.legal_actions)

    for seed in range(4):
        _play(*_env(TEST_SPACE + seed), check, limit=150)
    assert asked > 1000


def test_every_scripted_ability_cost_matches_the_payment_enumerator(monkeypatch):
    registry = get_registry()
    cards = list(load_card_database().cards.values())
    scripted = [
        (card, ability) for card in cards for ability in registry.activations(card.code)
    ]
    playable = [card for card in cards if card.elements and registry.get(card.code)]
    rng = random.Random(7)
    game = _env(TEST_SPACE)[0].game
    player = game.state.players[0]
    answers = {True: 0, False: 0}
    for card, ability in scripted:
        zone = {"Backup": "backups", "Monster": "monsters"}.get(
            card.card_type, "forwards"
        )
        for _ in range(3):
            player.hand[:] = rng.sample(playable, rng.randint(0, 3))
            if ability.special_discard and rng.random() < 0.7:
                player.hand.append(card)
            player.forwards = []
            player.monsters = []
            player.backups = [
                Permanent(other, dull=rng.random() < 0.3)
                for other in rng.sample(playable, rng.randint(0, 3))
            ]
            getattr(player, zone).append(Permanent(card))
            index = len(getattr(player, zone)) - 1

            def question():
                return game.ability_payable(ability, 0, zone, index)

            fast = question()
            assert fast == _enumerated(monkeypatch, question), (card.code, ability)
            answers[fast] += 1
    assert min(answers.values()) > 50


def test_payment_rows_are_the_payment_options():
    rows_seen = 0

    def check(env):
        nonlocal rows_seen
        for action in env.game.legal_actions():
            if type(action).__name__ not in ("PlayCard", "ActivateAbility"):
                continue
            rows = env.game.payment_rows_for_action(action)
            assert [Payment(*row) for row in rows] == (
                env.game.payment_options_for_action(action)
            )
            rows_seen += len(rows)

    _play(*_env(TEST_SPACE + 10), check, limit=120)
    assert rows_seen > 100


# ----------------------------------------------------------------------
# Field index
# ----------------------------------------------------------------------
def _scan(player):
    """A new index, which always reads the whole field."""
    fresh = FieldIndex()
    fresh.build(player, get_registry())
    return fresh


def _assert_index_is_current(player):
    index, fresh = field_index(player, get_registry()), _scan(player)
    assert index.rows.keys() == fresh.rows.keys()
    for key, permanents in fresh.rows.items():
        assert [id(p) for p in index.rows[key]] == [id(p) for p in permanents]
    assert [(z, i, id(p)) for z, i, p, _a in index.activated] == [
        (z, i, id(p)) for z, i, p, _a in fresh.activated
    ]
    assert index.names == fresh.names


def test_field_index_follows_the_field_through_whole_games():
    def check(env):
        for player in env.game.state.players:
            _assert_index_is_current(player)

    for seed, condition in enumerate(CONDITIONS):
        _play(*_env(TEST_SPACE + 20 + seed, condition), check)


def test_field_index_notices_every_way_to_change_a_zone():
    registry = get_registry()
    cards = [
        card
        for card in load_card_database().cards.values()
        if card.card_type == "Forward" and registry.get(card.code) is not None
    ][:8]
    player = _env(TEST_SPACE + 30)[0].game.state.players[0]
    player.forwards = [Permanent(card) for card in cards[:3]]
    changes = [
        lambda zone: zone.append(Permanent(cards[3])),
        lambda zone: zone.extend([Permanent(cards[4])]),
        lambda zone: zone.insert(0, Permanent(cards[5])),
        lambda zone: zone.pop(),
        lambda zone: zone.pop(0),
        lambda zone: zone.remove(zone[1]),
        lambda zone: zone.reverse(),
        lambda zone: zone.sort(key=lambda p: p.card.code),
        lambda zone: zone.__setitem__(0, Permanent(cards[6])),
        lambda zone: zone.__setitem__(slice(0, 1), [Permanent(cards[7])]),
        lambda zone: zone.__delitem__(0),
        lambda zone: zone.__iadd__([Permanent(cards[0])]),
        lambda zone: zone.__imul__(2),
        lambda zone: zone[0].replace_card(cards[1]),
        lambda zone: zone.clear(),
    ]
    for change in changes:
        _assert_index_is_current(player)
        change(player.forwards)
        _assert_index_is_current(player)
    player.forwards = [Permanent(cards[2])]
    _assert_index_is_current(player)
    before = field_index(player, registry).rows
    invalidate_field_indexes()
    assert field_index(player, registry).rows is not before


def test_card_copies_are_new_cards_and_pickles_leave_the_caches_out():
    card = next(iter(load_card_database().cards.values()))
    info = card_info(card, get_registry())
    encoder.card_features(card)
    other = copy.copy(card)
    assert other is not card and other == card and hash(other) == hash(card)
    assert card_info(other, get_registry()) is info
    stored = pickle.loads(pickle.dumps(card))
    assert stored == card and hash(stored) == hash(card)
    assert all(getattr(stored, name, None) is None for name in ("_info", "_features"))


# ----------------------------------------------------------------------
# Party attacks
# ----------------------------------------------------------------------
def test_party_attacks_match_the_rule_applied_to_each_party():
    registry = get_registry()
    forwards = [
        card
        for card in load_card_database().cards.values()
        if card.card_type == "Forward" and card.elements
    ]
    exceptions = [
        card
        for card in forwards
        if card.rules_code == "1-173C"
        or "any Element" in card.text
        or "party_any_element" in card_info(card, registry).keys
    ]
    assert exceptions
    rng = random.Random(3)
    game = _env(TEST_SPACE + 40)[0].game
    seat = game.state.turn_player
    found = 0
    for case in range(400):
        chosen = rng.sample(forwards, rng.randint(1, 4))
        if case % 2:
            chosen.append(rng.choice(exceptions))
        game.state.phase = Phase.ATTACK if case % 3 else Phase.MAIN_1
        player = game.state.players[seat]
        player.forwards = [
            Permanent(card, dull=rng.random() < 0.2, entered_turn=-1) for card in chosen
        ]
        eligible = [
            index
            for index, forward in enumerate(player.forwards)
            if game._can_attack(forward) and not game._cannot_party(forward)
        ]
        expected = [
            PartyAttack(party)
            for size in range(2, len(eligible) + 1)
            for party in itertools.combinations(eligible, size)
            if game._party_may_match_after_attack_phase_start(
                [player.forwards[index] for index in party]
            )
        ]
        assert game._party_attack_actions() == expected
        found += len(expected)
    assert found > 100


# ----------------------------------------------------------------------
# Trusted actions, copies
# ----------------------------------------------------------------------
@pytest.mark.parametrize("condition", CONDITIONS)
def test_trusted_actions_play_the_same_game(condition):
    played = []
    for trusted in (False, True):
        env, policies = _env(TEST_SPACE + 50, condition)
        env.trusted = trusted
        game = _play(env, policies)
        assert game.over
        played.append((game.state.log, replay.state_digest(game)))
    assert played[0] == played[1]


def test_live_games_check_their_actions():
    env, _policies = _env(TEST_SPACE + 51)
    assert env.trusted is False
    with pytest.raises(rules.IllegalAction):
        env.game.apply(PartyAttack((0, 1)))


def test_discard_frees_a_copy_without_the_garbage_collector():
    env, policies = _env(TEST_SPACE + 52)
    _play(env, policies, limit=30)
    before = fingerprint(env.game)
    other = clone(env, {id(env.game.state.log): []})
    discard(other.game)
    assert getattr(other.game, "state", None) is None
    assert fingerprint(env.game) == before
    _play(env, policies)  # the original shares nothing with it


def test_declaring_targets_leaves_no_copy_of_the_game_behind(monkeypatch):
    # The engine makes copies for that; on the block it hardly ever does.
    monkeypatch.setenv("CRYSTALVISION_BLOCK_PLAY", "off")
    made = []

    def counting(obj, memo=None):
        result = clone(obj, memo)
        made.append(result[0] if isinstance(result, tuple) else result)
        return result

    monkeypatch.setattr(clone_module, "clone", counting)
    game = _play(*_env(TEST_SPACE + 53))
    assert made
    assert all(getattr(finished, "state", None) is None for finished in made)
    assert game.state is not None


def test_spaces_are_built_on_first_use():
    env, _policies = _env(TEST_SPACE + 54)
    assert env._observation_spaces is None and env._action_spaces is None
    for agent in env.possible_agents:
        assert env.action_space(agent) is env.action_spaces[agent]
        assert env.observation_space(agent).contains(env.observe(agent))


# ----------------------------------------------------------------------
# Digests
# ----------------------------------------------------------------------
def _plain(value):
    """``digest.stable`` without its shortcuts."""
    if isinstance(value, Enum):
        return value.value
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Card):
        return ("card", value.code)
    if isinstance(value, Permanent):
        return ("permanent", value.card.code)
    if isinstance(value, (list, tuple)):
        return tuple(_plain(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return tuple(sorted((_plain(item) for item in value), key=repr))
    if isinstance(value, dict):
        return tuple(sorted((repr(key), _plain(item)) for key, item in value.items()))
    if dataclasses.is_dataclass(value):
        fields = dataclasses.fields(value)
        return (
            type(value).__name__,
            tuple(_plain(getattr(value, field.name)) for field in fields),
        )
    return type(value).__name__


def _plain_permanent(permanent):
    names = [field.name for field in dataclasses.fields(Permanent)]
    return (
        permanent.card.code,
        tuple(
            (name, _plain(getattr(permanent, name))) for name in names if name != "card"
        ),
    )


def _plain_text(game):
    """What a digest hashes, as the tuple that it is the text of. Recorded games
    hold such digests, so this must never change."""

    def codes(cards):
        return tuple(card.code for card in cards)

    def zone(permanents):
        return tuple(_plain_permanent(permanent) for permanent in permanents)

    state = game.state
    return repr(
        (
            tuple(
                (
                    player.name,
                    codes(player.deck),
                    codes(player.hand),
                    codes(player.break_zone),
                    codes(player.damage_zone),
                    codes(player.removed_from_game),
                    zone(player.forwards),
                    zone(player.backups),
                    zone(player.monsters),
                )
                for player in state.players
            ),
            state.turn,
            state.turn_player,
            _plain(state.phase),
            _plain(state.step),
            _plain(state.attacker),
            _plain(state.blocker),
            _plain(state.party),
            state.response_player,
            _plain(state.response_passed),
            tuple(
                (
                    item.kind,
                    item.controller,
                    item.label,
                    _plain(item.card),
                    _plain(item.source),
                    _plain(item.targets),
                    item.special,
                )
                for item in state.stack
            ),
            _plain(state.intent),
            state.hand_discard_pending,
            state.winner,
            state.draw,
            game.rng.getstate(),
            tuple(game._mulligans),
            game._started,
            _plain(game.delayed_break_watches),
            tuple(entry[:2] for entry in game.end_of_turn_effects),
            _plain(game.rule_process_leavers),
            _plain(game.cast_history),
            _plain(game.turn_effects),
            _plain(game.rules),
            tuple(
                (
                    item.definition.id,
                    item.controller,
                    _plain(item.source),
                    type(item.event).__name__,
                    _plain(item.target),
                )
                for item in game.ability_resolver.stack
            ),
        )
    )


def test_digests_match_the_plain_formula(monkeypatch):
    hasher = replay.StateHasher()

    def check(env):
        game = env.game
        log = hashlib.sha256("".join(f"{line}\n" for line in game.state.log).encode())
        whole = hashlib.sha256(_plain_text(game).encode())
        whole.update(log.digest())
        assert hasher.digest(game) == whole.hexdigest() == replay.state_digest(game)
        fast = fingerprint(game)
        with monkeypatch.context() as patch:
            patch.setattr(clone_module, "_PLAIN", frozenset())
            assert fast == fingerprint(game)

    _play(*_env(TEST_SPACE + 60), check, limit=120)


def test_a_digest_covers_rare_values():
    """Those that ordinary games do not have, or hardly ever."""
    env, _policies = _env(TEST_SPACE + 61)
    game = env.game
    player = game.state.players[0]
    permanent = Permanent(player.deck[0])
    player.forwards.append(permanent)
    player.name = "A 'quoted\" name \\ é"
    for change in (
        {"temporary_keywords": {"Haste": 3, "Brave": 1}},
        {"damaged_by": [(2, permanent)], "power_bonus": 0.5},
        {"effect_records": [AppliedEffect("power", 1000, source_name="It's")]},
        {"granted_triggers": [("attack", print, 3, player.deck[1])]},
        {"must_block_attacker": permanent, "dull": True},
    ):
        for name, value in change.items():
            setattr(permanent, name, value)
        game.cast_history.append((1, 0, player.deck[2]))
        game.state.party = [permanent]
        game.rng.random()
        found = digest.game_text(
            game,
            repr(game.rng.getstate()),
            repr(digest.stable(game.rules)),
        )
        assert found == _plain_text(game)


def test_known_text_of_a_permanent_is_only_used_for_the_same_values():
    card = next(iter(load_card_database().cards.values()))
    values = (0, 0.0, -0.0, False, None, 1, 1.0, True, 2000)
    for _ in range(2):  # the second time from what is kept
        for value in values:
            permanent = Permanent(card, power_bonus=value, dull=bool(value))
            for given in ({}, {"Haste": 3}):
                permanent.temporary_keywords = given
                assert digest.permanent_text(permanent) == repr(
                    _plain_permanent(permanent)
                )


# ----------------------------------------------------------------------
# Encoder and network
# ----------------------------------------------------------------------
def test_zone_pools_are_cached_by_content():
    rng = random.Random(5)
    cards = list(load_card_database().cards.values())
    for size in (0, 1, 7, 40):
        zone = rng.sample(cards, size)
        expected = np.zeros(encoder.POOL_SIZE, dtype=np.float32)
        if zone:
            ordered = sorted(zone, key=lambda card: card.code)
            expected[: encoder.CARD_SIZE] = np.mean(
                [encoder.card_features(card) for card in ordered], axis=0
            )
        expected[encoder.CARD_SIZE] = size / 50.0
        first = encoder._pool(zone)
        rng.shuffle(zone)
        assert encoder._pool(zone) is first
        assert first.tobytes() == expected.tobytes()
        assert not first.flags.writeable


def test_single_forward_equals_the_module_bit_for_bit():
    torch = pytest.importorskip("torch")
    from crystalvision.simulation.learning import network

    torch.manual_seed(0)
    model = network.DistillNet(network.NetConfig(d_model=32, layers=2, ff=64)).eval()
    direct = network._single_forward(model)
    table = encoder.CardTable()
    compared = 0

    def check(env):
        nonlocal compared
        seat = env.possible_agents.index(env.agent_selection)
        encoded = encoder.encode_decision(env, seat, env.legal_actions)
        if not len(encoded["codes"]) or not len(encoded["act_type"]):
            return
        batch = network.to_tensors(network.collate([encoded], table))
        cards = torch.as_tensor(table.matrix())
        with torch.inference_mode():
            for one, other in zip(direct(batch, cards), model(batch, cards)):
                assert torch.equal(one, other)
        compared += 1

    _play(*_env(TEST_SPACE + 70), check, limit=60)
    assert compared > 40


# ----------------------------------------------------------------------
# Frames
# ----------------------------------------------------------------------
@pytest.mark.parametrize("depth", [8, 24, 32])
def test_rgb_frame_has_the_pixels_of_array3d(depth):
    pygame = pytest.importorskip("pygame")
    from crystalvision.simulation.engine.render import _rgb_frame

    surface = pygame.Surface((37, 21), depth=depth)
    rng = random.Random(depth)
    if depth == 8:
        surface.set_palette([(i, 255 - i, i // 2) for i in range(256)])
    for x in range(37):
        for y in range(21):
            surface.set_at((x, y), [rng.randrange(256) for _ in range(3)])
    expected = np.transpose(pygame.surfarray.array3d(surface), axes=(1, 0, 2))
    frame = _rgb_frame(pygame.surfarray, surface)
    assert frame.shape == (21, 37, 3) and frame.dtype == np.uint8
    assert np.array_equal(frame, expected)
    surface.fill((1, 2, 3))  # the frame is a copy, not a view
    assert np.array_equal(frame, expected)


# ----------------------------------------------------------------------
# Decks, worker pool, garbage collector
# ----------------------------------------------------------------------
def test_deck_codes_match_the_deck_table():
    pytest.importorskip("pandas")
    names = sorted(path.stem for path in DECKS_DIR.glob("*.csv"))
    assert names
    for name in names:
        assert load_deck_codes(name) == list(load_deck(name)["code"])


def test_deck_codes_check_the_deck_size(tmp_path):
    (tmp_path / "short.csv").write_text("code,amount\n1-001H,3\n")
    with pytest.raises(ValueError, match="Expected 50"):
        load_deck_codes("short", tmp_path)


def _winner(seed):
    game = _play(*_env(TEST_SPACE + seed))
    return game.state.winner, game.state.turn, replay.state_digest(game)


def _fail(_seed):
    raise RuntimeError("no such game")


def test_pool_results_do_not_depend_on_the_workers():
    seeds = range(80, 84)
    results = []
    for workers in (0, 2):
        with pool.game_pool(workers) as executor:
            results.append(list(executor.map(_winner, seeds)))
            future = executor.submit(_fail, 0)
            with pytest.raises(RuntimeError, match="no such game"):
                future.result()
    assert results[0] == results[1]


def test_pool_preloads_once_in_the_parent():
    import multiprocessing

    if multiprocessing.get_start_method() != "fork":
        pytest.skip("workers load their own data where processes cannot fork")
    loaded = SimpleNamespace(count=0)

    def load():
        loaded.count += 1

    frozen = gc.get_freeze_count()
    with pool.game_pool(1, preload=(load, load)) as executor:
        assert gc.get_freeze_count() > frozen
        assert executor.submit(gc.get_freeze_count).result() > 0
    assert loaded.count == 2
    assert gc.get_freeze_count() == 0


def test_fewer_gc_passes_restores_the_setting():
    before = gc.get_threshold()
    try:
        gc.set_threshold(700, 10, 10)
        with memory.fewer_gc_passes():
            assert gc.get_threshold() == memory.SEARCH_GC_THRESHOLDS
            with memory.fewer_gc_passes():
                assert gc.get_threshold()[0] == memory.SEARCH_GC_THRESHOLDS[0]
            assert gc.get_threshold()[0] == memory.SEARCH_GC_THRESHOLDS[0]
        assert gc.get_threshold() == (700, 10, 10)
        with pytest.raises(KeyError):
            with memory.fewer_gc_passes():
                raise KeyError
        assert gc.get_threshold() == (700, 10, 10)
        for setting in (0, memory.SEARCH_GC_THRESHOLDS[0] * 2):  # off; rarer still
            gc.set_threshold(setting, 10, 10)
            with memory.fewer_gc_passes():
                assert gc.get_threshold()[0] == setting
    finally:
        gc.set_threshold(*before)


# ----------------------------------------------------------------------
# The benchmark tool
# ----------------------------------------------------------------------
def test_traces_repeat_and_compare_finds_a_difference(tmp_path):
    task = bench.tasks_for("random", 1)[0]
    first = json.loads(json.dumps(bench.trace(task)))
    second = json.loads(json.dumps(bench.trace(task)))
    paths = [tmp_path / "a.jsonl", tmp_path / "b.jsonl", tmp_path / "c.jsonl"]
    paths[0].write_text(json.dumps(first) + "\n")
    paths[1].write_text(json.dumps(second) + "\n")
    assert bench.compare(paths[0], paths[1])["ok"]
    changed = dict(second)
    key = next(
        k for k, v in second.items() if isinstance(v, list) and v and k != "task"
    )
    changed[key] = second[key][:-1]
    paths[2].write_text(json.dumps(changed) + "\n")
    assert not bench.compare(paths[0], paths[2])["ok"]


def test_games_stepped_side_by_side_play_as_they_do_alone():
    seeds = [TEST_SPACE + 90 + i for i in range(4)]
    alone = [replay.state_digest(_play(*_env(seed))) for seed in seeds]
    games = [_env(seed) for seed in seeds]
    while any(not env.game.over for env, _policies in games):
        for env, policies in games:
            _play(env, policies, limit=1)
    assert [replay.state_digest(env.game) for env, _policies in games] == alone


def test_many_games_benchmark():
    first = bench.many_workload(3, steps_per_game=20)
    again = bench.many_workload(3, steps_per_game=20)
    assert first["steps"] == 60 and first["logs"] == again["logs"]
    traced = bench.many_workload(2, steps_per_game=20, traced=True)
    assert traced["live_game_kb"] > traced["new_game_kb"] > 0
