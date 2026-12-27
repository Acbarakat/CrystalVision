"""Many games at once (#128): ``engine/flat/rest.py`` and ``simulation/server``."""

import copy
import pickle
import random
import threading

import pytest

pytest.importorskip("pettingzoo")
pytest.importorskip("lupa")

from crystalvision.simulation import server as servers  # noqa: E402
from crystalvision.simulation.decks import load_deck_codes  # noqa: E402
from crystalvision.simulation.engine.abilities import AppliedEffect  # noqa: E402
from crystalvision.simulation.engine.actions import Payment, PlayCard  # noqa: E402
from crystalvision.simulation.engine.flat import layout as at  # noqa: E402
from crystalvision.simulation.engine.flat import play, rest, shadow  # noqa: E402
from crystalvision.simulation.engine.replay import (  # noqa: E402
    GameRecorder,
    state_digest,
)
from crystalvision.simulation.envs.pettingzoo import (  # noqa: E402
    FFTCGAECEnv,
    SeededSelectors,
)
from crystalvision.simulation.learning import ladder  # noqa: E402
from crystalvision.simulation.learning.policies import RandomPolicy  # noqa: E402

SEED = 42_000_100
DECKS = [load_deck_codes("2016_FFVII"), load_deck_codes("2016_FFX")]


@pytest.fixture(params=["on", "off"])
def played(request, monkeypatch):
    """Games on the block, and by the engine alone."""
    monkeypatch.setenv(play.SWITCH, request.param)


def _env(condition="starter_mix", seed=SEED, **options):
    decks, pair, _label = ladder.ext.game_decks(condition, seed, seed)
    env = FFTCGAECEnv(
        [decks[pair[0]], decks[pair[1]]],
        seed=seed,
        action_mode="base",
        selectors=SeededSelectors(seed),
        **options,
    )
    env.reset(seed=seed)
    return env


def _play(env, moves, rests, seed=1):
    """Random moves; the state after each, and the number of times the game rested."""
    policies = [RandomPolicy(seed), RandomPolicy(seed + 1)]
    states, rested = [], 0
    for _ in range(moves):
        if env.over:
            break
        if rests:
            rested += env.rest(deep=rests == "deep")
        seat = env.decision_player
        env.advance(policies[seat].choose_index(env, seat))
        states.append(state_digest(env.game) + "".join(env.game.state.log[-3:]))
    return states, rested


# ----------------------------------------------------------------------
# Games at rest
# ----------------------------------------------------------------------
@pytest.mark.parametrize("rests", ["little", "deep"])
@pytest.mark.parametrize("trusted", [True, False])
@pytest.mark.parametrize("make", [_env, shadow.any_env])
def test_a_game_that_rests_after_every_move_goes_on_the_same(
    played, make, trusted, rests
):
    envs = [make(), make()] if make is _env else [make(5), make(5)]
    if trusted:
        for env in envs:
            env.play_trusted()
    states, _ = _play(envs[0], 60, False)
    same, rested = _play(envs[1], 60, rests)
    assert same == states
    assert rested == len(states) > 30
    assert envs[0].game.state.log == envs[1].game.state.log
    assert envs[0].legal_actions == envs[1].legal_actions


def test_a_game_at_rest_is_small(monkeypatch):
    monkeypatch.setenv(play.SWITCH, "on")
    env = _env()
    env.play_trusted()
    _play(env, 40, False)
    assert not env.rests
    assert env.rest() and env.rests
    assert env.rest()  # as it does already
    resting = env.__dict__["_resting"][0]
    assert len(resting.numbers) < 1500
    assert resting.game.state is None and resting.bridge is None
    assert set(env.__dict__) == {"_resting"}
    assert not env.over  # which wakes it
    assert not env.rests


@pytest.mark.parametrize("words", [0, 1, 623, 624, 625, 3000])
def test_random_numbers_are_counted(words):
    rng = random.Random(SEED)
    for _ in range(words):
        rng.getrandbits(32)
    found = rest.drawn(rng, SEED)
    assert type(found) is rest.Drawn and found.words == words
    assert rest.drawn(found, SEED) is found
    assert rest.again(found).getstate() == rng.getstate()
    assert rest.again(rng) is rng


def test_random_numbers_of_another_kind_stay():
    rng = random.Random(SEED)
    assert rest.drawn(rng, SEED + 1) is rng
    assert rest.drawn(rng, None) is rng
    assert rest.drawn(None, SEED) is None
    for _ in range(rest.ROUNDS * rest.WORDS + 1):  # more than are looked for
        rng.getrandbits(32)
    assert rest.drawn(rng, SEED) is rng
    rng = random.Random(SEED)
    rng.gauss(0, 1)  # which keeps a second number for later
    assert rest.drawn(rng, SEED) is rng


def test_selectors_of_a_game_in_a_deep_rest():
    """Somebody outside may know them."""
    decks, pair, _label = ladder.ext.game_decks("starter_mix", SEED, SEED)
    selectors = SeededSelectors(SEED, mode="random")
    env = FFTCGAECEnv(
        [decks[pair[0]], decks[pair[1]]],
        seed=SEED,
        action_mode="base",
        selectors=selectors,
    )
    env.reset(seed=SEED)
    selectors.rng.random()
    expected = selectors.rng.getstate()
    env.rest(deep=True)
    assert type(selectors._rng) is rest.Drawn
    assert selectors.rng.getstate() == expected
    assert env.rests


def test_resting_leaves_no_trace_in_what_is_set_meanwhile():
    env = _env()
    env.rewards = {"player_0": 3, "player_1": 0}
    env.rest()
    env.agent_selection = "player_1"
    assert env.rests
    assert env.rewards == {"player_0": 3, "player_1": 0}
    assert env.agent_selection == "player_1"
    assert env.terminations == {"player_0": False, "player_1": False}
    with pytest.raises(AttributeError, match="no attribute 'nothing'"):
        env.nothing  # pylint: disable=pointless-statement


def test_copies_of_a_game_at_rest(played):
    env = _env()
    _play(env, 20, False)
    expected = state_digest(env.game)
    for how in (copy.deepcopy, copy.copy):
        env.rest()
        assert state_digest(how(env).game) == expected


def test_what_only_the_objects_say_survives(monkeypatch):
    """Effects on permanents: those with a word in the block, and those without."""
    monkeypatch.setenv(play.SWITCH, "on")
    env = _env()
    env.play_trusted()
    while not env.game.state.players[0].forwards:
        assert not env.over
        _play(env, 1, False)
    for change in ("power", "job"):
        game = env.game
        forward = game.state.players[0].forwards[0]
        if change == "power":
            forward.temporary_keywords["Haste"] = game.state.turn
            forward.effect_records.append(
                AppliedEffect("keyword", value="Haste", expires_turn=game.state.turn)
            )
        else:
            forward.temporary_jobs["Moogle"] = game.state.turn
        env._block_play.forget()
        expected = state_digest(game)
        assert env.rest()
        resting = env.__dict__["_resting"][0]
        assert bool(resting.kept) == (change == "power")
        assert (resting.bridge is not None) == (change == "job")
        assert state_digest(env.game) == expected
        assert env.game.state.players[0].forwards[0].temporary_keywords


def test_a_recorded_game_may_rest(played):
    records = []
    for rests in (False, True):
        env = _env()
        recorder = GameRecorder.attach(env.game)
        _play(env, 40, rests)
        env.game  # pylint: disable=pointless-statement
        records.append(recorder.record().dumps())
    assert records[0] == records[1]


@pytest.mark.parametrize(
    "value", [0, 251, 252, 255, 256, 65535, 65536, (1 << 24) - 1, 1 << 24, -1, at.NONE]
)
def test_numbers_as_bytes(value):
    from crystalvision.simulation.engine.flat import arrays

    room = bytearray(8)
    end = arrays.write_number(room, 1, value)
    assert arrays.read_number(room, 1) == value
    assert arrays.number_size(room, 1) == end - 1


def test_a_log_is_compressed():
    log, lines = rest.Log(), [f"[turn {i}] player_0 plays a card" for i in range(500)]
    for i in range(0, 500, 7):
        log.add(lines[i : i + 7])
    log.add([])
    assert log.lines() == lines and log.count == 500
    assert sum(map(len, log.packed)) + len(log.last) < 5000


# ----------------------------------------------------------------------
# One process
# ----------------------------------------------------------------------
def _outside(server, status, index=0):
    """A move for whoever decides: a player outside, or a policy."""
    if status.seat == 0:
        actions = server.actions(status.id, 0)
        return server.act(status.id, 0, index % len(actions), status.revision)
    return server.play(status.id, 1)


def _finish(server, status, moves=400):
    for number in range(moves):
        if status.over:
            break
        status = _outside(server, status, 7 * number)
    return status


def _end(game):
    return state_digest(game), len(game.state.log)


@pytest.mark.parametrize("awake", [0, 2])
def test_games_do_not_notice_each_other(played, awake):
    alone = []
    for seed in range(4):
        registry = servers.GameRegistry()
        game = registry.create(DECKS, seed, (None, "random"))
        game = _finish(registry, game, 80)
        alone.append((game.revision, game.winner, registry.log(game.id)))
    registry = servers.GameRegistry(awake=awake)
    games = [registry.create(DECKS, seed, (None, "random")) for seed in range(4)]
    for number in range(80):
        games = [
            game if game.over else _outside(registry, game, 7 * number)
            for game in games
        ]
        assert sum(not each.env.rests for each in registry._sessions.values()) <= awake
    together = [(game.revision, game.winner, registry.log(game.id)) for game in games]
    assert together == alone
    assert registry.games() == games and len(registry) == 4


def test_policies_play_a_game_out():
    registry = servers.GameRegistry()
    game = registry.play(registry.create(DECKS, 3, ("random", "random")).id)
    assert game.over and game.seat is None and game.winner in (0, 1)
    assert registry.play(game.id) == game
    again = registry.create(DECKS, 3, ("random", "random"))
    while not again.over:
        again = registry.play(again.id, 5)
    assert again.revision == game.revision
    assert registry.log(again.id) == registry.log(game.id)


def test_what_is_refused_changes_nothing():
    registry = servers.GameRegistry(limit=2)
    game = registry.create(DECKS, 1, (None, "random"), first_player=0)
    assert game.seat == 0 and game.revision == 0
    with registry.look(game.id) as objects:
        before = state_digest(objects)
    count = len(registry.actions(game.id, 0))
    for error, call in (
        (servers.StaleRevision, lambda: registry.act(game.id, 0, 0, 1)),
        (servers.NotYourTurn, lambda: registry.act(game.id, 1, 0, 0)),
        (servers.NotYourTurn, lambda: registry.actions(game.id, 1)),
        (servers.IllegalChoice, lambda: registry.act(game.id, 0, count, 0)),
        (servers.IllegalChoice, lambda: registry.act(game.id, 0, -1, 0)),
        (servers.IllegalChoice, lambda: registry.act(game.id, 0, "0", 0)),
        (servers.UnknownGame, lambda: registry.act("nothing", 0, 0, 0)),
        (ValueError, lambda: registry.create(DECKS, 1, ("nobody", None))),
    ):
        with pytest.raises(error):
            call()
    with registry.look(game.id) as objects:
        assert state_digest(objects) == before
    assert registry.status(game.id) == game and len(registry) == 1


def test_a_policy_has_its_seat_for_itself():
    registry = servers.GameRegistry()
    game = registry.create(DECKS, 1, ("random", None), first_player=0)
    with pytest.raises(servers.NotYourTurn):
        registry.act(game.id, 0, 0, 0)
    assert registry.play(game.id, 0) == game
    moved = registry.play(game.id)
    assert moved.over or moved.seat == 1
    assert registry.play(game.id) == moved  # the player outside decides


def test_a_player_can_say_how_it_pays():
    registry = servers.GameRegistry()
    game = registry.create(DECKS, 2, (None, None))
    for _ in range(200):
        actions = registry.actions(game.id, game.seat)
        plays = [
            i
            for i, action in enumerate(actions)
            if isinstance(action, PlayCard)
            and len(registry.payments(game.id, game.seat, i)) > 1
        ]
        if plays:
            break
        game = registry.act(game.id, game.seat, 0, game.revision)
    options = registry.payments(game.id, game.seat, plays[0])
    with registry.look(game.id) as objects:
        before = state_digest(objects)
        hand = list(objects.state.players[game.seat].hand)
    for wrong in (
        Payment((), ()),
        Payment((99,), (99,)),
        Payment((-1,), ()),
        "nothing",
    ):
        with pytest.raises(servers.IllegalChoice):
            registry.act(game.id, game.seat, plays[0], game.revision, wrong)
    with pytest.raises(servers.IllegalChoice):
        registry.act(game.id, game.seat, len(actions) - 1, game.revision, options[0])
    with registry.look(game.id) as objects:
        assert state_digest(objects) == before
    seat, paid = game.seat, options[-1]
    game = registry.act(game.id, seat, plays[0], game.revision, paid)
    with registry.look(game.id) as objects:
        left = [card.code for card in objects.state.players[seat].hand]
    spent = {actions[plays[0]].hand_index, *paid.discards}
    assert left == [card.code for i, card in enumerate(hand) if i not in spent]


def test_a_game_can_be_played_again_elsewhere():
    registry = servers.GameRegistry()
    game = _finish(registry, registry.create(DECKS, 5, (None, "random")), 60)
    exported = pickle.loads(pickle.dumps(registry.export(game.id)))
    other = servers.GameRegistry()
    same = other.restore(exported, game.id)
    assert same == game
    assert other.log(game.id) == registry.log(game.id)
    ends = [_finish(each, game, 100) for each in (registry, other)]
    assert ends[0] == ends[1]


def test_a_game_may_be_closed_while_somebody_looks():
    registry = servers.GameRegistry()
    game = registry.create(DECKS, 1)
    with registry.look(game.id) as looked_at:
        registry.close(game.id)
        assert looked_at.state.players
    assert not registry.games() and not registry._awake


def test_games_make_room():
    now = [0.0]
    registry = servers.GameRegistry(limit=2, idle=60, clock=lambda: now[0])
    first = registry.create(DECKS, 1)
    now[0] = 50
    second = registry.create(DECKS, 2)
    with pytest.raises(servers.ServerFull):
        registry.create(DECKS, 3)
    now[0] = 70
    third = registry.create(DECKS, 3)
    assert registry.games() == [second, third]
    with pytest.raises(servers.UnknownGame):
        registry.status(first.id)
    registry.close(second.id)
    assert registry.games() == [third]


def test_games_that_wait_fall_asleep(monkeypatch):
    monkeypatch.setenv(play.SWITCH, "on")
    now = [0.0]
    registry = servers.GameRegistry(awake=1, sleep=5, clock=lambda: now[0])
    alone = servers.GameRegistry(sleep=1e9)
    seats = (None, "random")
    games = [registry.create(DECKS, seed, seats) for seed in range(8)]
    same = [alone.create(DECKS, seed, seats) for seed in range(8)]
    for _round in range(6):
        for place, game in enumerate(games):
            now[0] += 1
            games[place] = _finish(registry, game, 3)
            same[place] = _finish(alone, same[place], 3)
            asleep = [
                session
                for session in registry._sessions.values()
                if session.env.rests
                and type(session.env.__dict__["_resting"][0].game.rng) is rest.Drawn
            ]
            assert len(registry._awake) == 1
            assert len(registry._resting) + len(asleep) == 7
            if _round:
                assert len(asleep) == 3
                assert all(now[0] - session.used >= 5 for session in asleep)
    for game, other in zip(games, same):
        assert (game.revision, game.winner) == (other.revision, other.winner)
        assert registry.log(game.id) == alone.log(other.id)


def test_threads_may_share_a_registry():
    registry = servers.GameRegistry(awake=1)
    games = [registry.create(DECKS, seed, ("random",) * 2) for seed in range(4)]
    ends: list = [None] * 4

    def run(number):
        game = games[number]
        while not game.over:
            game = registry.play(game.id, 3)
        ends[number] = game.revision, registry.log(game.id)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for seed, end in enumerate(ends):
        game = registry.play(registry.create(DECKS, seed, ("random",) * 2).id)
        assert end == (game.revision, registry.log(game.id))


# ----------------------------------------------------------------------
# Several processes
# ----------------------------------------------------------------------
def _cards_in_hand(game, seat):
    return len(game.state.players[seat].hand)


def test_a_server_of_several_processes():
    registry = servers.GameRegistry()
    with servers.GameServer(processes=2, thinkers=1, awake=1) as server:
        games = [server.create(DECKS, seed, (None, "random")) for seed in range(4)]
        assert sorted(game.id[0] for game in games) == ["0", "0", "1", "1"]
        slow = server.create(DECKS, 9, ("ismcts10", None))
        assert slow.id[0] == "2"
        assert server.look(games[0].id, _cards_in_hand, 0) in (5, 6)
        for seed, game in enumerate(games):
            game = _finish(server, game, 60)
            same = _finish(registry, registry.create(DECKS, seed, (None, "random")), 60)
            assert (game.revision, game.winner) == (same.revision, same.winner)
            assert server.log(game.id) == registry.log(same.id)
        with pytest.raises(servers.StaleRevision):
            server.act(slow.id, 0, 0, 5)
        with pytest.raises(servers.UnknownGame):
            server.status("7:nothing")
        with pytest.raises(servers.UnknownGame):
            server.status("nothing")
        with pytest.raises(TypeError):  # the Game itself stays where it is
            server.look(slow.id, _itself)
        assert len(server.games()) == 5
        server.close(slow.id)
        assert len(server.games()) == 4
        assert len(server.expire(0)) == 4 and not server.games()


def test_many_requests_at_once():
    with servers.GameServer(processes=2) as server:
        games = [server.create(DECKS, seed) for seed in range(6)]
        found = server.submit_all(
            [(game.id, "actions", game.seat) for game in games]
            + [(games[0].id, "act", 0, 0, 7), ("0:nothing", "status")]
        )
        actions = [future.result() for future in found[:6]]
        assert actions == [server.actions(game.id, game.seat) for game in games]
        with pytest.raises(servers.StaleRevision):
            found[6].result()
        with pytest.raises(servers.UnknownGame):
            found[7].result()
        with pytest.raises(ValueError):
            server.submit(games[0].id, "create")
        # Each at its place in the row, though one before it is refused
        game = games[1]
        first, refused, second = server.submit_all(
            [
                (game.id, "act", game.seat, 0, 0),
                (game.id, "look", _itself),
                (game.id, "status"),
            ]
        )
        assert first.result() == second.result() != game
        with pytest.raises(TypeError):
            refused.result()
        # What the other process cannot read does no harm to it
        for view in (_Unknown(), threading.Lock()):
            with pytest.raises((servers.GameServerError, TypeError)):
                server.look(game.id, view)
        assert server.status(game.id) == second.result()
        # Those of a process that has ended fail, the others do not
        server._shards[0].process.kill()
        server._shards[0].process.join()
        found = server.submit_all([(game.id, "status") for game in games])
        dead = [future.exception() for future in found]
        assert [type(error) for error in dead].count(servers.ShardDied) == 3
        assert dead.count(None) == 3


class _Unknown:
    """Can be sent, but not be received."""

    def __reduce__(self):
        return int, ("nothing",)


def _itself(_game):
    return threading.Lock()


def test_a_shard_that_dies_takes_only_its_own_games():
    with servers.GameServer(processes=2) as server:
        first, second = [server.create(DECKS, seed) for seed in (1, 2)]
        server._shards[0].process.kill()
        server._shards[0].process.join()
        with pytest.raises(servers.ShardDied):
            server.actions(first.id, first.seat)
        assert server.actions(second.id, second.seat)
        third = server.create(DECKS, 3)
        assert third.id[0] == "1"
        assert {game.id for game in server.games()} == {second.id, third.id}


def test_a_server_needs_a_process():
    with pytest.raises(ValueError):
        servers.GameServer(0)
