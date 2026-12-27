"""Games on the flat state (#128): ``engine/flat/play.py`` and its shadow check."""

import copy
import dataclasses
import pickle
import random

import pytest

pytest.importorskip("pettingzoo")
pytest.importorskip("lupa")

from crystalvision.simulation.engine import compiled  # noqa: E402
from crystalvision.simulation.engine.abilities import (  # noqa: E402
    ActivateAbility,
    PermanentRef,
)
from crystalvision.simulation.engine.actions import (  # noqa: E402
    Attack,
    Block,
    DiscardToHandLimit,
    PartyAttack,
    Pass,
    Payment,
    PlayCard,
)
from crystalvision.simulation.engine.agents import RandomAgent  # noqa: E402
from crystalvision.simulation.engine.cards import load_card_database  # noqa: E402
from crystalvision.simulation.engine.clone import clone, fingerprint  # noqa: E402
from crystalvision.simulation.engine.flat import (  # noqa: E402
    core,
    play,
    shadow,
    turns,
)
from crystalvision.simulation.engine.flat import layout as at  # noqa: E402
from crystalvision.simulation.engine.flat.bridge import Bridge  # noqa: E402
from crystalvision.simulation.engine.flat.printings import NotFlat  # noqa: E402
from crystalvision.simulation.engine.heuristics import (  # noqa: E402
    HeuristicPaymentAgent,
)
from crystalvision.simulation.engine.replay import (  # noqa: E402
    GameRecorder,
    state_digest,
)
from crystalvision.simulation.engine.rules import IllegalAction  # noqa: E402
from crystalvision.simulation.engine.state import (  # noqa: E402
    AppliedEffect,
    Permanent,
    Phase,
    Step,
)
from crystalvision.simulation.envs.pettingzoo import (  # noqa: E402
    FFTCGAECEnv,
    SeededSelectors,
)
from crystalvision.simulation.learning import bench, ismcts, ladder  # noqa: E402
from crystalvision.simulation.learning.policies import RandomPolicy  # noqa: E402

SEED = 42_000_100


@pytest.fixture(autouse=True)
def on(monkeypatch):
    monkeypatch.setenv(play.SWITCH, "on")


def _env(condition="starter_mix", seed=SEED):
    decks, pair, _label = ladder.ext.game_decks(condition, seed, seed)
    env = FFTCGAECEnv(
        [decks[pair[0]], decks[pair[1]]],
        seed=seed,
        reveal_all={0: "forget", 1: "forget"},
        action_mode="base",
        selectors=SeededSelectors(seed),
        first_player=0,
    )
    env.reset(seed=seed)
    return env


def _play(env, moves, seed=1):
    """Random moves; returns the state after each."""
    policies = [RandomPolicy(seed), RandomPolicy(seed + 1)]
    states = []
    for _ in range(moves):
        if env.game.over:
            break
        seat = env.possible_agents.index(env.agent_selection)
        env.advance(policies[seat].choose_index(env, seat))
        states.append(state_digest(env.game))
        env.agent_selection = env.possible_agents[env.game.decision_player]
    return states


# ----------------------------------------------------------------------
# The same games
# ----------------------------------------------------------------------
@pytest.mark.parametrize("workload", ["random_heur", "snapshot"])
def test_whole_games_are_the_same_as_without_the_block(workload, monkeypatch):
    """Every decision, digest, log line and random number of the whole game."""
    bench.warm_up()
    tasks = bench.tasks_for(workload, 1)
    ours = [bench._strip(bench.trace(task)) for task in tasks]
    monkeypatch.setenv(play.SWITCH, "off")
    assert ours == [bench._strip(bench.trace(task)) for task in tasks]


def test_searches_are_the_same_as_without_the_block(monkeypatch):
    found = {}
    for switch in ("on", "off"):
        monkeypatch.setenv(play.SWITCH, switch)
        env = _env()
        _play(env, 40)
        assert (env._block_play is None) == (switch == "off")
        seat = env.game.decision_player
        policy = ismcts.ISMCTSPolicy(iterations=8, seed=5, verify=True)
        index = policy.choose_index(env, seat)
        found[switch] = index, policy.last_root, policy.stats["sim_steps"]
        assert policy.stats["contamination"] == 0
    assert found["on"] == found["off"]


def test_a_simulation_changes_nothing_of_the_game():
    env = _env()
    _play(env, 60)
    policy = ismcts.ISMCTSPolicy(iterations=2, seed=3)

    def everything():
        kept = {k: v for k, v in vars(env).items() if k not in ("_game", "_block_play")}
        return pickle.dumps((fingerprint(env.game), kept))

    before = everything()
    sim = policy._simulation_env(env, 0, random.Random(5))
    assert sim.game.rng is not env.game.rng
    assert sim.payment_agent is not env.payment_agent
    assert sim._cumulative_rewards is not env._cumulative_rewards
    policy._rollout(sim, random.Random(6), 0)
    assert sim.over
    assert everything() == before


@pytest.mark.parametrize("workload", ["random", "snapshot"])
def test_every_move_is_the_engines(workload):
    """Also: most steps are played on the block, so this checks something."""
    bench.warm_up()
    checked = shadow.Shadow()
    shadow.play(checked, [workload], 1)
    assert checked.moves > 200 and not checked.failures
    assert checked.played_out == (5 if workload == "random" else 0)
    for step in range(len(play.STEPS) + 1):  # payments too
        total = sum(n for (what, _), n in checked.steps.items() if what == step)
        assert checked.steps[step, at.DONE] > 0.75 * total > 0


@pytest.mark.parametrize("silent", [False, True])
def test_random_moves_are_those_of_random_policies(silent):
    """Whole games at once and one move at a time, with cards of all sets."""
    for index in range(8):
        env = shadow.any_env(index)
        moves = clone(env)
        ends = []
        for each, limit in ((env, 5000), (moves, 0)):
            each.simulate() if silent else each.play_trusted()
            policies = [RandomPolicy(index), RandomPolicy(-index)]
            steps = 0
            while not each.over:
                before = steps
                if limit:
                    rngs = [policy.rng for policy in policies]
                    steps = each.random_moves(*rngs, steps, limit)
                if steps == before:
                    seat = each.decision_player
                    each.advance(policies[seat].choose_index(each, seat))
                    steps += 1
            if silent:
                each.game.state.log = []
            draws = [policy.rng.random() for policy in policies]
            ends.append((steps, each.winner, state_digest(each.game), draws))
        assert ends[0] == ends[1]


def test_random_moves_stop_at_the_limit():
    ends = []
    for at_once in (True, False):
        env = _env()
        env.play_trusted()
        policies = [RandomPolicy(5), RandomPolicy(6)]
        steps = 0
        for limit in range(3, 90, 3):
            while steps < limit:
                before = steps
                if at_once:
                    steps = env.random_moves(
                        policies[0].rng, policies[1].rng, steps, limit
                    )
                    assert before <= steps <= limit
                if steps == before:
                    seat = env.decision_player
                    env.advance(policies[seat].choose_index(env, seat))
                    steps += 1
        ends.append((state_digest(env.game), env.legal_actions))
    assert ends[0] == ends[1]


# ----------------------------------------------------------------------
# Objects that are only brought up to date when somebody asks for the game
# ----------------------------------------------------------------------
def test_the_facts_of_a_game_whose_objects_are_behind():
    env, plain = _env(), _env()
    env.play_trusted()
    plain._block_play = None
    policies = [[RandomPolicy(1), RandomPolicy(2)] for _ in range(2)]
    behind = 0
    while not plain.over:
        for each, chosen in zip((env, plain), policies):
            seat = each.decision_player
            each.advance(chosen[seat].choose_index(each, seat))
        behind += env._block_play.behind
        assert (env.over, env.winner) == (plain.over, plain.winner)
        assert env.decision_player == plain.decision_player
        hand = plain.game.state.players[1].hand
        assert [env.hand_card(1, i) for i in range(len(hand))] == list(hand)
        if behind % 5 == 0:
            assert state_digest(env.game) == state_digest(plain.game)
            assert not env._block_play.behind
    assert behind > 50
    assert state_digest(env.game) == state_digest(plain.game)


@pytest.mark.parametrize("copied", [clone, copy.deepcopy])
def test_a_copy_of_an_environment_whose_game_is_behind(copied):
    env, plain = _env(), _env()
    env.play_trusted()
    states = _play(plain, 40)
    policies = [RandomPolicy(1), RandomPolicy(2)]
    for _ in range(40):
        seat = env.decision_player
        env.advance(policies[seat].choose_index(env, seat))
    assert env._block_play.behind
    made = copied(env)
    assert state_digest(made.game) == states[-1]
    assert made.legal_actions == plain.legal_actions
    assert _play(made, 40, 9) == _play(plain, 40, 9) == _play(env, 40, 9)


# ----------------------------------------------------------------------
# When a game is played on the block, and when not
# ----------------------------------------------------------------------
def test_the_switch(monkeypatch):
    for value, answer in (("on", True), ("off", False), ("auto", compiled.active())):
        monkeypatch.setenv(play.SWITCH, value)
        assert play.plays_on_block() == answer
    monkeypatch.delenv(play.SWITCH)
    assert play.plays_on_block() == compiled.active()
    monkeypatch.setenv(play.SWITCH, "yes")
    with pytest.raises(ValueError, match="auto, on or off"):
        play.plays_on_block()


def test_the_game_may_be_changed_between_moves():
    """The interface, a test or a script does that; only a search promises not to."""
    env = _env()
    _play(env, 30)
    twin = clone(env)
    twin._block_play = None
    for game in (env.game, twin.game):
        player = game.state.players[game.decision_player]
        player.damage_zone.append(player.deck.pop())
        player.hand.append(player.break_zone.pop() if player.break_zone else None)
        if player.hand[-1] is None:
            player.hand.pop()
    for each in (env, twin):
        each._actions = each.game.legal_actions()
    assert _play(env, 60) == _play(twin, 60)


def test_an_illegal_action_changes_nothing():
    env = _env()
    _play(env, 20)
    game, player = env.game, env._block_play
    before = fingerprint(game)
    with pytest.raises(IllegalAction):
        player.apply(game, Attack(15))
    unpaid = next(a for a in game.legal_actions() if isinstance(a, PlayCard))
    with pytest.raises(IllegalAction):
        player.apply(game, unpaid)
    assert fingerprint(game) == before
    twin = clone(env)
    twin._block_play = None
    assert _play(env, 40) == _play(twin, 40)


def test_a_recorded_game_is_played_on_the_block_too():
    records = []
    for on_block in (True, False):
        env = _env()
        if not on_block:
            env._block_play = None
        recorder = GameRecorder.attach(env.game)
        _play(env, 60)
        records.append(recorder.record().dumps())
    assert records[0] == records[1]
    env._block_play = play.BlockPlay()
    env._block_play.counts = {}
    _play(env, 10)
    assert len(recorder.steps) >= 60 and env._block_play.counts


def test_a_state_without_a_block_is_played_by_the_engine():
    env = _env()
    _play(env, 60)
    game = env.game
    forwards = [p for player in game.state.players for p in player.forwards]
    forwards[0].damage = 0.5
    twin = clone(env)
    twin._block_play = None
    env._block_play.counts = counts = {}
    assert _play(env, 1) == _play(twin, 1) and counts == {}
    assert _play(env, 80) == _play(twin, 80)
    assert counts  # the damage is gone after the turn


def test_effects_of_a_turn_end_after_the_discard_to_the_hand_limit():
    """The engine keeps them in lists of its own, so it has to end the turn."""
    env = _env()
    game = env.game
    player = game.state.players[game.state.turn_player]
    while len(player.hand) <= game.rules.hand_limit:
        player.hand.append(player.deck.pop())
    game.state.phase = Phase.END
    game.state.hand_discard_pending = True
    game.turn_effects.append((game.state.turn, 0, "damage_increase", {}, None))
    twin = clone(game)
    env._block_play.apply(game, DiscardToHandLimit((0,)))
    twin.apply(DiscardToHandLimit((0,)))
    assert game.turn_effects == [] and game.state.turn == 2
    assert state_digest(game) == state_digest(twin)


@pytest.mark.parametrize(
    "kind, expires, passes",
    [
        ("power", None, True),
        ("keyword", 0, True),
        ("keyword", 1, False),
        ("other", None, True),
    ],
)
def test_what_ends_with_the_turn_ends_on_the_block(kind, expires, passes):
    env = _env()
    game = env.game
    turn = game.state.turn
    _field(game, 0, "forwards", "1-001H")
    changed = game.state.players[0].forwards[0]
    changed.once_per_turn_used["x"] = turn
    changed.temporary_keywords["Haste"] = turn + (expires or 0)
    changed.damaged_by.append((turn, changed))
    changed.effect_records.append(
        AppliedEffect(
            kind=kind, expires_turn=None if expires is None else turn + expires
        )
    )
    bridge = Bridge()
    bridge.write(game)
    row = at.S_PLAYERS + at.P_FIELD
    flags = bridge.block[row + at.F_FLAGS]
    assert bool(flags & (at.RARE | at.MINOR)) != passes and flags & at.NOTED
    assert bridge.block[row + at.F_KEYWORDS] == (at.HASTE if passes else 0)
    ours, theirs = clone(env), clone(env)
    theirs._block_play = None
    counts = ours._block_play.counts = {}
    while ours.game.state.turn == turn:
        for one in (ours, theirs):
            one.advance(len(one.legal_actions) - 1)
        assert state_digest(ours.game) == state_digest(theirs.game)
        for found in zip(*(_all_permanents(one.game) for one in (ours, theirs))):
            assert found[0] == found[1]
            assert found[0].effect_records == found[1].effect_records
    left = {answer for _step, answer in counts if answer != at.DONE}
    assert (at.LEFT_RARE in left) != passes, counts
    left = ours.game.state.players[0].forwards[0]
    assert bool(left.temporary_keywords) != passes
    assert not left.once_per_turn_used


def _all_permanents(game):
    return [
        permanent
        for player in game.state.players
        for zone in (player.forwards, player.backups, player.monsters)
        for permanent in zone
    ]


def _field(game, seat, zone, *codes):
    """Permanents from an earlier turn, instead of those in ``zone``."""
    cards = load_card_database()
    permanents = [Permanent(cards.get(code), entered_turn=0) for code in codes]
    getattr(game.state.players[seat], zone)[:] = permanents
    return permanents


def _both(env, action):
    """The legal actions after ``action``, which the engine alone must also give."""
    game = env.game
    twin = clone(game)
    env._block_play.counts = {}
    env._block_play.apply(game, action)
    twin.apply(action)
    assert state_digest(game) == state_digest(twin)
    assert game.legal_actions() == twin.legal_actions()
    actions = env._block_play.actions()
    assert actions is None or actions == twin.legal_actions()
    return twin.legal_actions()


def test_a_backup_with_the_elements_of_the_other_field_pays_for_abilities():
    env = _env()
    game = env.game
    _field(game, 0, "forwards", "1-116L")  # Prishe: an ability for 1 Earth CP
    _field(game, 0, "backups", "1-103C")  # Kimahri: the opponent's Elements
    _field(game, 1, "forwards", "1-069C", "1-096C")
    for player in game.state.players:
        player.hand[:] = []
    abilities = [a for a in _both(env, Attack(0)) if isinstance(a, ActivateAbility)]
    assert [a.source.zone for a in abilities] == ["forwards"]
    assert set(env._block_play.counts) == {(step, at.DONE) for step in range(4)}


@pytest.mark.parametrize("count", [9, 11, 12, 14])
def test_more_parties_than_there_is_room_for(count):
    """The engine then lists the actions."""
    env = _env()
    game = env.game
    _field(game, 0, "forwards", *["1-016C"] * count)
    game.state.players[0].hand.extend(game.state.players[0].deck[:30])
    actions = _both(env, RandomAgent(1).choose_payment(game, PlayCard(0, None)))
    while game.decision_player == 1:
        actions = _both(env, Pass())
    parties = sum(type(action) is PartyAttack for action in actions)
    able = sum(type(action) is Attack for action in actions)
    assert able >= count - 1  # the card may dull one
    assert parties == 2**able - able - 1
    counts = env._block_play.counts
    assert ((3, at.LEFT_OVERFLOW) in counts) == (parties > at.OUT_MAX - at.OUT_REST)


@pytest.mark.parametrize("agent", [RandomAgent, HeuristicPaymentAgent])
def test_a_backup_with_the_elements_of_the_other_field_pays_for_cards(agent):
    """The block does not know its Elements, so the agent has to look itself."""
    env = _env()
    game = env.game
    _field(game, 0, "backups", "1-103C", "1-099C")
    _field(game, 1, "forwards", "1-069C", "1-096C")
    cards = load_card_database()
    game.state.players[0].hand[:] = [cards.get(c) for c in ("1-092C", "1-099C")]
    env.play_trusted()
    player, seat = env._block_play, game.decision_player
    player.bridge.write(game)
    seen = []
    for dull in (False, True):
        game.state.players[0].backups[0].dull = dull
        player.bridge.write(game)
        agents = agent(3), agent(3)
        alone = player.choose_payment(game, seat, at.DO_PLAY, agents[0])
        seen.append(alone)
        paid = player.pay(game, PlayCard(0), agent(3)).payment
        chosen = agents[1].choose_payment(game, PlayCard(0)).payment
        assert (paid.backups, paid.discards) == (chosen.backups, chosen.discards)
    assert seen == [False, True]


def test_a_party_member_that_left_still_protects_the_others():
    env = _env()
    state = env.game.state
    knight, geomancer, thief = _field(
        env.game, 0, "forwards", "1-165C", "1-168C", "1-069C"
    )
    state.phase, state.step = Phase.ATTACK, Step.BLOCK_RESPONSE
    state.party, state.attacker = [knight, geomancer, thief], knight
    (state.blocker,) = _field(env.game, 1, "forwards", "1-201S")
    state.players[0].hand.append(state.players[0].forwards.pop(0).card)
    state.response_player, state.response_passed = 1, {0}
    _both(env, Pass())
    assert geomancer in state.players[0].forwards and geomancer.damage == 0


def test_the_first_attacker_limits_blocks_after_it_left_the_field():
    env = _env()
    state = env.game.state
    lann, auron = _field(env.game, 0, "forwards", "1-027H", "1-002R")
    state.phase, state.step = Phase.ATTACK, Step.ATTACK_RESPONSE
    state.party, state.attacker = [lann, auron], lann
    _field(env.game, 1, "forwards", "1-001H", "1-075C")
    state.players[0].hand.append(state.players[0].forwards.pop(0).card)
    state.response_player, state.response_passed = 1, {0}
    assert _both(env, Pass()) == [Block(1), Pass()]


@pytest.mark.parametrize("others", [(), ("1-103C",)])
def test_a_cost_that_was_paid_too_early_is_taken_back(others):
    """Selphie is dulled and put into the Break Zone. Then the block finds that it has to
    leave the ability to the engine, for which she must be ready again."""
    env = _env()
    game = env.game
    _field(game, 0, "forwards", "1-142R")
    selphie = _field(game, 0, "backups", *others, "18-007C")[-1]
    yuna = _field(game, 1, "forwards", "12-105L")[0]
    yuna.named_element, yuna.named_element_turn = "Fire", game.state.turn
    source = PermanentRef(0, "backups", len(others))
    action = ActivateAbility("18-007C:lua-activated", source, None, Payment())
    twin = clone(game)
    twin.apply(action)
    env._block_play.counts = {}
    env._block_play.apply(game, action, trusted=True)
    assert state_digest(game) == state_digest(twin)
    assert selphie not in game.state.players[0].backups
    assert (0, at.LEFT_PROTECTED) in env._block_play.counts


def test_other_rules_are_played_by_the_engine():
    env = _env()
    env.game.rules = dataclasses.replace(env.game.rules, max_backups=4)
    twin = clone(env)
    twin._block_play = None
    env._block_play.counts = counts = {}
    assert _play(env, 80) == _play(twin, 80) and counts
    env.game.rules = twin.game.rules = dataclasses.replace(
        env.game.rules, enforce_field_limits=False
    )
    counts.clear()
    assert _play(env, 20) == _play(twin, 20) and not counts


# ----------------------------------------------------------------------
# Copies
# ----------------------------------------------------------------------
def test_a_copy_of_a_game_has_a_block_of_its_own():
    env = _env()
    _play(env, 30)
    before = fingerprint(env.game)
    sim = clone(env)
    sim.simulate()
    assert sim._block_play is not env._block_play
    assert sim._block_play.game is None
    lines = len(sim.game.state.log)
    plain = clone(env)
    plain._block_play = None
    plain.simulate()
    actions, states = [], []
    for each in (sim, plain):
        policies = [RandomPolicy(3), RandomPolicy(4)]
        for _ in range(60):
            if each.game.over:
                break
            seat = each.game.decision_player
            actions.append(list(each._actions))
            index = policies[seat].choose_index(each, seat)
            each.advance(index)
            each.agent_selection = each.possible_agents[each.game.decision_player]
        states.append(each.game)
    half = len(actions) // 2
    assert actions[:half] == actions[half:]
    ours, theirs = states
    # A simulation leaves out most of its log, which nobody reads.
    assert lines <= len(ours.state.log) < len(theirs.state.log)
    ours.state.log, theirs.state.log = [], []
    assert state_digest(ours) == state_digest(theirs)
    assert fingerprint(env.game) == before


@pytest.mark.parametrize(
    "copied", [copy.copy, copy.deepcopy, lambda p: pickle.loads(pickle.dumps(p))]
)
def test_other_copies_start_empty(copied):
    env = _env()
    _play(env, 10)
    env._block_play.current = True
    made = copied(env._block_play)
    assert type(made) is play.BlockPlay
    assert not made.current and made.bridge.cards == [None]


# ----------------------------------------------------------------------
# Errors
# ----------------------------------------------------------------------
@pytest.mark.python_engine
def test_an_error_in_a_question_is_raised(monkeypatch):
    env = _env()
    player = env._block_play

    def broken(*_args):
        raise RuntimeError("from a script")

    monkeypatch.setattr(play, "has_keyword", broken)
    monkeypatch.setattr(
        core, "may_attack", lambda *a: core.ask(a[0], at.ASK_KEYWORD, a[2], at.HASTE)
    )
    with pytest.raises(RuntimeError, match="from a script"):
        _play(env, 200)
    assert player.error is None and player.game is None and not player.current
    assert player.bridge.cards != [None]  # but nothing of the game is left
    assert not player.bridge.permanents


@pytest.mark.python_engine
def test_an_answer_that_is_no_number_leaves_the_step_to_the_engine(monkeypatch):
    env = _env()
    game = env.game
    _field(game, 0, "forwards", "1-116L")
    for player in game.state.players:
        player.hand[:] = []

    def half(_value):
        raise NotFlat("half a point of power")

    monkeypatch.setattr(play, "number", half)
    monkeypatch.setattr(
        core, "usable", lambda *a: core.ask(a[0], at.ASK_POWER, a[7], 0)
    )
    _both(env, Attack(0))
    assert env._block_play.counts[3, at.LEFT_LIMIT]


@pytest.mark.python_engine
def test_the_shadow_check_notices_a_wrong_core(monkeypatch):
    """A core that lets a permanent enter dull."""

    def dull(S, T, p, card, _flags):
        return core.enter(S, T, p, card, at.DULL)

    monkeypatch.setattr(turns, "enter", dull)
    bench.warm_up()
    with pytest.raises(shadow.Different, match="'dull', True|features"):
        shadow.play(shadow.Shadow(), ["random"], 1)


@pytest.mark.python_engine
def test_the_shadow_check_notices_a_wrong_payment(monkeypatch):
    """The payments are all there, but in another order."""
    pick = core.pick_backups

    def reverse(S, T, p, left, *rest):
        return pick(S, T, p, S[p + at.P_NFIELD + 1] - left, *rest)

    calls = []

    def once(*args):
        if len(calls) % 2 == 0:
            calls.append(1)
            try:
                return reverse(*args)
            finally:
                calls.append(1)
        return pick(*args)

    monkeypatch.setattr(core, "pick_backups", once)
    bench.warm_up()
    with pytest.raises(shadow.Different, match="payments for|played out"):
        shadow.play(shadow.Shadow(), ["random"], 2)


@pytest.mark.python_engine
def test_the_shadow_check_notices_a_wrong_bridge(monkeypatch):
    """A bridge that does not read damage."""
    read = Bridge.read_permanent

    def lazy(self, S, permanent, f):
        damage = permanent.damage
        read(self, S, permanent, f)
        permanent.damage = damage

    monkeypatch.setattr(Bridge, "read_permanent", lazy)
    bench.warm_up()
    with pytest.raises(shadow.Different, match="forwards"):
        shadow.play(shadow.Shadow(), ["random"], 2)
