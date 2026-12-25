"""Speed paths that must not change any result.

Each fast path is checked against the code it replaced, kept here as the
reference: the rule-process break scan (power floor), payment enumeration
(early return, spend cache), the script registry's ability index and power
grant check, the clone's ``random.Random`` copy, targets declared without a
copy of the game, and the opt-in ISMCTS early
stop (the chosen move, the search RNG afterwards, and so every game, are
unchanged; only the recorded iteration counts shrink).
"""

import copy
import itertools
import random
from types import SimpleNamespace

import pytest

pytest.importorskip("pettingzoo")
pytest.importorskip("lupa")

from crystalvision.simulation.engine import abilities, rules, scripting  # noqa: E402
from crystalvision.simulation.engine.actions import PaymentSpec  # noqa: E402
from crystalvision.simulation.engine.clone import clone, fingerprint  # noqa: E402
from crystalvision.simulation.engine.rules import Game, Phase  # noqa: E402
from crystalvision.simulation.engine.scripting import (  # noqa: E402
    LuaCardRegistry,
    get_registry,
)
from crystalvision.simulation.envs.pettingzoo import (  # noqa: E402
    FFTCGAECEnv,
    SeededSelectors,
)
from crystalvision.simulation.learning import bench  # noqa: E402
from crystalvision.simulation.learning import extended as ext  # noqa: E402
from crystalvision.simulation.learning import ismcts, phase2g  # noqa: E402
from crystalvision.simulation.learning import phase_ismcts as pi  # noqa: E402
from crystalvision.simulation.learning.policies import RandomPolicy  # noqa: E402
from tests.test_simulation_payment_enumeration import (  # noqa: E402
    ELEMENTS,
    _random_case,
    _reference_payment_options,
)

TEST_SPACE = 43_000_000  # outside every protocol seed space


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


def _play(env, policies, each_step=None, limit=5000):
    steps = 0
    while not env.game.over and steps < limit:
        seat = env.possible_agents.index(env.agent_selection)
        env.step(policies[seat].choose_index(env, seat))
        steps += 1
        if each_step is not None:
            each_step(env.game)
    state = env.game.state
    return state.winner, state.draw, state.turn, tuple(state.log)


# ----------------------------------------------------------------------
# Rule-process break scan
# ----------------------------------------------------------------------
def _reference_apply_rule_processes(self) -> None:
    """Game._apply_rule_processes before the power-floor scan (b4fadb1)."""
    if self.over:
        return
    while not self.over:
        players = self.state.players
        sources = [self._continuous_power_sources(player) for player in players]
        batch = [
            (index, permanent)
            for index, player in enumerate(players)
            for permanent in self._all_permanents(player)
            if self._is_broken(permanent, sources)
            and permanent.cannot_break_turn != self.state.turn
        ]
        if not batch:
            break
        previous = self.rule_process_leavers
        self.rule_process_leavers = previous + batch
        try:
            for index, permanent in batch:
                self._break(self.state.players[index], permanent)
        finally:
            self.rule_process_leavers = previous
    defeated = [
        index
        for index, player in enumerate(self.state.players)
        if player.damage >= self.rules.damage_to_lose
    ]
    if len(defeated) == 2:
        self.state.draw = True
        self.state.phase = Phase.END
        self.state.record("Both players are defeated; draw")
    elif defeated:
        self._win(1 - defeated[0])


GAMES = [
    ("random_opus1", TEST_SPACE + 1),
    ("same_FFVII", TEST_SPACE + 2),
    ("same_FFX", TEST_SPACE + 3),
    ("starter_mix", TEST_SPACE + 4),
]


@pytest.mark.python_engine  # replaces a function of the engine
@pytest.mark.parametrize(("condition", "seed"), GAMES)
def test_break_scan_plays_the_same_games_as_the_exact_scan(
    condition, seed, monkeypatch
):
    fast = _play(*_env(condition, seed, seed % 2))
    with monkeypatch.context() as patch:
        patch.setattr(Game, "_apply_rule_processes", _reference_apply_rule_processes)
        assert _play(*_env(condition, seed, seed % 2)) == fast
    with monkeypatch.context() as patch:
        # A possibly negative grant: every permanent takes the exact check.
        patch.setattr(rules, "_power_grants_nonnegative", lambda: False)
        assert _play(*_env(condition, seed, seed % 2)) == fast


@pytest.mark.python_engine
def test_power_floor_only_skips_permanents_the_exact_check_keeps(monkeypatch):
    """Both skips of the scan imply ``_is_broken`` is False, on every
    permanent the scan sees in real games (scripted grants included): the
    board as each rule-process check starts, before anything breaks."""
    counts = {
        "undamaged non-Forward": 0,
        "power above damage": 0,
        "exact": 0,
        "broken": 0,
    }
    scan = Game._apply_rule_processes

    def checked_scan(game):
        assert rules._power_grants_nonnegative()
        sources = [game._continuous_power_sources(p) for p in game.state.players]
        for player in game.state.players:
            for permanent in game._all_permanents(player):
                broken = game._is_broken(permanent, sources)
                counts["broken"] += broken
                # The floor: current power is never below printed (or
                # overriding) power plus the temporary bonus.
                assert game._power_of(permanent, sources) >= permanent.power
                if permanent.damage <= 0 and not permanent.is_forward:
                    counts["undamaged non-Forward"] += 1
                    assert not broken
                elif permanent.power > max(permanent.damage, 0):
                    counts["power above damage"] += 1
                    assert not broken
                else:
                    counts["exact"] += 1
        scan(game)

    monkeypatch.setattr(Game, "_apply_rule_processes", checked_scan)
    for condition, seed in GAMES:
        _play(*_env(condition, seed, seed % 2))
    assert all(count > 0 for count in counts.values()), counts


def test_registry_reports_whether_any_power_grant_is_negative(tmp_path):
    registry = get_registry()
    grants = [g for s in registry._scripts.values() for g in s.power_grants]
    assert grants and min(g.amount for g in grants) >= 0
    assert registry.power_grants_nonnegative is True

    (tmp_path / "9-001X.lua").write_text(
        'return { power_grants = { { amount = 1000, element = "Fire" } } }'
    )
    assert LuaCardRegistry(tmp_path).power_grants_nonnegative is True
    (tmp_path / "9-002X.lua").write_text(
        "return { power_grants = { { amount = -1000 } } }"
    )
    negative = LuaCardRegistry(tmp_path)
    assert negative.power_grants_nonnegative is False


def test_power_floor_is_used_only_when_the_registry_vouches_for_it(
    tmp_path, monkeypatch
):
    (tmp_path / "9-002X.lua").write_text(
        "return { power_grants = { { amount = -1000 } } }"
    )
    negative = LuaCardRegistry(tmp_path)
    monkeypatch.setattr(rules, "_get_registry", lambda: negative)
    assert rules._power_grants_nonnegative() is False
    monkeypatch.setattr(rules, "_get_registry", lambda: SimpleNamespace())
    assert rules._power_grants_nonnegative() is False  # no report: unsafe
    monkeypatch.setattr(rules, "_get_registry", None)
    assert rules._power_grants_nonnegative() is True  # no scripts, no grants


# ----------------------------------------------------------------------
# Payment enumeration
# ----------------------------------------------------------------------
def test_payment_early_return_lists_what_the_reference_lists():
    """Cases whose sources together fall short return at once; the
    exhaustive reference lists nothing for them either."""
    rng = random.Random(20261211)
    short = 0
    for _ in range(1500):
        game, spec, options = _random_case(rng, affordable=False)
        payer = options["player_index"]
        player = game.state.players[game.state.turn_player if payer is None else payer]
        backups = [
            i
            for i, b in enumerate(player.backups)
            if not b.dull and i != spec.excluded_backup
        ]
        discards = [
            i
            for i, c in enumerate(player.hand)
            if i != spec.excluded_hand and rules.LIGHT_DARK.isdisjoint(c.elements)
        ]
        per_discard = max(game.rules.cp_per_discard, 0)
        expected = _reference_payment_options(game, spec, **options)
        assert game.payment_options_for_spec(spec, **options) == expected
        if spec.required_total > len(backups) + per_discard * len(discards):
            short += 1
            assert expected == []
    assert short > 100


def _reference_spends(generated, spec, required_total):
    """The spend loop of payment_options_for_spec before the cache."""
    needed = {}
    for element in spec.required_elements:
        if element != "any":
            needed[element] = needed.get(element, 0) + 1
    if any(generated.count(e) < c for e, c in needed.items()):
        return ()
    if spec.x_cost:
        spend_sizes = range(
            required_total,
            min(
                len(generated),
                required_total
                + (spec.x_max if spec.x_max is not None else len(generated)),
            )
            + 1,
        )
    else:
        spend_sizes = (required_total,)
    return tuple(
        dict.fromkeys(
            tuple(sorted(generated[t] for t in token_ids))
            for size in spend_sizes
            for token_ids in itertools.combinations(range(len(generated)), size)
        )
    )


def test_spend_options_match_the_inline_loop():
    rng = random.Random(11)
    nonempty = 0
    for _ in range(3000):
        generated = [rng.choice(ELEMENTS[:6]) for _ in range(rng.randint(0, 6))]
        x_cost = rng.random() < 0.3
        spec = PaymentSpec(
            required_total=rng.randint(0, 4),
            required_elements=tuple(
                rng.choice(ELEMENTS[:6] + ["any", "any"])
                for _ in range(rng.randint(0, 3))
            ),
            x_cost=x_cost,
            x_max=rng.choice([None, 0, 1, 2, 4]) if x_cost else None,
        )
        needed = {}
        for element in spec.required_elements:
            if element != "any":
                needed[element] = needed.get(element, 0) + 1
        got = Game._spend_options(generated, needed.items(), spec, spec.required_total)
        assert got == _reference_spends(generated, spec, spec.required_total)
        nonempty += bool(got)
    assert nonempty > 500


# ----------------------------------------------------------------------
# Script registry
# ----------------------------------------------------------------------
def test_activated_by_id_is_the_first_match_in_load_order():
    registry = get_registry()

    def reference(ability_id):
        for script in registry._scripts.values():
            for ability in (
                (script.activated,) if script.activated is not None else ()
            ) + script.extra_activated:
                if ability.id == ability_id:
                    return ability
        return None

    ids = [
        ability.id
        for script in registry._scripts.values()
        for ability in ((script.activated,) if script.activated is not None else ())
        + script.extra_activated
    ]
    assert len(ids) > 20
    for ability_id in [*ids, "9-999X:lua-activated", ""]:
        assert registry.activated_by_id(ability_id) is reference(ability_id)


# ----------------------------------------------------------------------
# Clone: random.Random copies
# ----------------------------------------------------------------------
def test_clone_copies_a_random_exactly_and_independently():
    rng = random.Random(5)
    rng.random()
    rng.gauss(0, 1)  # sets gauss_next, part of the state
    reference = copy.deepcopy(rng)
    copied = clone(rng)
    assert type(copied) is random.Random and copied is not rng
    assert copied.getstate() == rng.getstate() == reference.getstate()
    draws = [copied.random(), copied.gauss(0, 1), copied.getrandbits(64)]
    assert draws == [
        reference.random(),
        reference.gauss(0, 1),
        reference.getrandbits(64),
    ]
    assert rng.getstate() != copied.getstate()  # the original did not move
    assert random.Random not in copy._deepcopy_dispatch  # restored after the call

    class Seeded(random.Random):
        pass

    sub = Seeded(9)
    sub_copy = clone(sub)
    assert type(sub_copy) is Seeded and sub_copy.getstate() == sub.getstate()

    shared = [rng, rng]
    pair = clone(shared)
    assert pair[0] is pair[1] and pair[0] is not rng  # one copy per object


def test_cloned_env_keeps_every_random_state_and_plays_on_identically():
    env, policies = _env("same_FFX", TEST_SPACE + 7, 1)
    for _ in range(60):
        seat = env.possible_agents.index(env.agent_selection)
        env.step(policies[seat].choose_index(env, seat))
    before = fingerprint(env.game)
    sim = clone(env)
    assert sim.game.rng is not env.game.rng
    assert sim.game.rng.getstate() == env.game.rng.getstate()
    assert sim.selectors.rng.getstate() == env.selectors.rng.getstate()
    assert sim.payment_agent.rng.getstate() == env.payment_agent.rng.getstate()
    twin = [copy.deepcopy(p) for p in policies]
    continued = _play(sim, policies)
    # (fingerprint hashes object identities: it compares one game over time.)
    assert fingerprint(env.game) == before  # the copy never touched it
    assert _play(env, twin) == continued


# ----------------------------------------------------------------------
# ISMCTS early stop
# ----------------------------------------------------------------------
def test_leader_settled_needs_a_lead_the_remaining_iterations_cannot_close():
    root = ismcts.Node()
    for key, visits in (("a", 6), ("b", 2), ("gone", 9)):
        root.children[key] = ismcts.Node()
        root.children[key].visits = visits
    keys = {"a": 0, "b": 1, "c": 2}  # "gone" is not legal here: ignored
    assert ismcts._leader_settled(root, keys, 3)
    assert not ismcts._leader_settled(root, keys, 4)  # b could tie a
    assert ismcts._leader_settled(root, {"a": 0, "c": 2}, 5)  # c has 0
    assert not ismcts._leader_settled(root, {"c": 2}, 0)  # nothing visited


def test_early_stop_chooses_the_same_moves_with_the_same_rng():
    env, policies = _env("starter_mix", TEST_SPACE + 11, 0)
    off = ismcts.ISMCTSPolicy(iterations=12, seed=5, verify=True)
    on = ismcts.ISMCTSPolicy(iterations=12, seed=5, verify=True, early_stop=True)
    assert "iterations_skipped" not in off.stats and off.early_stop is False
    searches = 0
    while not env.game.over and searches < 8:
        seat = env.possible_agents.index(env.agent_selection)
        if seat == 1 or len(env.legal_actions) < 2:
            env.step(policies[seat].choose_index(env, seat))
            continue
        before = fingerprint(env.game)
        index = off.choose_index(env, seat)
        assert on.choose_index(env, seat) == index
        assert on.rng.getstate() == off.rng.getstate()
        assert sum(v for v, _ in on.last_root.values()) <= 12
        assert fingerprint(env.game) == before
        env.step(index)
        searches += 1
    assert searches == 8
    assert on.card_log == off.card_log
    assert on.stats["contamination"] == off.stats["contamination"] == 0
    assert on.stats["searches"] == off.stats["searches"] == 8
    assert off.stats["iterations"] == 8 * 12
    assert on.stats["iterations"] + on.stats["iterations_skipped"] == 8 * 12
    assert on.stats["iterations_skipped"] > 0  # the stop was exercised
    assert on.stats["sim_steps"] < off.stats["sim_steps"]


@pytest.fixture(scope="module")
def snapshot_w():
    return phase2g.load_snapshot(pi.DEFAULT_SNAPSHOT)[0]


def test_early_stop_plays_the_same_held_out_game(snapshot_w):
    task = {
        "condition": "same_FFVII",
        "seed": 901,
        "opponent": "snapshot",
        "opp": 1,
        "order": "first",
        "g": 0,
        "game_seed": TEST_SPACE + 21,
    }
    settings = {
        "iterations": 5,
        "exploration": pi.PROTOCOL["exploration"],
        "rollout": "random",
        "max_sim_steps": pi.PROTOCOL["max_sim_steps"],
        "reveal": "forget",
        "verify": True,
    }
    off = pi.play_ismcts_game(task, snapshot_w, settings)
    on = pi.play_ismcts_game(task, snapshot_w, {**settings, "early_stop": True})
    for field in ("won", "draw", "truncated", "steps", "turns", "crash", "card_log"):
        assert on[field] == off[field], field
    for field in ("decisions", "searches", "single_action", "contamination"):
        assert on["search"][field] == off["search"][field], field
    skipped = on["search"]["iterations_skipped"]
    assert skipped > 0
    assert on["search"]["iterations"] + skipped == off["search"]["iterations"]
    assert "iterations_skipped" not in off["search"]


def test_early_stop_is_off_in_the_registered_protocol():
    args = pi.build_parser().parse_args(["--out", "x"])
    assert args.early_stop is False
    assert "early_stop" not in pi._settings(args)
    assert set(pi._settings(args)) == {
        "iterations",
        "exploration",
        "rollout",
        "max_sim_steps",
        "reveal",
        "verify",
    }
    on = pi._settings(pi.build_parser().parse_args(["--out", "x", "--early-stop"]))
    assert on["early_stop"] is True
    pi.check_settings(on)
    assert ismcts.ISMCTSPolicy().early_stop is False


# ----------------------------------------------------------------------
# Declaring targets without a copy of the game
# ----------------------------------------------------------------------
def test_choice_lines_reads_scripts_conservatively():
    lines = scripting.choice_lines
    one = "return { on_enter = function(ctx)\n local t = ctx:choose_forward() end }"
    assert lines(one) == (2,)
    assert lines(one.replace("choose_forward", "draw")) == ()
    each = "for _, t in ipairs(ctx:choose_targets({ count = 2 })) do t:dull() end"
    assert lines("return { on_enter = function(ctx) " + each + " end }") == (1,)
    for unsafe in (
        "return { on_enter = function(ctx) for i = 1, 2 do ctx:choose_forward() end end }",
        "return { on_enter = function(ctx) while x do ctx:choose_forward() end end }",
        "local pick = function(ctx) return ctx:choose_forward() end",
        "local function pick(ctx) return ctx:choose_forward() end",
        "return { on_enter = function(ctx) ctx:select_mode(2) end }",
        "return { on_enter = function(ctx) ctx:all_matching({ snapshot = true }) end }",
    ):
        assert lines(unsafe) == ()


def test_every_handler_knows_its_own_choices():
    registry = get_registry()
    wakka = registry.get("1-216S")
    assert registry.target_choice(wakka.handlers["attack"]) == scripting.ONE_CHOICE
    cloud = registry.get("1-187S")
    assert registry.target_choice(cloud.handlers["attack"]) == scripting.OTHER_CHOICE
    assert registry.target_choice(cloud.activated.handler) == scripting.ONE_CHOICE
    jihl = registry.get("1-193S")  # its helper function is shared
    assert registry.target_choice(jihl.handlers["enter_field"]) == scripting.ANY_CHOICE
    made_later = registry._runtime.eval("function(ctx) end")
    assert registry.target_choice(made_later) == scripting.ANY_CHOICE


@pytest.mark.python_engine
@pytest.mark.parametrize("workload", ["random", "random_heur", "snapshot"])
def test_choices_without_a_copy_play_the_same_games(workload, monkeypatch):
    tasks = bench.tasks_for(workload, 2)
    asked = []
    choose = abilities.ChoiceProbe._choose

    def counting(self, name, arguments):
        asked.append(name)
        choose(self, name, arguments)

    monkeypatch.setattr(abilities.ChoiceProbe, "_choose", counting)
    fast = [bench._strip(bench.trace(task)) for task in tasks]
    assert len(asked) > 20
    monkeypatch.setattr(
        LuaCardRegistry,
        "target_choice",
        lambda self, handler: min(
            self._handler_choice.get(handler, 1), scripting.ANY_CHOICE
        ),
    )
    seen = len(asked)
    assert [bench._strip(bench.trace(task)) for task in tasks] == fast
    assert len(asked) == seen  # the second time every choice used a copy


# ----------------------------------------------------------------------
# Draws without the Python code of ``random``
# ----------------------------------------------------------------------
def test_draws_are_those_of_random():
    from crystalvision.simulation.engine import draws
    from crystalvision.simulation.engine.zones import HiddenZone

    for seed in range(200):
        mine, theirs = random.Random(seed), random.Random(seed)
        count = 1 + seed % 70
        assert draws.pick(mine, count) == theirs.choice(range(count))
        assert draws.pick(mine, count) == theirs.randrange(count)
        zone, listed = HiddenZone(range(count)), list(range(count))
        draws.shuffle(mine, zone)
        theirs.shuffle(listed)
        assert zone == listed
        assert mine.getstate() == theirs.getstate()
    with pytest.raises(IndexError):
        draws.pick(random.Random(0), 0)


def test_shuffling_a_zone_forgets_what_it_forgot_before():
    from crystalvision.simulation.engine import draws
    from crystalvision.simulation.engine.zones import HiddenZone

    cards = [object() for _ in range(30)]
    mine, theirs = HiddenZone(cards), HiddenZone(cards)
    for zone in (mine, theirs):
        zone.reveal_to(0, cards[:10])
    draws.shuffle(random.Random(5), mine)
    random.Random(5).shuffle(theirs)
    assert mine == theirs
    assert mine.known_to(0) == theirs.known_to(0)
