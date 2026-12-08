"""Shared target filtering/selection (``ctx:choose_target(s)``) + Opus I cards.

Covers the filter API on the real engine (scope, kind, element, cost bounds,
dull/attacking/blocking state, Card Name / job / category, self exclusion,
up-to vs exactly-N counts, chooser validation) and the cards that use it:
1-019C, 1-028R, 1-039C, 1-061R, 1-065C, 1-067R, 1-088C and 1-090R.
"""

from dataclasses import replace

import pytest

from crystalvision.simulation.engine.abilities import (
    CardEnteredField,
    LuaEffectContext,
    PermanentRef,
    activated_actions,
    resolve_activation,
    run_lua_effect,
    sequential_target_selection,
)
from crystalvision.simulation.engine.cards import Card, load_card_database
from crystalvision.simulation.engine.rules import Game, GameRules
from crystalvision.simulation.engine.scripting import get_registry
from crystalvision.simulation.engine.state import Permanent

CARDS = load_card_database("fftcg_data.csv")


def make_card(
    code: str,
    *,
    name: str | None = None,
    card_type: str = "Forward",
    element: str = "Fire",
    cost: int = 1,
    power: int = 5000,
    job: str = "",
    categories: tuple[str, ...] = (),
) -> Card:
    return Card(
        code=code,
        name=name or code,
        elements=(element,),
        cost=cost,
        power=power if card_type == "Forward" else 0,
        card_type=card_type,
        job=job,
        categories=categories,
    )


def make_game(**kwargs) -> Game:
    filler = CARDS.get("1-014C")
    game = Game(
        [[filler] * 20, [filler] * 20],
        seed=7,
        rules=GameRules(starting_hand=0),
        **kwargs,
    )
    for player in game.state.players:
        player.hand.clear()
    return game


def put(game: Game, player: int, card: Card, *, dull: bool = False) -> Permanent:
    permanent = Permanent(card, dull=dull, entered_turn=0)
    zone = {"Forward": "forwards", "Backup": "backups", "Monster": "monsters"}
    getattr(game.state.players[player], zone[card.card_type]).append(permanent)
    return permanent


def backup(code: str, element: str = "Fire", cost: int = 2, **kwargs) -> Card:
    return make_card(code, card_type="Backup", element=element, cost=cost, **kwargs)


def ctx_for(game: Game, source, controller: int = 0) -> LuaEffectContext:
    return LuaEffectContext(game, controller, source)


def chosen(game: Game, refs) -> list[Permanent]:
    return [game.resolve_permanent(ref) for ref in refs]


def candidates(game: Game, spec: dict, source=None, controller: int = 0):
    source = source if source is not None else make_card("SRC", card_type="Summon")
    return chosen(game, ctx_for(game, source, controller).target_candidates(spec))


def select(game: Game, *permanents: Permanent) -> list:
    """Interactive single chooser: pick the given permanents in order."""
    offered: list[tuple] = []
    queue = list(permanents)

    def selector(current, _controller, _source, refs):
        offered.append(tuple(current.resolve_permanent(ref) for ref in refs))
        while queue:
            wanted = queue.pop(0)
            for ref in refs:
                if current.resolve_permanent(ref) is wanted:
                    return ref
        return None

    game.ability_resolver.target_selector = selector
    return offered


def enter(game: Game, code: str, controller: int = 0) -> Permanent:
    permanent = put(game, controller, CARDS.get(code))
    permanent.entered_turn = game.state.turn
    game.ability_resolver.collect(game, CardEnteredField(controller, permanent))
    game.ability_resolver.resolve_all(game)
    return permanent


def play_summon(game: Game, code: str, controller: int = 0) -> None:
    handler = get_registry().handler(code, "play")
    assert handler is not None
    run_lua_effect(game, handler, controller, CARDS.get(code))


def lua_action(game: Game, source: Permanent):
    return next(
        (
            action
            for action in activated_actions(game)
            if action.ability_id.endswith(":lua-activated")
            and game.resolve_permanent(action.source) is source
        ),
        None,
    )


def activate(game: Game, source: Permanent) -> None:
    action = lua_action(game, source)
    assert action is not None, f"no Lua activation for {source.card.code}"
    options = game.payment_options_for_action(action)
    assert options
    resolve_activation(game, replace(action, payment=options[0]))


# ---------------------------------------------------------------------------
# Shared filter API
# ---------------------------------------------------------------------------


def test_scope_and_kind_filters():
    game = make_game()
    my_fwd = put(game, 0, make_card("MF"))
    my_bkp = put(game, 0, backup("MB"))
    op_fwd = put(game, 1, make_card("OF"))
    op_bkp = put(game, 1, backup("OB"))

    assert candidates(game, {"kind": "Forward", "scope": "mine"}) == [my_fwd]
    assert candidates(game, {"kind": "Forward", "scope": "opponent"}) == [op_fwd]
    assert candidates(game, {"kind": "Backup"}) == [my_bkp, op_bkp]
    assert candidates(game, {"kind": "Character", "scope": "any"}) == [
        my_fwd,
        my_bkp,
        op_fwd,
        op_bkp,
    ]
    # Controller 1 sees "mine" from its own side.
    assert candidates(game, {"kind": "Backup", "scope": "mine"}, controller=1) == [
        op_bkp
    ]
    with pytest.raises(ValueError):
        candidates(game, {"kind": "Spell"})
    with pytest.raises(ValueError):
        candidates(game, {"scope": "everyone"})


def test_element_cost_and_state_filters():
    game = make_game()
    fire_cheap = put(game, 0, make_card("F1", cost=1))
    ice_five = put(game, 1, make_card("I5", element="Ice", cost=5), dull=True)
    wind_four = put(game, 1, make_card("W4", element="Wind", cost=4))

    assert candidates(game, {"kind": "Forward", "element": "Ice"}) == [ice_five]
    assert candidates(game, {"kind": "Forward", "element": ["Ice", "Wind"]}) == [
        ice_five,
        wind_four,
    ]
    # Boundaries are inclusive.
    assert candidates(game, {"kind": "Forward", "min_cost": 5}) == [ice_five]
    assert candidates(game, {"kind": "Forward", "max_cost": 4}) == [
        fire_cheap,
        wind_four,
    ]
    assert candidates(game, {"kind": "Forward", "min_cost": 4, "max_cost": 4}) == [
        wind_four
    ]
    assert candidates(game, {"kind": "Forward", "dull": True}) == [ice_five]
    assert candidates(game, {"kind": "Forward", "dull": False}) == [
        fire_cheap,
        wind_four,
    ]

    game.state.attacker = fire_cheap
    game.state.blocker = wind_four
    assert candidates(game, {"kind": "Forward", "attacking": True}) == [fire_cheap]
    assert candidates(game, {"kind": "Forward", "blocking": True}) == [wind_four]
    assert candidates(game, {"kind": "Forward", "attacking": False}) == [
        ice_five,
        wind_four,
    ]


def test_name_job_category_and_self_exclusion():
    game = make_game()
    lann = put(game, 0, make_card("LANN", name="Lann", job="Mirage Keeper"))
    reynn = put(game, 0, backup("REYNN", name="Reynn", categories=("WOFF",)))
    other = put(game, 1, make_card("X", name="Cloud", categories=("VII",)))

    assert candidates(game, {"name": "Lann"}) == [lann]
    assert candidates(game, {"exclude_name": "Lann"}) == [reynn, other]
    assert candidates(game, {"job": "mirage keeper"}) == [lann]
    assert candidates(game, {"category": "VII"}) == [other]

    # The new API includes the source unless exclude_self is printed.
    assert candidates(game, {"kind": "Backup"}, source=reynn) == [reynn]
    assert (
        candidates(game, {"kind": "Backup", "exclude_self": True}, source=reynn) == []
    )


def test_exactly_n_up_to_n_and_no_legal_target():
    game = make_game()
    first = put(game, 0, backup("B1"))
    second = put(game, 0, backup("B2"))
    source = make_card("SRC", card_type="Summon")

    # Headless fallback: first legal, distinct, capped by the legal count.
    exactly = ctx_for(game, source)._select_targets({"kind": "Backup", "count": 3})
    assert [target.permanent for target in exactly] == [first, second]

    # "Up to" may stop early: a None pick ends selection with zero chosen.
    game.ability_resolver.target_selector = lambda *_args: None
    up_to = ctx_for(game, source)._select_targets(
        {"kind": "Backup", "count": 2, "up_to": True}
    )
    assert up_to == []
    # A required choice may not be declined while legal targets exist.
    with pytest.raises(ValueError):
        ctx_for(game, source)._select_targets({"kind": "Backup", "count": 2})
    with pytest.raises(ValueError):
        ctx_for(game, source).choose_target({"kind": "Backup"})

    # No legal target: empty result, no chooser call, logged.
    calls = []
    game.ability_resolver.target_selector = lambda *args: calls.append(args)
    assert ctx_for(game, source).choose_target({"kind": "Forward"}) is None
    assert calls == []
    assert any("no legal target" in line for line in game.state.log)


def test_chooser_cannot_pick_illegal_or_repeated_targets():
    game = make_game()
    mine = put(game, 0, backup("MINE"))
    theirs = put(game, 1, backup("THEIRS"))
    source = make_card("SRC", card_type="Summon")
    opponent_ref = PermanentRef(1, "backups", 0)
    assert game.resolve_permanent(opponent_ref) is theirs

    game.ability_resolver.target_selector = lambda *_args: opponent_ref
    with pytest.raises(ValueError):
        ctx_for(game, source).choose_target({"kind": "Backup", "scope": "mine"})

    mine_ref = PermanentRef(0, "backups", 0)
    game.ability_resolver.multi_target_selector = lambda *_args: (mine_ref, mine_ref)
    with pytest.raises(ValueError):
        ctx_for(game, source)._select_targets({"kind": "Backup", "count": 2})
    game.ability_resolver.multi_target_selector = lambda *_args: (opponent_ref,)
    with pytest.raises(ValueError):
        ctx_for(game, source)._select_targets(
            {"kind": "Backup", "scope": "mine", "count": 2, "up_to": True}
        )
    assert not mine.dull and not theirs.dull


def test_multi_target_selector_receives_bounds():
    game = make_game()
    for index in range(3):
        put(game, 0, backup(f"B{index}"))
    seen = []

    def multi(current, controller, source, refs, min_count, max_count):
        seen.append((controller, len(refs), min_count, max_count))
        return refs[1:2]

    game.ability_resolver.multi_target_selector = multi
    result = ctx_for(game, make_card("SRC", card_type="Summon"))._select_targets(
        {"kind": "Backup", "scope": "mine", "count": 5, "up_to": True}
    )
    assert seen == [(0, 3, 0, 3)]
    assert [target.permanent.card.code for target in result] == ["B1"]


def test_sequential_selection_rejects_unoffered_ref():
    game = make_game()
    put(game, 0, backup("B0"))
    refs = (PermanentRef(0, "backups", 0),)
    game.ability_resolver.target_selector = lambda *_args: PermanentRef(1, "backups", 0)
    with pytest.raises(ValueError):
        sequential_target_selection(game, 0, None, refs, 0, 1)


# ---------------------------------------------------------------------------
# 1-019C Chocobo Chick
# ---------------------------------------------------------------------------


def test_chocobo_chick_activates_only_a_fire_backup():
    game = make_game()
    chick = put(game, 0, CARDS.get("1-019C"))
    payer = put(game, 0, backup("PAY", "Fire"))
    fire_dull = put(game, 1, backup("FIRE-OPP", "Fire"), dull=True)
    ice_dull = put(game, 0, backup("ICE", "Ice"), dull=True)
    fire_forward = put(game, 0, make_card("FIRE-FWD"), dull=True)
    offered = select(game, fire_dull)

    activate(game, chick)

    assert chick.dull and payer.dull
    assert not fire_dull.dull  # opponent's Fire Backup is legal
    assert ice_dull.dull and fire_forward.dull
    assert ice_dull not in offered[0] and fire_forward not in offered[0]
    assert chick in offered[0] and payer in offered[0]


def test_chocobo_chick_may_choose_itself():
    game = make_game()
    chick = put(game, 0, CARDS.get("1-019C"))
    put(game, 0, backup("PAY", "Fire"))
    select(game, chick)
    activate(game, chick)
    assert not chick.dull


def test_chocobo_chick_cost_requires_fire_and_active_source():
    game = make_game()
    chick = put(game, 0, CARDS.get("1-019C"))
    put(game, 0, backup("ICE-PAY", "Ice"))
    assert lua_action(game, chick) is None  # no Fire CP available
    game.state.players[0].backups[1] = Permanent(backup("FIRE-PAY", "Fire"))
    chick.dull = True
    assert lua_action(game, chick) is None  # dull cost unpayable


# ---------------------------------------------------------------------------
# 1-028R Reynn
# ---------------------------------------------------------------------------


def test_reynn_enter_and_ex_burst_search_lann():
    lann = CARDS.get("1-027H")
    game = make_game()
    game.state.players[0].deck = [CARDS.get("1-014C"), lann]
    enter(game, "1-028R")
    assert lann in game.state.players[0].hand

    declined = make_game(optional_selector=lambda *_args: False)
    declined.state.players[0].deck = [lann]
    enter(declined, "1-028R")
    assert lann not in declined.state.players[0].hand

    burst = make_game()
    burst.state.players[0].deck = [lann]
    assert burst._resolve_ex_burst(0, CARDS.get("1-028R"))
    assert lann in burst.state.players[0].hand


def test_reynn_activated_pumps_only_lann():
    game = make_game()
    reynn = put(game, 0, CARDS.get("1-028R"))
    put(game, 0, backup("PAY-F", "Fire"))
    put(game, 0, backup("PAY-2", "Ice"))
    not_lann = put(game, 0, CARDS.get("1-014C"))
    lann = put(game, 1, CARDS.get("1-027H"))  # any controller's Lann
    offered = select(game, lann)

    activate(game, reynn)

    assert reynn.dull
    assert offered[0] == (lann,)
    assert game.power_of(lann) == lann.card.power + 1000
    assert game.power_of(not_lann) == not_lann.card.power


def test_reynn_activated_without_lann_has_no_effect():
    game = make_game()
    reynn = put(game, 0, CARDS.get("1-028R"))
    put(game, 0, backup("PAY-F", "Fire"))
    put(game, 0, backup("PAY-2", "Ice"))
    other = put(game, 0, CARDS.get("1-014C"))
    activate(game, reynn)
    assert reynn.dull and other.power_bonus == 0


# ---------------------------------------------------------------------------
# 1-039C Shiva / 1-061R Alexander (Summons with EX Burst)
# ---------------------------------------------------------------------------


def test_shiva_damages_only_a_dull_forward():
    game = make_game()
    active = put(game, 1, make_card("ACT", power=9000))
    dull = put(game, 1, make_card("DULL", power=9000), dull=True)
    own_dull = put(game, 0, make_card("OWN", power=9000), dull=True)
    offered = select(game, dull)

    play_summon(game, "1-039C")

    assert dull.damage == 5000 and active.damage == 0 and own_dull.damage == 0
    assert set(map(id, offered[0])) == {id(dull), id(own_dull)}

    burst = make_game()
    target = put(burst, 1, make_card("DULL", power=9000), dull=True)
    put(burst, 1, make_card("ACT", power=9000))
    assert burst._resolve_ex_burst(0, CARDS.get("1-039C"))
    assert target.damage == 5000


def test_shiva_without_dull_forward_does_nothing():
    game = make_game()
    forward = put(game, 1, make_card("ACT", power=9000))
    play_summon(game, "1-039C")
    assert forward.damage == 0


def test_alexander_breaks_only_cost_five_or_more():
    game = make_game()
    four = put(game, 1, make_card("C4", cost=4))
    five = put(game, 1, make_card("C5", cost=5))
    seven = put(game, 0, make_card("C7", cost=7))
    offered = select(game, five)

    play_summon(game, "1-061R")

    assert five not in game.state.players[1].forwards
    assert five.card in game.state.players[1].break_zone
    assert four in game.state.players[1].forwards
    assert set(map(id, offered[0])) == {id(five), id(seven)}

    burst = make_game()
    put(burst, 1, make_card("C4", cost=4))
    big = put(burst, 1, make_card("C6", cost=6))
    assert burst._resolve_ex_burst(0, CARDS.get("1-061R"))
    assert big not in burst.state.players[1].forwards


# ---------------------------------------------------------------------------
# 1-065C Aerith / 1-067R Onion Knight
# ---------------------------------------------------------------------------


def test_aerith_activates_own_backup_other_than_itself():
    game = make_game()
    own = put(game, 0, backup("OWN"), dull=True)
    opp = put(game, 1, backup("OPP"), dull=True)
    offered = select(game, own)

    aerith = enter(game, "1-065C")

    assert not own.dull and opp.dull
    assert offered[0] == (own,)
    assert aerith not in offered[0]


def test_aerith_alone_has_no_legal_target():
    game = make_game()
    calls = []
    game.ability_resolver.target_selector = lambda *args: calls.append(args)
    put(game, 1, backup("OPP"), dull=True)
    enter(game, "1-065C")
    assert calls == []


def test_onion_knight_activates_only_own_backup():
    game = make_game()
    own = put(game, 0, backup("OWN"), dull=True)
    opp = put(game, 1, backup("OPP"), dull=True)
    own_forward = put(game, 0, make_card("FWD"), dull=True)
    offered = select(game, own)

    enter(game, "1-067R")

    assert not own.dull and opp.dull and own_forward.dull
    assert offered[0] == (own,)


# ---------------------------------------------------------------------------
# 1-088C Archer
# ---------------------------------------------------------------------------


def test_archer_breaks_backup_cost_three_or_less_after_leaving_field():
    game = make_game()
    archer = put(game, 0, CARDS.get("1-088C"))
    put(game, 0, backup("W1", "Wind"))
    put(game, 0, backup("W2", "Wind"))
    three = put(game, 1, backup("C3", cost=3))
    four = put(game, 1, backup("C4", cost=4))
    offered = select(game, three)

    activate(game, archer)

    assert archer.card in game.state.players[0].break_zone
    assert archer not in game.state.players[0].backups
    assert archer not in offered[0]  # the source is already gone
    assert four not in offered[0]
    assert three.card in game.state.players[1].break_zone
    assert four in game.state.players[1].backups


def test_archer_needs_two_wind_cp():
    game = make_game()
    archer = put(game, 0, CARDS.get("1-088C"))
    put(game, 0, backup("W1", "Wind"))
    put(game, 0, backup("F1", "Fire"))
    assert lua_action(game, archer) is None


# ---------------------------------------------------------------------------
# 1-090R Rikku
# ---------------------------------------------------------------------------


def test_rikku_returns_chosen_own_backups_only():
    game = make_game()
    own = [put(game, 0, backup(f"OWN{index}")) for index in range(6)]
    opp = put(game, 1, backup("OPP"))
    seen = []

    def multi(current, controller, source, refs, min_count, max_count):
        seen.append((min_count, max_count, chosen(current, refs)))
        return (refs[0], refs[2])

    game.ability_resolver.multi_target_selector = multi
    enter(game, "1-090R")

    hand = game.state.players[0].hand
    assert seen[0][:2] == (0, 5)
    assert seen[0][2] == own and opp not in seen[0][2]
    assert hand == [own[0].card, own[2].card]
    assert game.state.players[0].backups == [own[1], own[3], own[4], own[5]]
    assert opp in game.state.players[1].backups


def test_rikku_may_choose_zero_and_headless_caps_at_five():
    game = make_game()
    own = [put(game, 0, backup(f"OWN{index}")) for index in range(6)]
    game.ability_resolver.multi_target_selector = lambda *_args: ()
    enter(game, "1-090R")
    assert game.state.players[0].backups == own

    headless = make_game()
    own = [put(headless, 0, backup(f"OWN{index}")) for index in range(6)]
    enter(headless, "1-090R")
    assert headless.state.players[0].backups == [own[5]]
    assert len(headless.state.players[0].hand) == 5


def test_rikku_with_no_backups_resolves_cleanly():
    game = make_game()
    rikku = enter(game, "1-090R")
    assert rikku in game.state.players[0].forwards
    assert game.state.players[0].hand == []


# ---------------------------------------------------------------------------
# Interactive (pygame) multi-target chooser
# ---------------------------------------------------------------------------


def test_ui_multi_target_chooser_toggles_and_confirms(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pygame = pytest.importorskip("pygame")
    from crystalvision.simulation.engine.ui import PygameUI

    game = make_game()
    ui = PygameUI(game, choice_agent=None, ai_delay_ms=0, end_delay_ms=0)
    try:
        for index in range(3):
            put(game, ui.human_player, backup(f"B{index}"))
        refs = tuple(PermanentRef(ui.human_player, "backups", i) for i in range(3))
        key = pygame.KEYDOWN
        events = [
            pygame.event.Event(key, key=pygame.K_d),  # min 1 not met: ignored
            pygame.event.Event(key, key=pygame.K_DOWN),
            pygame.event.Event(key, key=pygame.K_RETURN),  # mark B1
            pygame.event.Event(key, key=pygame.K_DOWN),
            pygame.event.Event(key, key=pygame.K_RETURN),  # mark B2
            pygame.event.Event(key, key=pygame.K_RETURN),  # unmark B2
            pygame.event.Event(key, key=pygame.K_d),  # confirm
        ]
        monkeypatch.setattr(ui, "_draw", lambda *_args, **_kwargs: None)
        monkeypatch.setattr(
            ui, "_draw_permanent_choice_panel", lambda *_args, **_kwargs: []
        )
        monkeypatch.setattr(ui.renderer.pygame.display, "flip", lambda: None)
        monkeypatch.setattr(ui.renderer.pygame.event, "wait", lambda: events.pop(0))
        assert ui._choose_permanents(refs, None, 1, 2) == (refs[1],)

        # Human seat routes through the overlay; other seats use the fallback.
        monkeypatch.setattr(ui, "_choose_permanents", lambda refs, *_args: (refs[-1],))
        multi = game.ability_resolver.multi_target_selector
        assert multi(game, ui.human_player, None, refs, 0, 2) == (refs[-1],)
        other = 1 - ui.human_player
        assert multi(game, other, None, refs, 0, 2) == refs[:2]
    finally:
        ui.renderer.pygame.quit()


def test_ui_multi_target_panel_renders_marks_and_done_row(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pytest.importorskip("pygame")
    from crystalvision.simulation.engine.ui import PygameUI

    game = make_game()
    ui = PygameUI(game, choice_agent=None, ai_delay_ms=0, end_delay_ms=0)
    try:
        put(game, 0, backup("B0"))
        put(game, 0, backup("B1"))
        refs = (PermanentRef(0, "backups", 0), PermanentRef(0, "backups", 1))
        rendered = []
        monkeypatch.setattr(
            ui.renderer.inner,
            "blit_text",
            lambda text, *_args, **_kwargs: rendered.append(str(text)),
        )
        rows = ui._draw_permanent_choice_panel(
            refs, 0, CARDS.get("1-090R"), (refs[1],), "Done (1 chosen; 0-5)"
        )
        assert len(rows) == 3
        text = "\n".join(rendered)
        assert "[ ] P1 backups - B0" in text
        assert "[x] P1 backups - B1" in text
        assert "Done (1 chosen; 0-5)" in text
    finally:
        ui.renderer.pygame.quit()
