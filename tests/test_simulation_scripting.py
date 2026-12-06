"""Tests for the Lua card-script layer."""

import pytest

from crystalvision.simulation.engine.scripting import (
    LuaCardRegistry,
    ScriptError,
    get_registry,
    reset_registry,
)


def test_bundled_scripts_declare_keywords():
    registry = LuaCardRegistry()

    assert registry.has_keyword("1-014C", "Brave")
    assert registry.has_keyword("1-142R", "Haste")
    assert registry.has_keyword("2-013C", "First Strike")
    assert registry.has_keyword("1-186L", "First Strike")

    assert not registry.has_keyword("1-014C", "Haste")
    assert registry.keywords("NOPE-000") == frozenset()


def test_registry_loads_from_directory(tmp_path):
    (tmp_path / "TEST-1.lua").write_text(
        'return { keywords = { "Brave", "Haste" } }', encoding="utf-8"
    )

    registry = LuaCardRegistry(tmp_path)

    assert registry.keywords("TEST-1") == frozenset({"Brave", "Haste"})
    assert "TEST-1" in registry
    assert registry.get("TEST-1").code == "TEST-1"


def test_explicit_code_overrides_filename(tmp_path):
    (tmp_path / "filename.lua").write_text(
        'return { code = "REAL-CODE", keywords = { "Brave" } }', encoding="utf-8"
    )

    registry = LuaCardRegistry(tmp_path)

    assert registry.has_keyword("REAL-CODE", "Brave")
    assert "filename" not in registry


def test_duplicate_card_code_is_rejected(tmp_path):
    (tmp_path / "a.lua").write_text('return { code = "SAME" }', encoding="utf-8")
    (tmp_path / "b.lua").write_text('return { code = "SAME" }', encoding="utf-8")

    with pytest.raises(ScriptError, match="Duplicate card script for SAME"):
        LuaCardRegistry(tmp_path)


def test_broken_script_reports_filename(tmp_path):
    (tmp_path / "BAD.lua").write_text("this is not lua", encoding="utf-8")

    with pytest.raises(ScriptError, match="BAD.lua"):
        LuaCardRegistry(tmp_path)


def test_reload_picks_up_changes(tmp_path):
    path = tmp_path / "HOT.lua"
    path.write_text('return { keywords = { "Brave" } }', encoding="utf-8")
    registry = LuaCardRegistry(tmp_path)
    assert registry.has_keyword("HOT", "Brave")

    path.write_text('return { keywords = { "Haste" } }', encoding="utf-8")
    registry.reload()

    assert registry.has_keyword("HOT", "Haste")
    assert not registry.has_keyword("HOT", "Brave")


def test_missing_directory_is_empty(tmp_path):
    registry = LuaCardRegistry(tmp_path / "missing")

    assert len(registry) == 0


def _game():
    from crystalvision.simulation.engine.cards import load_card_database
    from crystalvision.simulation.engine.rules import Game, GameRules

    filler = load_card_database().get("1-014C")
    return Game(
        [[filler] * 30, [filler] * 30], seed=3, rules=GameRules(starting_hand=0)
    )


def test_scripts_load_effect_handlers():
    registry = LuaCardRegistry()

    assert registry.handler("1-142R", "enter_field") is not None
    assert registry.handler("1-006H", "attack") is not None
    assert registry.handler("1-124R", "play") is not None
    assert registry.handler("1-014C", "enter_field") is None


def test_script_declares_activated_ability():
    registry = LuaCardRegistry()

    activated = registry.activated("1-121C")
    assert activated is not None
    assert activated.cp_cost == ("Lightning",)
    assert activated.dull_source is True
    assert registry.activated_by_id(activated.id) is activated
    assert registry.activated("1-014C") is None


def test_summon_effect_breaks_forward_and_goes_to_break_zone():
    from crystalvision.simulation.engine.actions import PlayCard
    from crystalvision.simulation.engine.cards import load_card_database
    from crystalvision.simulation.engine.state import Permanent

    cards = load_card_database()
    game = _game()
    player = game.active_player()
    odin = cards.get("1-124R")
    target = Permanent(cards.get("1-014C"), entered_turn=0)
    player.hand = [odin]
    player.backups = [Permanent(cards.get("1-130C")) for _ in range(7)]
    game.state.players[1].forwards = [target]

    payment = game.payment_options(0)[0]
    assert payment is not None
    game.apply(PlayCard(0, payment))

    assert game.state.players[1].forwards == []
    assert target.card in game.state.players[1].break_zone
    assert odin in player.break_zone


def test_monster_enter_effect_draws():
    from crystalvision.simulation.engine.actions import PlayCard
    from crystalvision.simulation.engine.cards import Card, load_card_database
    from crystalvision.simulation.engine.state import Permanent

    cards = load_card_database()
    game = _game()
    player = game.active_player()
    apkallu = cards.get("23-096C")
    water_backup = Card("W-BK", "Water backup", ("Water",), 0, 0, "Backup")
    player.hand = [apkallu]
    player.backups = [Permanent(water_backup)]

    payment = game.payment_options(0)[0]
    assert payment is not None
    game.apply(PlayCard(0, payment))

    assert [monster.card.code for monster in player.monsters] == ["23-096C"]
    assert len(player.hand) == 1


def test_lua_enter_handler_dulls_opponent_forward():
    from crystalvision.simulation.engine.abilities import CardEnteredField
    from crystalvision.simulation.engine.cards import load_card_database
    from crystalvision.simulation.engine.state import Permanent

    cards = load_card_database()
    game = _game()
    lightning = Permanent(cards.get("1-142R"))
    opponent_forward = Permanent(cards.get("1-014C"), entered_turn=0)
    game.state.players[0].forwards = [lightning]
    game.state.players[1].forwards = [opponent_forward]

    game.ability_resolver.collect(game, CardEnteredField(0, lightning))
    game.ability_resolver.resolve_all(game)

    assert opponent_forward.dull is True


def test_lua_enter_handler_breaks_backup():
    from crystalvision.simulation.engine.abilities import CardEnteredField
    from crystalvision.simulation.engine.cards import load_card_database
    from crystalvision.simulation.engine.state import Permanent

    cards = load_card_database()
    game = _game()
    sephiroth = Permanent(cards.get("1-186L"))
    backup = Permanent(cards.get("1-105C"))
    game.state.players[0].forwards = [sephiroth]
    game.state.players[1].backups = [backup]

    game.ability_resolver.collect(game, CardEnteredField(0, sephiroth))
    game.ability_resolver.resolve_all(game)

    assert game.state.players[1].backups == []
    assert backup.card in game.state.players[1].break_zone


def test_lua_attack_handler_boosts_power_until_end_of_turn():
    from crystalvision.simulation.engine.actions import Attack, EndTurn, Pass
    from crystalvision.simulation.engine.cards import load_card_database
    from crystalvision.simulation.engine.state import Permanent

    cards = load_card_database()
    game = _game()
    garland = Permanent(cards.get("1-006H"), entered_turn=0)
    game.state.players[0].forwards = [garland]
    base_power = garland.power

    game.apply(Attack(0))
    assert garland.power_bonus == 4000
    assert garland.power == base_power + 4000

    game.apply(Pass())
    game.apply(Pass())
    game.apply(EndTurn())

    assert garland.power_bonus == 0
    assert garland.power == base_power


def test_lua_attack_handler_grants_keyword():
    from crystalvision.simulation.engine.abilities import has_keyword
    from crystalvision.simulation.engine.actions import Attack
    from crystalvision.simulation.engine.cards import load_card_database
    from crystalvision.simulation.engine.state import Permanent

    cards = load_card_database()
    game = _game()
    vincent = Permanent(cards.get("1-202S"), entered_turn=0)
    game.state.players[0].forwards = [vincent]

    game.apply(Attack(0))

    assert has_keyword(vincent, "First Strike", game.state.turn)


def test_engine_uses_lua_keywords():
    from crystalvision.simulation.engine.abilities import has_keyword
    from crystalvision.simulation.engine.cards import load_card_database
    from crystalvision.simulation.engine.state import Permanent

    card = load_card_database().get("1-142R")
    permanent = Permanent(card)

    reset_registry()
    assert has_keyword(permanent, "Haste", turn=1)
    assert get_registry().has_keyword("1-142R", "Haste")
