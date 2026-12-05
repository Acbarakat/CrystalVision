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


def test_engine_uses_lua_keywords():
    from crystalvision.simulation.engine.abilities import has_keyword
    from crystalvision.simulation.engine.cards import load_card_database
    from crystalvision.simulation.engine.state import Permanent

    card = load_card_database().get("1-142R")
    permanent = Permanent(card)

    reset_registry()
    assert has_keyword(permanent, "Haste", turn=1)
    assert get_registry().has_keyword("1-142R", "Haste")
