"""The card-script Lua runtime: Lua 5.4, and the lupa <= 2.8 GC stopgap.

lupa 2.8 can hand a card script another live object in place of the one
pushed (lupa GH#293, GH#294). Its default runtime, Lua 5.5, does so within a
few dozen calls. The Lua 5.4 runtime the registry pins does too, only less
often. Long Phase 0 learning runs had a card script (1-129C, 1-131R) get a
LuaEffectContext, LuaTarget or function back from
``ctx:remove_top_card_from_game()`` and fail with ``AttributeError: ... no
attribute 'card_type'``. The pin does not prevent this. Until lupa >= 2.9,
the registry stops Lua's automatic GC and collects once per game, which the
tests below check. ``test_lua_wrapper_finalizing.py`` checks lupa itself.
"""

import weakref

import pytest

pytest.importorskip("lupa")

from crystalvision.simulation.engine.scripting import (
    GARBAGE_KB,
    LuaCardRegistry,
    get_registry,
)
from crystalvision.simulation.learning.decks import starter_decks
from crystalvision.simulation.learning.harness import play_game
from crystalvision.simulation.learning.policies import RandomPolicy


class Entity:
    def __init__(self, name):
        self.name = name


def test_registry_runs_lua_54():
    """The scripts need nothing newer. The pin does not prevent GH#293/GH#294."""
    runtime = get_registry()._runtime
    assert runtime.lua_version == (5, 4)


def test_registry_runtime_returns_the_object_it_was_given():
    """Upstream GH#294 repro: fails within ~50 calls on Lua 5.5 with the
    automatic GC. On Lua 5.4 it passes even with lupa 2.8, which still has
    the bug there, so passing does not show the bug is gone."""
    runtime = get_registry()._runtime
    echo = runtime.eval("function(entity, event) return entity end")
    entities = [Entity("A"), Entity("B"), Entity("C")]
    for i in range(3000):
        expected = entities[i % 3]
        assert echo(expected, runtime.table(name="update")) is expected, i


# The lupa <= 2.8 stopgap (LuaCardRegistry.full_gc): the runtime's automatic
# GC is stopped and each game runs one full collection. Remove these tests
# together with the stopgap once lupa >= 2.9 is pinned.


def _gc_running(registry):
    return registry._runtime.eval('collectgarbage("isrunning")')


def test_card_script_runtime_gc_stays_stopped(tmp_path):
    assert not _gc_running(get_registry())
    registry = LuaCardRegistry(tmp_path)  # what reset_registry() rebuilds
    assert not _gc_running(registry)
    registry.full_gc()
    assert not _gc_running(registry)
    registry.reload()
    assert not _gc_running(registry)


def test_only_full_gc_releases_objects_scripts_dropped(tmp_path):
    registry = LuaCardRegistry(tmp_path)
    runtime = registry._runtime
    entity = Entity("A")
    alive = weakref.ref(entity)
    runtime.eval("function(entity) local dropped = {entity} end")(entity)
    del entity
    runtime.execute("for i = 1, 100000 do local garbage = {} end")
    assert alive() is not None  # no automatic GC: the dead wrapper keeps it
    registry.full_gc()
    assert alive() is None  # its __gc ran inside full_gc


def test_full_gc_waits_until_there_is_enough_garbage(tmp_path):
    registry = LuaCardRegistry(tmp_path)
    runtime = registry._runtime
    count = runtime.eval('function() return collectgarbage("count") end')
    runtime.execute(f"garbage = string.rep('x', 1024 * {GARBAGE_KB} // 2)")
    runtime.execute("garbage = nil")
    before = count()
    registry.full_gc()
    assert count() >= before
    runtime.execute(f"garbage = string.rep('y', 1024 * {GARBAGE_KB})")
    runtime.execute("garbage = nil")
    registry.full_gc()
    assert count() < before


@pytest.mark.python_engine
def test_each_game_runs_one_full_gc(monkeypatch):
    calls = []
    monkeypatch.setattr(LuaCardRegistry, "full_gc", lambda self: calls.append(self))
    decks = starter_decks()
    pair = tuple(sorted(decks))[:2]
    for seed in range(3):
        play_game(decks, pair, [RandomPolicy(seed), RandomPolicy(seed + 10)], seed)
    assert calls == [get_registry()] * 3
