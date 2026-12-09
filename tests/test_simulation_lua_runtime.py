"""The card-script Lua runtime keeps Python object identity (lupa GH#294).

lupa 2.8's default runtime is Lua 5.5, whose Python-object wrappers can be
swapped for another live object after a few dozen calls. In long Phase 0
learning runs a card script (1-129C, 1-131R) then got a LuaEffectContext,
LuaTarget or function back from ``ctx:remove_top_card_from_game()`` and
failed with ``AttributeError: ... no attribute 'card_type'``.
"""

import weakref

import pytest

pytest.importorskip("lupa")

from crystalvision.simulation.engine.scripting import LuaCardRegistry, get_registry
from crystalvision.simulation.learning.decks import starter_decks
from crystalvision.simulation.learning.harness import play_game
from crystalvision.simulation.learning.policies import RandomPolicy


class Entity:
    def __init__(self, name):
        self.name = name


def test_registry_runs_lua_54():
    runtime = get_registry()._runtime
    assert runtime.lua_version == (5, 4)


def test_registry_runtime_returns_the_object_it_was_given():
    """Upstream GH#294 repro: on Lua 5.5 this fails within ~50 calls."""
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


def test_each_game_runs_one_full_gc(monkeypatch):
    calls = []
    monkeypatch.setattr(LuaCardRegistry, "full_gc", lambda self: calls.append(self))
    decks = starter_decks()
    pair = tuple(sorted(decks))[:2]
    for seed in range(3):
        play_game(decks, pair, [RandomPolicy(seed), RandomPolicy(seed + 10)], seed)
    assert calls == [get_registry()] * 3
