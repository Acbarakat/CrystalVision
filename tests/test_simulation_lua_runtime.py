"""The card-script Lua runtime keeps Python object identity (lupa GH#294).

lupa 2.8's default runtime is Lua 5.5, whose Python-object wrappers can be
swapped for another live object after a few dozen calls. In long Phase 0
learning runs a card script (1-129C, 1-131R) then got a LuaEffectContext,
LuaTarget or function back from ``ctx:remove_top_card_from_game()`` and
failed with ``AttributeError: ... no attribute 'card_type'``.
"""

import pytest

pytest.importorskip("lupa")

from crystalvision.simulation.engine.scripting import get_registry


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
