"""lupa wrapper-slot regression (lupa GH#293) on the card scripts' Lua module.

Lua removes a dead Python-object wrapper from lupa's weak reference table
before the wrapper's __gc runs, and lupa up to 2.8 takes new wrapper slots
from that table. A push inside that window can get the dead wrapper's slot,
and the late __gc then frees the new wrapper's slot and Python reference. Lua
then gets another live object, or keeps a wrapper whose object was already
freed (which returns whatever object reuses that memory). Fixed upstream by
``0b06b96`` (GH#299). GH#294's ``a3bda96`` alone is not enough. Neither is in
a release as of 2026-12-09.

Each test opens the window deterministically: a Lua finalizer created after
the wrapper runs first, inside the window, and pushes. Both fail on lupa 2.8
with ``lupa.lua54`` (the module ``scripting`` uses) and pass on lupa master
(``b8f3a81``). They build their own runtime with Lua's default GC because they
test lupa itself. ``LuaCardRegistry``'s stopped GC and per-game collection do
not help when a finalizer pushes during a collection, as these do. The
dangling wrapper is never read: on affected versions that is a use-after-free,
which can crash the interpreter instead of failing the test.

Drop the xfail once the lupa pin is >= 2.9 (Remedy 3).
"""

import weakref

import pytest
from packaging.version import Version

pytest.importorskip("lupa")

import lupa

from crystalvision.simulation.engine import scripting

pytestmark = pytest.mark.xfail(
    Version(lupa.__version__) < Version("2.9"),
    reason=(
        "requires lupa>=2.9 containing upstream 0b06b96; Remedy-1 GC collect "
        "stopgap doesn't fix lupa internals"
    ),
    raises=AssertionError,
    strict=False,
)

WHILE_FINALIZING = """
function while_finalizing(push_old, callback)
    local function drop_wrapper()
        local wrapper = push_old()
        setmetatable({}, {__gc = callback})  -- finalized before the wrapper
    end
    drop_wrapper()
    collectgarbage()
    collectgarbage()
end
"""


class Owned:
    pass


def _runtime():
    runtime = scripting.lupa.LuaRuntime(unpack_returned_tuples=True)
    runtime.execute(WHILE_FINALIZING)
    return runtime


def test_wrapper_pushed_while_finalizing_keeps_its_object():
    runtime = _runtime()
    owner = [Owned()]
    owned = weakref.ref(owner[0])
    runtime.execute(
        "local push = ...; while_finalizing(push, function() NEW_WRAPPER = push() end)",
        lambda: owner[0],
    )
    owner.clear()
    assert owned() is not None  # Lua still holds NEW_WRAPPER
    assert runtime.eval("rawequal(NEW_WRAPPER, ...)", owned())


def test_repush_after_finalizing_window_returns_the_same_object():
    runtime = _runtime()
    new = Owned()
    runtime.execute(
        "local push_old, push_new = ...; "
        "while_finalizing(push_old, function() NEW_WRAPPER = push_new() end)",
        lambda: Owned(),
        lambda: new,
    )
    others = [Owned() for _ in range(8)]
    runtime.execute("KEEP = {...}", *others)
    assert runtime.eval("function(x) return x end")(new) is new
