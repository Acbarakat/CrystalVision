"""Exact copies of a running game, for search, that never touch the original.

``copy.deepcopy`` alone is not safe on a live :class:`~.rules.Game`:

* Stack objects (``StackObject.resolve``) and ``AbilityResolver.defer`` are
  Python closures over the game. ``deepcopy`` shares function objects, so a
  copy would resolve its stack against the *original* game, and its trigger
  deferral would read the original's ``_in_apply``.
* Lua values cannot be deep-copied (``TypeError``), and some card scripts
  create Lua closures at run time that capture Python objects: 1-104H Kefka's
  ``ctx:at_end_of_turn(function() target:destroy() end)`` keeps a
  ``LuaTarget`` bound to the game that created it.
* Card objects are immutable, and ``HiddenZone`` knowledge is keyed by card
  identity, so cards must be shared rather than copied.

:func:`clone` deep-copies an object graph (a ``Game``, an env holding one, or
a tuple of such objects) with three overrides that apply only during the
call:

1. :class:`~.cards.Card` instances are shared.
2. Python functions with a closure or defaults are rebuilt around deep-copied
   cells and defaults, so they bind to the copy.
3. Lua values are shared (card scripts never modify their own tables), except
   Lua closures whose upvalues hold Python objects. Those are rebuilt from
   their bytecode (``string.dump`` + ``load``) with each Python upvalue
   deep-copied (``debug.setupvalue``).

It also copies ``random.Random`` instances (exactly that class) the way
``deepcopy`` does, a new instance given the original's ``getstate()``, but
without deep-copying the 625 integers of that state one by one: they are
immutable, so the copy can reuse them. This saves time, not behaviour.

:func:`fingerprint` summarises a game's full state (zones in order, card
identities, every permanent field, stack, pending triggers, delayed effects,
RNG state, hidden-zone knowledge), so a caller can check that a search left
the original unchanged.

The engine is single-threaded; ``clone`` temporarily extends the ``copy``
module's dispatch table and must not run concurrently in one process.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import random
import types
from contextlib import contextmanager
from enum import Enum
from typing import Any

from .cards import Card
from .state import HiddenZone, Permanent

try:
    from .scripting import get_registry as _get_registry
except ImportError:  # lupa (simulation group) is not installed: no card scripts
    _get_registry = None

_ATOMIC = (type(None), bool, int, float, complex, str, bytes)

# Per Lua runtime: (exact lupa value types, helper table).
_LUA_CACHE: dict[int, tuple[tuple[type, ...], Any]] = {}

_LUA_HELPERS = """
{
  info = function(f)
    local info = debug.getinfo(f, "Su")
    return info.what, info.nups
  end,
  getupvalue = function(f, i) return debug.getupvalue(f, i) end,
  rebuild = function(f) return load(string.dump(f)) end,
  setupvalue = function(f, i, v) return debug.setupvalue(f, i, v) end,
}
"""


def _lua_support() -> tuple[tuple[type, ...], Any]:
    """Exact lupa value types and Lua helpers for the card-script runtime."""
    if _get_registry is None:
        return (), None
    runtime = _get_registry()._runtime
    cached = _LUA_CACHE.get(id(runtime))
    if cached is not None:
        return cached
    samples = runtime.eval(
        "{function() end, {}, coroutine.wrap(function() end),"
        " coroutine.create(function() end)}"
    )
    lua_types = tuple(
        sorted({type(samples[i]) for i in range(1, 5)}, key=lambda t: t.__name__)
    )
    support = (lua_types, runtime.eval(_LUA_HELPERS))
    _LUA_CACHE.clear()
    _LUA_CACHE[id(runtime)] = support
    return support


def _is_lua(value: Any) -> bool:
    return type(value).__module__.startswith("lupa")


def _python_upvalue(value: Any) -> bool:
    """True for an upvalue that holds Python state (needs re-binding)."""
    return not (isinstance(value, _ATOMIC) or _is_lua(value))


def _copy_lua(value: Any, memo: dict) -> Any:
    """Share a Lua value; rebuild Lua closures that capture Python objects."""
    _types, helpers = _lua_support()
    if helpers is None or type(value).__name__ != "_LuaFunction":
        return value
    what, nups = helpers["info"](value)
    if what == "C" or not nups:
        return value
    upvalues = [helpers["getupvalue"](value, i)[1] for i in range(1, int(nups) + 1)]
    if not any(_python_upvalue(v) for v in upvalues):
        return value
    rebuilt = helpers["rebuild"](value)
    for index, upvalue in enumerate(upvalues, start=1):
        if _python_upvalue(upvalue):
            upvalue = copy.deepcopy(upvalue, memo)
        helpers["setupvalue"](rebuilt, index, upvalue)
    return rebuilt


def _copy_function(fn: types.FunctionType, memo: dict) -> types.FunctionType:
    """Rebuild a closure (or a function with defaults) around copied state."""
    if not fn.__closure__ and not fn.__defaults__ and not fn.__kwdefaults__:
        return fn
    cells = None
    if fn.__closure__:
        rebuilt_cells = []
        for cell in fn.__closure__:
            new = memo.get(id(cell))
            if new is None:
                try:
                    contents = cell.cell_contents
                except ValueError:  # an empty cell (variable not yet bound)
                    new = types.CellType()
                else:
                    new = types.CellType(copy.deepcopy(contents, memo))
                memo[id(cell)] = new
                memo.setdefault(id(memo), []).append(cell)  # keep ids valid
            rebuilt_cells.append(new)
        cells = tuple(rebuilt_cells)
    new_fn = types.FunctionType(
        fn.__code__,
        fn.__globals__,
        fn.__name__,
        copy.deepcopy(fn.__defaults__, memo),
        cells,
    )
    new_fn.__kwdefaults__ = copy.deepcopy(fn.__kwdefaults__, memo)
    new_fn.__qualname__ = fn.__qualname__
    new_fn.__dict__.update(fn.__dict__)
    return new_fn


def _copy_random(rng: random.Random, memo: dict) -> random.Random:
    """What ``deepcopy`` makes of a ``random.Random``.

    ``Random.__reduce__`` gives ``(Random, (), rng.getstate())``, so
    ``deepcopy`` calls ``Random()`` and then ``setstate`` with a deep copy of
    the state. The state holds only integers, which deep-copy to themselves,
    so passing the state unchanged builds the same object without visiting
    each integer.
    """
    new = random.Random()
    new.setstate(rng.getstate())
    return new


_DEPTH = 0


@contextmanager
def _clone_dispatch():
    """Temporarily teach ``copy.deepcopy`` the overrides above."""
    global _DEPTH
    table = copy._deepcopy_dispatch
    lua_types, _helpers = _lua_support()
    keys = (types.FunctionType, Card, random.Random, *lua_types)
    saved = {key: table.get(key) for key in keys} if _DEPTH == 0 else {}
    if _DEPTH == 0:
        table[types.FunctionType] = _copy_function
        table[Card] = copy._deepcopy_atomic
        # Exact type: a subclass keeps the default path (its own reduce).
        table[random.Random] = _copy_random
        for lua_type in lua_types:
            table[lua_type] = _copy_lua
    _DEPTH += 1
    try:
        yield
    finally:
        _DEPTH -= 1
        if _DEPTH == 0:
            for key, value in saved.items():
                if value is None:
                    table.pop(key, None)
                else:
                    table[key] = value


def clone(obj: Any, memo: dict | None = None) -> Any:
    """An independent deep copy of ``obj`` that is safe for a live game.

    ``memo`` may pre-seed replacements (``{id(original): replacement}``), for
    example ``{id(game.state.log): []}`` to start the copy with an empty log;
    the caller keeps the originals alive for the duration of the call.
    """
    memo = {} if memo is None else memo
    with _clone_dispatch():
        return copy.deepcopy(obj, memo)


# ----------------------------------------------------------------------
# Fingerprint
# ----------------------------------------------------------------------
def _freeze(value: Any) -> Any:
    """A hashable, identity-aware summary of one value (no deep recursion
    into permanents, which are summarised where they live)."""
    if isinstance(value, Enum):
        return (type(value).__name__, value.value)
    if isinstance(value, _ATOMIC):
        return value
    if isinstance(value, Card):
        return ("card", value.code, id(value))
    if isinstance(value, Permanent):
        return ("permanent", id(value))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return tuple(sorted((_freeze(item) for item in value), key=repr))
    if isinstance(value, dict):
        return tuple(
            sorted(((repr(k), _freeze(v)) for k, v in value.items()), key=repr)
        )
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return (
            type(value).__name__,
            tuple(_freeze(getattr(value, f.name)) for f in dataclasses.fields(value)),
        )
    return (type(value).__name__, id(value))


def _permanent_summary(permanent: Permanent) -> tuple:
    return (
        id(permanent),
        tuple(
            (f.name, _freeze(getattr(permanent, f.name)))
            for f in dataclasses.fields(permanent)
        ),
    )


def _zone_summary(zone) -> tuple:
    cards = tuple(("card", card.code, id(card)) for card in zone)
    if isinstance(zone, HiddenZone):
        known = tuple(
            sorted(
                (viewer, tuple(sorted(zone.known_to(viewer))))
                for viewer in list(zone._known)
            )
        )
        return cards, known
    return cards, ()


def fingerprint(game) -> str:
    """SHA-256 over the game's full state; equal before and after a search
    means the search did not change the game."""
    state = game.state
    players = []
    for player in state.players:
        players.append(
            (
                player.name,
                _zone_summary(player.deck),
                _zone_summary(player.hand),
                tuple(_permanent_summary(p) for p in player.forwards),
                tuple(_permanent_summary(p) for p in player.backups),
                tuple(_permanent_summary(p) for p in player.monsters),
                _zone_summary(player.break_zone),
                _zone_summary(player.damage_zone),
                _zone_summary(player.removed_from_game),
            )
        )
    summary = (
        tuple(players),
        _freeze(state.turn),
        _freeze(state.turn_player),
        _freeze(state.phase),
        _freeze(state.step),
        _freeze(state.attacker),
        _freeze(state.blocker),
        _freeze(state.party),
        _freeze(state.response_player),
        _freeze(state.response_passed),
        tuple(
            (item.kind, item.controller, item.label, id(item), _freeze(item.source))
            for item in state.stack
        ),
        _freeze(state.intent),
        state.hand_discard_pending,
        state.winner,
        state.draw,
        tuple(state.log),
        _freeze(game.rng.getstate()),
        _freeze(game._mulligans),
        game._started,
        game._in_apply,
        _freeze(game.delayed_break_watches),
        tuple(
            (turn, controller, _freeze(source), id(handler))
            for turn, controller, source, handler in game.end_of_turn_effects
        ),
        _freeze(game.rule_process_leavers),
        _freeze(game.cast_history),
        _freeze(getattr(game, "turn_effects", [])),
        tuple(
            (
                item.definition.id,
                item.controller,
                id(item.source),
                _freeze(item.event),
                _freeze(item.target),
                id(item.lua_handler),
            )
            for item in game.ability_resolver.stack
        ),
    )
    return hashlib.sha256(repr(summary).encode()).hexdigest()
