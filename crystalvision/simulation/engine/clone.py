"""Exact copies of a running game, for search, that never touch the original.

``copy.deepcopy`` alone is not safe on a live :class:`~.rules.Game`:

* A selector or an effect can be a Python closure over the game. ``deepcopy``
  shares function objects, so the copy's would act on the *original* game.
  (The engine itself keeps what to do later as data, :class:`~.state.Later`.)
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
   cells and defaults, so they bind to the copy. Closures made by the compiled
   engine cannot be opened; copying one is an error.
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

``clone`` copies the usual state (containers, dataclasses, plain objects) with
its own code. For a type with its own copy protocol it calls ``copy.deepcopy``
and extends the ``copy`` module's dispatch table during that call.
"""

from __future__ import annotations

import copy
import copyreg
import dataclasses
import gc
import random
import types
from contextlib import contextmanager
from enum import Enum
from operator import attrgetter
from typing import Any

from .sha import sha256
from .abilities import AbilityResolver
from .cards import Card
from .rules import Game
from .state import (
    FieldIndex,
    FieldZone,
    GameState,
    HiddenZone,
    Later,
    Permanent,
    PlayerState,
    set_attribute,
)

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
    if type(value).__name__ != "_LuaFunction":
        return value
    helpers = _lua_support()[1]
    if helpers is None:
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
            upvalue = _copy(upvalue, memo)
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
                    new = types.CellType(_copy(contents, memo))
                memo[id(cell)] = new
                _keep_alive(cell, memo)  # keep ids valid
            rebuilt_cells.append(new)
        cells = tuple(rebuilt_cells)
    new_fn = types.FunctionType(
        fn.__code__,
        fn.__globals__,
        fn.__name__,
        _copy(fn.__defaults__, memo),
        cells,
    )
    new_fn.__kwdefaults__ = _copy(fn.__kwdefaults__, memo)
    new_fn.__qualname__ = fn.__qualname__
    for name, value in fn.__dict__.items():
        setattr(new_fn, name, _copy(value, memo))
    return new_fn


def _copy_random(rng: random.Random, memo: dict) -> random.Random:
    """What ``deepcopy`` makes of a ``random.Random``.

    ``Random.__reduce__`` gives ``(Random, (), rng.getstate())``, so
    ``deepcopy`` calls ``Random()`` and then ``setstate`` with a deep copy of
    the state. The state holds only integers, which deep-copy to themselves,
    so passing the state unchanged builds the same object without visiting
    each integer. ``Random.__new__`` alone skips seeding from the operating
    system's entropy, which ``setstate`` would overwrite at once.
    """
    new = random.Random.__new__(random.Random)
    new.setstate(rng.getstate())
    return new


# ----------------------------------------------------------------------
# The copier
# ----------------------------------------------------------------------
# ``copy.deepcopy`` spends most of its time on generic machinery (reduce
# tuples, one memo entry per value). The copier below gives the same result
# with one small function per exact type, chosen once per type by ``_plan``:
#
# * values that deepcopy returns unchanged, and cards, are in ``_SHARED``;
# * lists, dicts, tuples, sets, plain objects and slotted objects are rebuilt
#   in the same order as deepcopy rebuilds them;
# * anything with its own copy protocol goes through ``copy.deepcopy`` itself
#   or its reduce value, with the same memo.
_SHARED: set[type] = {
    type(None),
    type(Ellipsis),
    type(NotImplemented),
    bool,
    int,
    float,
    complex,
    str,
    bytes,
    type,
    range,
    types.CodeType,
    types.BuiltinFunctionType,
    types.ModuleType,
    property,
    Card,
}
_COPIERS: dict[type, Any] = {}
_MISSING = object()


def _keep_alive(value: Any, memo: dict) -> None:
    """Keep ``value`` alive while ``memo`` (keyed by id) is in use."""
    memo.setdefault(id(memo), []).append(value)


def _copy(value: Any, memo: dict) -> Any:
    """``copy.deepcopy(value, memo)`` with the overrides of this module."""
    cls = type(value)
    if cls in _SHARED:
        return value
    known = memo.get(id(value), _MISSING)
    if known is not _MISSING:
        return known
    copier = _COPIERS.get(cls)
    if copier is None:
        copier = _plan(cls)
        if copier is None:
            _SHARED.add(cls)
            return value
        _COPIERS[cls] = copier
    new = copier(value, memo)
    if new is not value:
        memo[id(value)] = new
    return new


def _copy_list(value: list, memo: dict) -> list:
    new: list = []
    memo[id(value)] = new
    shared = _SHARED
    new += [v if type(v) in shared else _copy(v, memo) for v in value]
    return new


def _copy_dict(value: dict, memo: dict) -> dict:
    new: dict = {}
    memo[id(value)] = new
    shared = _SHARED
    for k, v in value.items():
        new[k if type(k) in shared else _copy(k, memo)] = (
            v if type(v) in shared else _copy(v, memo)
        )
    return new


def _copy_tuple(value: tuple, memo: dict) -> tuple:
    shared = _SHARED
    changed = False
    items = []
    for v in value:
        if type(v) not in shared:
            new = _copy(v, memo)
            if new is not v:
                changed = True
            v = new
        items.append(v)
    # A tuple that contains itself was copied while its items were.
    known = memo.get(id(value))
    if known is not None:
        return known
    return tuple(items) if changed else value


def _copy_set(value, memo: dict):
    # Built from a list in iteration order, as set.__reduce__ does, so the
    # copy iterates in the same order as deepcopy's.
    shared = _SHARED
    return type(value)([v if type(v) in shared else _copy(v, memo) for v in value])


def _copy_method(value: types.MethodType, memo: dict) -> types.MethodType:
    return types.MethodType(value.__func__, _copy(value.__self__, memo))


def _copy_hidden_zone(value: HiddenZone, memo: dict) -> HiddenZone:
    new = HiddenZone.__new__(HiddenZone)
    memo[id(value)] = new
    shared = _SHARED
    list.extend(new, [v if type(v) in shared else _copy(v, memo) for v in value])
    known = value._known
    new._known = _copy(known, memo) if known else {}
    return new


def _copy_permanent(value: Permanent, memo: dict) -> Permanent:
    """One line per field, because a game has up to a few dozen permanents of
    about 45 fields each, most of its state by far. Fields without ``_copy``
    hold immutable values (numbers, flags, names, cards). A test checks that
    every field is here."""
    new = Permanent.__new__(Permanent)
    memo[id(value)] = new
    new.card = value.card
    new.dull = value.dull
    new.entered_turn = value.entered_turn
    new.attacked_turn = value.attacked_turn
    new.attacks_this_turn = value.attacks_this_turn
    new.damage = value.damage
    new.power_bonus = value.power_bonus
    new.temporary_forward = value.temporary_forward
    new.forward_expires_end_of_turn = value.forward_expires_end_of_turn
    new.abilities_used_turn = value.abilities_used_turn
    new.frozen = value.frozen
    new.skip_next_activation = value.skip_next_activation
    new.state_trigger_pending = value.state_trigger_pending
    new.cannot_break_turn = value.cannot_break_turn
    new.next_damage_zero_turn = value.next_damage_zero_turn
    new.power_override = value.power_override
    new.power_override_until = value.power_override_until
    new.attack_limit = value.attack_limit
    new.abilities_suppressed_turn = value.abilities_suppressed_turn
    new.auto_abilities_suppressed = value.auto_abilities_suppressed
    new.named_element = value.named_element
    new.named_element_turn = value.named_element_turn
    new.break_zone_removal_turn = value.break_zone_removal_turn
    new.named_job = value.named_job
    new.named_job_turn = value.named_job_turn
    new.power_double_turn = value.power_double_turn
    v = value.forward_restore_zone
    new.forward_restore_zone = None if v is None else _copy(v, memo)
    v = value.must_block_attacker
    new.must_block_attacker = None if v is None else _copy(v, memo)
    v = value.power_double_sources
    new.power_double_sources = None if v is None else _copy(v, memo)
    v = value.temporary_keywords
    new.temporary_keywords = _copy(v, memo) if v else {}
    v = value.once_per_turn_used
    new.once_per_turn_used = _copy(v, memo) if v else {}
    v = value.granted_uses_left
    new.granted_uses_left = _copy(v, memo) if v else {}
    v = value.lost_keywords
    new.lost_keywords = _copy(v, memo) if v else {}
    v = value.unselectable_elements
    new.unselectable_elements = _copy(v, memo) if v else {}
    v = value.temporary_elements
    new.temporary_elements = _copy(v, memo) if v else {}
    v = value.temporary_jobs
    new.temporary_jobs = _copy(v, memo) if v else {}
    v = value.damage_multipliers
    new.damage_multipliers = _copy(v, memo) if v else []
    v = value.damaged_by
    new.damaged_by = _copy(v, memo) if v else []
    v = value.granted_triggers
    new.granted_triggers = _copy(v, memo) if v else []
    v = value.granted_abilities
    new.granted_abilities = _copy(v, memo) if v else []
    v = value.next_damage_reduction
    new.next_damage_reduction = _copy(v, memo) if v else []
    v = value.effect_records
    new.effect_records = _copy(v, memo) if v else []
    return new


def _copy_player(value: PlayerState, memo: dict) -> PlayerState:
    new = PlayerState.__new__(PlayerState)
    memo[id(value)] = new
    index = FieldIndex()
    set_attribute(new, "_field_index", index)
    memo[id(value._field_index)] = index
    set_attribute(new, "name", value.name)
    set_attribute(new, "deck", _copy(value.deck, memo))
    set_attribute(new, "hand", _copy(value.hand, memo))
    set_attribute(new, "forwards", _copy(value.forwards, memo))
    set_attribute(new, "backups", _copy(value.backups, memo))
    set_attribute(new, "monsters", _copy(value.monsters, memo))
    set_attribute(new, "break_zone", _copy(value.break_zone, memo))
    set_attribute(new, "damage_zone", _copy(value.damage_zone, memo))
    set_attribute(new, "removed_from_game", _copy(value.removed_from_game, memo))
    return new


def _copy_state(value: GameState, memo: dict) -> GameState:
    new = GameState.__new__(GameState)
    memo[id(value)] = new
    new.players = _copy(value.players, memo)
    new.turn = value.turn
    new.turn_player = value.turn_player
    new.phase = value.phase
    new.step = value.step
    new.attacker = _copy(value.attacker, memo)
    new.blocker = _copy(value.blocker, memo)
    new.party = _copy(value.party, memo)
    new.response_player = value.response_player
    new.response_passed = _copy(value.response_passed, memo)
    new.stack = _copy(value.stack, memo)
    new.intent = _copy(value.intent, memo)
    new.hand_discard_pending = value.hand_discard_pending
    new.winner = value.winner
    new.draw = value.draw
    new.log = _copy(value.log, memo)
    return new


def _copy_later(value: Later, memo: dict) -> Later:
    return Later(value.function, *_copy(value.arguments, memo))


def _copy_resolver(value: AbilityResolver, memo: dict) -> AbilityResolver:
    new = _copy_empty_resolver(value, memo)
    new.stack = _copy(value.stack, memo)
    return new


def _copy_empty_resolver(value: AbilityResolver, memo: dict) -> AbilityResolver:
    new = AbilityResolver.__new__(AbilityResolver)
    memo[id(value)] = new
    new.stack = []
    new.target_selector = _copy(value.target_selector, memo)
    new.multi_target_selector = _copy(value.multi_target_selector, memo)
    new.target_declinable = value.target_declinable
    return new


def _copy_game(value: Game, memo: dict) -> Game:
    new = copy_shell(value, memo)
    fill_shell(value, new, memo)
    return new


def copy_shell(value: Game, memo: dict) -> Game:
    """A copy of a game without its state and what else changes with every move:
    :func:`fill_shell`, with the same ``memo``, copies that."""
    new = Game.__new__(Game)
    memo[id(value)] = new
    # Set once at construction and immutable all the way down.
    new.rules = value.rules
    new.initial_rules = value.initial_rules
    new.names = value.names
    new.deck_codes = value.deck_codes
    new.seed = value.seed
    new.first_player = value.first_player
    new.recorder = _copy(value.recorder, memo)
    new.ability_resolver = _copy_empty_resolver(value.ability_resolver, memo)
    new._in_apply = value._in_apply
    new._trusted = value._trusted
    new._trigger_hold = value._trigger_hold
    new.ex_burst_selector = _copy(value.ex_burst_selector, memo)
    new.discard_selector = _copy(value.discard_selector, memo)
    new.discard_optional = value.discard_optional
    new.discard_source = value.discard_source
    new.optional_selector = _copy(value.optional_selector, memo)
    new.element_selector = _copy(value.element_selector, memo)
    new.backup_overflow_selector = _copy(value.backup_overflow_selector, memo)
    new.search_choice_selector = _copy(value.search_choice_selector, memo)
    new.damage_division_selector = _copy(value.damage_division_selector, memo)
    new.trigger_order_selector = _copy(value.trigger_order_selector, memo)
    new.mode_selector = _copy(value.mode_selector, memo)
    new.job_selector = _copy(value.job_selector, memo)
    new.effect_payment_selector = _copy(value.effect_payment_selector, memo)
    new.rng = _copy(value.rng, memo)
    new.state = None
    new._mulligans = _copy(value._mulligans, memo)
    new._started = value._started
    new._settled_actions = None
    # Whatever a tool or a test set on the game besides (hand_selector, say).
    extras = vars(value)
    if not extras.keys() <= GAME_FIELDS:
        for name in extras.keys() - GAME_FIELDS:
            setattr(new, name, _copy(extras[name], memo))
    return new


def fill_shell(value: Game, new: Game, memo: dict) -> None:
    """The rest of :func:`copy_shell`."""
    new.ability_resolver.stack = _copy(value.ability_resolver.stack, memo)
    new.state = _copy(value.state, memo)
    new.delayed_break_watches = _copy(value.delayed_break_watches, memo)
    new.end_of_turn_effects = _copy(value.end_of_turn_effects, memo)
    new.rule_process_leavers = _copy(value.rule_process_leavers, memo)
    new.cast_history = _copy(value.cast_history, memo)
    new.turn_effects = _copy(value.turn_effects, memo)
    new._settled_actions = _copy(value._settled_actions, memo)


#: The attributes :func:`_copy_game` copies one by one.
GAME_FIELDS = frozenset(
    (
        "rules initial_rules names deck_codes seed first_player recorder"
        " ability_resolver _in_apply _trusted _trigger_hold ex_burst_selector"
        " discard_selector discard_optional discard_source optional_selector"
        " element_selector backup_overflow_selector search_choice_selector"
        " damage_division_selector trigger_order_selector mode_selector"
        " job_selector effect_payment_selector rng state _mulligans _started"
        " delayed_break_watches end_of_turn_effects rule_process_leavers"
        " cast_history turn_effects _settled_actions"
    ).split()
)


def _copy_field_zone(value: FieldZone, memo: dict) -> FieldZone:
    new = FieldZone.__new__(FieldZone)
    memo[id(value)] = new
    new.field_index = _copy(value.field_index, memo)
    shared = _SHARED
    list.extend(new, [v if type(v) in shared else _copy(v, memo) for v in value])
    return new


def _copy_field_index(_value: FieldIndex, _memo: dict) -> FieldIndex:
    return FieldIndex()  # rebuilt from the copied zones on first use


def _object_copier(cls: type, slots: tuple[str, ...], has_dict: bool):
    """A copier for instances whose whole state is attributes.

    ``cls.CLONE_SHARED`` may name attributes that hold only immutable values
    (nested tuples of strings, say); the copy refers to the same ones.
    """
    make = cls.__new__
    immutable = getattr(cls, "CLONE_SHARED", frozenset())

    def copy_dict_object(value, memo):
        new = make(cls)
        memo[id(value)] = new
        shared = _SHARED
        attributes = new.__dict__
        for name, v in value.__dict__.items():
            attributes[name] = (
                v if type(v) in shared or name in immutable else _copy(v, memo)
            )
        return new

    if not slots:
        return copy_dict_object

    def copy_slotted_object(value, memo):
        new = copy_dict_object(value, memo) if has_dict else make(cls)
        memo[id(value)] = new
        shared = _SHARED
        for name in slots:
            try:
                v = getattr(value, name)
            except AttributeError:  # an unset slot stays unset
                continue
            set_attribute(
                new,
                name,
                v if type(v) in shared or name in immutable else _copy(v, memo),
            )
        return new

    return copy_slotted_object


def copy_attributes(value: Any, memo: dict) -> Any:
    """A copy of an object whose whole state is its ``__dict__``, for a
    ``clone_for`` method that has something to do before."""
    return _object_copier(type(value), (), True)(value, memo)


def _typed_attributes(cls: type) -> tuple[str, ...]:
    """The C attributes of a typed class of the compiled engine; none for any
    other class (attributes in ``__dict__`` or ``__slots__``)."""
    if cls.__flags__ & _HEAP_TYPE or cls.__module__.partition(".")[0] != _PACKAGE:
        return ()
    if dataclasses.is_dataclass(cls):
        return tuple(field.name for field in dataclasses.fields(cls))
    return cls.CLONE_FIELDS


_HEAP_TYPE = 1 << 9  # Py_TPFLAGS_HEAPTYPE: created by a class statement
_PACKAGE = __name__.partition(".")[0]


def _frozen_copier(cls: type, copier, names: tuple[str, ...], typed: bool):
    """Copier for a frozen dataclass: when every field copies to itself the
    instance is as immutable as its fields, so it is shared (as deepcopy
    shares such tuples). A typed one is built again from its copied fields,
    which nothing but its own constructor can set."""

    def copy_frozen(value, memo):
        shared = _SHARED
        for name in names:
            if type(getattr(value, name)) not in shared:
                break
        else:
            return value
        if typed:
            return cls(*[_copy(getattr(value, name), memo) for name in names])
        return copier(value, memo)

    return copy_frozen


def _copy_by_protocol(value: Any, memo: dict) -> Any:
    """``copy.deepcopy`` for a type with its own copy or pickle protocol."""
    with _clone_dispatch():
        # The memo has no entry for ``value`` (``_copy`` looked).
        return copy.deepcopy(value, memo)


def _plan(cls: type):
    """The copier of ``cls``, or None when its instances are shared."""
    if issubclass(cls, (Enum, type)):
        return None
    if cls.__module__.startswith("lupa"):
        return _copy_lua
    simple = _SIMPLE_COPIERS.get(cls)
    if simple is not None:
        return simple
    if hasattr(cls, "clone_for"):  # says itself what a copy of it is
        return cls.clone_for
    typed = _typed_attributes(cls)
    if not typed and (
        hasattr(cls, "__deepcopy__")
        or cls in copyreg.dispatch_table
        or cls in copy._deepcopy_dispatch
        or cls.__reduce_ex__ is not object.__reduce_ex__
        or cls.__reduce__ is not object.__reduce__
        or cls.__getstate__ is not object.__getstate__
        or hasattr(cls, "__setstate__")
        or hasattr(cls, "__getnewargs__")
        or hasattr(cls, "__getnewargs_ex__")
        # Instances that hold more than attributes (list, int, C types...).
        or cls.__new__ is not object.__new__
        or issubclass(cls, (list, dict, set, frozenset, tuple))
    ):
        return _copy_by_protocol
    slots = typed or tuple(copyreg._slotnames(cls))
    copier = _object_copier(cls, slots, cls.__dictoffset__ != 0)
    params = getattr(cls, "__dataclass_params__", None)
    if params is not None and params.frozen:
        names = tuple(f.name for f in dataclasses.fields(cls))
        return _frozen_copier(cls, copier, names, bool(typed))
    return copier


_SIMPLE_COPIERS: dict[type, Any] = {
    list: _copy_list,
    dict: _copy_dict,
    tuple: _copy_tuple,
    set: _copy_set,
    frozenset: _copy_set,
    HiddenZone: _copy_hidden_zone,
    FieldZone: _copy_field_zone,
    Permanent: _copy_permanent,
    Game: _copy_game,
    AbilityResolver: _copy_resolver,
    PlayerState: _copy_player,
    GameState: _copy_state,
    FieldIndex: _copy_field_index,
    random.Random: _copy_random,
    types.FunctionType: _copy_function,
    types.MethodType: _copy_method,
    Later: _copy_later,
}


def _copy_compiled_function(value: Any, _memo: dict) -> Any:
    """Share a function of the compiled engine, unless it is a closure."""
    for held in gc.get_referents(value):
        if type(held).__name__.startswith("__pyx_scope_struct"):
            raise TypeError(f"{value!r} is a compiled closure, which cannot be copied")
    return value


_COMPILED_FUNCTION = type(_copy_later)
if _COMPILED_FUNCTION is not types.FunctionType:
    _COPIERS[_COMPILED_FUNCTION] = _copy_compiled_function

_DEPTH = 0


def _itself(value: Any, _memo: dict) -> Any:
    return value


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
        table[Card] = _itself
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
    return _copy(obj, {} if memo is None else memo)


def discard(game: Any) -> None:
    """Take apart a finished copy of a game, so its memory is freed at once.

    A game is one big reference cycle, and dead Lua wrappers keep hold of it
    until the next full Lua collection. Without this, the copies made while
    declaring targets (several per turn) and the simulated games of a search
    stay in memory long after their last use. Only for copies nobody will
    look at again: any later use of ``game`` fails.
    """
    state = game.state
    resolver = game.ability_resolver
    if state is None:  # it never had any (``flat/play.py``)
        resolver.target_selector = resolver.multi_target_selector = None
        return
    for player in state.players:
        for zone in ("forwards", "backups", "monsters"):
            set_attribute(player, zone, None)
    state.players = state.stack = state.party = None
    state.attacker = state.blocker = None
    resolver.stack = None
    resolver.target_selector = resolver.multi_target_selector = None
    game.state = game.ability_resolver = None
    game.end_of_turn_effects = game.delayed_break_watches = None
    game.rule_process_leavers = game.turn_effects = game._settled_actions = None


# ----------------------------------------------------------------------
# Fingerprint
# ----------------------------------------------------------------------
_PLAIN = frozenset(_ATOMIC)
_PERMANENT_FIELDS = tuple(f.name for f in dataclasses.fields(Permanent))
_permanent_values = attrgetter(*_PERMANENT_FIELDS)


def _freeze(value: Any) -> Any:
    """A hashable, identity-aware summary of one value (no deep recursion
    into permanents, which are summarised where they live)."""
    if type(value) in _PLAIN:
        return value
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
            [
                (name, value if type(value) in _PLAIN else _freeze(value))
                for name, value in zip(_PERMANENT_FIELDS, _permanent_values(permanent))
            ]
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
    """SHA-256 over the game's full state (:func:`summary`)"""
    return sha256(repr(summary(game)).encode()).hexdigest()


def summary(game) -> tuple:
    """The game's full state; equal before and after a search means the search did not
    change the game."""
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
    return (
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
        game.rng.getstate(),  # integers only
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
