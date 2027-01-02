"""Lua card scripts, keeping card data separate from the engine.

Each script is a Lua file named after the card code in
``crystalvision/simulation/cards/``. It returns a table:

.. code-block:: lua

    -- 1-014C Samurai
    return {
        keywords = { "Brave" },
    }

The table can later declare effect handlers (``on_enter``, ``on_attack``,
``activated``, ...). Scripts are first-party code, so they are not sandboxed
yet; see ``docs/card-scripting.md`` for the security notes.
"""

from __future__ import annotations

import logging
import re
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, NamedTuple
from zlib import compress, decompress

# Pin the Lua runtime to 5.4 (``lupa.lua54``): the scripts need nothing
# newer, and ``lupa.LuaRuntime`` would pick the newest bundled Lua (5.5 in
# lupa 2.8). The pin does not prevent the lupa package's wrapper-slot bugs
# (lupa GH#293, GH#294; lupa 2.8 is the newest release). A card script can
# get another live object in place of the one pushed: a
# LuaEffectContext/LuaTarget/function where it expected a Card ("no
# attribute 'card_type'"), or silently a different card. Lua 5.5 shows it
# within dozens of calls. Lua 5.4 shows it less often: long learning runs hit
# it after a few hundred games. Until lupa >= 2.9 is pinned, LuaCardRegistry
# stops the automatic Lua GC and collects once per game (see its __init__).
# Then remove that stopgap. The release must contain upstream 0b06b96, the
# GH#293 fix: GH#294's a3bda96 alone is not enough.
from lupa import lua54 as lupa

from .cards import invalidate_card_info
from .reprints import ReprintIndex, load_reprint_index
from .state import invalidate_field_indexes

log = logging.getLogger(__name__)

SCRIPT_DIR = Path(__file__).resolve().parents[1] / "cards"

#: How much garbage the card-script runtime may keep when a game or a search asks
#: for a collection: that of about 10 short games, whose cards and players it keeps
#: alive too. A collection takes 0.02 to 0.2 milliseconds, a short game 5.
GARBAGE_KB = 16
#: Collections look at young objects only and leave the loaded scripts alone. That is
#: faster, and forked processes go on sharing the scripts: marking them would give each
#: process its own copy, 4 MB. Objects that lived through two collections and died later
#: wait until all of Lua has doubled.
_FULL_GC = """
(function()
  collectgarbage("generational")
  local kept, limit
  local function all()
    collectgarbage("collect")
    kept = collectgarbage("count")
    limit = 2 * kept
  end
  all()
  return function(garbage)
    if not garbage then
      all()
    elseif collectgarbage("count") - kept >= garbage then
      collectgarbage("step", 0)
      kept = collectgarbage("count")
      if kept > limit then all() end
    end
  end
end)()
"""

# A script that calls a ``ctx:choose_*`` target helper (not ``choose_element``,
# which is a value, not a target) has targets to declare when its Summon or
# ability goes on the stack (CR 11.3.3, 11.6.5, 11.8.9). "Select" effects
# (``keep_one_forward_each_player``) are decided on resolution (11.11.5.1).
# ``choose_*`` target helpers, modal ``select_mode`` ("Select 1 of the N
# following actions"), Break Zone target choices and locked-set ``snapshot``
# reads are declared as the Summon/ability goes on the stack.
_CHOOSES_TARGETS = re.compile(
    r"choose_(?!element\b|option\b)\w+|select_mode\b"
    r"|return_card_from_break_zone\b|snapshot\s*=\s*true"
)


# Whether a Lua handler chooses targets (:meth:`LuaCardRegistry.target_choice`)
NO_CHOICE = 0  # its script has no target choice
ANY_CHOICE = 1  # it may make some
ONE_CHOICE = 2  # it makes at most one, by one of these calls
OTHER_CHOICE = 3  # another handler of its script does, this one does not
_ONE_CHOICE = re.compile(
    r"choose_(?:targets?|forward(?:_filtered|_cost)?|opponent_forward"
    r"|backup(?:_filtered)?|character)\("
)
_HANDLER = re.compile(r"function\s*\(\s*ctx\s*\)")
_ASSIGNED = re.compile(r"(\blocal\s+)?\b\w+\s*=\s*$")
_ITERATED_ONCE = re.compile(r"\bfor\s+\w+\s*,\s*\w+\s+in\s+ipairs\(\s*ctx:$")


def choice_lines(source: str) -> tuple[int, ...]:
    """The line of each target choice in a script.

    Empty when it has none, or when a loop or a helper function could make one
    of them several times. This reads the text, so anything unusual counts as
    "could".
    """
    lines = []
    for choice in _CHOOSES_TARGETS.finditer(source):
        start = choice.start()
        opening = source.rfind("function", 0, start)
        head = _HANDLER.match(source, opening) if opening >= 0 else None
        assigned = _ASSIGNED.search(source[:opening]) if head else None
        if (
            not _ONE_CHOICE.match(source, start)
            or assigned is None
            or assigned[1]  # a local function: a helper
        ):
            return ()
        before = _ITERATED_ONCE.sub("ctx:", source[head.end() : start])
        if not before.endswith("ctx:") or re.search(r"\b(for|while|repeat)\b", before):
            return ()
        lines.append(source.count("\n", 0, start) + 1)
    return tuple(lines)


class ScriptError(RuntimeError):
    """Raised when a Lua card script cannot be loaded."""


HANDLER_KEYS = {
    "on_enter": "enter_field",
    "on_attack": "attack",
    "on_attack_phase_start": "attack_phase_start",
    "on_block": "block",
    # "When X is blocked": CardBlocked for each blocked attacking Forward.
    "on_blocked": "blocked",
    "on_damage_opponent": "damage_opponent",
    "on_receive_damage": "receive_damage",
    "on_summon_cast": "summon_cast",
    "on_delayed_break": "delayed_break",
    "on_play": "play",
    "on_ex_burst": "ex_burst",
    # zone-move triggers (CR 11.8.16); on_broken/on_backup_broken are
    # scoped variants of on_leave_field. Registered under their own keys;
    # the resolver prefers on_leave_field when present.
    "on_leave_field": "leave_field",
    "on_broken": "broken",
    "on_backup_broken": "backup_broken",
    # "When X is chosen by a Summon or an ability of your opponent"; resolved
    # immediately by abilities.notify_chosen, not collected on the stack.
    "on_chosen_by_opponent": "chosen_by_opponent",
    # "When the Forward that took damage from <this> is put from the field
    # into the Break Zone on the same turn" (damage-source tracking).
    "on_damaged_forward_break_zone": "damaged_forward_break_zone",
    # "When your opponent is dealt damage" (PlayerReceivedDamage of the
    # other player; on_receive_damage is the controller's own).
    "on_opponent_receive_damage": "opponent_receive_damage",
    # "At the beginning of your Main Phase 1" (MainPhaseStart).
    "on_main_phase_1_start": "main_phase_1_start",
    # Global "When a Character enters the field": every CardEnteredField,
    # whoever entered (on_enter is only this card entering). The script
    # filters with ctx:entered().
    "on_character_enter": "character_enter",
    # "When 1 or more Forwards you control are chosen by your opponent's
    # Summon/ability": once per declaring Summon/ability (3-045R Qun'mi).
    "on_forwards_chosen_by_opponent": "forwards_chosen_by_opponent",
    # "When X is chosen by a Summon [or an ability]" (either player's);
    # resolved immediately by abilities.notify_chosen like the opponent form.
    "on_chosen": "chosen",
    # "When <a Character you control> is chosen by your opponent's Summon or
    # ability": runs on this card for each of its controller's Characters
    # (itself included) the opponent chooses; ``ctx:chosen_target()``.
    "on_ally_chosen_by_opponent": "ally_chosen_by_opponent",
    # A second printed auto-ability with the same trigger as on_attack /
    # on_block (2-078R Vincent, 3-030L Kuja): collected as a separate trigger.
    "on_attack_2": "attack_2",
    "on_block_2": "block_2",
}


@dataclass(frozen=True)
class LuaActivatedAbility:
    """An activated ability declared by a Lua script."""

    id: str
    card_code: str
    cp_cost: tuple[str, ...] = ()
    dull_source: bool = False
    discard_source: bool = False
    once_per_turn: bool = False
    special_discard: bool = False
    sacrifice_backup: bool = False
    discard_cost: bool = False
    x_cost: bool = False
    # "remove <this card> from the game" cost (paid like ``discard_source``).
    remove_source: bool = False
    # "put 1 Forward into the Break Zone" cost; the handler reads the
    # Forward's last-known power with ``ctx:sacrificed_power()``.
    sacrifice_forward: bool = False
    # ``discard_cost = "<Card Name>"``: the discarded card must have that name.
    discard_cost_name: str | None = None
    # "dull 1 active <Card Name>" cost (Forward or Backup you control).
    dull_character_name: str | None = None
    min_controller_damage: int = 0
    turn_only: bool = False
    window: str | None = None
    condition: Any = None
    handler: Any = None
    # "Dull 1 active [Card Name (X)]" cost: an active Character you control
    # with that Card Name (2-015H Palom, 2-135H Porom).
    dull_named: str | None = None
    # "Put 1 [Card Name (X)] or 1 [Card Name (Y)] into the Break Zone" cost:
    # a Character you control with one of these Card Names (2-096H Leblanc).
    sacrifice_named: tuple[str, ...] = ()
    # "You may use <this> Special Ability by discarding <type/Element> instead
    # of a same-name card": (card type or None, Element or None) (2-094H Rydia).
    special_discard_alt: tuple[str | None, str | None] | None = None


class CountSpec(NamedTuple):
    """Characters a printed "for each ..." / "if you control ..." counts.

    ``kind`` is Forward/Backup/Monster/Character and ``scope`` mine/opponent/
    all (relative to the grant's source). ``names`` and ``jobs`` together are
    one any-of test (printed "[Card Name (Monk)] and [Job (Monk)]"); empty
    both means any card. ``categories``/``elements`` are any-of filters too,
    ``dull`` limits to dull (``True``) or active (``False``) Characters,
    ``exclude_self`` drops the source ("other than X") and ``min_count`` is
    the threshold an "if you control" condition needs.
    """

    kind: str = "Character"
    scope: str = "mine"
    names: tuple[str, ...] = ()
    jobs: tuple[str, ...] = ()
    categories: tuple[str, ...] = ()
    elements: tuple[str, ...] = ()
    exclude_self: bool = False
    dull: bool | None = None
    min_count: int = 1
    max_cost: int | None = None


class PowerGrant(NamedTuple):
    """A continuous power modifier recomputed whenever power is read.

    ``scale`` selects who benefits and how the amount multiplies:
    ``None`` (every matching Forward the source's controller controls),
    ``"self"`` (only the source), ``"backups"`` / ``"other_forwards"`` /
    ``"opponent_forwards"`` / ``"damage_received"`` (only the source, once per
    counted card or per point of damage its controller has received).
    ``control_name`` / ``control_category`` are "if you control ..."
    conditions; ``control_other`` excludes cards sharing the source's name
    (printed "other than <name>").

    Opus II additions: ``card_names`` (Card Name filter; with ``job`` either
    one matches, printed "[Job (Ninja)] and [Card Name (Ninja)] Forwards"),
    ``exclude_self`` ("other than X"), ``max_cost`` (Forwards of cost N or
    less), ``scale = "count"`` with ``count`` (one ``amount`` per matching
    Character), ``require`` (an "if you control ..." :class:`CountSpec`
    threshold) and ``all_forwards`` (every Forward its controller controls
    matches the spec, printed "If all the Forwards you control have ...").
    """

    amount: int
    element: str | None = None
    job: str | None = None
    scale: str | None = None
    control_name: str | None = None
    control_category: str | None = None
    control_type: str | None = None
    control_other: bool = False
    card_names: tuple[str, ...] = ()
    exclude_self: bool = False
    max_cost: int | None = None
    count: CountSpec | None = None
    require: CountSpec | None = None
    all_forwards: CountSpec | None = None
    # Declarative "if ..." condition (``abilities.condition_met``; Opus III),
    # plain Python data converted on load.
    condition: Any = None


class StaticGrant(NamedTuple):
    """A continuous keyword grant (``static_grants`` row).

    Filters on the receiving Character: ``card_name`` / ``job`` (either one
    matches when both are set), ``max_cost``, ``category``, ``element``,
    ``kind`` (``"Forward"`` limits it to Forwards), ``exclude_self`` ("other
    than X"); ``min_damage`` is an "if you have received N points of damage
    or more" condition on the source's controller (2-081L Gabranth).
    """

    keyword: str
    card_name: str | None = None
    max_cost: int | None = None
    job: str | None = None
    category: str | None = None
    element: str | None = None
    kind: str | None = None
    exclude_self: bool = False
    min_damage: int | None = None
    # Declarative "if ..." condition (``abilities.condition_met``), e.g. "during
    # your turn" (3-083C Segwarides).
    condition: Any = None


class DamageReplacement(NamedTuple):
    """Printed "If <this> deals damage to a Forward [of cost N or more],
    double the damage instead": ``multiplier`` and optional ``min_cost``."""

    multiplier: int = 2
    min_cost: int | None = None


class ScriptCache:
    """Attributes of a :class:`CardScript` that are not fields of it."""


@dataclass(frozen=True)
class CardScript(ScriptCache):
    code: str
    keywords: frozenset[str]
    handlers: dict[str, Any] = None  # event name -> Lua function
    activated: LuaActivatedAbility | None = None
    extra_activated: tuple[LuaActivatedAbility, ...] = ()
    data: Any = None
    static_grants: tuple[StaticGrant, ...] = ()
    power_grants: tuple[PowerGrant, ...] = ()
    gained_elements: tuple[str, ...] = ()
    replace_break_zone_with_removal: bool = False
    damage_replacements: tuple[DamageReplacement, ...] = ()
    chooses_targets: bool = False  # source calls a ``ctx:choose_*`` target helper
    choice_lines: tuple[int, ...] = ()  # see choice_lines()
    # Printed "<X> is also [Card Name (Y)] in all situations" (3-034H).
    also_named: tuple[str, ...] = ()
    # A script filed under a reprint code that replaces the canonical
    # card's script for that printing only (issue #68; see LuaCardRegistry).
    printing_override: bool = False
    packed: bytes = b""  # see ``source``

    def __post_init__(self) -> None:
        if self.handlers is None:
            object.__setattr__(self, "handlers", {})
        # ``data`` in Python, all of it: nothing is added during games, when forked
        # processes share the scripts.
        values = {} if self.data is None else self.data.items()
        values = {_shared(key): _shared(value) for key, value in values}
        specs = {
            key: lua_to_python(value)
            for key, value in values.items()
            if hasattr(value, "items")
        }
        object.__setattr__(self, "_values", values)
        object.__setattr__(self, "_specs", specs)

    @property
    def source(self) -> str:
        """The Lua text, for the programs of the block engine (``flat/programs.py``)."""
        return decompress(self.packed).decode() if self.packed else ""

    def value(self, key: str) -> Any:
        """``data[key]``, read from Lua when the script was loaded.

        Each ``data[key]`` read is a Lua round trip. Card scripts never
        modify their own tables after loading, and a reload builds new
        ``CardScript`` objects, so this cannot go stale. Returns ``None``
        for a missing key or a script without data.
        """
        return self._values.get(key)

    def spec(self, key: str) -> Any:
        """``data[key]`` converted once with :func:`lua_to_python`.

        For declarative tables (specs, conditions, rows) read by the engine
        on every check; Lua functions inside them pass through unchanged.
        """
        found = self._specs.get(key)
        return self._values.get(key) if found is None else found


def _text(value: Any) -> str:
    """``str(value)``: one object for all equal texts, of which Lua makes many."""
    return sys.intern(str(value))


def _shared(value: Any) -> Any:
    return sys.intern(value) if type(value) is str else value


def _opt_str(value: Any) -> str | None:
    return _text(value) if value else None


def lua_to_python(value: Any) -> Any:
    """Convert a Lua table (recursively) to Python lists / dicts.

    A table whose keys are exactly 1..n becomes a list; any other table a
    dict. Scalars pass through. Used for declarative script data (specs and
    conditions) read on every power/keyword check, so it is read from Lua
    once, at load time.
    """
    if not hasattr(value, "items") or isinstance(value, dict):
        return _shared(value)
    items = list(value.items())
    keys = [key for key, _ in items]
    if (
        keys
        and all(isinstance(key, int) for key in keys)
        and sorted(keys) == list(range(1, len(keys) + 1))
    ):
        return [lua_to_python(item) for _, item in sorted(items)]
    return {_text(key): lua_to_python(item) for key, item in items}


def _str_tuple(value: Any) -> tuple[str, ...]:
    """A Lua string list (or a single string / nil) as a Python tuple."""
    if value is None or value is False:
        return ()
    if isinstance(value, str):
        return (_text(value),)
    return tuple(_text(item) for item in value.values())


def _opt_int(value: Any) -> int | None:
    return int(value) if value is not None else None


def count_spec(table: Any) -> CountSpec | None:
    """Parse a Lua :class:`CountSpec` table (``nil`` -> ``None``)."""
    if table is None:
        return None
    dull = table["dull"]
    return CountSpec(
        kind=str(table["kind"] or "Character"),
        scope=str(table["scope"] or "mine"),
        names=_str_tuple(table["name"]),
        jobs=_str_tuple(table["job"]),
        categories=_str_tuple(table["category"]),
        elements=_str_tuple(table["element"]),
        exclude_self=bool(table["exclude_self"]),
        dull=None if dull is None else bool(dull),
        min_count=int(table["min"] if table["min"] is not None else 1),
        max_cost=_opt_int(table["max_cost"]),
    )


class LuaCardRegistry:
    """Load and query the Lua card scripts.

    Reprints (issue #68): a script is named after its card's canonical code
    (the original printing). Every query (``get``, ``keywords``, ``handler``,
    ``activated``, ``activations`` and the code-keyed tables) resolves a
    reprint code to the canonical card's script, using a
    :class:`~.reprints.ReprintIndex` that ``reload()`` rebuilds. A script
    under a reprint code is rejected unless it sets
    ``printing_override = true``: the rare printing whose text really
    differs (document it in the script).
    """

    def __init__(
        self,
        script_dir: Path | str | None = None,
        reprints: ReprintIndex | None = None,
    ) -> None:
        self.script_dir = Path(script_dir) if script_dir else SCRIPT_DIR
        # Fixed alias index (tests); None reads the card data on each reload.
        self._fixed_reprints = reprints
        self._runtime = lupa.LuaRuntime(unpack_returned_tuples=True)
        # lupa <= 2.8 wrapper-slot workaround (lupa GH#293, GH#294). Lua drops
        # a dead Python-object wrapper from lupa's weak reference table before
        # the wrapper's __gc runs, and lupa takes new wrapper slots from that
        # table. A push in between can take the freed slot, and the late __gc
        # then releases the new wrapper's slot and Python reference. A script
        # then gets another live object, or a wrapper whose object was freed.
        # This happens on Lua 5.4 too, only less often than on 5.5. With the
        # automatic GC stopped, the only collections are whole ones (full_gc,
        # once per game from Game.__init__; of the young objects, or of all).
        # Such a collection clears the dead wrappers and runs all their __gc
        # inside one call, so no push can land in between (unless a finalizer
        # pushes during it; nothing here does). The GC is stopped before any
        # script loads, when no wrapper can be dead yet. Never use
        # self._runtime.nogc(): leaving it restarts the GC.
        #
        # NOTE remedy-1 future resolution: this stopgap can be REMOVED when
        # `lupa>=2.9` containing upstream `0b06b96` is released + tested.
        # Remedy 3: update `lupa = ">=2.9"`, relock; no API changes; keep
        # `lua54`; correct `scripting.py` + `test_simulation_lua_runtime.py`
        # comments; add/enable `tests/test_lua_wrapper_finalizing.py`; verify
        # repro + full suite + perf; remove `collectgarbage("stop")`,
        # `_full_gc`, per-game `full_gc()` calls; restore automatic Lua GC.
        # Upstream GH#293 + GH#294 fixed; `0b06b96`.
        self._runtime.execute('collectgarbage("stop")')
        self._full_gc = self._runtime.eval(_FULL_GC)
        self._scripts: dict[str, CardScript] = {}
        self.reload()

    def settle(self) -> None:
        """Free all garbage. What is left is old from here on (see ``_FULL_GC``)."""
        self._full_gc(None)  # runs the finalizers
        self._full_gc(None)  # frees what they had kept

    def full_gc(self, garbage: int = GARBAGE_KB) -> None:
        """Run one whole garbage collection on the card-script Lua runtime, once
        there is enough ``garbage`` (in KB) for it to be worth the time.
        It looks at the objects made since the last ones, and at all objects
        only when Lua's memory has doubled.

        ``Game.__init__`` calls this once per game, before the game runs any
        script. The runtime's automatic GC is stopped (lupa <= 2.8
        workaround; see ``__init__``). Until this runs, the Lua garbage stays
        in memory: dead wrappers, and the Python objects they keep alive.
        """
        self._full_gc(garbage)

    def __len__(self) -> int:
        """Number of script files loaded (reprint aliases not counted)."""
        return len(self._scripts)

    def __contains__(self, code: str) -> bool:
        """Whether ``code`` (any printing) has a script."""
        return code in self._lookup

    def canonical_code(self, code: str) -> str:
        """The canonical card code of a printing code (itself if canonical)."""
        return self.reprints.canonical_code(code)

    def reload(self) -> None:
        """Re-read every script and the reprint aliases from disk (hot reload)."""
        reprints = (
            self._fixed_reprints
            if self._fixed_reprints is not None
            else load_reprint_index()
        )
        scripts: dict[str, CardScript] = {}
        if self.script_dir.is_dir():
            for path in sorted(self.script_dir.glob("*.lua")):
                script = self.load_script(path)
                if script.code in scripts:
                    raise ScriptError(
                        f"Duplicate card script for {script.code}: {path.name}"
                    )
                original = reprints.canonical_code(script.code)
                if original != script.code and not script.printing_override:
                    raise ScriptError(
                        f"{path.name}: {script.code} is a reprint of {original}; "
                        f"its script is {original}.lua (set printing_override "
                        "= true only for a printing whose text differs)"
                    )
                if script.printing_override and original == script.code:
                    raise ScriptError(
                        f"{path.name}: printing_override is set but "
                        f"{script.code} is not a reprint code"
                    )
                scripts[script.code] = script
        # Every printing code -> its script: own script (canonical, or a
        # printing override) first, else the canonical card's.
        lookup = dict(scripts)
        for printing, original in reprints.canonical.items():
            if printing not in lookup and original in scripts:
                lookup[printing] = scripts[original]
        self.reprints = reprints
        self._lookup = lookup
        # First ability per id, in the order activated_by_id reports.
        abilities_by_id: dict[str, LuaActivatedAbility] = {}
        for script in scripts.values():
            for ability in (
                (script.activated,) if script.activated is not None else ()
            ) + script.extra_activated:
                abilities_by_id.setdefault(ability.id, ability)
        self._scripts = scripts
        self._abilities_by_id = abilities_by_id
        # Facts and field indexes worked out from the old scripts are stale.
        invalidate_card_info()
        invalidate_field_indexes()
        # Lua function -> whether it chooses targets (see target_choice).
        handler_choice: dict[Any, int] = {}
        lines = self._runtime.eval(
            "function(f) local i = debug.getinfo(f, 'S') "
            "return i.linedefined, i.lastlinedefined end"
        )
        for script in scripts.values():
            functions = list(script.handlers.values())
            functions += [
                ability.handler
                for ability in (
                    (script.activated,) if script.activated is not None else ()
                )
                + script.extra_activated
            ]
            state_trigger = script.spec("state_trigger")
            if state_trigger:
                functions.append(state_trigger.get("on_resolve"))
            for function in functions:
                if function is None:
                    continue
                choice = ANY_CHOICE if script.chooses_targets else NO_CHOICE
                if script.choice_lines:
                    first, last = lines(function)
                    inside = [n for n in script.choice_lines if first <= n <= last]
                    if len(inside) <= 1:
                        choice = ONE_CHOICE if inside else OTHER_CHOICE
                handler_choice[function] = choice
        self._handler_choice = handler_choice
        # Cards with a state-triggered auto-ability (checked before priority).
        self.state_trigger_codes = frozenset(
            code for code, script in lookup.items() if script.spec("state_trigger")
        )
        # Read by the rules engine's break check: when no grant is negative,
        # printed power plus temporary bonus is a floor on current power.
        self.power_grants_nonnegative = all(
            grant.amount >= 0
            for script in scripts.values()
            for grant in script.power_grants
        )
        # "All Forwards lose Haste. Forwards cannot gain Haste." (2-031C):
        # code -> keywords every Forward loses while the card is on the field.
        self.forward_keyword_losses: dict[str, frozenset[str]] = {}
        # "The Forwards forming a party with <this> gain First Strike."
        # (2-060C): code -> keywords its party members gain.
        self.party_keyword_grants: dict[str, frozenset[str]] = {}
        for code, script in lookup.items():
            for key, table in (
                ("forwards_lose_keywords", self.forward_keyword_losses),
                ("party_grants", self.party_keyword_grants),
            ):
                value = script.value(key)
                if value:
                    table[code] = frozenset(str(item) for _, item in value.items())
        self.settle()

    def load_script(self, path: Path) -> CardScript:
        source = path.read_text(encoding="utf-8").replace("\x00", "")
        try:
            result = self._runtime.execute(source)
        except lupa.LuaError as err:
            raise ScriptError(f"{path.name}: {err}") from err

        if result is None:
            result = {}

        code = _text(result["code"] or path.stem)
        keywords = frozenset(
            _text(keyword) for keyword in (result["keywords"] or {}).values()
        )
        handlers = {
            event_name: result[lua_key]
            for lua_key, event_name in HANDLER_KEYS.items()
            if result[lua_key] is not None
        }

        activated_list = []
        for key in ("activated", "activated2", "activated3", "activated4"):
            activated_data = result[key]
            if activated_data is not None:
                activated_list.append(
                    LuaActivatedAbility(
                        id=(
                            f"{code}:lua-activated"
                            if key == "activated"
                            else f"{code}:lua-{key}"
                        ),
                        card_code=code,
                        cp_cost=tuple(
                            _text(cp)
                            for cp in (activated_data["cp_cost"] or {}).values()
                        ),
                        dull_source=bool(activated_data["dull_source"]),
                        discard_source=bool(activated_data["discard_source"]),
                        once_per_turn=bool(activated_data["once_per_turn"]),
                        special_discard=bool(activated_data["special_discard"]),
                        sacrifice_backup=bool(activated_data["sacrifice_backup"]),
                        discard_cost=bool(activated_data["discard_cost"]),
                        discard_cost_name=(
                            _text(activated_data["discard_cost"])
                            if isinstance(activated_data["discard_cost"], str)
                            else None
                        ),
                        x_cost=bool(activated_data["x_cost"]),
                        remove_source=bool(activated_data["remove_source"]),
                        sacrifice_forward=bool(activated_data["sacrifice_forward"]),
                        dull_character_name=(
                            _text(activated_data["dull_character"])
                            if activated_data["dull_character"]
                            else None
                        ),
                        min_controller_damage=int(
                            activated_data["min_controller_damage"] or 0
                        ),
                        turn_only=bool(activated_data["turn_only"]),
                        window=(
                            _text(activated_data["window"])
                            if activated_data["window"]
                            else None
                        ),
                        condition=activated_data["condition"],
                        handler=activated_data["on_resolve"],
                        dull_named=_opt_str(activated_data["dull_named"]),
                        sacrifice_named=_str_tuple(activated_data["sacrifice_named"]),
                        special_discard_alt=(
                            (
                                _opt_str(activated_data["special_discard_alt"]["type"]),
                                _opt_str(
                                    activated_data["special_discard_alt"]["element"]
                                ),
                            )
                            if activated_data["special_discard_alt"] is not None
                            else None
                        ),
                    )
                )
        activated = activated_list[0] if activated_list else None

        static_grants = []
        static_data = result["static_grants"]
        if static_data is not None:
            for _, grant in static_data.items():
                static_grants.append(
                    StaticGrant(
                        keyword=_text(grant["keyword"]),
                        card_name=_opt_str(grant["card_name"]),
                        max_cost=_opt_int(grant["max_cost"]),
                        job=_opt_str(grant["job"]),
                        category=_opt_str(grant["category"]),
                        element=_opt_str(grant["element"]),
                        kind=_opt_str(grant["kind"]),
                        exclude_self=bool(grant["exclude_self"]),
                        min_damage=_opt_int(grant["min_damage"]),
                        condition=lua_to_python(grant["condition"]),
                    )
                )

        power_grants = []
        power_data = result["power_grants"]
        if power_data is not None:
            for _, grant in power_data.items():
                power_grants.append(
                    PowerGrant(
                        amount=int(grant["amount"] or 0),
                        element=_opt_str(grant["element"]),
                        job=_opt_str(grant["job"]),
                        scale=_opt_str(grant["scale"]),
                        control_name=_opt_str(grant["control_name"]),
                        control_category=_opt_str(grant["control_category"]),
                        control_type=_opt_str(grant["control_type"]),
                        control_other=bool(grant["control_other"]),
                        card_names=_str_tuple(grant["card_name"]),
                        exclude_self=bool(grant["exclude_self"]),
                        max_cost=_opt_int(grant["max_cost"]),
                        count=count_spec(grant["count"]),
                        require=count_spec(grant["require"]),
                        all_forwards=count_spec(grant["all_forwards"]),
                        condition=lua_to_python(grant["condition"]),
                    )
                )

        gained_elements = tuple(
            _text(element) for element in (result["gained_elements"] or {}).values()
        )
        replace_break_zone_with_removal = bool(
            result["replace_break_zone_with_removal"]
        )

        damage_replacements = []
        damage_data = result["damage_replacements"]
        if damage_data is not None:
            for _, replacement in damage_data.items():
                min_cost = replacement["min_cost"]
                damage_replacements.append(
                    DamageReplacement(
                        multiplier=int(replacement["multiplier"] or 2),
                        min_cost=int(min_cost) if min_cost is not None else None,
                    )
                )

        also_named = tuple(
            _text(name) for name in (result["also_named"] or {}).values()
        )
        printing_override = bool(result["printing_override"])

        return CardScript(
            code=code,
            keywords=keywords,
            handlers=handlers,
            activated=activated,
            extra_activated=tuple(activated_list[1:]),
            data=result,
            static_grants=tuple(static_grants),
            power_grants=tuple(power_grants),
            gained_elements=gained_elements,
            replace_break_zone_with_removal=replace_break_zone_with_removal,
            damage_replacements=tuple(damage_replacements),
            chooses_targets=bool(_CHOOSES_TARGETS.search(source)),
            choice_lines=choice_lines(source),
            also_named=also_named,
            printing_override=printing_override,
            packed=compress(source.encode(), 9),
        )

    def get(self, code: str) -> CardScript | None:
        """The script for ``code``: a reprint code gets its canonical card's."""
        return self._lookup.get(code)

    def keywords(self, code: str) -> frozenset[str]:
        script = self.get(code)
        return script.keywords if script else frozenset()

    def has_keyword(self, code: str, keyword: str) -> bool:
        return keyword in self.keywords(code)

    def target_choice(self, handler: Any) -> int:
        """Whether a Lua handler chooses targets (so they need declaring).

        Looked up by function; a handler the registry does not know (a Lua
        closure made at run time) may choose, to be safe.
        """
        return self._handler_choice.get(handler, ANY_CHOICE)

    def handler(self, code: str, event_name: str):
        """Return the Lua handler for an event, if the card defines one."""
        script = self.get(code)
        return script.handlers.get(event_name) if script else None

    def activated(self, code: str) -> LuaActivatedAbility | None:
        script = self.get(code)
        return script.activated if script else None

    def activated_by_id(self, ability_id: str) -> LuaActivatedAbility | None:
        """The first loaded ability with this id (scripts in load order)."""
        return self._abilities_by_id.get(ability_id)

    def activations(self, code: str) -> tuple[LuaActivatedAbility, ...]:
        script = self.get(code)
        if script is None:
            return ()
        return (
            (script.activated,) if script.activated is not None else ()
        ) + script.extra_activated


@lru_cache(maxsize=1)
def get_registry() -> LuaCardRegistry:
    """Process-wide registry of the bundled card scripts."""
    return LuaCardRegistry()


def reset_registry() -> None:
    """Drop the cached registry (used after editing scripts or in tests)."""
    get_registry.cache_clear()
