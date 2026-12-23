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
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, NamedTuple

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

log = logging.getLogger(__name__)

SCRIPT_DIR = Path(__file__).resolve().parents[1] / "cards"

# A script that calls a ``ctx:choose_*`` target helper (not ``choose_element``,
# which is a value, not a target) has targets to declare when its Summon or
# ability goes on the stack (CR 11.3.3, 11.6.5, 11.8.9). "Select" effects
# (``keep_one_forward_each_player``) are decided on resolution (11.11.5.1).
# ``choose_*`` target and mode helpers, and locked-set ``snapshot`` reads,
# are declared as the Summon/ability goes on the stack.
_CHOOSES_TARGETS = re.compile(r"choose_(?!element\b)\w+|snapshot\s*=\s*true")


class ScriptError(RuntimeError):
    """Raised when a Lua card script cannot be loaded."""


HANDLER_KEYS = {
    "on_enter": "enter_field",
    "on_attack": "attack",
    # A second, separate "When X attacks" auto-ability (3-030L Kuja); it
    # triggers and goes on the stack on its own, after ``on_attack``.
    "on_attack2": "attack2",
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
    """

    amount: int
    element: str | None = None
    job: str | None = None
    scale: str | None = None
    control_name: str | None = None
    control_category: str | None = None
    control_type: str | None = None
    control_other: bool = False
    # Recipient filters: Card Name (``|`` separates alternatives, "The
    # [Card Name (Palom)] you control", 3-023C) and "other than <this card>"
    # (3-003R Ace).
    card_name: str | None = None
    exclude_self: bool = False
    # Declarative "if ..." condition (``abilities.condition_met``) and, for
    # ``scale = "count"``, the count spec it multiplies by ("for each ...",
    # ``abilities.count_matching``). Plain Python data, converted on load.
    condition: Any = None
    count: Any = None


class DamageReplacement(NamedTuple):
    """Printed "If <this> deals damage to a Forward [of cost N or more],
    double the damage instead": ``multiplier`` and optional ``min_cost``."""

    multiplier: int = 2
    min_cost: int | None = None


@dataclass(frozen=True)
class CardScript:
    code: str
    keywords: frozenset[str]
    handlers: dict[str, Any] = None  # event name -> Lua function
    activated: LuaActivatedAbility | None = None
    extra_activated: tuple[LuaActivatedAbility, ...] = ()
    data: Any = None
    # (keyword, card name, max cost, job, category, condition) rows.
    static_grants: tuple[
        tuple[str, str | None, int | None, str | None, str | None, Any], ...
    ] = ()
    power_grants: tuple[PowerGrant, ...] = ()
    gained_elements: tuple[str, ...] = ()
    replace_break_zone_with_removal: bool = False
    damage_replacements: tuple[DamageReplacement, ...] = ()
    chooses_targets: bool = False  # source calls a ``ctx:choose_*`` target helper
    # Printed "<X> is also [Card Name (Y)] in all situations" (3-034H).
    also_named: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.handlers is None:
            object.__setattr__(self, "handlers", {})
        # Python-side cache of ``data`` reads; see ``value``.
        object.__setattr__(self, "_values", {})
        object.__setattr__(self, "_specs", {})

    def value(self, key: str) -> Any:
        """``data[key]``, read from Lua once and then cached on this script.

        Each ``data[key]`` read is a Lua round trip. Card scripts never
        modify their own tables after loading, and a reload builds new
        ``CardScript`` objects, so the cache cannot go stale. Returns ``None``
        for a missing key or a script without data.
        """
        values = self._values
        try:
            return values[key]
        except KeyError:
            value = self.data[key] if self.data is not None else None
            values[key] = value
            return value

    def spec(self, key: str) -> Any:
        """``data[key]`` converted once with :func:`lua_to_python`.

        For declarative tables (specs, conditions, rows) read by the engine
        on every check; Lua functions inside them pass through unchanged.
        """
        specs = self._specs
        try:
            return specs[key]
        except KeyError:
            value = specs[key] = lua_to_python(self.value(key))
            return value


def _opt_str(value: Any) -> str | None:
    return str(value) if value else None


def lua_to_python(value: Any) -> Any:
    """Convert a Lua table (recursively) to Python lists / dicts.

    A table whose keys are exactly 1..n becomes a list; any other table a
    dict. Scalars pass through. Used for declarative script data (specs and
    conditions) read on every power/keyword check, so it is read from Lua
    once, at load time.
    """
    if not hasattr(value, "items") or isinstance(value, dict):
        return value
    items = list(value.items())
    keys = [key for key, _ in items]
    if (
        keys
        and all(isinstance(key, int) for key in keys)
        and sorted(keys) == list(range(1, len(keys) + 1))
    ):
        return [lua_to_python(item) for _, item in sorted(items)]
    return {str(key): lua_to_python(item) for key, item in items}


class LuaCardRegistry:
    """Load and query the Lua card scripts."""

    def __init__(self, script_dir: Path | str | None = None) -> None:
        self.script_dir = Path(script_dir) if script_dir else SCRIPT_DIR
        self._runtime = lupa.LuaRuntime(unpack_returned_tuples=True)
        # lupa <= 2.8 wrapper-slot workaround (lupa GH#293, GH#294). Lua drops
        # a dead Python-object wrapper from lupa's weak reference table before
        # the wrapper's __gc runs, and lupa takes new wrapper slots from that
        # table. A push in between can take the freed slot, and the late __gc
        # then releases the new wrapper's slot and Python reference. A script
        # then gets another live object, or a wrapper whose object was freed.
        # This happens on Lua 5.4 too, only less often than on 5.5. With the
        # automatic GC stopped, the only collections are full ones (full_gc,
        # once per game from Game.__init__). A full collection clears the dead
        # wrappers and runs all their __gc inside one call, so no push can
        # land in between (unless a finalizer pushes during it; nothing here
        # does). The GC is stopped before any script loads, when no wrapper
        # can be dead yet. Never use self._runtime.nogc(): leaving it restarts
        # the GC.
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
        self._full_gc = self._runtime.eval('function() collectgarbage("collect") end')
        self._scripts: dict[str, CardScript] = {}
        self.reload()

    def full_gc(self) -> None:
        """Run one full garbage collection on the card-script Lua runtime.

        ``Game.__init__`` calls this once per game, before the game runs any
        script. The runtime's automatic GC is stopped (lupa <= 2.8
        workaround; see ``__init__``). Until this runs, the Lua garbage stays
        in memory: dead wrappers, and the Python objects they keep alive.
        """
        self._full_gc()

    def __len__(self) -> int:
        return len(self._scripts)

    def __contains__(self, code: str) -> bool:
        return code in self._scripts

    def reload(self) -> None:
        """Re-read every script from disk (hot reload)."""
        scripts: dict[str, CardScript] = {}
        if self.script_dir.is_dir():
            for path in sorted(self.script_dir.glob("*.lua")):
                script = self.load_script(path)
                if script.code in scripts:
                    raise ScriptError(
                        f"Duplicate card script for {script.code}: {path.name}"
                    )
                scripts[script.code] = script
        # First ability per id, in the order activated_by_id reports.
        abilities_by_id: dict[str, LuaActivatedAbility] = {}
        for script in scripts.values():
            for ability in (
                (script.activated,) if script.activated is not None else ()
            ) + script.extra_activated:
                abilities_by_id.setdefault(ability.id, ability)
        self._scripts = scripts
        self._abilities_by_id = abilities_by_id
        # Lua function -> its script calls ``choose_*`` (see may_choose_targets).
        handler_choice: dict[Any, bool] = {}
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
                if function is not None:
                    handler_choice[function] = script.chooses_targets
        self._handler_choice = handler_choice
        # Cards with a state-triggered auto-ability (checked before priority).
        self.state_trigger_codes = frozenset(
            code for code, script in scripts.items() if script.spec("state_trigger")
        )
        # Read by the rules engine's break check: when no grant is negative,
        # printed power plus temporary bonus is a floor on current power.
        self.power_grants_nonnegative = all(
            grant.amount >= 0
            for script in scripts.values()
            for grant in script.power_grants
        )

    def load_script(self, path: Path) -> CardScript:
        source = path.read_text(encoding="utf-8").replace("\x00", "")
        try:
            result = self._runtime.execute(source)
        except lupa.LuaError as err:
            raise ScriptError(f"{path.name}: {err}") from err

        if result is None:
            result = {}

        code = str(result["code"] or path.stem)
        keywords = frozenset(
            str(keyword) for keyword in (result["keywords"] or {}).values()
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
                            str(cp) for cp in (activated_data["cp_cost"] or {}).values()
                        ),
                        dull_source=bool(activated_data["dull_source"]),
                        discard_source=bool(activated_data["discard_source"]),
                        once_per_turn=bool(activated_data["once_per_turn"]),
                        special_discard=bool(activated_data["special_discard"]),
                        sacrifice_backup=bool(activated_data["sacrifice_backup"]),
                        discard_cost=bool(activated_data["discard_cost"]),
                        discard_cost_name=(
                            str(activated_data["discard_cost"])
                            if isinstance(activated_data["discard_cost"], str)
                            else None
                        ),
                        x_cost=bool(activated_data["x_cost"]),
                        remove_source=bool(activated_data["remove_source"]),
                        sacrifice_forward=bool(activated_data["sacrifice_forward"]),
                        dull_character_name=(
                            str(activated_data["dull_character"])
                            if activated_data["dull_character"]
                            else None
                        ),
                        min_controller_damage=int(
                            activated_data["min_controller_damage"] or 0
                        ),
                        turn_only=bool(activated_data["turn_only"]),
                        window=(
                            str(activated_data["window"])
                            if activated_data["window"]
                            else None
                        ),
                        condition=activated_data["condition"],
                        handler=activated_data["on_resolve"],
                    )
                )
        activated = activated_list[0] if activated_list else None

        static_grants = []
        static_data = result["static_grants"]
        if static_data is not None:
            for _, grant in static_data.items():
                static_grants.append(
                    (
                        str(grant["keyword"]),
                        str(grant["card_name"]) if grant["card_name"] else None,
                        (
                            int(grant["max_cost"])
                            if grant["max_cost"] is not None
                            else None
                        ),
                        str(grant["job"]) if grant["job"] else None,
                        str(grant["category"]) if grant["category"] else None,
                        lua_to_python(grant["condition"]),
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
                        card_name=_opt_str(grant["card_name"]),
                        exclude_self=bool(grant["exclude_self"]),
                        condition=lua_to_python(grant["condition"]),
                        count=lua_to_python(grant["count"]),
                    )
                )

        gained_elements = tuple(
            str(element) for element in (result["gained_elements"] or {}).values()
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

        also_named = tuple(str(name) for name in (result["also_named"] or {}).values())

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
            also_named=also_named,
        )

    def get(self, code: str) -> CardScript | None:
        return self._scripts.get(code)

    def keywords(self, code: str) -> frozenset[str]:
        script = self.get(code)
        return script.keywords if script else frozenset()

    def has_keyword(self, code: str, keyword: str) -> bool:
        return keyword in self.keywords(code)

    def may_choose_targets(self, handler: Any) -> bool:
        """Whether a Lua handler may choose targets (so they need declaring).

        Looked up by function; a handler the registry does not know (a Lua
        closure made at run time) may choose, to be safe.
        """
        return self._handler_choice.get(handler, True)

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
