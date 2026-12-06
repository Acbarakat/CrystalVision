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
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import lupa

log = logging.getLogger(__name__)

SCRIPT_DIR = Path(__file__).resolve().parents[1] / "cards"


class ScriptError(RuntimeError):
    """Raised when a Lua card script cannot be loaded."""


HANDLER_KEYS = {
    "on_enter": "enter_field",
    "on_attack": "attack",
    "on_play": "play",
    "on_ex_burst": "ex_burst",
    # zone-move triggers (CR 11.8.16); on_broken/on_backup_broken are
    # scoped variants of on_leave_field. Registered under their own keys;
    # the resolver prefers on_leave_field when present.
    "on_leave_field": "leave_field",
    "on_broken": "broken",
    "on_backup_broken": "backup_broken",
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
    handler: Any = None


@dataclass(frozen=True)
class CardScript:
    code: str
    keywords: frozenset[str]
    handlers: dict[str, Any] = None  # event name -> Lua function
    activated: LuaActivatedAbility | None = None
    data: Any = None
    static_grants: tuple[tuple[str, str | None, int | None], ...] = ()

    def __post_init__(self) -> None:
        if self.handlers is None:
            object.__setattr__(self, "handlers", {})


class LuaCardRegistry:
    """Load and query the Lua card scripts."""

    def __init__(self, script_dir: Path | str | None = None) -> None:
        self.script_dir = Path(script_dir) if script_dir else SCRIPT_DIR
        self._runtime = lupa.LuaRuntime(unpack_returned_tuples=True)
        self._scripts: dict[str, CardScript] = {}
        self.reload()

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
        self._scripts = scripts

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

        activated = None
        activated_data = result["activated"]
        if activated_data is not None:
            activated = LuaActivatedAbility(
                id=f"{code}:lua-activated",
                card_code=code,
                cp_cost=tuple(
                    str(cp) for cp in (activated_data["cp_cost"] or {}).values()
                ),
                dull_source=bool(activated_data["dull_source"]),
                discard_source=bool(activated_data["discard_source"]),
                once_per_turn=bool(activated_data["once_per_turn"]),
                special_discard=bool(activated_data["special_discard"]),
                handler=activated_data["on_resolve"],
            )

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
                    )
                )

        return CardScript(
            code=code,
            keywords=keywords,
            handlers=handlers,
            activated=activated,
            data=result,
            static_grants=tuple(static_grants),
        )

    def get(self, code: str) -> CardScript | None:
        return self._scripts.get(code)

    def keywords(self, code: str) -> frozenset[str]:
        script = self.get(code)
        return script.keywords if script else frozenset()

    def has_keyword(self, code: str, keyword: str) -> bool:
        return keyword in self.keywords(code)

    def handler(self, code: str, event_name: str):
        """Return the Lua handler for an event, if the card defines one."""
        script = self.get(code)
        return script.handlers.get(event_name) if script else None

    def activated(self, code: str) -> LuaActivatedAbility | None:
        script = self.get(code)
        return script.activated if script else None

    def activated_by_id(self, ability_id: str) -> LuaActivatedAbility | None:
        for script in self._scripts.values():
            if script.activated is not None and script.activated.id == ability_id:
                return script.activated
        return None


@lru_cache(maxsize=1)
def get_registry() -> LuaCardRegistry:
    """Process-wide registry of the bundled card scripts."""
    return LuaCardRegistry()


def reset_registry() -> None:
    """Drop the cached registry (used after editing scripts or in tests)."""
    get_registry.cache_clear()
