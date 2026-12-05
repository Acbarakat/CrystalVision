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


@dataclass(frozen=True)
class CardScript:
    code: str
    keywords: frozenset[str]
    data: Any = None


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
        source = path.read_text(encoding="utf-8")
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
        return CardScript(code=code, keywords=keywords, data=result)

    def get(self, code: str) -> CardScript | None:
        return self._scripts.get(code)

    def keywords(self, code: str) -> frozenset[str]:
        script = self.get(code)
        return script.keywords if script else frozenset()

    def has_keyword(self, code: str, keyword: str) -> bool:
        return keyword in self.keywords(code)


@lru_cache(maxsize=1)
def get_registry() -> LuaCardRegistry:
    """Process-wide registry of the bundled card scripts."""
    return LuaCardRegistry()


def reset_registry() -> None:
    """Drop the cached registry (used after editing scripts or in tests)."""
    get_registry.cache_clear()
