"""Reprint identity: which printing codes are the same card (issue #68).

A card can be printed more than once: a numbered-Opus reprint, a Legacy
Collection ``Re-*`` card, a promo. The card data encodes this as a slash
code-field, ``<printing>/<original>`` (``8-017C/1-023R``, ``Re-008C/1-007R``,
``11-062R/PR-055``). Every slash field in ``fftcg_data.csv`` has that shape:
no code is the printing (left) of one pair and the original (right) of
another, so each family is one original plus its reprints.

Three things are kept apart:

* the **canonical card**: the original printing (the right-hand code). It is
  the one card the rules know: its Lua script, its text and its card number
  for the deck copy limit. Every existing ``.lua`` is named after it, so it
  needs no renames.
* the **printings** (aliases): every code that prints the card. Each keeps
  its own set, rarity and art.
* **resolution**: :meth:`ReprintIndex.canonical_code` maps any printing to
  its canonical code. The card database (``cards.py``) and the script
  registry (``scripting.py``) both use it.

The pairs come from the data only (never from name matching). Pairs the data
does not encode go in the checked-in table ``reprint_aliases.json`` next to
this module (``{"aliases": {"<printing>": "<canonical>"}}``).

Deck copy limit: CR 5.2.5.1 defines "the same card" as cards with the same
card number. A reprint is printed with both numbers, so every printing in a
family counts towards one limit of three (CR 8.1.1.2). See ``decklist.py``.
"""

from __future__ import annotations

import csv
import json
import os
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Mapping

ALIAS_TABLE = Path(__file__).with_name("reprint_aliases.json")

_RARITY_SUFFIX = re.compile(r"-\d+([A-Z])$")


def split_code_field(code_field: str) -> tuple[str, ...]:
    """The printing codes of one card-data code field (``"A/B"`` -> A, B)."""
    return tuple(part.strip() for part in str(code_field).split("/") if part.strip())


def printed_rarity(code: str, default: str = "") -> str:
    """The rarity printed in a card number (CR 5.2.5.1: "number and rarity").

    ``8-017C`` -> ``C``; promo numbers (``PR-055``) -> ``PR``; otherwise
    ``default``.
    """
    if code.startswith("PR-"):
        return "PR"
    match = _RARITY_SUFFIX.search(code)
    return match.group(1) if match else default


def field_pairs(code_fields: Iterable[str]) -> list[tuple[str, str]]:
    """``(printing, canonical)`` pairs for the slash fields in ``code_fields``.

    The last code of a field is the original printing; each earlier code is
    a reprint of it.
    """
    pairs: list[tuple[str, str]] = []
    for code_field in code_fields:
        parts = split_code_field(code_field)
        for printing in parts[:-1]:
            pairs.append((printing, parts[-1]))
    return pairs


@dataclass(frozen=True)
class ReprintIndex:
    """Map every printing code to its canonical code.

    ``canonical`` holds only the non-canonical printings; a code missing from
    it is canonical (or not a reprint at all).
    """

    canonical: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        families: dict[str, list[str]] = {}
        for printing, original in self.canonical.items():
            families.setdefault(original, [original]).append(printing)
        object.__setattr__(
            self,
            "_families",
            {
                original: (members[0], *sorted(members[1:]))
                for original, members in families.items()
            },
        )

    def canonical_code(self, code: str) -> str:
        """The canonical code of ``code`` (itself when it is canonical)."""
        return self.canonical.get(code, code)

    def is_alias(self, code: str) -> bool:
        """True for a reprint printing, i.e. a code that is not canonical."""
        return code in self.canonical

    def printings(self, code: str) -> tuple[str, ...]:
        """Every printing of ``code``'s card, canonical first."""
        original = self.canonical_code(code)
        return self._families.get(original, (original,))

    @property
    def families(self) -> Mapping[str, tuple[str, ...]]:
        """Canonical code -> its printings (canonical first), reprints only."""
        return self._families

    def __len__(self) -> int:
        return len(self.canonical)


def build_index(pairs: Iterable[tuple[str, str]]) -> ReprintIndex:
    """Build a :class:`ReprintIndex` from ``(printing, canonical)`` pairs.

    Chains (``A -> B`` and ``B -> C``) resolve to the root ``C``. A printing
    that maps to two different cards, or a cycle, raises ``ValueError``:
    alias data must be explicit and consistent.
    """
    direct: dict[str, str] = {}
    for printing, original in pairs:
        if printing == original:
            continue
        known = direct.get(printing)
        if known is not None and known != original:
            raise ValueError(
                f"Reprint {printing} maps to two cards: {known} and {original}"
            )
        direct[printing] = original

    resolved: dict[str, str] = {}
    for printing in direct:
        seen = [printing]
        code = direct[printing]
        while code in direct:
            if code in seen:
                raise ValueError(f"Reprint alias cycle: {' -> '.join(seen + [code])}")
            seen.append(code)
            code = direct[code]
        resolved[printing] = code
    return ReprintIndex(resolved)


def table_pairs(path: Path | str | None = None) -> list[tuple[str, str]]:
    """``(printing, canonical)`` pairs from the checked-in alias table."""
    path = Path(path) if path is not None else ALIAS_TABLE
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as fp:
        data = json.load(fp)
    return [(str(k), str(v)) for k, v in (data.get("aliases") or {}).items()]


def source_code_fields(path: Path | str) -> list[str]:
    """Every English code field of a card-data file (CSV or card API JSON)."""
    path = Path(path)
    if path.suffix == ".json":
        with open(path, encoding="utf-8") as fp:
            data = json.load(fp)
        records = data.get("cards", data) if isinstance(data, dict) else data
        return [str(record.get("code") or "").strip() for record in records]
    with open(path, newline="", encoding="utf-8") as fp:
        return [
            (row.get("code") or "").strip()
            for row in csv.DictReader(fp)
            if row.get("language") in (None, "", "eg")
        ]


def _mtime(path: Path | str | None) -> float:
    try:
        return os.stat(path).st_mtime if path is not None else 0.0
    except OSError:
        return 0.0


@lru_cache(maxsize=8)
def _cached_index(
    source: str, source_mtime: float, table: str, table_mtime: float
) -> ReprintIndex:
    return build_index(field_pairs(source_code_fields(source)) + table_pairs(table))


def load_reprint_index(
    source: Path | str | None = None, table: Path | str | None = None
) -> ReprintIndex:
    """The reprint index of a card-data file plus the alias table.

    ``source`` defaults to the file :func:`cards.load_card_database` reads.
    Cached per file modification time, so an edited CSV or alias table is
    picked up by the next call (hot reload) without re-reading unchanged
    data.
    """
    if source is None:
        from .cards import default_card_source

        source = default_card_source()
    table = Path(table) if table is not None else ALIAS_TABLE
    return _cached_index(str(source), _mtime(source), str(table), _mtime(table))
