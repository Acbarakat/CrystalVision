"""Card definitions and database loading for the FFTCG simulation."""

from __future__ import annotations

import csv
import json
import marshal
import re
import sys
import zlib
from collections.abc import Mapping, ValuesView
from dataclasses import dataclass, fields, replace
from functools import lru_cache
from operator import attrgetter
from pathlib import Path
from typing import Any, Iterable, Iterator

from .compiled import ENGINE_DIR
from .reprints import (
    ReprintIndex,
    build_index,
    field_pairs,
    printed_rarity,
    split_code_field,
    table_pairs,
)

REPO_ROOT = ENGINE_DIR.parents[2]
DEFAULT_CSV = REPO_ROOT / "fftcg_data.csv"

CARD_TYPES = ("Forward", "Backup", "Monster", "Summon")

_KEYWORD_NAMES = r"(?:Haste|Brave|First Strike|Back Attack)"
KEYWORD_LINE = re.compile(
    rf"\s*{_KEYWORD_NAMES}(?:[,\s]+{_KEYWORD_NAMES})*(?![\w])", re.I
)
KEYWORD_NAME = re.compile(_KEYWORD_NAMES, re.I)
# Paragraph breaks and inline HTML in card text: some rows wrap their text in
# ``<p>...</p>`` and break lines with ``<br />`` instead of ``[[br]]``.
_PARAGRAPH_BREAK = re.compile(r"\[\[br\]\]|\n|<br\s*/?>", re.I)
_HTML_TAG = re.compile(r"<[^>]+>")

ELEMENT_MAP = {
    "火": "Fire",
    "氷": "Ice",
    "風": "Wind",
    "土": "Earth",
    "雷": "Lightning",
    "水": "Water",
    "光": "Light",
    "闇": "Dark",
}


LIGHT_DARK = frozenset(("Light", "Dark"))


@lru_cache(maxsize=8192)
def printed_keywords(text: str) -> frozenset[str]:
    """Lower-cased printed keywords of a card text (``Card.has_keyword``)."""
    found: set[str] = set()
    for paragraph in _PARAGRAPH_BREAK.split(text):
        names = KEYWORD_LINE.match(_HTML_TAG.sub("", paragraph))
        if names:
            found.update(name.lower() for name in KEYWORD_NAME.findall(names.group(0)))
    return frozenset(found)


def parse_elements(raw: object) -> tuple[str, ...]:
    """Normalize a card's element field to a tuple of English names."""
    if raw is None:
        return ()
    if isinstance(raw, (list, tuple, set)):
        parts = [str(part) for part in raw]
    else:
        parts = [part for part in re.split(r"[_/,]", str(raw)) if part.strip()]

    elements: list[str] = []
    for part in parts:
        part = part.strip().strip("'\"() ")
        if not part:
            continue
        element = ELEMENT_MAP.get(part, part)
        if element not in elements:
            elements.append(element)
    return tuple(map(sys.intern, elements))


def _as_int(value: object, default: int = 0) -> int:
    try:
        return int(float(str(value)))
    except (TypeError, ValueError):
        return default


TRUE_VALUES = {"1", "true", "yes", "y", "○", "\u25cb"}


def _as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in TRUE_VALUES


def _categories(*values: object) -> tuple[str, ...]:
    result: list[str] = []
    for value in values:
        # A multi-category row joins them: "DFF &middot; IX" (CR 5.2.2.2).
        for part in str(value or "").replace("&middot;", "·").split("·"):
            text = part.strip()
            if text and text.lower() not in ("none", "nan") and text not in result:
                result.append(sys.intern(text))
    return tuple(result)


class CardExtras:
    """What is worked out later and kept on a card. Not dataclass fields: two
    cards are equal whatever is stored here."""


@dataclass(frozen=True)
class Card(CardExtras):
    """A single FFTCG card definition."""

    code: str
    name: str
    elements: tuple[str, ...]
    cost: int
    power: int
    card_type: str
    text: str = ""
    job: str = ""
    categories: tuple[str, ...] = ()
    rarity: str = ""
    set_name: str = ""
    ex_burst: bool = False
    multicard: bool = False
    limit_break: bool = False
    sability: bool = False
    crystal_effect: bool = False
    # The canonical printing when this card is a reprint (issue #68), empty
    # when ``code`` is itself canonical. ``code`` stays the printed code:
    # deck lists, art and set/rarity follow it; rules identity (Lua script,
    # copy limit) follows :attr:`rules_code`.
    canonical_code: str = ""
    # Every card number printed on this card (CR 5.2.5.1), when more than its
    # own code: a dual-number reprint ``8-017C/1-023R`` bears both. Empty
    # means just ``code``. The deck copy limit counts per number (8.1.1.2).
    card_numbers: tuple[str, ...] = ()

    @property
    def numbers(self) -> tuple[str, ...]:
        """The card numbers this card bears (CR 5.2.5.1)."""
        return self.card_numbers or (self.code,)

    @property
    def rules_code(self) -> str:
        """The canonical card code: what the rules and scripts know it as."""
        return self.canonical_code or self.code

    @property
    def is_reprint(self) -> bool:
        """True for a non-canonical printing (``8-017C`` of ``1-023R``)."""
        return bool(self.canonical_code)

    @property
    def element(self) -> str | None:
        return self.elements[0] if self.elements else None

    @property
    def is_multielement(self) -> bool:
        return len(self.elements) > 1

    @property
    def generic(self) -> bool:
        """True when the card has the generic icon (no one-per-name limit).

        The card API/CSV calls this ``multicard``.
        """
        return self.multicard

    @property
    def is_light_or_dark(self) -> bool:
        return bool(set(self.elements) & {"Light", "Dark"})

    def has_keyword(self, keyword: str) -> bool:
        """True when ``keyword`` is a *printed* keyword of this card.

        Printed keywords occupy their own leading paragraph(s) ("Haste",
        "Brave (Attacking does not ...)", "Haste First Strike"). A keyword
        mentioned inside an ability sentence ("Fang gains First Strike until
        the end of the turn") is not a printed keyword. Inline HTML
        (``<p>Haste<br />``) is ignored.
        """
        return keyword.lower() in printed_keywords(self.text)

    def __copy__(self) -> Card:
        """Another physical copy of the card. It shares the cached extras
        (``_info``, ``_features``), which depend only on the fields."""
        new = type(self)(*_card_values(self))
        for name in _EXTRAS:
            object.__setattr__(new, name, getattr(self, name))
        return new

    def __reduce__(self) -> tuple:
        # Only the fields: cached extras are worked out again when needed, and
        # a CardInfo's Lua values cannot be pickled.
        return (type(self), _card_values(self))

    @property
    def is_forward(self) -> bool:
        return self.card_type == "Forward"

    @property
    def is_backup(self) -> bool:
        return self.card_type == "Backup"

    @property
    def is_summon(self) -> bool:
        return self.card_type == "Summon"


_card_values = attrgetter(*(field.name for field in fields(Card)))
_EXTRAS = ("_info", "_features")
try:
    for _name in _EXTRAS:
        setattr(CardExtras, _name, None)
except TypeError:  # the compiled class: its attributes start as None
    pass

# Script keys that change what a card itself costs to play or cast.
_COST_KEYS = frozenset(
    (
        "cost_reduction",
        "cost_reduction_per_damage",
        "cost_reduction_per_break_zone",
        "cost_reduction_per_category",
        "pay_only_element",
        "cast_cp_from",
    )
)

# Counts script reloads: a CardInfo made before the last one is stale.
_info_epoch = 0


def invalidate_card_info() -> None:
    """Make every :class:`CardInfo` rebuild on its next use."""
    global _info_epoch
    _info_epoch += 1
    _infos.clear()


class CardInfo:
    """Facts that depend only on a card and its script, worked out once.

    The rules read these for every card on every decision. All copies of a
    card share one ``CardInfo`` per script registry (see :func:`card_info`).
    """

    __slots__ = (
        "registry",
        "epoch",
        "script",
        "keys",
        "names",
        "activations",
        "elements",
        "light_dark",
        "cp_elements",
        "any_element_cp",
        "base_cost",
        "requirements",
        "own_cost_rules",
        "back_attack",
    )

    def __init__(self, card: Card, registry: Any) -> None:
        script = registry.get(card.code) if registry is not None else None
        self.registry = registry
        self.epoch = _info_epoch
        self.script = script
        # Script keys with a value (not nil or false), and "@<event>" for each
        # handler. The raw ``on_...`` handler keys are left out.
        keys: set[str] = set()
        data = getattr(script, "data", None)
        if data is not None:
            keys.update(
                str(key)
                for key, value in data.items()
                if value is not None
                and value is not False
                and not str(key).startswith("on_")
            )
        keys.update(f"@{event}" for event in getattr(script, "handlers", None) or ())
        self.keys = frozenset(keys)
        # Every Card Name (see abilities.card_names).
        names = {card.name.strip().lower()}
        names.update(part.strip().lower() for part in card.name.split("/"))
        if script is not None:
            names.update(name.lower() for name in script.also_named)
        self.names = frozenset(names)
        # Activated abilities that do something, in printed order.
        self.activations = (
            tuple(
                ability
                for ability in registry.activations(card.code)
                if ability.handler is not None
            )
            if script is not None
            else ()
        )
        # Elements on the field without temporary effects; None when they
        # depend on the opponent's Characters ("opponent_elements").
        if script is None:
            self.elements = card.elements
        elif "opponent_elements" in keys:
            self.elements = None
        else:
            self.elements = tuple(
                dict.fromkeys((*card.elements, *script.gained_elements))
            )
        self.light_dark = next(
            (element for element in card.elements if element in LIGHT_DARK), None
        )
        # Elements it can be discarded for (CR 11.2: never Light or Dark).
        self.cp_elements = () if self.light_dark is not None else card.elements
        self.any_element_cp = "backup_any_element" in keys
        self.base_cost = 0 if card.cost == 0 else max(card.cost, len(card.elements))
        self.requirements = (
            () if self.base_cost == 0 or self.light_dark is not None else card.elements
        )
        self.own_cost_rules = not _COST_KEYS.isdisjoint(keys)
        self.back_attack = card.has_keyword("Back Attack")


# (Card by value) -> CardInfo, for the registry they were last built with.
_infos: dict[Card, CardInfo] = {}
_INFO_LIMIT = 20000  # printings in the database: about 5000


def card_info(card: Card, registry: Any) -> CardInfo:
    """The shared :class:`CardInfo` of ``card`` for ``registry`` (or None)."""
    info: CardInfo | None = card._info  # type: ignore[attr-defined]
    if info is not None and info.registry is registry and info.epoch == _info_epoch:
        return info
    info = _infos.get(card)
    if info is None or info.registry is not registry or info.epoch != _info_epoch:
        if len(_infos) >= _INFO_LIMIT:
            _infos.clear()
        info = _infos[card] = CardInfo(card, registry)
    object.__setattr__(card, "_info", info)
    return info


class _PackedValues(ValuesView):
    """The cards of a :class:`PackedCards`, without keeping those that nobody had
    asked for."""

    def __iter__(self) -> Iterator[Card]:
        packed: PackedCards = self._mapping
        for number, block in enumerate(packed._blocks):
            for values in packed._unpacked(block):
                card = packed._made.get(values[0])
                yield Card(*values) if card is None else card


class PackedCards(Mapping):
    """Cards by code. Experiments play a few hundred of 4,500 cards: a card is made
    when it is first asked for, and stays. The others take 1 MB instead of 4."""

    BLOCK = 64  # cards that are packed together

    def __init__(self, cards: Mapping[str, Card]) -> None:
        self._made: dict[str, Card] = {}
        self._place = {code: n // self.BLOCK for n, code in enumerate(cards)}
        values = [_card_values(card) for card in cards.values()]
        self._blocks = [
            zlib.compress(marshal.dumps(values[start : start + self.BLOCK]))
            for start in range(0, len(values), self.BLOCK)
        ]
        self._last: tuple[bytes, list[tuple]] = (b"", [])

    def _unpacked(self, block: bytes) -> list[tuple]:
        if self._last[0] is not block:
            self._last = block, marshal.loads(zlib.decompress(block))
        return self._last[1]

    def __getitem__(self, code: str) -> Card:
        card = self._made.get(code)
        if card is None:
            for values in self._unpacked(self._blocks[self._place[code]]):
                if values[0] == code:
                    card = self._made.setdefault(code, Card(*values))
        return card

    def __contains__(self, code: object) -> bool:
        return code in self._place

    def __iter__(self) -> Iterator[str]:
        return iter(self._place)

    def __len__(self) -> int:
        return len(self._place)

    def values(self) -> ValuesView:
        return _PackedValues(self)


class CardDatabase:
    """Code-indexed card definitions.

    ``cards`` holds one :class:`Card` per printing code (a slash field
    ``8-017C/1-023R`` becomes ``8-017C`` and ``1-023R``). ``lookup`` maps
    further accepted spellings (the raw slash field) to a printing code, and
    ``reprints`` maps printings to canonical codes (issue #68).
    """

    def __init__(
        self,
        cards: Iterable[Card],
        lookup: Mapping[str, str] | None = None,
        reprints: ReprintIndex | None = None,
    ):
        self.cards: Mapping[str, Card] = {card.code: card for card in cards}
        self.lookup: dict[str, str] = dict(lookup or {})
        self.reprints = reprints if reprints is not None else ReprintIndex()

    def get(self, code: str) -> Card:
        try:
            return self.cards[code]
        except KeyError:
            pass
        try:
            return self.cards[self.lookup[code]]
        except KeyError as err:
            raise KeyError(f"Unknown card code: {code}") from err

    def __contains__(self, code: str) -> bool:
        return code in self.cards or code in self.lookup

    def __len__(self) -> int:
        return len(self.cards)

    def __iter__(self) -> Iterator[Card]:
        return iter(self.cards.values())

    def canonical_code(self, code: str) -> str:
        """The canonical card code of any accepted code (unknown -> KeyError)."""
        return self.get(code).rules_code

    def printings(self, code: str) -> tuple[str, ...]:
        """Every printing code of ``code``'s card, canonical first."""
        return self.reprints.printings(self.canonical_code(code))


def _build_database(
    records: Iterable[tuple[str, Card]], alias_table: Path | str | None = None
) -> CardDatabase:
    """Assemble a :class:`CardDatabase` from ``(code field, card)`` records.

    The first record of a code field wins. A slash field ``A/B`` yields the
    printings ``A`` and ``B`` (``B``, the original, is canonical): ``A`` keeps
    the record's set and the rarity printed in its number (CR 5.2.5.1), and
    takes every gameplay field (name, text, cost, power, ...) from ``B``'s own
    record so both codes play identically. ``B`` keeps its own record; when
    it has none (promo originals such as ``PR-055``) it is built from the
    pair's record. Both printings of a slash field bear both numbers
    (``card_numbers``), as the physical card does.
    """
    standalone: dict[str, Card] = {}
    paired: dict[str, Card] = {}
    lookup: dict[str, str] = {}
    fields: dict[str, None] = {}  # insertion-ordered set
    for code_field, card in records:
        parts = split_code_field(code_field)
        if not parts or code_field in fields:
            continue
        fields[code_field] = None
        if len(parts) == 1:
            standalone.setdefault(parts[0], card)
            continue
        lookup.setdefault(code_field, parts[0])
        for index, code in enumerate(parts):
            promo = index == len(parts) - 1 and code.startswith("PR-")
            printing = replace(
                card,
                code=code,
                rarity=printed_rarity(code, card.rarity),
                set_name="Promo" if promo else card.set_name,
                card_numbers=parts,
            )
            paired.setdefault(code, printing)

    reprints = build_index(field_pairs(fields) + table_pairs(alias_table))
    # Standalone records first (in data order), then printings that only
    # exist inside a slash field.
    printings = dict(standalone)
    for code, card in paired.items():
        printings.setdefault(code, card)
    # Printings are one card, so a category on any of their rows belongs to all
    # of them (some originals' rows lack a category their reprint row has).
    categories: dict[str, tuple[str, ...]] = {}
    for code, card in printings.items():
        original = reprints.canonical_code(code)
        categories[original] = _categories(
            *categories.get(original, ()), *card.categories
        )
    for code, card in printings.items():
        merged = categories[reprints.canonical_code(code)]
        if card.categories != merged:
            printings[code] = replace(card, categories=merged)
    cards: list[Card] = []
    for code, card in printings.items():
        original = reprints.canonical_code(code)
        canonical = printings.get(original)
        if original == code or canonical is None:
            cards.append(card if card.code == code else replace(card, code=code))
            continue
        # Gameplay fields follow the canonical printing; the printing fields
        # follow the listed code.
        cards.append(
            replace(
                canonical,
                code=code,
                rarity=card.rarity,
                set_name=card.set_name,
                canonical_code=original,
                # A table alias with its own record still bears both numbers.
                card_numbers=card.card_numbers or (code, original),
            )
        )
    # Table aliases with no record of their own: a printing the data lacks.
    for printing, original in reprints.canonical.items():
        if printing not in printings and original in printings:
            cards.append(
                replace(
                    printings[original],
                    code=printing,
                    rarity=printed_rarity(printing),
                    set_name="",
                    canonical_code=original,
                    card_numbers=(printing, original),
                )
            )
    database = CardDatabase(cards, lookup=lookup, reprints=reprints)
    database.cards = PackedCards(database.cards)
    return database


# Both loaders make each Card as its record is read: a dict per record, all
# alive until the database is built, left the heap full of holes (7 MB). The
# few hundred distinct jobs, sets, ... are stored once (``sys.intern``).
def _csv_records(path: Path | str) -> Iterator[tuple[str, Card]]:
    with open(path, newline="", encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            if row.get("language") not in (None, "", "eg"):
                continue

            code = (row.get("code") or "").strip()
            card_type = (row.get("type") or "").strip()
            if not code or card_type not in CARD_TYPES:
                continue

            text = (row.get("text") or "").strip()
            yield (
                code,
                Card(
                    code=code,
                    name=(row.get("name") or code).strip(),
                    elements=parse_elements(row.get("element")),
                    cost=_as_int(row.get("cost")),
                    power=_as_int(row.get("power")),
                    card_type=sys.intern(card_type),
                    text=text,
                    job=sys.intern((row.get("job") or "").strip()),
                    categories=_categories(
                        row.get("category_1"), row.get("category_2")
                    ),
                    rarity=sys.intern((row.get("rarity") or "").strip()),
                    set_name=sys.intern((row.get("set") or "").strip()),
                    ex_burst=_as_bool(row.get("ex_burst")),
                    multicard=_as_bool(row.get("multicard")),
                    limit_break=_as_bool(row.get("limit_break")),
                    sability=_as_bool(row.get("sability")) or "《S》" in text,
                    crystal_effect=_as_bool(row.get("crystal_effect"))
                    or "《C》" in text,
                ),
            )


def load_cards_from_csv(
    path: Path | str, alias_table: Path | str | None = None
) -> CardDatabase:
    """Load English card definitions from ``fftcg_data.csv``."""
    return _build_database(_csv_records(path), alias_table)


def _json_records(path: Path | str) -> Iterator[tuple[str, Card]]:
    with open(path, encoding="utf-8") as fp:
        data = json.load(fp)
    for record in data.get("cards", data) if isinstance(data, dict) else data:
        code = str(record.get("code") or "").strip()
        card_type = str(record.get("type_en") or record.get("type") or "").strip()
        if not code or card_type not in CARD_TYPES:
            continue
        yield (
            code,
            Card(
                code=code,
                name=str(record.get("name_en") or record.get("name") or code),
                elements=parse_elements(record.get("element")),
                cost=_as_int(record.get("cost")),
                power=_as_int(record.get("power")),
                card_type=sys.intern(card_type),
                text=str(record.get("text_en") or record.get("text") or ""),
                job=sys.intern(str(record.get("job_en") or record.get("job") or "")),
                categories=_categories(
                    record.get("category_1"), record.get("category_2")
                ),
                rarity=sys.intern(str(record.get("rarity") or "")),
                set_name=sys.intern(str(record.get("set") or "")),
                ex_burst=_as_bool(record.get("ex_burst")),
                multicard=_as_bool(record.get("multicard")),
                limit_break=_as_bool(record.get("limit_break")),
                sability="《S》" in str(record.get("text_en") or ""),
                crystal_effect="《C》" in str(record.get("text_en") or ""),
            ),
        )


def load_cards_from_json(
    path: Path | str, alias_table: Path | str | None = None
) -> CardDatabase:
    """Load card definitions from the card API JSON (``data/cards.json``)."""
    return _build_database(_json_records(path), alias_table)


def default_card_source() -> Path:
    """The card-data file :func:`load_card_database` reads by default.

    ``data/cards.json`` (card API) when present, else the committed
    ``fftcg_data.csv``.
    """
    from crystalvision.data.base import CARD_API_FILEPATH

    for candidate in (Path(CARD_API_FILEPATH), DEFAULT_CSV):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "No card data found. Expected data/cards.json or fftcg_data.csv."
    )


@lru_cache(maxsize=4)
def load_card_database(path: Path | str | None = None) -> CardDatabase:
    """Load the card database, preferring the card API JSON.

    Args:
        path: Optional explicit JSON/CSV file. When omitted, ``data/cards.json``
            is used if present, otherwise the committed ``fftcg_data.csv``.
    """
    if path is None:
        return load_card_database(default_card_source())
    path = Path(path)
    if path.suffix == ".json":
        return load_cards_from_json(path)
    return load_cards_from_csv(path)


def expand_deck_list(
    entries, amount_key: str = "amount", code_key: str = "code"
) -> list[str]:
    """Expand a compact deck list to one card code per card.

    Combines duplicate entries of the same card BEFORE expanding (a card
    listed twice with amount 2 means 4 copies total, matching official
    decklists; note constructed FFTCG caps copies at 3, CR 8.1.1.2, but
    prebuilt limited starter decks are exempt, CR 8.1.1.1).
    """
    combined: dict[str, int] = {}
    for entry in entries:
        if isinstance(entry, dict):
            code = str(entry[code_key])
            amount = int(entry.get(amount_key, 1))
        else:
            code, amount = entry
            amount = int(amount)
        combined[code] = combined.get(code, 0) + amount
    result: list[str] = []
    for code, amount in combined.items():
        result.extend([code] * amount)
    return result


def deck_cards(deck: Iterable[str], database: CardDatabase | None = None) -> list[Card]:
    """Resolve a sequence of card codes to card definitions."""
    database = database or load_card_database()
    return [database.get(code) for code in deck]
