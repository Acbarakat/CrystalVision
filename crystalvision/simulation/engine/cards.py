"""Card definitions and database loading for the FFTCG simulation."""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Iterator

REPO_ROOT = Path(__file__).resolve().parents[3]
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
    return tuple(elements)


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
        text = str(value or "").strip()
        if text and text.lower() not in ("none", "nan") and text not in result:
            result.append(text)
    return tuple(result)


@dataclass(frozen=True)
class Card:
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
        wanted = keyword.lower()
        for paragraph in _PARAGRAPH_BREAK.split(self.text):
            names = KEYWORD_LINE.match(_HTML_TAG.sub("", paragraph))
            if names and wanted in {
                name.lower() for name in KEYWORD_NAME.findall(names.group(0))
            }:
                return True
        return False

    @property
    def is_forward(self) -> bool:
        return self.card_type == "Forward"

    @property
    def is_backup(self) -> bool:
        return self.card_type == "Backup"

    @property
    def is_summon(self) -> bool:
        return self.card_type == "Summon"


class CardDatabase:
    """Code-indexed card definitions."""

    def __init__(self, cards: Iterable[Card]):
        self.cards: dict[str, Card] = {card.code: card for card in cards}

    def get(self, code: str) -> Card:
        try:
            return self.cards[code]
        except KeyError as err:
            raise KeyError(f"Unknown card code: {code}") from err

    def __contains__(self, code: str) -> bool:
        return code in self.cards

    def __len__(self) -> int:
        return len(self.cards)

    def __iter__(self) -> Iterator[Card]:
        return iter(self.cards.values())


def load_cards_from_csv(path: Path | str) -> CardDatabase:
    """Load English card definitions from ``fftcg_data.csv``."""
    cards: dict[str, Card] = {}
    with open(path, newline="", encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            if row.get("language") not in (None, "", "eg"):
                continue

            code = (row.get("code") or "").strip()
            card_type = (row.get("type") or "").strip()
            if not code or code in cards or card_type not in CARD_TYPES:
                continue

            cards[code] = Card(
                code=code,
                name=(row.get("name") or code).strip(),
                elements=parse_elements(row.get("element")),
                cost=_as_int(row.get("cost")),
                power=_as_int(row.get("power")),
                card_type=card_type,
                text=(row.get("text") or "").strip(),
                job=(row.get("job") or "").strip(),
                categories=_categories(row.get("category_1"), row.get("category_2")),
                rarity=(row.get("rarity") or "").strip(),
                set_name=(row.get("set") or "").strip(),
                ex_burst=_as_bool(row.get("ex_burst")),
                multicard=_as_bool(row.get("multicard")),
                limit_break=_as_bool(row.get("limit_break")),
                sability=_as_bool(row.get("sability"))
                or "《S》" in (row.get("text") or ""),
                crystal_effect=_as_bool(row.get("crystal_effect"))
                or "《C》" in (row.get("text") or ""),
            )
    return CardDatabase(cards.values())


def load_cards_from_json(path: Path | str) -> CardDatabase:
    """Load card definitions from the card API JSON (``data/cards.json``)."""
    with open(path, encoding="utf-8") as fp:
        data = json.load(fp)
    records = data.get("cards", data) if isinstance(data, dict) else data

    cards: list[Card] = []
    for record in records:
        code = str(record.get("code") or "").strip()
        card_type = str(record.get("type_en") or record.get("type") or "").strip()
        if not code or card_type not in CARD_TYPES:
            continue
        cards.append(
            Card(
                code=code,
                name=str(record.get("name_en") or record.get("name") or code),
                elements=parse_elements(record.get("element")),
                cost=_as_int(record.get("cost")),
                power=_as_int(record.get("power")),
                card_type=card_type,
                text=str(record.get("text_en") or record.get("text") or ""),
                job=str(record.get("job_en") or record.get("job") or ""),
                categories=_categories(
                    record.get("category_1"), record.get("category_2")
                ),
                rarity=str(record.get("rarity") or ""),
                set_name=str(record.get("set") or ""),
                ex_burst=_as_bool(record.get("ex_burst")),
                multicard=_as_bool(record.get("multicard")),
                limit_break=_as_bool(record.get("limit_break")),
                sability="《S》" in str(record.get("text_en") or ""),
                crystal_effect="《C》" in str(record.get("text_en") or ""),
            )
        )
    return CardDatabase(cards)


@lru_cache(maxsize=4)
def load_card_database(path: Path | str | None = None) -> CardDatabase:
    """Load the card database, preferring the card API JSON.

    Args:
        path: Optional explicit JSON/CSV file. When omitted, ``data/cards.json``
            is used if present, otherwise the committed ``fftcg_data.csv``.
    """
    if path is not None:
        path = Path(path)
        if path.suffix == ".json":
            return load_cards_from_json(path)
        return load_cards_from_csv(path)

    from crystalvision.data.base import CARD_API_FILEPATH

    candidates = [Path(CARD_API_FILEPATH), DEFAULT_CSV]
    for candidate in candidates:
        if candidate.exists():
            return load_card_database(candidate)

    raise FileNotFoundError(
        "No card data found. Expected data/cards.json or fftcg_data.csv."
    )


def expand_deck_list(entries, amount_key: str = "amount", code_key: str = "code") -> list[str]:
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
