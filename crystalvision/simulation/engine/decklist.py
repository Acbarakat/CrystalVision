"""Deck construction checks (CR 8.1), reprint-aware (issue #68).

Rules applied:

* CR 8.1.1.1: a constructed main deck has exactly 50 cards, a limited one 40
  or more. An LB deck has up to 8 cards.
* CR 5.2.5.1 / 8.1.1.2: a constructed deck may contain up to three copies of
  a card with the same card **number**; a limited deck has no cap. A
  dual-number reprint (``8-017C/1-023R``) bears both numbers, so it counts
  towards both: 2x ``1-023R`` + 2x ``8-017C`` is four cards bearing
  ``1-023R``, which is illegal. The count is one counter per number, not one
  per connected family (a card bearing X and Y does not tie X to Y's other
  printings).
* Cards with the same name but different numbers count separately (the name
  is not the copy-limit identity, 5.2.5.1 vs 5.2.2.1).
* The generic icon (``multicard`` / ``Card.generic``) does not change the
  deck limit. It only lifts the one-per-name *field* limit (5.2.2.1, 7.7.3).
* CR 8.1.3: in a constructed game, Limit Break cards go only in the LB deck.

Not modelled: deck-construction field abilities (CR 8.1.2) and format
legality (Standard, L3/L6 card pools, ban lists).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Iterable

from .cards import Card, CardDatabase, load_card_database

MAX_COPIES = 3  # CR 8.1.1.2
CONSTRUCTED_MAIN_SIZE = 50  # CR 8.1.1.1
LIMITED_MIN_MAIN_SIZE = 40  # CR 8.1.1.1
MAX_LB_SIZE = 8  # CR 8.1.1.1


@dataclass(frozen=True)
class DeckProblem:
    """One deck-construction violation."""

    kind: str  # unknown_code, main_size, lb_size, copy_limit, lb_in_main, not_lb
    message: str
    codes: tuple[str, ...] = ()


class DeckValidationError(ValueError):
    """A deck breaks the construction rules; ``problems`` lists every one."""

    def __init__(self, problems: list[DeckProblem]):
        self.problems = problems
        super().__init__("; ".join(problem.message for problem in problems))


def _resolve(
    codes: Iterable[str], database: CardDatabase, problems: list[DeckProblem]
) -> list[Card]:
    cards: list[Card] = []
    unknown: list[str] = []
    for code in codes:
        if code in database:
            cards.append(database.get(code))
        else:
            unknown.append(code)
    if unknown:
        listed = ", ".join(sorted(set(unknown)))
        problems.append(
            DeckProblem(
                "unknown_code", f"Unknown card code(s): {listed}", tuple(unknown)
            )
        )
    return cards


def _copy_problems(cards: list[Card], label: str) -> list[DeckProblem]:
    """Card numbers borne by more than three cards (CR 5.2.5.1, 8.1.1.2)."""
    per_number: Counter[str] = Counter()
    printings: dict[str, Counter[str]] = {}
    for card in cards:
        for number in card.numbers:
            per_number[number] += 1
            printings.setdefault(number, Counter())[card.code] += 1
    problems = []
    for number, count in per_number.items():
        if count <= MAX_COPIES:
            continue
        listed = ", ".join(f"{code} x{n}" for code, n in printings[number].items())
        problems.append(
            DeckProblem(
                "copy_limit",
                f"{label}: {count} cards bear card number {number} "
                f"(max {MAX_COPIES}, CR 8.1.1.2): {listed}",
                tuple(printings[number]),
            )
        )
    return problems


def deck_problems(
    main: Iterable[str],
    database: CardDatabase | None = None,
    *,
    lb: Iterable[str] = (),
    limited: bool = False,
) -> list[DeckProblem]:
    """Every construction problem of a deck (empty when the deck is legal).

    ``main`` and ``lb`` are card codes, one per card (any printing code, or
    a raw slash code field). ``limited`` applies the limited-deck rules
    (40+ cards, no copy cap, any card in the LB deck).
    """
    database = database or load_card_database()
    problems: list[DeckProblem] = []
    main_codes = list(main)
    lb_codes = list(lb)
    main_cards = _resolve(main_codes, database, problems)
    lb_cards = _resolve(lb_codes, database, problems)

    if limited:
        if len(main_codes) < LIMITED_MIN_MAIN_SIZE:
            problems.append(
                DeckProblem(
                    "main_size",
                    f"Limited main deck has {len(main_codes)} cards "
                    f"(needs {LIMITED_MIN_MAIN_SIZE} or more, CR 8.1.1.1)",
                )
            )
    elif len(main_codes) != CONSTRUCTED_MAIN_SIZE:
        problems.append(
            DeckProblem(
                "main_size",
                f"Constructed main deck has {len(main_codes)} cards "
                f"(needs exactly {CONSTRUCTED_MAIN_SIZE}, CR 8.1.1.1)",
            )
        )
    if len(lb_codes) > MAX_LB_SIZE:
        problems.append(
            DeckProblem(
                "lb_size",
                f"LB deck has {len(lb_codes)} cards "
                f"(max {MAX_LB_SIZE}, CR 8.1.1.1)",
            )
        )
    if limited:
        return problems

    problems += _copy_problems(main_cards, "Main deck")
    problems += _copy_problems(lb_cards, "LB deck")
    in_main = tuple(card.code for card in main_cards if card.limit_break)
    if in_main:
        problems.append(
            DeckProblem(
                "lb_in_main",
                "Limit Break cards cannot be in a constructed main deck "
                f"(CR 8.1.3): {', '.join(sorted(set(in_main)))}",
                in_main,
            )
        )
    not_lb = tuple(card.code for card in lb_cards if not card.limit_break)
    if not_lb:
        problems.append(
            DeckProblem(
                "not_lb",
                "A constructed LB deck can only contain Limit Break cards "
                f"(CR 8.1.3): {', '.join(sorted(set(not_lb)))}",
                not_lb,
            )
        )
    return problems


def validate_deck(
    main: Iterable[str],
    database: CardDatabase | None = None,
    *,
    lb: Iterable[str] = (),
    limited: bool = False,
) -> list[Card]:
    """Check a deck (see :func:`deck_problems`) and return its main-deck cards.

    Raises :class:`DeckValidationError` listing every problem.
    """
    database = database or load_card_database()
    main_codes = list(main)
    problems = deck_problems(main_codes, database, lb=lb, limited=limited)
    if problems:
        raise DeckValidationError(problems)
    return [database.get(code) for code in main_codes]
