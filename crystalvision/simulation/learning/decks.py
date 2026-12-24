"""Opus I deck pool for Phase 0 training and audits.

The card-pool scope is every Opus I code in the database. Codes listed in
``TRAINING_EXCLUDED`` stay in that scope (audits still deal them) but are
left out of active training decks. 1-192S Cid Raines and 1-211S Rygdea
were excluded for the dropped-break-watch bug; it is fixed (see
``Game.register_break_watch``), so they are back in. Add a code here, with
the reason, when an audit or report shows it misbehaves.
"""

from __future__ import annotations

import random
from functools import lru_cache

from ..decks import load_deck_codes
from ..engine.cards import Card, deck_cards, load_card_database

OPUS_PREFIX = "1-"
STARTER_DECKS = ("2016_FFVII", "2016_FFX", "2016_FFXIII")
TRAINING_EXCLUDED: dict[str, str] = {}
DECK_SIZE = 50
MAX_COPIES = 3
ELEMENTS = ("Fire", "Ice", "Wind", "Earth", "Lightning", "Water")


@lru_cache(maxsize=4)
def _opus1_cards(database) -> tuple[Card, ...]:
    # One pass over every card; the random decks of each game ask for it.
    return tuple(
        sorted(
            (card for card in database if card.code.startswith(OPUS_PREFIX)),
            key=lambda card: card.code,
        )
    )


def opus1_pool(database=None) -> list[Card]:
    return list(_opus1_cards(database or load_card_database()))


def starter_decks(database=None) -> dict[str, list[Card]]:
    database = database or load_card_database()
    return {name: deck_cards(load_deck_codes(name), database) for name in STARTER_DECKS}


def random_opus1_deck(
    rng: random.Random,
    database=None,
    exclude: bool = True,
    min_backups: int = 15,
) -> tuple[tuple[str, str], list[Card]]:
    """A 50-card two-element Opus I deck (no Light/Dark), 1-3 copies each.

    Returns ``((element, element), cards)``. ``exclude`` drops
    ``TRAINING_EXCLUDED`` codes (training); audits pass ``exclude=False``.
    """
    pool = opus1_pool(database)
    elements = tuple(rng.sample(ELEMENTS, 2))
    usable = [
        card
        for card in pool
        if set(card.elements) <= set(elements)
        and not (exclude and card.code in TRAINING_EXCLUDED)
    ]
    backups = [card for card in usable if card.card_type == "Backup"]
    others = [card for card in usable if card.card_type != "Backup"]
    copies: dict[str, int] = {}
    deck: list[Card] = []

    def add_from(cards, target):
        while len(deck) < target:
            choices = [c for c in cards if copies.get(c.code, 0) < MAX_COPIES]
            if not choices:
                return
            card = rng.choice(choices)
            copies[card.code] = copies.get(card.code, 0) + 1
            deck.append(card)

    add_from(backups, min_backups)
    add_from(others, DECK_SIZE)
    add_from(usable, DECK_SIZE)
    if len(deck) != DECK_SIZE:
        raise ValueError(f"Could not build a {DECK_SIZE}-card deck for {elements}")
    return elements, deck


# Starter-deck shape for generated mono-element decks: type counts are
# (min, max) ranges taken from the three 2016 starter decks, and the cost
# weights roughly follow their copy counts per cost (index = cost, last = 6+).
MONO_SHAPE = {"Backup": (18, 20), "Summon": (4, 7)}
COST_WEIGHTS = {
    "Forward": (1, 1, 7, 9, 5, 2, 3),
    "Backup": (1, 3, 7, 4, 4, 1, 1),
    "Summon": (1, 3, 3, 2, 1, 1, 1),
}


def random_mono_deck(
    rng: random.Random,
    element: str | None = None,
    database=None,
    exclude: bool = True,
) -> tuple[str, list[Card]]:
    """A 50-card mono-element Opus I deck (no Light/Dark), starter-shaped.

    18-20 Backups, 4-7 Summons, the rest Forwards (Monsters count with
    Forwards); 1-3 copies each; card picks follow ``COST_WEIGHTS`` so the
    curve looks like a starter deck's. Returns ``(element, cards)``.
    """
    pool = opus1_pool(database)
    element = element or rng.choice(ELEMENTS)
    usable = [
        card
        for card in pool
        if tuple(card.elements) == (element,)
        and not (exclude and card.code in TRAINING_EXCLUDED)
    ]
    buckets = {
        "Backup": [c for c in usable if c.card_type == "Backup"],
        "Summon": [c for c in usable if c.card_type == "Summon"],
        "Forward": [c for c in usable if c.card_type not in ("Backup", "Summon")],
    }
    targets = {kind: rng.randint(lo, hi) for kind, (lo, hi) in MONO_SHAPE.items()}
    targets["Forward"] = DECK_SIZE - sum(targets.values())
    copies: dict[str, int] = {}
    deck: list[Card] = []
    for kind, target in targets.items():
        weights = COST_WEIGHTS[kind]
        for _ in range(target):
            choices = [c for c in buckets[kind] if copies.get(c.code, 0) < MAX_COPIES]
            if not choices:
                raise ValueError(f"Not enough {element} {kind} cards for {target}")
            card = rng.choices(
                choices, [weights[min(int(c.cost or 0), 6)] for c in choices]
            )[0]
            copies[card.code] = copies.get(card.code, 0) + 1
            deck.append(card)
    return element, deck
