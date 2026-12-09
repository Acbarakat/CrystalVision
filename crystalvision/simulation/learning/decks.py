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

from ..decks import load_deck
from ..engine.cards import Card, deck_cards, load_card_database

OPUS_PREFIX = "1-"
STARTER_DECKS = ("2016_FFVII", "2016_FFX", "2016_FFXIII")
TRAINING_EXCLUDED: dict[str, str] = {}
DECK_SIZE = 50
MAX_COPIES = 3
ELEMENTS = ("Fire", "Ice", "Wind", "Earth", "Lightning", "Water")


def opus1_pool(database=None) -> list[Card]:
    database = database or load_card_database()
    return sorted(
        (card for card in database if card.code.startswith(OPUS_PREFIX)),
        key=lambda card: card.code,
    )


def starter_decks(database=None) -> dict[str, list[Card]]:
    database = database or load_card_database()
    return {
        name: deck_cards(load_deck(name)["code"].tolist(), database)
        for name in STARTER_DECKS
    }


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
