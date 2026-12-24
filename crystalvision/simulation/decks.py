"""Deck loading helpers for the FFTCG simulation."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd

DECKS_DIR = Path(__file__).resolve().parent / "decks"
DECK_SIZE = 50


def _check_size(deck_name: str, card_count: int) -> None:
    if card_count != DECK_SIZE:
        raise ValueError(f"Expected {DECK_SIZE} cards but {deck_name} has {card_count}")


def load_deck_codes(deck_name: str, decks_dir: Path = DECKS_DIR) -> list[str]:
    """The card codes of a deck CSV, one per card, in file order.

    The same codes as ``load_deck(deck_name)["code"]``, without pandas: with
    pyarrow it takes about 60 MB in every process that only plays games.
    """
    codes: list[str] = []
    with open(Path(decks_dir) / f"{deck_name}.csv", newline="", encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            codes.extend([row["code"]] * int(row["amount"]))
    _check_size(deck_name, len(codes))
    return codes


def load_deck(deck_name: str, decks_dir: Path = DECKS_DIR) -> pd.DataFrame:
    """Load a deck CSV and expand it to one row per card.

    Args:
        deck_name (str): Deck file stem, e.g. ``2016_FFVII``.
        decks_dir (Path): Directory containing the deck CSV files.

    Returns:
        DataFrame with one row per card and the deck name in ``attrs``.
    """
    import pandas as pd

    file_path = Path(decks_dir) / f"{deck_name}.csv"
    df = pd.read_csv(file_path)
    _check_size(deck_name, df["amount"].sum())

    df = (
        df.reindex(df.index.repeat(df["amount"]))
        .drop("amount", axis=1)
        .reset_index(drop=True)
    )
    df.attrs["name"] = deck_name
    return df
