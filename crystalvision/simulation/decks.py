"""Deck loading helpers for the FFTCG simulation."""

from pathlib import Path

import pandas as pd

DECKS_DIR = Path(__file__).resolve().parent / "decks"


def load_deck(deck_name: str, decks_dir: Path = DECKS_DIR) -> pd.DataFrame:
    """Load a deck CSV and expand it to one row per card.

    Args:
        deck_name (str): Deck file stem, e.g. ``2016_FFVII``.
        decks_dir (Path): Directory containing the deck CSV files.

    Returns:
        DataFrame with one row per card and the deck name in ``attrs``.
    """
    file_path = Path(decks_dir) / f"{deck_name}.csv"
    df = pd.read_csv(file_path)

    if (card_count := df["amount"].sum()) != 50:
        raise ValueError(f"Expected 50 cards but {deck_name} has {card_count}")

    df = (
        df.reindex(df.index.repeat(df["amount"]))
        .drop("amount", axis=1)
        .reset_index(drop=True)
    )
    df.attrs["name"] = deck_name
    return df
