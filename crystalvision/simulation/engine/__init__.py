"""Basic FFTCG rules engine."""

from . import compiled

compiled.install()  # before any engine module is imported

from .cards import Card, CardDatabase, load_card_database  # noqa: E402
from .rules import Game, GameRules  # noqa: E402

__all__ = ["Card", "CardDatabase", "Game", "GameRules", "load_card_database"]
