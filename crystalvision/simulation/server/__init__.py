"""Many games at once (#128): :class:`GameRegistry` keeps those of one process, and
:class:`GameServer` spreads them over several."""

from .registry import (
    GameRegistry,
    GameServerError,
    GameStatus,
    IllegalChoice,
    NotYourTurn,
    ServerFull,
    StaleRevision,
    UnknownGame,
)
from .shards import GameServer, ShardDied

__all__ = [
    "GameRegistry",
    "GameServer",
    "GameServerError",
    "GameStatus",
    "IllegalChoice",
    "NotYourTurn",
    "ServerFull",
    "ShardDied",
    "StaleRevision",
    "UnknownGame",
]
