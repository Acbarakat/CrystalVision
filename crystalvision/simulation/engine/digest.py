"""The text that a state digest hashes (``replay.StateHasher``).

It is ``repr`` of one large tuple with everything there is to know about a game:
``_plain_text`` in ``tests/test_simulation_fast_paths.py`` builds it that way. Here
it is put together from the texts of its parts, because few of them change between
two digests. A different text would make every recorded game unreadable.
"""

from __future__ import annotations

import dataclasses
from enum import Enum
from functools import lru_cache
from operator import attrgetter
from typing import Any

from .cards import Card
from .rules import Game
from .state import GameState, Permanent, PlayerState

#: Exact types that :func:`stable` returns unchanged (nearly every value)
PLAIN = frozenset({type(None), bool, int, float, str})


@lru_cache(maxsize=None)
def field_names(cls: type) -> tuple[str, ...]:
    return tuple([field.name for field in dataclasses.fields(cls)])


def stable(value: Any) -> Any:
    """A repr-stable summary of a value (identities become card codes)."""
    if type(value) in PLAIN:
        return value
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Card):
        return ("card", value.code)
    if isinstance(value, Permanent):
        return ("permanent", value.card.code)
    if isinstance(value, (list, tuple)):
        return tuple([stable(item) for item in value])
    if isinstance(value, (set, frozenset)):
        return tuple(sorted([stable(item) for item in value], key=repr))
    if isinstance(value, dict):
        return tuple(sorted([(repr(key), stable(item)) for key, item in value.items()]))
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        names = field_names(type(value))
        return (
            type(value).__name__,
            tuple([stable(getattr(value, name)) for name in names]),
        )
    return type(value).__name__


class Written:
    """A value whose ``repr`` was worked out before."""

    __slots__ = ("text",)

    def __init__(self, text: str) -> None:
        self.text = text

    def __repr__(self) -> str:
        return self.text


def tuple_text(parts: list) -> str:
    """``repr`` of a tuple whose items have these texts."""
    if len(parts) == 1:
        return f"({parts[0]},)"
    return f"({', '.join(parts)})"


def codes_text(cards: list) -> str:
    texts = []
    for item in cards:
        card: Card = item
        texts.append(repr(card.code))
    return tuple_text(texts)


PERMANENT_FIELDS = tuple([name for name in field_names(Permanent) if name != "card"])
permanent_values = attrgetter(*PERMANENT_FIELDS)
# Fields that hold a list or dict, nearly always empty, and the others.
CONTAINER_FIELDS = tuple(
    [
        field.name
        for field in dataclasses.fields(Permanent)
        if field.default_factory is not dataclasses.MISSING
    ]
)
SCALAR_FIELDS = tuple([n for n in PERMANENT_FIELDS if n not in CONTAINER_FIELDS])
permanent_containers = attrgetter(*CONTAINER_FIELDS)
permanent_scalars = attrgetter(*SCALAR_FIELDS)
WRITTEN_ONCE = PLAIN - {float}  # 0.0 and -0.0 are equal


def permanent_text(permanent: Permanent) -> str:
    """The text of a permanent, which is looked up if it is a common one.

    The types are part of what is looked up, because equal values can be written
    differently (1 and True).
    """
    if not any(permanent_containers(permanent)):
        values = permanent_scalars(permanent)
        types = tuple(map(type, values))
        if WRITTEN_ONCE.issuperset(types):
            return usual_text(permanent.card.code, values, types)
    pairs = [
        (name, stable(value) if value or type(value) in PLAIN else ())
        for name, value in zip(PERMANENT_FIELDS, permanent_values(permanent))
    ]
    return repr((permanent.card.code, tuple(pairs)))


@lru_cache(maxsize=512)  # one text is 1 to 2 KB
def usual_text(code: str, values: tuple, _types: tuple) -> str:
    """Of a permanent whose lists and dicts are all empty."""
    scalars = dict(zip(SCALAR_FIELDS, values))
    return repr(
        (code, tuple([(name, scalars.get(name, ())) for name in PERMANENT_FIELDS]))
    )


def zone_text(zone: list) -> str:
    return tuple_text([permanent_text(permanent) for permanent in zone])


def player_text(player: PlayerState) -> str:
    return tuple_text(
        [
            repr(player.name),
            codes_text(player.deck),
            codes_text(player.hand),
            codes_text(player.break_zone),
            codes_text(player.damage_zone),
            codes_text(player.removed_from_game),
            zone_text(player.forwards),
            zone_text(player.backups),
            zone_text(player.monsters),
        ]
    )


def game_text(game: Game, rng: str, rules: str, players: str | None = None) -> str:
    """Everything a digest covers but the log. ``rng`` and ``rules`` are the texts
    of the random generator's state and of the summary of the rules, ``players`` that
    of the players if it is known (``flat/text.py``)."""
    state: GameState = game.state
    rest = (
        state.turn,
        state.turn_player,
        stable(state.phase),
        stable(state.step),
        stable(state.attacker),
        stable(state.blocker),
        stable(state.party),
        state.response_player,
        stable(state.response_passed),
        tuple(
            [
                (
                    item.kind,
                    item.controller,
                    item.label,
                    stable(item.card),
                    stable(item.source),
                    stable(item.targets),
                    item.special,
                )
                for item in state.stack
            ]
        ),
        stable(state.intent),
        state.hand_discard_pending,
        state.winner,
        state.draw,
        Written(rng),
        tuple(game._mulligans),
        game._started,
        stable(game.delayed_break_watches),
        tuple([(entry[0], entry[1]) for entry in game.end_of_turn_effects]),
        stable(game.rule_process_leavers),
        stable(game.cast_history),
        stable(game.turn_effects),
        Written(rules),
        tuple(
            [
                (
                    item.definition.id,
                    item.controller,
                    stable(item.source),
                    type(item.event).__name__,
                    stable(item.target),
                )
                for item in game.ability_resolver.stack
            ]
        ),
    )
    if players is None:
        players = tuple_text([player_text(player) for player in state.players])
    return f"({players}, {repr(rest)[1:]}"
