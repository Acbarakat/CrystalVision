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
#: Those that it makes tuples of
CONTAINERS = frozenset({list, tuple, set, frozenset, dict})


@lru_cache(maxsize=None)
def field_names(cls: type) -> tuple[str, ...]:
    return tuple([field.name for field in dataclasses.fields(cls)])


def stable(value: Any) -> Any:
    """A repr-stable summary of a value (identities become card codes)."""
    if type(value) in PLAIN:
        return value
    if isinstance(value, Enum):
        return value._value_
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


def text_of(value: Any) -> str:
    """``repr(stable(value))``."""
    if value is None or type(value) in PLAIN:
        return repr(value)
    if type(value) in CONTAINERS and not value:
        return "()"
    return repr(stable(value))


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
#: What the text of a permanent has before each value
BEFORE_VALUES = tuple(
    [f"{'), (' if i else '('}{name!r}, " for i, name in enumerate(PERMANENT_FIELDS)]
)


def permanent_text(permanent: Permanent) -> str:
    """``repr`` of the code of its card and of a pair for each other field."""
    texts = ["(", repr(permanent.card.code), ", ("]
    for before, value in zip(BEFORE_VALUES, permanent_values(permanent)):
        texts.append(before)
        if value or type(value) in PLAIN:
            texts.append(text_of(value))
        else:
            texts.append("()")
    texts.append(")))")
    return "".join(texts)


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
    if players is None:
        players = tuple_text([player_text(player) for player in state.players])
    stack = [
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
    triggers = [
        (
            item.definition.id,
            item.controller,
            stable(item.source),
            type(item.event).__name__,
            stable(item.target),
        )
        for item in game.ability_resolver.stack
    ]
    texts = [
        players,
        repr(state.turn),
        repr(state.turn_player),
        text_of(state.phase),
        text_of(state.step),
        text_of(state.attacker),
        text_of(state.blocker),
        text_of(state.party),
        repr(state.response_player),
        text_of(state.response_passed),
        repr(tuple(stack)),
        text_of(state.intent),
        repr(state.hand_discard_pending),
        repr(state.winner),
        repr(state.draw),
        rng,
        repr(tuple(game._mulligans)),
        repr(game._started),
        text_of(game.delayed_break_watches),
        repr(tuple([(entry[0], entry[1]) for entry in game.end_of_turn_effects])),
        text_of(game.rule_process_leavers),
        text_of(game.cast_history),
        text_of(game.turn_effects),
        rules,
        repr(tuple(triggers)),
    ]
    return tuple_text(texts)
