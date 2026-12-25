"""Record, save, load and replay a game from its seed and accepted actions.

A game is deterministic given its seed, both decks, its rules and the
sequence of things that were *decided* in it. :class:`GameRecorder` hooks the
engine's own boundaries (``Game.apply``, ``Game.mulligan``, ``Game.start``,
``Game.deal_showdown_damage``), so every front end (the terminal loop, the
pygame UI, the LLM and env harnesses, a future server) feeds the same record.
Per top-level *step* it keeps:

* the accepted action as an object (type, fields, payment, player), never a
  UI click index; payment-expanded options are distinct actions;
* every in-resolution choice the engine asked a selector for while the step
  ran (EX Burst, targets, searches, discards, ``you may``, modes, ...), as an
  index into the options that were offered (or the plain value);
* a digest of the full game state after the step.

:class:`GameRecord` is the versioned JSON file format (``save``/``load``). Its
loader rejects truncated, corrupt, edited or unsupported files with a
:class:`RecordError` that says what is wrong; it never returns a half-read
record. :class:`Replay` re-simulates a record headlessly (no UI, no agents)
from the seed: forward, back (re-simulating from the seed, no snapshots), to
any revision, verifying the recorded state digest at every revision, and can
hand the game over at its head to continue playing (and recording).

A *revision* is the number of recorded steps applied: revision 0 is the dealt
opening hand; the mulligans, the start of the game and each action are one
step each.

Limits: the card database and card scripts must match the ones the record was
made with (a difference shows up as a digest mismatch, reported with the
revision); state changed by hand outside a step is not recorded.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import os
import tempfile
from collections import deque
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from operator import attrgetter
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from .abilities import ActivateAbility, PermanentRef
from .actions import (
    Attack,
    Block,
    DiscardToHandLimit,
    EndTurn,
    PartyAttack,
    Pass,
    Payment,
    PlayCard,
)
from .cards import Card, deck_cards, load_card_database
from .rules import Game, GameRules, IllegalAction
from .state import Permanent

FORMAT = "crystalvision.game-record"
VERSION = 1


class RecordError(ValueError):
    """A recording or save file that cannot be used (the message says why)."""


class ReplayError(RecordError):
    """Re-simulation diverged from the recording."""


# ----------------------------------------------------------------------
# Actions <-> JSON
# ----------------------------------------------------------------------
_ACTION_TYPES = {
    cls.__name__: cls
    for cls in (
        PlayCard,
        Attack,
        PartyAttack,
        Block,
        Pass,
        EndTurn,
        DiscardToHandLimit,
        ActivateAbility,
    )
}
_VALUE_TYPES = {cls.__name__: cls for cls in (Payment, PermanentRef)}


def _encode_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, (tuple, list)):
        return [_encode_value(item) for item in value]
    if dataclasses.is_dataclass(value) and type(value).__name__ in {
        **_ACTION_TYPES,
        **_VALUE_TYPES,
    }:
        return {
            "type": type(value).__name__,
            **{
                field.name: _encode_value(getattr(value, field.name))
                for field in dataclasses.fields(value)
            },
        }
    raise RecordError(f"Cannot record {type(value).__name__} value {value!r}")


def _decode_value(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(_decode_value(item) for item in value)
    if isinstance(value, dict):
        fields = dict(value)
        name = fields.pop("type", None)
        cls = {**_ACTION_TYPES, **_VALUE_TYPES}.get(name)
        if cls is None:
            raise RecordError(f"Unknown action or value type {name!r}")
        known = {field.name for field in dataclasses.fields(cls)}
        if set(fields) - known:
            raise RecordError(
                f"{name} has unknown field(s) {sorted(set(fields) - known)}"
            )
        try:
            return cls(**{key: _decode_value(item) for key, item in fields.items()})
        except TypeError as err:
            raise RecordError(f"Invalid {name}: {err}") from err
    return value


def encode_action(action: Any) -> dict:
    """The JSON form of an accepted action (type, fields, payment)."""
    if type(action).__name__ not in _ACTION_TYPES:
        raise RecordError(f"Cannot record action {action!r}")
    return _encode_value(action)


def decode_action(data: Any) -> Any:
    """Inverse of :func:`encode_action`; raises :class:`RecordError`."""
    if not isinstance(data, dict) or data.get("type") not in _ACTION_TYPES:
        raise RecordError(f"Not an action: {data!r}")
    return _decode_value(data)


# ----------------------------------------------------------------------
# Choices made by selectors
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class _Kind:
    owner: str  # "game" or "resolver" (game.ability_resolver)
    attr: str
    mode: str
    # Position (after the game argument) of the offered options for a pick.
    options: int | None = None


KINDS: dict[str, _Kind] = {
    "target": _Kind("resolver", "target_selector", "pick", 2),
    "multi_target": _Kind("resolver", "multi_target_selector", "picks", 2),
    "ex_burst": _Kind("game", "ex_burst_selector", "bool"),
    "discard": _Kind("game", "discard_selector", "int?"),
    "optional": _Kind("game", "optional_selector", "bool"),
    "element": _Kind("game", "element_selector", "str?"),
    "backup_overflow": _Kind("game", "backup_overflow_selector", "pick", 1),
    "search_choice": _Kind("game", "search_choice_selector", "pick", 2),
    "damage_division": _Kind("game", "damage_division_selector", "ints"),
    "trigger_order": _Kind("game", "trigger_order_selector", "ints?"),
    "mode": _Kind("game", "mode_selector", "int"),
    "job": _Kind("game", "job_selector", "str"),
    "effect_payment": _Kind("game", "effect_payment_selector", "pick", 2),
    "hand": _Kind("game", "hand_selector", "int?"),
}
_MISSING = object()


def _owner(game: Game, kind: _Kind):
    return game.ability_resolver if kind.owner == "resolver" else game


def _current(game: Game, kind: _Kind):
    return getattr(_owner(game, kind), kind.attr, None)


def _index_of(options: Sequence, chosen: Any, kind: str) -> int:
    for index, option in enumerate(options):
        if option is chosen:
            return index
    for index, option in enumerate(options):
        if option == chosen:
            return index
    raise RecordError(f"The {kind} selector returned {chosen!r}, which was not offered")


def _label(value: Any) -> str:
    if isinstance(value, Card):
        return f"{value.code} {value.name}"
    if isinstance(value, Permanent):
        return f"{value.card.code} {value.card.name}"
    if isinstance(value, PermanentRef):
        return f"player {value.player + 1} {value.zone}[{value.index}]"
    return type(value).__name__


def _int(value: Any, kind: str) -> int:
    if isinstance(value, bool) or not hasattr(value, "__index__"):
        raise RecordError(f"The {kind} selector returned {value!r}, not an integer")
    return int(value)


def encode_choice(kind: str, args: tuple, result: Any) -> dict:
    """Record one selector answer (``args``: the call after the game)."""
    spec = KINDS[kind]
    out: dict[str, Any] = {"kind": kind}
    mode = spec.mode
    if mode == "pick":
        options = args[spec.options]
        if result is None:
            out["pick"] = None
        else:
            out["pick"] = _index_of(options, result, kind)
            out["label"] = _label(result)
    elif mode == "picks":
        options = args[spec.options]
        picked = [] if result is None else list(result)
        out["picks"] = [_index_of(options, item, kind) for item in picked]
        out["label"] = ", ".join(_label(item) for item in picked)
    elif mode == "bool":
        out["value"] = bool(result)
    elif mode in ("int", "int?"):
        out["value"] = None if result is None and mode == "int?" else _int(result, kind)
    elif mode in ("str", "str?"):
        if result is None and mode == "str?":
            out["value"] = None
        elif isinstance(result, str):
            out["value"] = result
        else:
            raise RecordError(f"The {kind} selector returned {result!r}, not a name")
    else:  # ints / ints?
        if result is None and mode == "ints?":
            out["value"] = None
        else:
            out["value"] = [_int(item, kind) for item in result]
    return out


def decode_choice(kind: str, args: tuple, record: dict) -> Any:
    """The selector answer a recorded choice stands for."""
    spec = KINDS[kind]
    mode = spec.mode
    try:
        if mode == "pick":
            pick = record["pick"]
            return None if pick is None else args[spec.options][pick]
        if mode == "picks":
            options = args[spec.options]
            return tuple(options[pick] for pick in record["picks"])
        value = record["value"]
    except (KeyError, IndexError, TypeError) as err:
        raise ReplayError(
            f"The recorded {kind} choice does not fit the options now offered ({err!r})"
        ) from err
    if mode in ("ints", "ints?"):
        return None if value is None else tuple(value)
    return value


# ----------------------------------------------------------------------
# State digest
# ----------------------------------------------------------------------
_PLAIN = frozenset({type(None), bool, int, float, str})
"""Exact types that :func:`_stable` returns unchanged (nearly every value)."""


@lru_cache(maxsize=None)
def _field_names(cls: type) -> tuple[str, ...]:
    return tuple(f.name for f in dataclasses.fields(cls))


def _stable(value: Any) -> Any:
    """A repr-stable summary of a value (identities become card codes)."""
    if type(value) in _PLAIN:
        return value
    if isinstance(value, Enum):
        return value.value
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Card):
        return ("card", value.code)
    if isinstance(value, Permanent):
        return ("permanent", value.card.code)
    if isinstance(value, (list, tuple)):
        return tuple(_stable(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return tuple(sorted((_stable(item) for item in value), key=repr))
    if isinstance(value, dict):
        return tuple(
            sorted(((repr(key), _stable(item)) for key, item in value.items()))
        )
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return (
            type(value).__name__,
            tuple(
                [_stable(getattr(value, name)) for name in _field_names(type(value))]
            ),
        )
    return type(value).__name__


_PERMANENT_FIELDS = tuple(name for name in _field_names(Permanent) if name != "card")
_permanent_values = attrgetter(*_PERMANENT_FIELDS)
# Fields that hold a list or dict, nearly always empty, and the others.
_CONTAINER_FIELDS = tuple(
    field.name
    for field in dataclasses.fields(Permanent)
    if field.default_factory is not dataclasses.MISSING
)
_SCALAR_FIELDS = tuple(n for n in _PERMANENT_FIELDS if n not in _CONTAINER_FIELDS)
_permanent_containers = attrgetter(*_CONTAINER_FIELDS)
_permanent_scalars = attrgetter(*_SCALAR_FIELDS)
_WRITTEN_ONCE = _PLAIN - {float}  # 0.0 and -0.0 are equal


def _permanent_summary(permanent: Permanent) -> tuple:
    return (
        permanent.card.code,
        tuple(
            [
                (
                    name,
                    # Nearly every other value is a list or dict with nothing in it.
                    (
                        value
                        if type(value) in _PLAIN
                        else (_stable(value) if value else ())
                    ),
                )
                for name, value in zip(_PERMANENT_FIELDS, _permanent_values(permanent))
            ]
        ),
    )


def _written_permanent(permanent: Permanent) -> Any:
    """:func:`_permanent_summary`, or its text when that is already known.

    Few permanents change between two digests. The types are part of what is
    looked up, because equal values can be written differently (1 and True).
    """
    if any(_permanent_containers(permanent)):
        return _permanent_summary(permanent)
    values = _permanent_scalars(permanent)
    types = tuple(map(type, values))
    if not _WRITTEN_ONCE.issuperset(types):
        return _permanent_summary(permanent)
    return _permanent_text(permanent.card.code, values, types)


@lru_cache(maxsize=512)  # one text is 1 to 2 KB
def _permanent_text(code: str, values: tuple, _types: tuple) -> _Written:
    scalars = dict(zip(_SCALAR_FIELDS, values))
    pairs = tuple([(name, scalars.get(name, ())) for name in _PERMANENT_FIELDS])
    return _Written(repr((code, pairs)))


def _codes(cards: Iterable[Card]) -> tuple[str, ...]:
    return tuple([card.code for card in cards])


def _game_summary(game: Game, rng_state: Any = None) -> tuple:
    """Everything a digest covers but the log. ``rng_state`` stands in for
    the random generator's state (:class:`StateHasher`)."""
    state = game.state
    players = tuple(
        (
            player.name,
            _codes(player.deck),
            _codes(player.hand),
            _codes(player.break_zone),
            _codes(player.damage_zone),
            _codes(player.removed_from_game),
            tuple([_written_permanent(p) for p in player.forwards]),
            tuple([_written_permanent(p) for p in player.backups]),
            tuple([_written_permanent(p) for p in player.monsters]),
        )
        for player in state.players
    )
    resolver = game.ability_resolver
    return (
        players,
        state.turn,
        state.turn_player,
        _stable(state.phase),
        _stable(state.step),
        _stable(state.attacker),
        _stable(state.blocker),
        _stable(state.party),
        state.response_player,
        _stable(state.response_passed),
        tuple(
            (
                item.kind,
                item.controller,
                item.label,
                _stable(item.card),
                _stable(item.source),
                _stable(item.targets),
                item.special,
            )
            for item in state.stack
        ),
        _stable(state.intent),
        state.hand_discard_pending,
        state.winner,
        state.draw,
        # (version, 625 integers, None): already as stable as it gets.
        game.rng.getstate() if rng_state is None else rng_state,
        tuple(game._mulligans),
        game._started,
        _stable(game.delayed_break_watches),
        tuple(
            (turn, controller) for turn, controller, *_rest in game.end_of_turn_effects
        ),
        _stable(game.rule_process_leavers),
        _stable(game.cast_history),
        _stable(game.turn_effects),
        _stable(game.rules),
        tuple(
            (
                item.definition.id,
                item.controller,
                _stable(item.source),
                type(item.event).__name__,
                _stable(item.target),
            )
            for item in resolver.stack
        ),
    )


class _Written:
    """A value whose ``repr`` was worked out before."""

    __slots__ = ("text",)

    def __init__(self, text: str) -> None:
        self.text = text

    def __repr__(self) -> str:
        return self.text


class StateHasher:
    """State digests for one game that only ever grows its log.

    The log is hashed incrementally (each digest covers every log line so
    far), so digesting every revision of a long game stays cheap. So does
    the random generator's state, by far the longest value of the summary:
    it is written out again only after the game drew from it.
    """

    def __init__(self) -> None:
        self._log = hashlib.sha256()
        self._seen = 0
        self._rng_state: tuple | None = None
        self._rng_text = _Written("")

    def digest(self, game: Game) -> str:
        log = game.state.log
        if len(log) < self._seen:
            raise RecordError("The game log shrank; it can only grow")
        for line in log[self._seen :]:
            self._log.update(line.encode("utf-8"))
            self._log.update(b"\n")
        self._seen = len(log)
        rng_state = game.rng.getstate()
        if rng_state != self._rng_state:
            self._rng_state = rng_state
            self._rng_text = _Written(repr(rng_state))
        summary = _game_summary(game, self._rng_text)
        whole = hashlib.sha256(repr(summary).encode("utf-8"))
        whole.update(self._log.digest())
        return whole.hexdigest()


def state_digest(game: Game) -> str:
    """A hash of the whole game state, its RNG and its log."""
    return StateHasher().digest(game)


# ----------------------------------------------------------------------
# The record (file format)
# ----------------------------------------------------------------------
_STEP_TYPES = ("mulligan", "showdown", "start", "action")


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _checksum(game: dict, steps: list, initial_digest: str) -> str:
    return hashlib.sha256(
        _canonical({"game": game, "steps": steps, "initial": initial_digest})
    ).hexdigest()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RecordError(message)


def _is_digest(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(c in "0123456789abcdef" for c in value)
    )


@dataclass
class GameRecord:
    """Everything needed to rebuild a game and step through it.

    ``game`` holds seed, player names, deck codes, first player, rules and the
    selector configuration; ``steps`` the accepted steps (see module doc);
    ``meta`` free-form information (deck names, creation time) that is not
    part of the checksum.
    """

    game: dict
    steps: list[dict]
    initial_digest: str
    meta: dict

    @property
    def revisions(self) -> int:
        return len(self.steps)

    def prefix(self, revision: int) -> GameRecord:
        """The record cut after ``revision`` steps (a save at that point)."""
        _require(
            0 <= revision <= len(self.steps),
            f"Revision {revision} is outside 0..{len(self.steps)}",
        )
        return GameRecord(
            copy.deepcopy(self.game),
            copy.deepcopy(self.steps[:revision]),
            self.initial_digest,
            copy.deepcopy(self.meta),
        )

    # -- serialisation ---------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "format": FORMAT,
            "version": VERSION,
            "meta": self.meta,
            "game": self.game,
            "initial_digest": self.initial_digest,
            "steps": self.steps,
            "final": {
                "revisions": len(self.steps),
                "digest": (
                    self.steps[-1]["digest"] if self.steps else self.initial_digest
                ),
            },
            "checksum": _checksum(self.game, self.steps, self.initial_digest),
        }

    def dumps(self) -> str:
        """JSON text, one step per line."""
        data = self.to_dict()
        steps = data.pop("steps")
        head = json.dumps(data, indent=1)[:-2]  # drop the closing "\n}"
        lines = ",\n".join("  " + json.dumps(step) for step in steps)
        return f'{head},\n "steps": [\n{lines}\n ]\n}}\n'

    def save(self, path: str | os.PathLike) -> None:
        """Write the record atomically (a crash never leaves half a file)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        handle, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as out:
                out.write(self.dumps())
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    @classmethod
    def loads(cls, text: str, source: str = "record") -> GameRecord:
        try:
            data = json.loads(text)
        except json.JSONDecodeError as err:
            raise RecordError(
                f"{source} is not valid JSON ({err}); the file is corrupt or truncated"
            ) from err
        try:
            return cls.from_dict(data)
        except RecordError as err:
            raise RecordError(f"{source}: {err}") from err

    @classmethod
    def load(cls, path: str | os.PathLike) -> GameRecord:
        path = Path(path)
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            raise RecordError(f"{path} does not exist") from None
        except (OSError, UnicodeDecodeError) as err:
            raise RecordError(f"{path} cannot be read: {err}") from err
        return cls.loads(text, str(path))

    @classmethod
    def from_dict(cls, data: Any) -> GameRecord:
        """Validate ``data`` fully; raises :class:`RecordError` on any defect."""
        _require(isinstance(data, dict), "the top level is not a JSON object")
        _require(
            data.get("format") == FORMAT,
            f"not a CrystalVision game record (format {data.get('format')!r})",
        )
        version = data.get("version")
        _require(
            isinstance(version, int) and not isinstance(version, bool),
            "missing format version",
        )
        _require(
            version <= VERSION,
            f"record version {version} is newer than this program supports "
            f"({VERSION}); upgrade CrystalVision",
        )
        _require(version >= 1, f"unsupported record version {version}")
        for key in ("game", "steps", "initial_digest", "final", "checksum"):
            _require(key in data, f"missing {key!r} (the file is truncated)")
        game, steps = data["game"], data["steps"]
        _require(isinstance(game, dict), "'game' is not an object")
        _require(isinstance(steps, list), "'steps' is not a list")
        _require(_is_digest(data["initial_digest"]), "bad initial digest")
        meta = data.get("meta", {})
        _require(isinstance(meta, dict), "'meta' is not an object")
        final = data["final"]
        _require(isinstance(final, dict), "'final' is not an object")
        _require(
            final.get("revisions") == len(steps),
            f"the file holds {len(steps)} steps but was saved with "
            f"{final.get('revisions')!r} (truncated or edited)",
        )
        _require(
            data["checksum"] == _checksum(game, steps, data["initial_digest"]),
            "checksum mismatch (the file was edited or is corrupt)",
        )
        cls._validate_game(game)
        for number, step in enumerate(steps):
            cls._validate_step(number, step)
        last = steps[-1]["digest"] if steps else data["initial_digest"]
        _require(final.get("digest") == last, "final digest does not match the steps")
        _require(
            [seg["from"] for seg in game["selector_sets"]]
            == sorted({seg["from"] for seg in game["selector_sets"]})
            and all(seg["from"] <= len(steps) for seg in game["selector_sets"]),
            "selector configuration is out of order",
        )
        return cls(game, steps, data["initial_digest"], meta)

    @staticmethod
    def _validate_game(game: dict) -> None:
        for key in (
            "seed",
            "names",
            "decks",
            "first_player",
            "rules",
            "auto_started",
            "selector_sets",
        ):
            _require(key in game, f"game.{key} is missing")
        seed = game["seed"]
        _require(
            isinstance(seed, int) and not isinstance(seed, bool),
            "game.seed must be an integer",
        )
        names, decks = game["names"], game["decks"]
        _require(
            isinstance(names, list)
            and len(names) == 2
            and all(isinstance(name, str) for name in names),
            "game.names must be two names",
        )
        _require(
            isinstance(decks, list)
            and len(decks) == 2
            and all(
                isinstance(deck, list)
                and deck
                and all(isinstance(code, str) for code in deck)
                for deck in decks
            ),
            "game.decks must be two non-empty lists of card codes",
        )
        _require(game["first_player"] in (0, 1), "game.first_player must be 0 or 1")
        _require(isinstance(game["auto_started"], bool), "bad game.auto_started")
        rules = game["rules"]
        names_ = {f.name for f in dataclasses.fields(GameRules)}
        _require(
            isinstance(rules, dict) and set(rules) == names_,
            "game.rules does not match this version's rules",
        )
        sets = game["selector_sets"]
        _require(
            isinstance(sets, list)
            and sets
            and all(
                isinstance(seg, dict)
                and isinstance(seg.get("from"), int)
                and isinstance(seg.get("kinds"), list)
                and all(kind in KINDS for kind in seg["kinds"])
                for seg in sets
            ),
            "game.selector_sets is malformed",
        )

    @staticmethod
    def _validate_step(number: int, step: Any) -> None:
        where = f"step {number}"
        _require(isinstance(step, dict), f"{where} is not an object")
        kind = step.get("type")
        _require(kind in _STEP_TYPES, f"{where} has unknown type {kind!r}")
        _require(_is_digest(step.get("digest")), f"{where} has a bad digest")
        choices = step.get("choices", [])
        _require(isinstance(choices, list), f"{where}: choices is not a list")
        for choice in choices:
            _require(
                isinstance(choice, dict) and choice.get("kind") in KINDS,
                f"{where}: unknown choice {choice!r}",
            )
            _require(
                sum(key in choice for key in ("pick", "picks", "value")) == 1,
                f"{where}: malformed choice {choice!r}",
            )
        if kind in ("mulligan", "action"):
            _require(step.get("player") in (0, 1), f"{where}: bad player")
        if kind == "action":
            try:
                decode_action(step.get("action"))
            except RecordError as err:
                raise RecordError(f"{where}: {err}") from err


# ----------------------------------------------------------------------
# Recorder
# ----------------------------------------------------------------------
class GameRecorder:
    """Records a live game; see the module docstring.

    Attach it **after** every front end (UI, agents) has installed its
    selectors: it wraps the selectors present at that moment. Selectors
    installed or replaced later would escape the recording, so the recorder
    checks on every step and raises :class:`RecordError` instead of silently
    recording a game it cannot reproduce.
    """

    def __init__(self, game: Game) -> None:
        self.game = game
        self.steps: list[dict] = []
        self.game_header: dict = {}
        self.meta: dict = {}
        self.initial_digest = ""
        self.hasher = StateHasher()
        self.failed: BaseException | None = None
        self._open: dict | None = None
        self._asking = False
        self._wrapped: dict[str, tuple[Callable, Callable]] = {}
        self._empty: list[str] = []

    # Clones of a recorded game (search) share, never copy, the recorder; the
    # recorder ignores any game but its own.
    def __deepcopy__(self, memo):
        return self

    def __copy__(self):
        return self

    @classmethod
    def attach(
        cls,
        game: Game,
        *,
        meta: dict | None = None,
        record: GameRecord | None = None,
    ) -> GameRecorder:
        """Start recording ``game`` (or continue ``record`` at its head).

        Without ``record`` the game must not have had an action applied yet.
        With one, the game must be at the record's last revision (e.g. from
        :meth:`Replay.resume`); the record's steps are kept and extended.
        """
        _require(game.recorder is None, "the game already has a recorder")
        _require(
            isinstance(game.seed, int),
            "the game has no integer seed, so it could not be replayed",
        )
        recorder = cls(game)
        recorder._wrap_selectors()
        kinds = sorted(recorder._wrapped)
        if record is None:
            header = {
                "seed": game.seed,
                "names": list(game.names),
                "decks": [list(deck) for deck in game.deck_codes],
                "first_player": game.first_player,
                "rules": dataclasses.asdict(game.initial_rules),
                "auto_started": game.started,
                "selector_sets": [{"from": 0, "kinds": kinds}],
            }
            recorder.game_header = header
            recorder.meta = dict(meta or {})
            recorder.initial_digest = recorder.hasher.digest(game)
        else:
            recorder.game_header = copy.deepcopy(record.game)
            recorder.steps = copy.deepcopy(record.steps)
            recorder.meta = {**record.meta, **(meta or {})}
            recorder.initial_digest = record.initial_digest
            head = recorder.hasher.digest(game)
            expected = (
                record.steps[-1]["digest"] if record.steps else record.initial_digest
            )
            if head != expected:
                recorder.detach()
                raise RecordError(
                    "the game is not at the end of the record "
                    f"(revision {len(record.steps)}); resume it with Replay.resume()"
                )
            sets = recorder.game_header["selector_sets"]
            if sets[-1]["kinds"] != kinds:
                sets.append({"from": len(recorder.steps), "kinds": kinds})
        game.recorder = recorder
        return recorder

    # -- selectors -----------------------------------------------------------
    def _wrap_selectors(self) -> None:
        for name, spec in KINDS.items():
            inner = _current(self.game, spec)
            if inner is None:
                continue
            wrapper = self._make_wrapper(name, inner)
            setattr(_owner(self.game, spec), spec.attr, wrapper)
            self._wrapped[name] = (inner, wrapper)

    def _make_wrapper(self, name: str, inner: Callable) -> Callable:
        def recorded(game, *args):
            if self._asking or game is not self.game or self._open is None:
                return inner(game, *args)
            # Only the outermost answer is recorded: a multi-target chooser may
            # ask the single-target selector itself, and replay answers the
            # outer question without running its internals.
            self._asking = True
            try:
                result = inner(game, *args)
            finally:
                self._asking = False
            self._open["choices"].append(encode_choice(name, args, result))
            return result

        return recorded

    def _check_selectors(self) -> None:
        for name, spec in KINDS.items():
            now = _current(self.game, spec)
            if name in self._wrapped:
                ok = now is self._wrapped[name][1]
            else:
                ok = now is None
            if not ok:
                raise RecordError(
                    f"the {name} selector was replaced after the recorder was "
                    "attached; attach the recorder after the UI and agents "
                    "have installed their selectors"
                )

    def detach(self) -> None:
        """Stop recording and restore the original selectors."""
        for name, (inner, wrapper) in self._wrapped.items():
            spec = KINDS[name]
            owner = _owner(self.game, spec)
            if getattr(owner, spec.attr, None) is wrapper:
                setattr(owner, spec.attr, inner)
        self._wrapped.clear()
        if self.game.recorder is self:
            self.game.recorder = None

    # -- steps ---------------------------------------------------------------
    def step(self, kind: str, **data: Any):
        return _Step(self, kind, data)

    def _begin(self, kind: str, data: dict) -> bool:
        if self._open is not None or self.failed is not None:
            return False  # nested (part of the open step) or recording stopped
        self._check_selectors()
        step: dict[str, Any] = {"type": kind}
        if "player" in data:
            step["player"] = data["player"]
        if "action" in data:
            step["action"] = encode_action(data["action"])
        step["choices"] = []
        self._open = step
        self._log_before = len(self.game.state.log)
        return True

    def _commit(self) -> None:
        step, self._open = self._open, None
        step["digest"] = self.hasher.digest(self.game)
        self.steps.append(step)

    def _abort(self, error: BaseException) -> None:
        self._open = None
        # A rejected action leaves the game untouched; anything else may have
        # changed it half way, so this record stops at the last good step.
        if not isinstance(error, IllegalAction) or (
            len(self.game.state.log) != self._log_before
        ):
            self.failed = error

    # -- output --------------------------------------------------------------
    def record(self) -> GameRecord:
        """A snapshot of the record so far (valid at any revision)."""
        return GameRecord(
            copy.deepcopy(self.game_header),
            copy.deepcopy(self.steps),
            self.initial_digest,
            dict(self.meta),
        )

    def save(self, path: str | os.PathLike) -> GameRecord:
        record = self.record()
        record.save(path)
        return record


class _Step:
    """Context manager around one top-level step (see ``Game._recorded``)."""

    def __init__(self, recorder: GameRecorder, kind: str, data: dict) -> None:
        self.recorder = recorder
        self.kind = kind
        self.data = data
        self.owner = False

    def __enter__(self) -> None:
        self.owner = self.recorder._begin(self.kind, self.data)

    def __exit__(self, exc_type, exc, tb) -> None:
        if not self.owner:
            return
        if exc is None:
            self.recorder._commit()
        else:
            self.recorder._abort(exc)


# ----------------------------------------------------------------------
# Replay
# ----------------------------------------------------------------------
class _Feed:
    """What the replay's selectors read: the choices of the step being applied.

    Selectors hold this small object, never the :class:`Replay`: the engine
    keeps references to the selectors present when an effect declared its
    targets (inside stack objects), and a clone of the game must not drag the
    whole record along. Clones share the feed.
    """

    def __init__(self, game: Game) -> None:
        self.game = game
        self.queue: deque | None = None
        self.number = 0  # the revision being applied (1-based), for messages
        # After ``Replay.resume`` the live selectors take over: a replay
        # selector still referenced from the game state forwards to them.
        self.detached = False

    def __deepcopy__(self, memo):
        return self

    def __copy__(self):
        return self


class Replay:
    """Headless re-simulation of a :class:`GameRecord`.

    Needs no UI and no agents: the recorded actions and choices drive a fresh
    game built from the seed and decks. ``verify`` (default) compares the
    state digest with the recording at every revision and raises
    :class:`ReplayError` naming the first revision that differs.
    """

    def __init__(
        self,
        record: GameRecord,
        *,
        database=None,
        verify: bool = True,
    ) -> None:
        self.record = record
        self.verify = verify
        self._database = database
        self.game: Game
        self.revision = 0
        self._installed: dict[str, tuple[Any, str, Any]] = {}
        self._feed: _Feed | None = None
        self._rebuild()

    # -- building ------------------------------------------------------------
    def _rebuild(self) -> None:
        self._uninstall()
        header = self.record.game
        if self._database is None:
            self._database = load_card_database()
        try:
            decks = [deck_cards(codes, self._database) for codes in header["decks"]]
        except KeyError as err:
            raise ReplayError(
                f"the card database has no card {err}; the record needs the card "
                "data it was made with"
            ) from err
        self.game = Game(
            decks,
            names=tuple(header["names"]),
            seed=header["seed"],
            rules=GameRules(**header["rules"]),
            first_player=header["first_player"],
            auto_start=header["auto_started"],
        )
        self.revision = 0
        self.hasher = StateHasher()
        self._segment = None
        self._feed = _Feed(self.game)
        self._check(self.record.initial_digest, "the initial state")

    def _check(self, expected: str, where: str) -> None:
        digest = self.hasher.digest(self.game)
        if self.verify and digest != expected:
            raise ReplayError(
                f"re-simulation diverged at {where}: the state differs from the "
                "recording (different card data or engine version, or the file "
                "was altered)"
            )

    @property
    def revisions(self) -> int:
        return len(self.record.steps)

    @property
    def at_end(self) -> bool:
        return self.revision >= self.revisions

    # -- selectors -----------------------------------------------------------
    def _kinds_at(self, revision: int) -> list[str]:
        kinds: list[str] = []
        for segment in self.record.game["selector_sets"]:
            if segment["from"] <= revision:
                kinds = segment["kinds"]
        return kinds

    def _install(self, kinds: Iterable[str]) -> None:
        self._uninstall()
        for name in kinds:
            spec = KINDS[name]
            owner = _owner(self.game, spec)
            self._installed[name] = (
                owner,
                spec.attr,
                getattr(owner, spec.attr, _MISSING),
            )
            setattr(owner, spec.attr, self._make_selector(name))

    def _uninstall(self) -> None:
        for owner, attr, original in self._installed.values():
            if original is _MISSING:
                if attr in vars(owner):
                    delattr(owner, attr)
            else:
                setattr(owner, attr, original)
        self._installed = {}

    def _make_selector(self, name: str) -> Callable:
        feed = self._feed
        spec = KINDS[name]

        def replayed(game, *args):
            if feed.detached:
                live = _current(feed.game, spec)
                if live is None or getattr(live, "_replay_feed", None) is feed:
                    raise ReplayError(
                        f"the engine asked for a {name} choice after the replay "
                        "ended and no live selector is installed"
                    )
                return live(game, *args)
            queue = feed.queue
            if queue is None:
                raise ReplayError(
                    f"the engine asked for a {name} choice outside a recorded step"
                )
            if not queue:
                raise ReplayError(
                    f"revision {feed.number}: the engine asked for a {name} "
                    "choice that the recording does not contain"
                )
            choice = queue.popleft()
            if choice["kind"] != name:
                raise ReplayError(
                    f"revision {feed.number}: the engine asked for a {name} "
                    f"choice but the recording has a {choice['kind']} choice"
                )
            return decode_choice(name, args, choice)

        replayed._replay_feed = feed
        return replayed

    # -- stepping ------------------------------------------------------------
    def forward(self) -> None:
        """Apply the next recorded step."""
        if self.at_end:
            raise RecordError("already at the end of the record")
        step = self.record.steps[self.revision]
        number = self.revision + 1
        kinds = self._kinds_at(self.revision)
        if kinds != self._segment:
            self._install(kinds)
            self._segment = list(kinds)
        feed = self._feed
        feed.queue = deque(step["choices"])
        feed.number = number
        try:
            match step["type"]:
                case "mulligan":
                    self.game.mulligan(step["player"])
                case "showdown":
                    self.game.deal_showdown_damage()
                case "start":
                    self.game.start()
                case "action":
                    self.game.apply(
                        decode_action(step["action"]), player_index=step["player"]
                    )
            if feed.queue:
                raise ReplayError(
                    f"revision {number}: the recording holds {len(feed.queue)} "
                    "choice(s) the engine never asked for"
                )
        except ReplayError:
            raise
        except Exception as err:  # noqa: BLE001 - report which revision broke
            raise ReplayError(
                f"revision {number} ({step['type']}) failed in the engine: {err!r}"
            ) from err
        finally:
            feed.queue = None
        self.revision += 1
        self._check(step["digest"], f"revision {number}")

    def goto(self, revision: int) -> Game:
        """Re-simulate to ``revision`` (going back restarts from the seed)."""
        if not 0 <= revision <= self.revisions:
            raise RecordError(f"Revision {revision} is outside 0..{self.revisions}")
        if revision < self.revision:
            self._rebuild()
        while self.revision < revision:
            self.forward()
        return self.game

    def back(self) -> Game:
        """One revision back, by re-simulating from the seed."""
        if self.revision == 0:
            raise RecordError("already at the start of the record")
        return self.goto(self.revision - 1)

    def run(self) -> Game:
        """Re-simulate to the end of the record."""
        return self.goto(self.revisions)

    def resume(self, revision: int | None = None) -> Game:
        """The game at ``revision`` (default: the end), ready to play on.

        The replay's own selectors are removed, so the caller installs the
        live ones (UI, agents) and then attaches a recorder with
        ``GameRecorder.attach(game, record=...)`` where ``record`` is
        ``replay.record`` for the end or ``replay.record.prefix(revision)``.
        """
        self.goto(self.revisions if revision is None else revision)
        self._uninstall()
        self._segment = None
        self._feed.detached = True
        return self.game


def replay_record(record: GameRecord, **kwargs) -> Game:
    """Re-simulate ``record`` headlessly to its end and return the game."""
    return Replay(record, **kwargs).run()


# ----------------------------------------------------------------------
# Human-readable export
# ----------------------------------------------------------------------
def export_log(
    record: GameRecord,
    *,
    reveal_mode: str = "forget",
    revision: int | None = None,
    database=None,
) -> str:
    """The game's log as text, for review and sharing.

    The record is re-simulated (headless) so the log is exactly the game's
    own. ``reveal_mode`` ("forget" by default, "persist" or "all") follows
    the board's visibility rules (issue #19): the shared default redacts log
    wording that depends on hidden information and prints no action detail;
    "all" is the unredacted debug view with every recorded action.
    """
    try:
        from ..render import visible_log_entries
    except ImportError as err:
        if reveal_mode != "all":
            raise RecordError(
                "the visibility filter needs pygame (the simulation group); "
                "use reveal_mode='all' for the unfiltered log"
            ) from err
        visible_log_entries = None

    replay = Replay(record, database=database)
    names = record.game["names"]
    target = record.revisions if revision is None else revision
    lines = [
        f"{names[0]} vs {names[1]}",
        f"Seed: {record.game['seed']}",
        f"Revisions: {target} of {record.revisions}",
        "",
    ]
    seen = 0

    def new_lines() -> list[str]:
        nonlocal seen
        log = replay.game.state.log
        fresh = list(log[seen:])
        seen = len(log)
        if visible_log_entries is None:
            return fresh
        return visible_log_entries(fresh, reveal_mode=reveal_mode)

    lines.extend(new_lines())
    for number in range(target):
        step = record.steps[number]
        replay.forward()
        lines.append(f"-- revision {number + 1}: {_describe(step, names, reveal_mode)}")
        lines.extend(f"  {line}" for line in new_lines())
    return "\n".join(lines) + "\n"


def _describe(step: dict, names: list[str], reveal_mode: str) -> str:
    kind = step["type"]
    who = names[step["player"]] if "player" in step else ""
    if kind == "action":
        action = decode_action(step["action"])
        detail = repr(action) if reveal_mode == "all" else type(action).__name__
        return f"{who}: {detail}"
    return f"{who} {kind}".strip() if who else kind
