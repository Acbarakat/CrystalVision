"""RLCard environment for 1v1 FFTCG, played by the engine in ``simulation.engine``.

Importing this module registers the env with RLCard::

    import rlcard
    import crystalvision.simulation.envs.rlcard  # registers "fftcg"

    env = rlcard.make("fftcg", {"seed": 1, "game_decks": ["2016_FFVII", "2016_FFX"]})
    state, player = env.reset()

There is no second rules engine here: :class:`FFTCGGame` gives
:class:`~.pettingzoo.FFTCGAECEnv` (base-action mode) the interface RLCard
expects of a game, and :class:`FFTCGRLCardEnv` adds the numeric observation.

**Config** (``rlcard.make`` keys besides ``seed`` and ``allow_step_back``):
see :data:`DEFAULT_GAME_CONFIG`.

**Actions.** ``num_actions`` ids with a fixed meaning (:data:`ACTION_BLOCKS`,
:func:`describe_action_id`): an id names a hand, field or ability *slot*, not
a position in the current legal list. ``state["legal_actions"]`` maps the
legal ids to ``None`` in the same order as ``state["raw_legal_actions"]`` (the
action objects). An id that is not legal now raises ``ValueError``.

Paying costs and choosing while an effect resolves (targets, EX Burst, "you
may", effect discards) are not actions: the per-seat policy in
``game_sub_decisions`` makes them (``pettingzoo.SeededSelectors``).

**Observations** hold only what the observing seat may know. ``obs`` is a
fixed-size ``float32`` vector (:func:`flatten_encoding`, or
``info_set_observation``); ``raw_obs`` is a readable view (:func:`seat_view`)
that also carries the unflattened encoding. A seat that is not deciding gets
no legal actions, because they would reveal the other seat's hand.
"""

from __future__ import annotations

import operator
import re
from collections import OrderedDict
from types import SimpleNamespace

import numpy as np
from rlcard.envs import Env
from rlcard.envs.registration import register, registry

from ..decks import DECK_SIZE, load_deck_codes
from ..engine.abilities import ActivateAbility
from ..engine.actions import Attack, Block, EndTurn, Pass, PlayCard
from ..engine.cards import Card, deck_cards
from ..engine.clone import clone, discard
from ..engine.rules import Game
from ..engine.state import GRANTED_PREFIX
from ..learning import encoder as enc
from .pettingzoo import (
    INFO_SET_SIZE,
    PLAYERS,
    DiscardOne,
    FFTCGAECEnv,
    PartyAdd,
    PartyDeclare,
    PartyStart,
    SeededSelectors,
    info_set_observation,
    opponent_hand_known,
    reveal_modes,
)

ENV_ID = "fftcg"
NUM_PLAYERS = len(PLAYERS)

DEFAULT_GAME_CONFIG = {
    "game_num_players": NUM_PLAYERS,
    # Required: one deck per seat, each a deck name in ``simulation/decks``,
    # a list of card codes or a list of ``Card``.
    "game_decks": None,
    # Seat that takes the first turn: 0, 1 or "random" (drawn on every reset).
    "game_first_player": "random",
    # Who picks targets, EX Bursts, "you may" and payments: a key of
    # ``pettingzoo.SUB_DECISION_SPECS`` or a ``{seat: key}`` mapping.
    "game_sub_decisions": "heuristic",
    # Object with ``choose_mulligan(game, seat)``; None keeps every hand.
    "game_mulligan_agent": None,
    # ``GameRules``; None is Comprehensive Rules v3.3 with a 100-turn limit.
    "game_rules": None,
    # Decisions after which an unfinished game is stopped as a 0-0 result.
    "game_max_steps": 5000,
    # "encoder" (the #122 encoding, flattened) or "info_set" (small vector).
    "game_observation": "encoder",
    # "forget", or "persist" to also list opponent Hand cards legally seen
    # (needs "info_set"); one value or a ``{seat: value}`` mapping.
    "game_reveal": "forget",
    # "rgb_array" or "human" (a window, redrawn after every action).
    "game_render_mode": "rgb_array",
    # Seat the board is drawn for; None is the seat that decides.
    "game_viewer": None,
}
OBSERVATIONS = ("encoder", "info_set")

# ----------------------------------------------------------------------
# Action ids
# ----------------------------------------------------------------------
HAND_SLOTS = 32
FORWARD_SLOTS = 32
ABILITY_SLOTS = 8
_ABILITY_ZONES = {"forwards": FORWARD_SLOTS, "backups": 8, "monsters": 16}

# (name, size) of every block of consecutive ids, in id order. In the last
# three an id is ``slot * ABILITY_SLOTS + ability``.
ACTION_BLOCKS = (
    ("Pass", 1),
    ("EndTurn", 1),
    ("PartyStart", 1),
    ("PartyDeclare", 1),
    ("PlayCard", HAND_SLOTS),
    ("DiscardOne", HAND_SLOTS),
    ("Attack", FORWARD_SLOTS),
    ("Block", FORWARD_SLOTS),
    ("PartyAdd", FORWARD_SLOTS),
    *(
        (f"ActivateAbility:{zone}", slots * ABILITY_SLOTS)
        for zone, slots in _ABILITY_ZONES.items()
    ),
)
_BLOCK_SIZE = dict(ACTION_BLOCKS)
_BLOCK_START: dict[str, int] = {}
NUM_ACTIONS = 0
for _name, _size in ACTION_BLOCKS:
    _BLOCK_START[_name] = NUM_ACTIONS
    NUM_ACTIONS += _size

_SLOT_FIELD = {
    PlayCard: "hand_index",
    DiscardOne: "hand_index",
    Attack: "forward_index",
    Block: "forward_index",
    PartyAdd: "forward_index",
}
_SINGLE = (Pass, EndTurn, PartyStart, PartyDeclare)
_PRINTED_ABILITY = re.compile(r"lua-activated(\d*)")


def _action_id(block: str, slot: int = 0) -> int:
    if not 0 <= slot < _BLOCK_SIZE[block]:
        raise RuntimeError(f"{block} slot {slot} does not fit the RLCard action space")
    return _BLOCK_START[block] + slot


def _printed_ability(action: ActivateAbility) -> int | None:
    """0 for a card's first scripted ability, 1 for its second, ..."""
    if action.ability_id.startswith(GRANTED_PREFIX) or action.target is not None:
        return None
    match = _PRINTED_ABILITY.fullmatch(action.ability_id.rsplit(":", 1)[-1])
    if match is None:
        return None
    index = int(match.group(1) or 1) - 1
    return index if index < ABILITY_SLOTS else None


def _ability_ids(actions: list[ActivateAbility]) -> dict[ActivateAbility, int]:
    """Ids of the legal abilities: a card's own abilities get the slot of
    their number, any other (granted by another card) the last free slots."""
    ids: dict[ActivateAbility, int] = {}
    used: set[int] = set()
    others = []
    for action in actions:
        ability = _printed_ability(action)
        if ability is None:
            others.append(action)
            continue
        source = action.source
        number = _action_id(
            f"ActivateAbility:{source.zone}", source.index * ABILITY_SLOTS + ability
        )
        if number in used:
            others.append(action)
            continue
        used.add(number)
        ids[action] = number
    for action in others:
        source = action.source
        first = _action_id(
            f"ActivateAbility:{source.zone}", source.index * ABILITY_SLOTS
        )
        free = [n for n in range(first, first + ABILITY_SLOTS) if n not in used]
        if not free:
            raise RuntimeError(f"more than {ABILITY_SLOTS} abilities on one permanent")
        used.add(free[-1])
        ids[action] = free[-1]
    return ids


def action_ids(actions) -> list[int]:
    """The id of every action of one decision (``FFTCGAECEnv.legal_actions``).

    Raises ``RuntimeError`` if a slot is outside the action space, rather than
    hiding a legal action.
    """
    abilities = _ability_ids([a for a in actions if isinstance(a, ActivateAbility)])
    ids = []
    for action in actions:
        kind = type(action)
        if kind is ActivateAbility:
            ids.append(abilities[action])
        elif kind in _SLOT_FIELD:
            ids.append(_action_id(kind.__name__, getattr(action, _SLOT_FIELD[kind])))
        elif kind in _SINGLE:
            ids.append(_action_id(kind.__name__))
        else:
            raise RuntimeError(f"no action id for {action!r}")
    if len(set(ids)) != len(ids):
        raise RuntimeError(f"two legal actions share an id: {actions!r}")
    return ids


def describe_action_id(action_id: int) -> tuple:
    """What an id means: ``("PlayCard", 3)``, ``("Pass",)`` or
    ``("ActivateAbility", "backups", 2, 0)`` (zone, slot, ability)."""
    action_id = operator.index(action_id)
    if not 0 <= action_id < NUM_ACTIONS:
        raise ValueError(f"action id must be in range({NUM_ACTIONS}), got {action_id}")
    for name, size in ACTION_BLOCKS:
        slot = action_id - _BLOCK_START[name]
        if slot < size:
            break
    if size == 1:
        return (name,)
    kind, _, zone = name.partition(":")
    return (kind, zone, *divmod(slot, ABILITY_SLOTS)) if zone else (kind, slot)


# ----------------------------------------------------------------------
# Observations
# ----------------------------------------------------------------------
# Rows of the flattened encoding: ``(encoder zones, rows)``. Row k of a hand
# or field group is slot k of that zone, as in the action ids; row 0 of the
# stack is the object that resolves next.
OBS_ROWS = (
    (("own_hand",), 10),
    (("own_forward",), 10),
    (("own_backup",), 6),
    (("own_monster",), 4),
    (("opp_forward",), 10),
    (("opp_backup",), 6),
    (("opp_monster",), 4),
    (("stack_own", "stack_opp"), 5),
)
# Present, controlled by the observer, then the encoder's own features.
OBS_ROW_SIZE = 2 + enc.DYN_SIZE + enc.CARD_SIZE
OBS_SIZE = (
    enc.SCALAR_SIZE
    + enc.POOL_COUNT * enc.POOL_SIZE
    + sum(rows for _zones, rows in OBS_ROWS) * OBS_ROW_SIZE
)


def flatten_encoding(encoding: dict) -> np.ndarray:
    """``encoder.encode_decision`` output as one ``float32`` vector.

    Scalars, pooled zones, then the rows of :data:`OBS_ROWS`. Cards beyond a
    group's rows are left out here (the scalars still count them, and
    ``raw_obs["encoding"]`` has them all).
    """
    names = [enc.ENTITY_ZONES[zone] for zone in encoding["zones"]]
    blocks = []
    for zones, count in OBS_ROWS:
        rows = np.zeros((count, OBS_ROW_SIZE), dtype=np.float32)
        entities = [i for i, name in enumerate(names) if name in zones]
        if "stack_own" in zones:
            entities.reverse()  # the encoder lists the stack bottom first
        for row, entity in zip(rows, entities):
            card = encoding["cards"][encoding["codes"][entity]]
            row[0] = 1.0
            row[1] = "opp" not in names[entity]
            row[2 : 2 + enc.DYN_SIZE] = encoding["dyn"][entity]
            row[2 + enc.DYN_SIZE :] = enc.card_features(card)
        blocks.append(rows.ravel())
    return np.concatenate([encoding["scalars"], encoding["pools"].ravel(), *blocks])


def _codes(cards) -> list[str]:
    return [card.code for card in cards]


def _public_view(game: Game, seat: int) -> dict:
    """What everyone may see of ``seat``'s side."""
    player = game.state.players[seat]

    def field(zone):
        return [
            {
                "code": permanent.card.code,
                "power": game.power_of(permanent),
                "damage": permanent.damage,
                "dull": permanent.dull,
                "frozen": permanent.frozen,
                "is_forward": permanent.is_forward,
            }
            for permanent in zone
        ]

    return {
        "hand_size": len(player.hand),
        "deck_size": len(player.deck),
        "damage": player.damage,
        "forwards": field(player.forwards),
        "backups": field(player.backups),
        "monsters": field(player.monsters),
        "damage_zone": _codes(player.damage_zone),
        "break_zone": _codes(player.break_zone),
        "removed_from_game": _codes(player.removed_from_game),
    }


def _table_view(game: Game) -> dict:
    """Turn, phase, priority and the stack (public)."""
    state = game.state

    def stack_code(item):
        source = item.card if item.card is not None else item.source
        return getattr(getattr(source, "card", source), "code", None)

    return {
        "turn": state.turn,
        "turn_player": state.turn_player,
        "phase": state.phase.value,
        "step": None if state.step is None else state.step.value,
        "current_player": game.decision_player,
        "priority_player": game.priority_player,
        "hand_discard_pending": state.hand_discard_pending,
        "stack": [  # bottom first
            {"code": stack_code(item), "kind": item.kind, "controller": item.controller}
            for item in state.stack
        ],
        "winner": state.winner,
    }


def seat_view(game: Game, seat: int, reveal_mode: str = "forget") -> dict:
    """Readable state of ``game`` with only what ``seat`` may know.

    The seat's own deck is listed sorted by code, so its order stays hidden.
    ``opponent_hand_known`` follows ``pettingzoo.opponent_hand_known``.
    """
    player = game.state.players[seat]
    return {
        "player": seat,
        **_table_view(game),
        "hand": _codes(player.hand),
        "deck_contents": sorted(_codes(player.deck)),
        "own": _public_view(game, seat),
        "opponent": _public_view(game, 1 - seat),
        "opponent_hand_known": sorted(
            _codes(opponent_hand_known(game, seat, reveal_mode))
        ),
    }


# ----------------------------------------------------------------------
# Game
# ----------------------------------------------------------------------
def resolve_deck(deck) -> list[Card]:
    """The cards of a deck name, a list of card codes or a list of ``Card``.

    Checks the size and that no Limit Break card is in the main deck. The
    three-copy limit is not checked, since official starter decks break it;
    use ``engine.decklist.validate_deck`` for constructed decks.
    """
    if isinstance(deck, str):
        deck = load_deck_codes(deck)
    if deck is None or not all(isinstance(card, (str, Card)) for card in deck):
        raise ValueError("a deck is a deck name, a list of card codes or of Cards")
    cards = [card if isinstance(card, Card) else deck_cards([card])[0] for card in deck]
    if len(cards) != DECK_SIZE:
        raise ValueError(f"a deck needs {DECK_SIZE} cards, got {len(cards)}")
    limit_break = sorted({card.code for card in cards if card.limit_break})
    if limit_break:
        raise ValueError(
            f"Limit Break cards cannot be in the main deck: {', '.join(limit_break)}"
        )
    return cards


class FFTCGGame:
    """The engine-based AEC env behind the interface RLCard wants of a game."""

    def __init__(self, config: dict, allow_step_back: bool = False) -> None:
        options = {**DEFAULT_GAME_CONFIG, **config}
        unknown = sorted(
            key
            for key in config
            if key.startswith("game_") and key not in DEFAULT_GAME_CONFIG
        )
        if unknown:
            raise ValueError(f"unknown config keys: {', '.join(unknown)}")
        if options["game_num_players"] != NUM_PLAYERS:
            raise ValueError("FFTCG is played by exactly 2 players")
        decks = options["game_decks"]
        if decks is None or isinstance(decks, str) or len(decks) != NUM_PLAYERS:
            raise ValueError("game_decks needs two decks, one per player")
        if options["game_first_player"] not in (0, 1, "random"):
            raise ValueError('game_first_player must be 0, 1 or "random"')
        self.observation = options["game_observation"]
        if self.observation not in OBSERVATIONS:
            raise ValueError(f"game_observation must be one of {OBSERVATIONS}")
        reveal = options["game_reveal"]
        self.reveal = reveal_modes(
            dict.fromkeys(range(NUM_PLAYERS), reveal)
            if isinstance(reveal, str)
            else reveal
        )
        if "all" in self.reveal.values():
            raise ValueError(
                "observations never show hidden cards; use get_perfect_information()"
            )
        if self.observation == "encoder" and "persist" in self.reveal.values():
            raise ValueError('game_reveal="persist" needs game_observation="info_set"')

        self.allow_step_back = allow_step_back
        self.first_player = options["game_first_player"]
        self.max_steps = options["game_max_steps"]
        self.np_random = np.random.RandomState()
        self.aec = FFTCGAECEnv(
            [resolve_deck(deck) for deck in decks],
            render_mode=options["game_render_mode"],
            rules=options["game_rules"],
            reveal_all=self.reveal,
            viewer=options["game_viewer"],
            action_mode="base",
            selectors=SeededSelectors.from_spec(None, options["game_sub_decisions"]),
            mulligan_agent=options["game_mulligan_agent"],
        )
        self.steps = 0
        self.history: list[tuple[FFTCGAECEnv, int]] = []

    # -- RLCard's game interface ---------------------------------------
    def init_game(self) -> tuple[dict, int]:
        """Start a new game, seeded from ``np_random``."""
        self._forget_history()
        seed = int(self.np_random.randint(2**31 - 1))
        first = self.np_random.randint(NUM_PLAYERS)
        if self.first_player != "random":
            first = self.first_player
        self.aec.first_player = int(first)
        self.aec.reset(seed=seed)
        self.steps = 0
        self._list_actions()
        player = self.get_player_id()
        return self.get_state(player), player

    def step(self, action) -> tuple[dict, int]:
        """Apply one of the current legal action objects."""
        index = self.action_index(action)
        if self.allow_step_back:
            self.history.append((self._copy_env(), self.steps))
        self.aec.step(index)
        self.steps += 1
        self._list_actions()
        player = self.get_player_id()
        return self.get_state(player), player

    def step_back(self) -> bool:
        """Restore the state before the last action, including every RNG."""
        if not self.history:
            return False
        self.aec.close()
        undone = self.aec.game
        self.aec, self.steps = self.history.pop()
        discard(undone)
        self._list_actions()
        return True

    def get_state(self, player_id: int) -> dict:
        """:func:`seat_view` plus the seat's legal actions and encoding."""
        game = self.engine
        deciding = player_id == self.get_player_id() and not self.is_over()
        actions = list(self.actions) if deciding else []
        state = seat_view(game, player_id, self.reveal[player_id])
        state["legal_actions"] = actions
        if self.observation == "encoder":
            # Party members and discards being picked are the deciding seat's
            # own business until declared, so the other seat's view of the
            # env has neither.
            env = self.aec if deciding else SimpleNamespace(game=game)
            state["encoding"] = enc.encode_decision(env, player_id, actions)
        else:
            state["features"] = info_set_observation(
                game, player_id, self.reveal[player_id]
            )
        return state

    def get_legal_actions(self) -> list:
        return list(self.actions)

    def get_payoffs(self) -> list[int]:
        """+1 / -1, or 0 each while undecided, for a draw or a stopped game."""
        winner = self.engine.state.winner
        if winner is None:
            return [0] * NUM_PLAYERS
        return [1 if seat == winner else -1 for seat in range(NUM_PLAYERS)]

    def get_player_id(self) -> int:
        return self.aec.possible_agents.index(self.aec.agent_selection)

    def is_over(self) -> bool:
        return self.engine.over or self.truncated

    @staticmethod
    def get_num_players() -> int:
        return NUM_PLAYERS

    @staticmethod
    def get_num_actions() -> int:
        return NUM_ACTIONS

    # -- the rest ------------------------------------------------------
    @property
    def engine(self) -> Game:
        """The running engine game."""
        if self.aec.game is None:
            raise RuntimeError("call reset() first")
        return self.aec.game

    @property
    def truncated(self) -> bool:
        """Whether ``game_max_steps`` stopped the game before it ended."""
        return self.steps >= self.max_steps and not self.engine.over

    def action_index(self, action) -> int:
        """Position of ``action`` in the legal list; ``ValueError`` if illegal."""
        try:
            return self.actions.index(action)
        except ValueError:
            raise ValueError(f"illegal action: {action!r}") from None

    def _list_actions(self) -> None:
        self.actions = [] if self.is_over() else self.aec.legal_actions
        self.ids = action_ids(self.actions)
        if not self.actions and not self.is_over():
            raise RuntimeError("no legal action in an unfinished game")

    def _copy_env(self) -> FFTCGAECEnv:
        """The env as it is now, without its window."""
        env = self.aec
        renderer, env.renderer = env.renderer, None
        agent = env.mulligan_agent  # only used by reset: share it
        try:
            return clone(env, {} if agent is None else {id(agent): agent})
        finally:
            env.renderer = renderer

    def _forget_history(self) -> None:
        for env, _steps in self.history:
            discard(env.game)
        self.history = []


# ----------------------------------------------------------------------
# Env
# ----------------------------------------------------------------------
class FFTCGRLCardEnv(Env):
    """FFTCG for RLCard agents (module docstring: config, ids, observations)."""

    def __init__(self, config: dict) -> None:
        self.name = ENV_ID
        self.default_game_config = DEFAULT_GAME_CONFIG
        self.game = FFTCGGame(config)
        super().__init__({"allow_step_back": False, "seed": None, **config})
        size = OBS_SIZE if self.game.observation == "encoder" else INFO_SET_SIZE
        self.state_shape = [[size] for _ in range(self.num_players)]
        self.action_shape = [None for _ in range(self.num_players)]

    def step(self, action, raw_action: bool = False):
        """Apply an action id (or, with ``raw_action``, an action object).

        Raises ``ValueError``, leaving the game as it was, if it is illegal.
        """
        if self.is_over():
            raise ValueError("the game is over; call reset()")
        if not raw_action:
            action = self._decode_action(action)
        self.game.action_index(action)  # raises before anything is recorded
        return super().step(action, raw_action=True)

    def step_back(self):
        """Undo the last action: ``(state, player)``, or False at the start."""
        if not self.allow_step_back:
            raise RuntimeError("step_back needs allow_step_back=True in rlcard.make")
        if not self.game.step_back():
            return False
        self.action_recorder.pop()
        self.timestep -= 1
        player = self.get_player_id()
        return self.get_state(player), player

    def get_payoffs(self) -> np.ndarray:
        return np.array(self.game.get_payoffs())

    def get_perfect_information(self) -> dict:
        """The whole state, hidden cards included (decks top card first)."""
        game = self.game.engine
        players = game.state.players
        return {
            "num_players": self.num_players,
            **_table_view(game),
            "players": [_public_view(game, seat) for seat in range(self.num_players)],
            "hands": [_codes(player.hand) for player in players],
            "decks": [_codes(player.deck) for player in players],
            "legal_actions": self.game.get_legal_actions(),
        }

    def render(self):
        """Draw the board: an RGB array, or None in "human" mode."""
        return self.game.aec.render()

    def close(self) -> None:
        self.game.aec.close()

    # -- RLCard hooks --------------------------------------------------
    def _extract_state(self, state: dict) -> dict:
        actions = state["legal_actions"]
        ids = self.game.ids if actions else []
        return {
            "obs": (
                flatten_encoding(state["encoding"])
                if "encoding" in state
                else state["features"]
            ),
            "legal_actions": OrderedDict.fromkeys(ids),
            "raw_obs": state,
            "raw_legal_actions": list(actions),
            "action_record": self._action_record(state["player"]),
        }

    def _action_record(self, seat: int) -> list[tuple]:
        """``(player, action)`` history as ``seat`` saw it.

        The opponent's hand slots would hint at when a card was drawn, so its
        plays and discards are given by name only, and a party being formed
        shows once it is declared. ``action_recorder`` has the full record.
        """
        record = []
        for player, action in self.action_recorder:
            if player != seat:
                if isinstance(action, (PartyStart, PartyAdd)):
                    continue
                if isinstance(action, (PlayCard, DiscardOne)):
                    action = type(action).__name__
            record.append((player, action))
        return record

    def _decode_action(self, action_id):
        """The legal action object behind ``action_id``."""
        kind = describe_action_id(action_id)
        try:
            return self.game.actions[self.game.ids.index(action_id)]
        except ValueError:
            raise ValueError(f"illegal action id {action_id}: {kind}") from None

    def _get_legal_actions(self) -> OrderedDict:
        return OrderedDict.fromkeys(self.game.ids)


if ENV_ID not in registry.env_specs:
    register(
        env_id=ENV_ID,
        entry_point="crystalvision.simulation.envs.rlcard:FFTCGRLCardEnv",
    )
