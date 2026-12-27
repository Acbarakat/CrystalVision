"""PettingZoo AEC environment wrapping the basic FFTCG engine.

The observation is a small numeric summary of the game plus an action mask;
the action space is a padded Discrete space over the legal actions.

Rendering is no-reveal by default (issue #19, FFTCG CR ver.3.3): each frame
shows only what the currently selected agent's seat may see, or a fixed
seat when ``viewer`` (a seat index or agent name) is given.
Every seat uses the "forget" reveal mode unless ``reveal_all`` says
otherwise: ``True`` puts every seat in "all" (debug/spectator), a set/tuple
of seats or agent names puts those seats in "all", and a mapping of seat or
agent name -> mode ("forget", "persist", "all"; or a bool for "all"/
"forget") sets each listed seat. A frame drawn for a seat uses that seat's
mode through the shared policy in ``crystalvision.simulation.render``;
"persist" shows the Hand cards that seat legally saw (engine
``Game.reveal_cards``).

This only changes rendered frames. Observations, action masks, legal
actions and the ``(game, actions)`` an agent chooses from are unaffected.

Learning-agent harness (opt-in; defaults keep the original behaviour):

* ``observation="info_set"`` swaps the 12-value summary for
  :func:`info_set_observation`, a pure function of what one seat may know
  (its own hand, public zones, and, under the seat's reveal mode, the
  opponent's Hand cards it legally saw via the engine's ``HiddenZone``).
* ``selectors`` (a :class:`SeededSelectors`) supplies explicit, seeded
  choices for in-resolution decisions: targets, EX Burst, optional "you
  may" effects and effect discards. The default ``"deterministic"`` mode
  reproduces the engine's own defaults exactly.
* ``action_mode="base"`` exposes ``Game.legal_actions()`` without payment
  variants; the env pays for a chosen PlayCard/ActivateAbility with a
  seeded :class:`RandomAgent` payment choice (``payment_agent``).
* ``sequential_discards`` (default on) replaces the End Phase hand-limit
  discard's combinatorial action list with one :class:`DiscardOne` choice
  per excess card, so the action list stays within ``MAX_ACTIONS``.
* ``sequential_parties`` (default on) replaces the engine's one
  ``PartyAttack`` per legal party (2^N - N - 1 of them for N same-Element
  Forwards, which overflows ``MAX_ACTIONS`` at N = 10) with one
  :class:`PartyStart` action; choosing it lists one :class:`PartyAdd` per
  Forward that still extends some legal party, plus :class:`PartyDeclare`
  once the picked members form a legal party. The env then applies the
  engine's ``PartyAttack``. A party attack has no cost, so no payment
  choice is involved.
* ``first_player`` picks the seat that takes the first turn.
"""

from __future__ import annotations

from array import array
from dataclasses import replace
from collections.abc import Iterable, Mapping
from functools import lru_cache
from typing import Sequence

import gymnasium
import numpy as np
from gymnasium import spaces
from pettingzoo import AECEnv
from pettingzoo.utils.agent_selector import AgentSelector

import random
from dataclasses import dataclass

from ..engine import heuristics
from ..engine.agents import RandomAgent
from ..engine.heuristics import HeuristicPaymentAgent
from ..engine.cards import Card
from ..engine.clone import clone, copy_attributes, copy_shell, discard
from ..engine.abilities import (
    ACTIVATED_ABILITIES,
    ActivateAbility,
    sequential_target_selection,
)
from ..engine.actions import DiscardToHandLimit, PartyAttack, PlayCard
from ..engine.flat.play import BlockPlay, plays_on_block
from ..engine.flat.printings import Printings
from ..engine.flat.rest import Drawn, again, drawn
from ..engine.rules import Game, GameRules
from ..engine.state import Phase

# Mirrors ``crystalvision.simulation.render`` (not imported: it needs pygame,
# and observations must work headlessly without it).
REVEAL_MODES = ("forget", "persist", "all")  # in the order of ``flat/facts.py``
DEFAULT_REVEAL_MODE = "forget"

MAX_ACTIONS = 1024
UNUSED_RNG = random.Random(0)  # where a search puts another one
OBS_SIZE = 12
PLAYERS = ("player_0", "player_1")


ACTION_MODES = ("payment", "base")
OBSERVATION_TYPES = ("summary", "info_set")
SELECTOR_MODES = ("deterministic", "random", "heuristic")
PAYMENT_MODES = ("random", "heuristic")
# Per-seat sub-decision policies (``SeededSelectors.from_spec``): what a seat
# does for in-resolution choices and for paying costs.
SUB_DECISION_SPECS = {
    "deterministic": ("deterministic", "random"),
    "random": ("random", "random"),
    "heuristic": ("heuristic", "heuristic"),
    "heuristic-targets": ("heuristic", "random"),
    "heuristic-payments": ("deterministic", "heuristic"),
}


@dataclass(frozen=True)
class DiscardOne:
    """One End Phase hand-limit discard (CR 9.5.1.2), chosen card by card.

    The env collects these until the excess is reached, then applies a
    single ``DiscardToHandLimit`` with the chosen hand indices.
    """

    hand_index: int


@dataclass(frozen=True)
class PartyStart:
    """Begin choosing party members one at a time (``sequential_parties``).

    ``forward_indices`` lists every Forward that is in at least one legal
    party (informational, e.g. for action features).
    """

    forward_indices: tuple[int, ...] = ()


@dataclass(frozen=True)
class PartyAdd:
    """Add the Forward at ``forward_index`` to the party being formed.

    ``forward_indices`` is the party after adding it (informational).
    """

    forward_index: int
    forward_indices: tuple[int, ...] = ()


@dataclass(frozen=True)
class PartyDeclare:
    """Declare the picked members (a legal party) as a party attack."""

    forward_indices: tuple[int, ...]


def _per_seat(value, default: str, allowed: tuple[str, ...], what: str) -> tuple:
    """``value`` (None, one mode, a ``{seat: mode}`` mapping or a pair) per seat."""
    if value is None:
        modes = [default, default]
    elif isinstance(value, str):
        modes = [value, value]
    elif isinstance(value, Mapping):
        modes = [default, default]
        for seat, mode in value.items():
            modes[_seat(int(seat), what)] = mode
    else:
        modes = list(value)
        if len(modes) != 2:
            raise ValueError(f"{what} needs one mode per seat, got {value!r}")
    for mode in modes:
        if mode not in allowed:
            raise ValueError(f"{what} must be one of {allowed}, got {mode!r}")
    return tuple(modes)


class SeededSelectors:
    """Explicit seeded choices for decisions made while effects resolve.

    ``mode="deterministic"`` mirrors the engine defaults (first legal
    target, always use EX Burst, always accept optional effects, discard
    the first hand card), so games are reproducible from the game seed
    alone. ``mode="random"`` draws every choice from ``random.Random(seed)``.
    ``mode="heuristic"`` (issue #119) aims harmful effects at the opponent and
    beneficial ones at the chooser's own permanents, discards the cheapest
    card and declines a harmful EX Burst / "you may" that could only hit its
    own cards (``engine.heuristics``); ties use the same seeded RNG.

    The policy belongs to the player, not the env: ``seat_modes`` maps a seat
    to its mode (``{1: "heuristic"}``, or a pair) and ``mode`` is the default
    for every seat not listed. ``payment_modes`` does the same for paying
    costs ("random" is the env's default seeded :class:`RandomAgent`;
    "heuristic" is :class:`HeuristicPaymentAgent`). Both seats share one
    instance; each call is a pure function of the game state and this
    selector's RNG. The "deterministic" and "random" behaviour, and the
    default payment agent, are unchanged by the heuristic modes.
    """

    def __init__(
        self,
        seed: int | None = None,
        mode: str = "deterministic",
        seat_modes=None,
        payment_modes=None,
    ):
        if mode not in SELECTOR_MODES:
            raise ValueError(f"mode must be one of {SELECTOR_MODES}, got {mode!r}")
        self.mode = mode
        self.seat_modes = _per_seat(seat_modes, mode, SELECTOR_MODES, "seat_modes")
        self.payment_modes = _per_seat(
            payment_modes, "random", PAYMENT_MODES, "payment_modes"
        )
        self.reseed(seed)

    @classmethod
    def from_spec(cls, seed: int | None, spec=None) -> SeededSelectors:
        """Selectors for a sub-decision ``spec`` (None: the defaults).

        ``spec`` is a key of :data:`SUB_DECISION_SPECS` for both seats, a
        ``{seat: key}`` mapping (unlisted seats stay "deterministic"), or a
        ``(key, key)`` pair.
        """
        keys = _per_seat(spec, "deterministic", tuple(SUB_DECISION_SPECS), "spec")
        return cls(
            seed,
            seat_modes=[SUB_DECISION_SPECS[key][0] for key in keys],
            payment_modes=[SUB_DECISION_SPECS[key][1] for key in keys],
        )

    @property
    def needs_reseed(self) -> bool:
        """True when a seat draws from the RNG (reseeded from each game seed)."""
        return any(mode in ("random", "heuristic") for mode in self.seat_modes)

    @property
    def uses_heuristic(self) -> bool:
        return "heuristic" in self.seat_modes

    def describe(self) -> dict:
        """The sub-decision policy per seat, for result / run metadata."""
        return {
            "targets": list(self.seat_modes),
            "payments": list(self.payment_modes),
        }

    def reseed(self, seed: int | None) -> None:
        self.seed = seed
        self._rng: random.Random | None = None if seed is not None else random.Random()

    @property
    def rng(self) -> random.Random:
        """The random numbers. They are only made when somebody draws one: that is 2.5 KB
        per game, and most games have no use for them."""
        if self._rng is None:
            self._rng = random.Random(self.seed)
        elif type(self._rng) is Drawn:  # by a game that rests
            self._rng = again(self._rng)
        return self._rng

    @rng.setter
    def rng(self, value: random.Random) -> None:
        self._rng = value

    def target(self, game, controller, source, targets):
        if not targets:
            return None
        mode = self.seat_modes[controller]
        if mode == "deterministic":
            return targets[0]
        if mode == "heuristic":
            return heuristics.pick_target(game, controller, source, targets, self.rng)
        return self.rng.choice(targets)

    def multi_target(self, game, controller, source, refs, min_count, max_count):
        """Multi-target chooser, installed only when a seat is heuristic."""
        if self.seat_modes[controller] == "heuristic":
            return heuristics.pick_targets(
                game, controller, source, refs, min_count, max_count, self.rng
            )
        return sequential_target_selection(
            game, controller, source, refs, min_count, max_count
        )

    def ex_burst(self, game, player, card) -> bool:
        mode = self.seat_modes[player]
        if mode == "heuristic":
            return heuristics.use_ex_burst(game, player, card)
        return True if mode == "deterministic" else self.rng.random() < 0.5

    def optional(self, game, player, source) -> bool:
        mode = self.seat_modes[player]
        if mode == "heuristic":
            return heuristics.accept_optional(game, player, source)
        return True if mode == "deterministic" else self.rng.random() < 0.5

    def discard(self, game, player, hand) -> int | None:
        if not hand:
            return None
        mode = self.seat_modes[player]
        if mode == "deterministic":
            return 0
        if mode == "heuristic":
            return heuristics.pick_discard(game, player, hand, self.rng)
        return self.rng.randrange(len(hand))

    def game_kwargs(self) -> dict:
        """Keyword arguments wiring these selectors into ``Game``."""
        return {
            "target_selector": self.target,
            "ex_burst_selector": self.ex_burst,
            "optional_selector": self.optional,
            "discard_selector": self.discard,
        }

    def install(self, game) -> None:
        """Wire these selectors into an existing ``Game`` (after its UI/agents)."""
        game.ability_resolver.target_selector = self.target
        game.ex_burst_selector = self.ex_burst
        game.optional_selector = self.optional
        game.discard_selector = self.discard
        self.install_multi_target(game)

    def install_multi_target(self, game) -> None:
        """Multi-target choices follow the heuristic rule (heuristic seats only).

        Left unset otherwise, so "deterministic" / "random" games keep the
        engine's own sequential default exactly.
        """
        if self.uses_heuristic:
            game.ability_resolver.multi_target_selector = self.multi_target

    def make_payment_agent(self, seed: int | None):
        """The env payment agent for these ``payment_modes`` (seeded)."""
        if all(mode == "random" for mode in self.payment_modes):
            return RandomAgent(seed)
        agents = [
            HeuristicPaymentAgent(seed) if mode == "heuristic" else RandomAgent(seed)
            for mode in self.payment_modes
        ]
        if all(mode == "heuristic" for mode in self.payment_modes):
            return agents[0]
        return heuristics.SeatPayments(agents)


_PHASES = tuple(Phase)
INFO_SET_FEATURES = (
    "my_hand",
    "my_hand_forwards",
    "my_hand_backups",
    "my_hand_summons",
    "my_hand_monsters",
    "my_hand_mean_cost",
    "my_deck",
    "my_damage",
    "my_break_zone",
    "my_forwards",
    "my_active_forwards",
    "my_forward_power",
    "my_backups",
    "my_active_backups",
    "my_monsters",
    "opp_hand",
    "opp_hand_known",
    "opp_hand_known_forwards",
    "opp_deck",
    "opp_damage",
    "opp_break_zone",
    "opp_forwards",
    "opp_active_forwards",
    "opp_forward_power",
    "opp_backups",
    "opp_active_backups",
    "opp_monsters",
    "turn",
    "is_my_turn",
    "went_first",
    "stack_size",
    "in_attack_step",
    *(f"phase_{phase.value}" for phase in _PHASES),
)
INFO_SET_SIZE = len(INFO_SET_FEATURES)


def first_player_of(game: Game) -> int:
    """The seat that took turn 1 (turns alternate, starting at 1)."""
    state = game.state
    return state.turn_player if state.turn % 2 == 1 else 1 - state.turn_player


def opponent_hand_known(game: Game, seat: int, reveal_mode: str) -> list[Card]:
    """Opponent Hand cards ``seat`` may use under ``reveal_mode``.

    "forget": none (only the current public view). "persist": the cards the
    engine records as legally seen and still in that hand (CR 7.4).
    "all": the whole hand (full-information debugging/training).
    """
    if reveal_mode not in REVEAL_MODES:
        raise ValueError(f"reveal_mode must be one of {REVEAL_MODES}")
    hand = game.state.players[1 - seat].hand
    if reveal_mode == "all":
        return list(hand)
    if reveal_mode == "persist":
        known = hand.known_to(seat) if hasattr(hand, "known_to") else frozenset()
        return [card for card in hand if id(card) in known]
    return []


def info_set_observation(
    game: Game, seat: int, reveal_mode: str = DEFAULT_REVEAL_MODE
) -> np.ndarray:
    """Information-set features for ``seat`` (names: ``INFO_SET_FEATURES``).

    A pure function of the game state: it reads only the seat's own hand,
    public zones and counts, and the opponent hand knowledge allowed by
    ``reveal_mode``. It never reads deck order or unseen opponent cards.
    """
    state = game.state
    mine = state.players[seat]
    theirs = state.players[1 - seat]
    hand = list(mine.hand)
    known = opponent_hand_known(game, seat, reveal_mode)

    def count(cards, card_type):
        return float(sum(1 for card in cards if card.card_type == card_type))

    def power(player):
        return float(sum(game.power_of(forward) for forward in player.forwards))

    phase = [float(state.phase is value) for value in _PHASES]
    values = [
        float(len(hand)),
        count(hand, "Forward"),
        count(hand, "Backup"),
        count(hand, "Summon"),
        count(hand, "Monster"),
        float(np.mean([card.cost for card in hand])) if hand else 0.0,
        float(len(mine.deck)),
        float(mine.damage),
        float(len(mine.break_zone)),
        float(len(mine.forwards)),
        float(len(mine.active_forwards())),
        power(mine),
        float(len(mine.backups)),
        float(len(mine.active_backups())),
        float(len(mine.monsters)),
        float(len(theirs.hand)),
        float(len(known)),
        count(known, "Forward"),
        float(len(theirs.deck)),
        float(theirs.damage),
        float(len(theirs.break_zone)),
        float(len(theirs.forwards)),
        float(len(theirs.active_forwards())),
        power(theirs),
        float(len(theirs.backups)),
        float(len(theirs.active_backups())),
        float(len(theirs.monsters)),
        float(state.turn),
        float(state.turn_player == seat),
        float(first_player_of(game) == seat),
        float(len(state.stack)),
        float(state.step is not None),
        *phase,
    ]
    return np.asarray(values, dtype=np.float32)


def _seat(value, label: str) -> int:
    """A seat index from a seat index or agent name; ``ValueError`` otherwise."""
    if isinstance(value, str):
        if value not in PLAYERS:
            raise ValueError(f"{label} must be one of {PLAYERS}, got {value!r}")
        return PLAYERS.index(value)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be a seat index or agent name, got {value!r}")
    if not 0 <= value < len(PLAYERS):
        raise ValueError(f"{label} must be in range(0, {len(PLAYERS)}), got {value}")
    return value


def reveal_modes(reveal_all) -> dict[int, str]:
    """The reveal mode of every seat (the single validation path).

    ``reveal_all`` is a bool (every seat "all" / "forget"), an iterable of
    seats / agent names (those seats "all", others "forget"), or a mapping
    of seat / agent name -> mode or bool (unlisted seats "forget").
    """
    modes = {seat: DEFAULT_REVEAL_MODE for seat in range(len(PLAYERS))}
    if isinstance(reveal_all, bool):
        return {seat: "all" if reveal_all else "forget" for seat in modes}
    if isinstance(reveal_all, Mapping):
        given: dict[int, str] = {}
        for key, value in reveal_all.items():
            if isinstance(value, bool):
                mode = "all" if value else "forget"
            elif isinstance(value, str) and value in REVEAL_MODES:
                mode = value
            else:
                raise ValueError(
                    f"reveal_all values must be a bool or one of {REVEAL_MODES}, "
                    f"got {value!r}"
                )
            seat = _seat(key, "reveal_all seat")
            if seat in given and given[seat] != mode:
                raise ValueError(f"reveal_all gives seat {seat} conflicting values")
            given[seat] = mode
        return modes | given
    if isinstance(reveal_all, Iterable) and not isinstance(reveal_all, (str, bytes)):
        for value in reveal_all:
            modes[_seat(value, "reveal_all seat")] = "all"
        return modes
    raise ValueError(
        "reveal_all must be a bool, an iterable of seats/agent names or a "
        f"seat->mode mapping, got {reveal_all!r}"
    )


def reveal_seats(reveal_all) -> frozenset[int]:
    """Seats whose rendered views reveal everything (mode "all")."""
    return frozenset(
        seat for seat, mode in reveal_modes(reveal_all).items() if mode == "all"
    )


def _new_books() -> dict:
    """PettingZoo's bookkeeping of a game that has just begun."""
    return {
        "agents": list(PLAYERS),
        "rewards": dict.fromkeys(PLAYERS, 0),
        "_cumulative_rewards": dict.fromkeys(PLAYERS, 0),
        "terminations": dict.fromkeys(PLAYERS, False),
        "truncations": dict.fromkeys(PLAYERS, False),
        "infos": {agent: {} for agent in PLAYERS},
    }


@lru_cache(maxsize=64)
def _shared_names(names: tuple[str, ...]) -> tuple[str, ...]:
    """The same tuple for equal ones."""
    return names


class FFTCGAECEnv(AECEnv):
    """Two-player FFTCG environment for PettingZoo's AEC API."""

    metadata = {
        "render_modes": ["human", "rgb_array"],
        "name": "fftcg_v0",
        "is_parallelizable": False,
        "render_fps": 2,
    }

    #: False: nobody reads what a policy thinks of a move (``last_q``), so it need
    #: not value the only legal one (``learning/harness.py`` without a logger).
    logged = True

    def __init__(
        self,
        decks: Sequence[Sequence[Card]],
        render_mode: str | None = None,
        seed: int | None = None,
        rules: GameRules | None = None,
        reveal_all: bool | Iterable | Mapping = False,
        viewer: int | str | None = None,
        *,
        action_mode: str = "payment",
        observation: str = "summary",
        selectors: SeededSelectors | None = None,
        sequential_discards: bool = True,
        sequential_parties: bool = True,
        first_player: int = 0,
        payment_agent=None,
        mulligan_agent=None,
    ) -> None:
        super().__init__()
        if action_mode not in ACTION_MODES:
            raise ValueError(f"action_mode must be one of {ACTION_MODES}")
        if observation not in OBSERVATION_TYPES:
            raise ValueError(f"observation must be one of {OBSERVATION_TYPES}")
        self.action_mode = action_mode
        self.observation_type = observation
        self.selectors = selectors
        self.sequential_discards = sequential_discards
        self.sequential_parties = sequential_parties
        self.first_player = _seat(first_player, "first_player")
        # Pays for base-mode PlayCard/ActivateAbility choices; reseeded from
        # the game seed on reset unless the caller supplied one.
        self._own_payment_agent = payment_agent is None
        self.payment_agent = payment_agent or RandomAgent(seed)
        # Offers each seat the opening-hand mulligan on reset (turn 0, first
        # player first) through ``mulligan_agent.choose_mulligan(game, seat)``
        # (``SeatedAgents`` routes it per seat). None (default): no mulligans,
        # the game starts with the dealt hands.
        self.mulligan_agent = mulligan_agent
        self._picked_discards: list[int] = []
        # Party being formed under ``sequential_parties``: None when not
        # forming one, else the picked Forward indices; the legal parties
        # are snapshotted when PartyStart is offered (the game cannot
        # change while members are picked).
        self._party_pick: list[int] | None = None
        self._party_options: list[tuple[int, ...]] = []
        # ``Game.legal_actions()`` as ``Game.apply`` settled it, taken right
        # after ``apply`` returns and used by the next ``_decision_actions``.
        self._settled: list | None = None
        # Skip the engine's check that a chosen action is legal. Only for an
        # env that picks from its own ``legal_actions`` and payments while
        # nothing else changes the game (``learning/harness.py``, a search's
        # copies): they are legal by construction. See ``Game.apply``.
        self.trusted = False
        # Plays the moves as ``Game.apply`` does, only faster (``flat/play.py``).
        self._block_play: BlockPlay | None = None
        self.decks = decks
        self.rules = rules
        self.seed = seed
        self.render_mode = render_mode
        if viewer is not None:
            viewer = _seat(viewer, "viewer")
        self.reveal_all = reveal_all
        # Per-seat reveal mode: "all" for full-information AI training or
        # debugging, "persist" for a remembered-reveals view, "forget" (the
        # default) for the CR v3.3 view of what the seat may see now.
        self.reveal_modes = reveal_modes(reveal_all)
        self.reveal_seats = reveal_seats(reveal_all)
        self.viewer = viewer

        self.possible_agents = list(PLAYERS)
        self.agents = list(PLAYERS)
        # Built on first use: self-play and search never read them.
        self._action_spaces: dict | None = None
        self._observation_spaces: dict | None = None

        self._game: Game | None = None
        self._choices: list | None = []
        self._agent_selector = AgentSelector(self.agents)
        self.agent_selection = self._agent_selector.reset()
        self.rewards = {agent: 0 for agent in self.agents}
        self._cumulative_rewards = {agent: 0 for agent in self.agents}
        self.terminations = {agent: False for agent in self.agents}
        self.truncations = {agent: False for agent in self.agents}
        self.infos = {agent: {} for agent in self.agents}
        self.renderer = None

    # ------------------------------------------------------------------
    # The game. While ``_block_play`` is ``lazy`` its objects may be behind; to
    # ask for ``game`` brings them up to date, so ask again after every move.
    # The three facts below are to be had without that.
    # ------------------------------------------------------------------
    @property
    def game(self) -> Game | None:
        """The running game, as it is now."""
        player = self._block_play
        if player is not None:
            player.refresh(self._game)
        return self._game

    @game.setter
    def game(self, value: Game | None) -> None:
        self._game = value
        if self._block_play is not None:
            self._block_play.forget()

    @property
    def over(self) -> bool:
        """``game.over``."""
        player = self._block_play
        return self._game.over if player is None else player.over(self._game)

    @property
    def winner(self) -> int | None:
        """``game.state.winner``."""
        player = self._block_play
        if player is None:
            return self._game.state.winner
        return player.winner(self._game)

    @property
    def decision_player(self) -> int:
        """``game.decision_player``."""
        player = self._block_play
        if player is None:
            return self._game.decision_player
        return player.decision_player(self._game)

    # ------------------------------------------------------------------
    # Between two moves
    # ------------------------------------------------------------------
    def rest(self, deep: bool = False) -> bool:
        """Take little memory until somebody asks for the game or plays on, which then
        works as before. The objects of the game are other ones then.

        ``deep``: even less, for a game that may wait for long. That takes about 0.1 ms
        more, because it finds out how often the random numbers were drawn.

        Returns False if that is not possible now: nothing has changed in that case."""
        if self.rests:
            if deep:
                resting, _plays, names, values = self._resting
                self._put_random_numbers(drawn, resting.game, dict(zip(names, values)))
            return True
        game, player = self._game, self._block_play
        if game is None:
            return False
        plays = player is not None
        over = game.over if player is None else player.over(game)
        resting = (player if plays else BlockPlay()).rest(game)
        if resting is None:
            return False
        self._game = self._block_play = None
        if not over:  # else nobody lists them again
            self._choices = self._settled = None
        attributes = self.__dict__
        if deep:
            self._put_random_numbers(drawn, game, attributes)
        for name, value in _new_books().items():
            if attributes[name] == value:
                del attributes[name]
        names = _shared_names(tuple(attributes))
        self.__dict__ = {
            "_resting": (resting, plays, names, tuple(attributes.values()))
        }
        return True

    @property
    def rests(self) -> bool:
        """Whether that is so now."""
        return "_resting" in self.__dict__

    def __getattr__(self, name: str):
        """Whatever :meth:`rest` has put away. This is only called for what is not
        there."""
        if "_resting" in self.__dict__:
            self._wake()
            if name in self.__dict__:
                return self.__dict__[name]
        raise AttributeError(f"{type(self).__name__!r} has no attribute {name!r}")

    @staticmethod
    def _put_random_numbers(how, game: Game, attributes: dict) -> None:
        """Replace the generators of the game by ``how(generator, seed)``: ``drawn``."""
        seed, selectors = attributes["seed"], attributes["selectors"]
        game.rng = how(game.rng, seed)
        if type(selectors) is SeededSelectors:
            selectors._rng = how(selectors._rng, selectors.seed)
        if attributes["_own_payment_agent"]:
            agent = attributes["payment_agent"]
            for one in getattr(agent, "agents", (agent,)):
                if hasattr(one, "rng"):
                    one.rng = how(one.rng, seed)

    def _wake(self) -> None:
        """Be again as before :meth:`rest`."""
        changed = self.__dict__
        resting, plays, names, values = changed.pop("_resting")
        attributes = _new_books()
        attributes.update(zip(names, values))
        attributes.update(changed)
        self.__dict__ = attributes
        if type(resting.game.rng) is Drawn:
            self._put_random_numbers(
                lambda rng, _seed: again(rng), resting.game, attributes
            )
        player = BlockPlay()
        player.wake(resting)
        self._game = resting.game
        if plays:
            self._block_play = player
        else:
            player.refresh(self._game)

    @property
    def _actions(self) -> list:
        """The current actions, listed when somebody asks for them."""
        if self._choices is None:
            self._choices = self._decision_actions()
        return self._choices

    @_actions.setter
    def _actions(self, value: list | None) -> None:
        self._choices = value

    def __getstate__(self) -> dict:
        """What ``copy`` and ``pickle`` take: the game as it is now."""
        game, actions = self.game, self._actions
        return {**self.__dict__, "_choices": actions, "_game": game}

    def clone_for(self, memo: dict) -> FFTCGAECEnv:
        """The same for ``clone``."""
        if self._game is not None and not self.over:
            self._actions  # pylint: disable=pointless-statement
        self.game  # pylint: disable=pointless-statement
        return copy_attributes(self, memo)

    def hand_card(self, seat: int, index: int) -> Card:
        """``game.state.players[seat].hand[index]``."""
        player = self._block_play
        if player is None:
            return self._game.state.players[seat].hand[index]
        return player.hand_card(self._game, seat, index)

    # ------------------------------------------------------------------
    # The current choices as numbers, for whoever scores them without looking at the
    # objects of the game (``flat/play.py``)
    # ------------------------------------------------------------------
    def _numbered(self) -> BlockPlay | None:
        """The player, if nobody has asked for the list of actions yet."""
        if (
            self._choices is not None
            or self._party_pick is not None
            or self.action_mode != "base"
            or not (self.sequential_discards and self.sequential_parties)
        ):
            return None
        return self._block_play

    def count_actions(self) -> int:
        """``len(self.legal_actions)``."""
        player = self._numbered()
        count = 0 if player is None else player.choices(self._picked_discards)
        return count or len(self._actions)

    def choice_codes(self) -> list[int] | None:
        """For each of the legal actions a number that says which it is
        (``BlockPlay.choice_codes``), or None if only the actions themselves do."""
        player = self._numbered()
        return None if player is None else player.choice_codes(self._picked_discards)

    def look_at_actions(self) -> list:
        """``legal_actions``, for somebody who goes on with their numbers after that."""
        listed = self._choices
        actions, self._choices = self._actions, listed
        return actions

    def facts(self, seat: int) -> array | None:
        """What ``seat`` may know about the state and the current choices
        (``flat/facts.py``), or None if the objects have to say it."""
        player = self._numbered()
        if player is None:
            return None
        sees = REVEAL_MODES.index(self.reveal_modes[seat])
        return player.facts(self._game, self._picked_discards, seat, sees)

    def position(self, seat: int) -> tuple[array, array] | None:
        """What a network that plays ``seat`` sees of the current choices and of the
        state, or None if the objects have to say it, or it is not its turn."""
        player = self._numbered()
        if player is None:
            return None
        return player.position(self._game, self._picked_discards, seat)

    @property
    def printings(self) -> Printings | None:
        """What the numbers for cards in :meth:`facts` and :meth:`position` mean."""
        return self._block_play.bridge.printings

    # ------------------------------------------------------------------
    @property
    def action_spaces(self) -> dict:
        """Action space of every agent."""
        if self._action_spaces is None:
            self._action_spaces = {
                agent: spaces.Discrete(MAX_ACTIONS) for agent in self.possible_agents
            }
        return self._action_spaces

    @action_spaces.setter
    def action_spaces(self, value: dict) -> None:
        self._action_spaces = value

    @property
    def observation_spaces(self) -> dict:
        """Observation space of every agent."""
        if self._observation_spaces is None:
            size = INFO_SET_SIZE if self.observation_type == "info_set" else OBS_SIZE
            self._observation_spaces = {
                agent: spaces.Dict(
                    {
                        "observation": spaces.Box(
                            low=-1e6, high=1e6, shape=(size,), dtype=np.float32
                        ),
                        "action_mask": spaces.Box(
                            low=0, high=1, shape=(MAX_ACTIONS,), dtype=np.int8
                        ),
                    }
                )
                for agent in self.possible_agents
            }
        return self._observation_spaces

    @observation_spaces.setter
    def observation_spaces(self, value: dict) -> None:
        self._observation_spaces = value

    def observation_space(self, agent):
        return self.observation_spaces[agent]

    def action_space(self, agent):
        return self.action_spaces[agent]

    def observe(self, agent):
        assert self.game is not None
        state = self.game.state
        me = self.possible_agents.index(agent)
        mine = state.players[me]
        theirs = state.players[1 - me]

        mask = np.zeros(MAX_ACTIONS, dtype=np.int8)
        if agent == self.agent_selection:
            mask[: len(self._actions)] = 1

        if self.observation_type == "info_set":
            observation = info_set_observation(self.game, me, self.reveal_modes[me])
            return {"observation": observation, "action_mask": mask}

        observation = np.array(
            [
                float(len(mine.hand)),
                float(len(mine.deck)),
                float(mine.damage),
                float(len(mine.forwards)),
                float(len(mine.backups)),
                float(sum(self.game.power_of(forward) for forward in mine.forwards)),
                float(len(theirs.hand)),
                float(len(theirs.deck)),
                float(theirs.damage),
                float(len(theirs.forwards)),
                float(len(theirs.backups)),
                float(sum(self.game.power_of(forward) for forward in theirs.forwards)),
            ],
            dtype=np.float32,
        )

        return {"observation": observation, "action_mask": mask}

    @property
    def legal_actions(self) -> list:
        """The actions behind the current action mask, in index order."""
        return list(self._actions)

    # ------------------------------------------------------------------
    def reset(self, seed=None, options=None) -> None:
        if seed is not None:
            self.seed = seed

        self.close()  # a renderer draws the one game it was made for
        selector_kwargs = {}
        if self.selectors is not None:
            if self.selectors.needs_reseed:
                self.selectors.reseed(self.seed)
            selector_kwargs = self.selectors.game_kwargs()
        if self._own_payment_agent:
            self.payment_agent = (
                self.selectors.make_payment_agent(self.seed)
                if self.selectors is not None
                else RandomAgent(self.seed)
            )
        self._picked_discards = []
        self._party_pick = None
        self._party_options = []
        self._settled = None
        self._block_play = BlockPlay() if plays_on_block() else None
        self._game = Game(
            self.decks,
            names=self.possible_agents,
            seed=self.seed,
            rules=self.rules,
            first_player=self.first_player,
            auto_start=self.mulligan_agent is None,
            **selector_kwargs,
        )
        if self.selectors is not None:
            self.selectors.install_multi_target(self.game)
        if self.mulligan_agent is not None:
            self.game.offer_mulligans(self.mulligan_agent)
            self.game.start()
        self.agents = self.possible_agents[:]
        self.rewards = {agent: 0 for agent in self.agents}
        self._cumulative_rewards = {agent: 0 for agent in self.agents}
        self.terminations = {agent: False for agent in self.agents}
        self.truncations = {agent: False for agent in self.agents}
        self.infos = {agent: {} for agent in self.agents}

        self._agent_selector = AgentSelector(self.agents)
        self._agent_selector.reset()
        self.agent_selection = self.possible_agents[self.game.decision_player]
        self._actions = self._decision_actions()

    def simulate(self) -> None:
        """Make this copy one that only a search plays on. Every action comes from
        its own legal actions and payments, nothing else changes its game, and
        nobody reads the game's log: it is not complete from here on."""
        self.play_trusted()
        if self._block_play is not None:
            self._block_play.silence()

    def replaced_in_simulations(self) -> dict:
        """For ``clone``: what a copy for :meth:`simulate` gets instead. Its log
        starts empty. The search gives it other random numbers and another payment
        agent, so these are not copied, and ``advance`` neither reads nor changes
        the decks and PettingZoo's bookkeeping, so they are shared."""
        game = self.game
        replaced = {id(game.state.log): [], id(game.rng): UNUSED_RNG}
        replaced[id(self.payment_agent)] = None
        numbers = getattr(self.selectors, "_rng", None)
        if numbers is not None:
            replaced[id(numbers)] = numbers
        replaced[id(self._cumulative_rewards)] = {}  # the one that is changed
        for shared in (
            self.decks,
            self.reveal_modes,
            self.possible_agents,
            self.agents,
            self.rewards,
            self.terminations,
            self.truncations,
            self.infos,
            self._agent_selector,
        ):
            replaced[id(shared)] = shared
        return replaced

    def copy_to_simulate(self) -> FFTCGAECEnv:
        """A copy after :meth:`simulate`, for a search. It has to come to its end before
        anybody plays on here. If this game is played on its block, that is all that is
        copied: the copy gets objects when it needs them."""
        replaced = self.replaced_in_simulations()
        player, game = self._block_play, self._game
        if (
            player is None
            or not (self.trusted and player.lazy and player.current)
            or player.over(game)
            or game.recorder is not None
            or ACTIVATED_ABILITIES
        ):
            copy = clone(self, replaced)
        else:
            replaced[id(player)] = player.copied(game, replaced)
            copy_shell(game, replaced)
            if self._choices is not None:
                replaced[id(self._choices)] = None  # listed when somebody asks
            copy = copy_attributes(self, replaced)
        # Every simulated action comes from the copy's own legal actions.
        copy.simulate()
        return copy

    def has_no_objects(self) -> bool:
        """Whether this copy (:meth:`copy_to_simulate`) can :meth:`start_again`."""
        return self._block_play is not None and self._block_play.has_no_objects()

    def start_again(self, env: FFTCGAECEnv) -> bool:
        """Be a new copy of ``env``, as ``env.copy_to_simulate()`` made this one, for a
        tenth of the time. False if that cannot be."""
        player, like = self._block_play, env._block_play
        if player is None or like is None or not player.start_again(like):
            return False
        self._picked_discards = env._picked_discards[:]
        self._party_options = env._party_options
        picked = env._party_pick
        self._party_pick = None if picked is None else picked[:]
        self._choices = self._settled = None
        return True

    def redeal(self, observer: int, rng: random.Random, reveal_mode: str) -> int | None:
        """``ismcts.determinize`` of the game, or None if somebody has to do that with
        its objects."""
        player = self._block_play
        if player is None or not (player.current and player.behind):
            return None
        return player.redeal(observer, rng, reveal_mode == "persist")

    def choose_with(self, seed: int, selectors, payment_agent) -> None:
        """What the rest of the game gets its random numbers and choices from.
        ``selectors``: None for those that it has."""
        if self.has_no_objects():
            self._block_play.bridge.seed = seed  # most simulations draw none
        else:
            self._game.rng = random.Random(seed)
        if selectors is not None:
            selectors.install(self._game)
            self.selectors = selectors
        self.payment_agent = payment_agent

    def play_trusted(self) -> None:
        """Skip what only matters when actions come from elsewhere, or when
        something else changes the game: from here on, neither is the case.

        Whoever looks at the game must take it from ``self.game`` after each move:
        its objects are only brought up to date there."""
        self.trusted = True
        if self._block_play is not None:
            self._block_play.lazy = True

    def _decision_actions(self):
        """The current discrete actions.

        Payment mode exposes each explicit payment choice as a distinct
        action; base mode exposes ``Game.legal_actions()`` and pays later.
        A pending hand-limit discard becomes one ``DiscardOne`` per card
        still in hand and not yet picked (``sequential_discards``).
        """
        player, game = self._block_play, self._game
        assert game is not None
        settled, self._settled = self._settled, None
        if self.sequential_discards and (
            game.state.hand_discard_pending
            if player is None
            else player.discarding(game)
        ):
            if player is None:
                count = len(game.state.players[game.state.turn_player].hand)
            else:
                count = player.hand_size(game, player.decision_player(game))
            return [
                DiscardOne(index)
                for index in range(count)
                if index not in self._picked_discards
            ]
        if self._party_pick is not None:
            return self._party_build_actions()
        if settled is None and player is not None and player.behind:
            settled = player.actions()
        legal = settled if settled is not None else self.game.legal_actions()
        if self.sequential_parties:
            legal = self._bundle_parties(legal)
        if self.action_mode == "base":
            if len(legal) > MAX_ACTIONS:
                raise RuntimeError(
                    f"Legal actions exceed the AEC action space ({len(legal)} > {MAX_ACTIONS})"
                )
            return legal
        actions = []
        for action in legal:
            if isinstance(action, (PlayCard, ActivateAbility)):
                payer = (
                    action.source.player
                    if isinstance(action, ActivateAbility)
                    else self.game.decision_player
                )
                actions.extend(
                    replace(action, payment=payment)
                    for payment in self.game.payment_options_for_spec(
                        self.game.payment_spec_for_action(action),
                        include_extra_sources=True,
                        limit=1024,
                        player_index=payer,
                    )
                )
            else:
                actions.append(action)
        if len(actions) > MAX_ACTIONS:
            raise RuntimeError(
                f"Payment choices exceed the AEC action space ({len(actions)} > {MAX_ACTIONS})"
            )
        return actions

    @property
    def party_options(self) -> list[tuple[int, ...]]:
        """Legal parties behind the current PartyStart (sorted indices)."""
        if self._choices is None:
            self._choices = self._decision_actions()
        return list(self._party_options)

    @property
    def party_picked(self) -> tuple[int, ...] | None:
        """Members picked so far, or None when no party is being formed."""
        return None if self._party_pick is None else tuple(self._party_pick)

    def _bundle_parties(self, legal: list) -> list:
        """Replace every PartyAttack with one PartyStart at the first's slot."""
        parties = [a for a in legal if isinstance(a, PartyAttack)]
        if not parties:
            self._party_options = []
            return legal
        self._party_options = [tuple(sorted(a.forward_indices)) for a in parties]
        out = []
        for action in legal:
            if not isinstance(action, PartyAttack):
                out.append(action)
            elif action is parties[0]:
                members = sorted({i for option in self._party_options for i in option})
                out.append(PartyStart(tuple(members)))
        return out

    def _party_build_actions(self) -> list:
        """PartyAdd for each Forward that keeps a legal party reachable, and
        PartyDeclare when the picked members already form a legal party."""
        picked = set(self._party_pick or ())
        reachable = [
            option for option in self._party_options if picked.issubset(option)
        ]
        additions = sorted({i for option in reachable for i in option} - picked)
        actions: list = [
            PartyAdd(index, tuple(sorted(picked | {index}))) for index in additions
        ]
        current = tuple(sorted(picked))
        if current in self._party_options:
            actions.append(PartyDeclare(current))
        return actions

    def step(self, action: int) -> None:
        if (
            self.terminations[self.agent_selection]
            or self.truncations[self.agent_selection]
        ):
            return self._was_dead_step(action)

        applied = self.advance(action)
        if applied:
            if self.over:
                rewards = {agent: 0 for agent in self.agents}
                winner = self.game.state.winner
                if winner is not None:
                    winner = self.possible_agents[winner]
                    for agent in self.agents:
                        rewards[agent] = 1 if agent == winner else -1
                self.rewards = rewards
                self.terminations = {agent: True for agent in self.agents}
            else:
                self.agent_selection = self.possible_agents[self.decision_player]
        self._accumulate_rewards()

        if applied and self.render_mode == "human":
            self.render()

    def advance(self, action: int) -> bool:
        """Play ``action`` without PettingZoo's bookkeeping (whose turn it is,
        rewards, terminations): all that a search's simulations need.

        Returns False while the action is one of several that together make a
        game action (a party, a hand-limit discard) and more must follow.
        """
        game, player = self._game, self._block_play
        assert game is not None
        picked = self._picked_discards
        numbered = self._numbered()
        if numbered is not None and 0 <= action < numbered.choices(picked):
            before = len(picked)
            if numbered.choose(game, action, picked, self.payment_agent):
                self._party_options = []
                if picked:
                    self._picked_discards = []
                self._list_actions()
                return True
            if len(picked) > before:
                return False
        actions = self._actions
        if action >= len(actions):
            raise ValueError(f"Illegal action index: {action}")

        chosen = actions[action]
        if isinstance(chosen, (PartyStart, PartyAdd)):
            if isinstance(chosen, PartyStart):
                self._party_pick = []
            else:
                self._party_pick.append(chosen.forward_index)
            self._actions = self._decision_actions()
            return False
        if isinstance(chosen, PartyDeclare):
            chosen = PartyAttack(chosen.forward_indices)
            self._party_pick = None
            self._party_options = []
        elif isinstance(chosen, DiscardOne):
            self._picked_discards.append(chosen.hand_index)
            state = self.game.state
            hand = state.players[state.turn_player].hand
            excess = len(hand) - game.rules.hand_limit
            if len(self._picked_discards) < excess:
                self._actions = self._decision_actions()
                return False
            chosen = DiscardToHandLimit(tuple(sorted(self._picked_discards)))
            self._picked_discards = []
        elif isinstance(chosen, (PlayCard, ActivateAbility)) and chosen.payment is None:
            if player is not None and self.trusted and player.current:
                chosen = player.pay(game, chosen, self.payment_agent)
            else:
                chosen = self.payment_agent.choose_payment(self.game, chosen)
        # A choice made in several steps does not change the game, so its
        # decision player is still the agent whose turn it is.
        if player is None:
            game.apply(chosen, game.decision_player, self.trusted)
        else:
            player.apply(game, chosen, self.trusted)
        self._list_actions()
        return True

    def discard(self) -> None:
        """Take apart the game of a copy that nobody will look at again."""
        discard(self._game)
        if self._block_play is not None:
            self._block_play.release()

    def _list_actions(self) -> None:
        """Have the actions listed after a move, unless the game is over."""
        game, player = self._game, self._block_play
        # Nothing has touched the game since it settled priority, so the legal
        # actions that were found then are still current.
        if player is None:
            if not game.over:
                self._settled = game.take_settled_actions()
                self._actions = self._decision_actions()
        elif not player.over(game):
            if player.lazy:
                self._actions = None  # until somebody asks
            else:
                self._settled = player.actions()
                self._actions = self._decision_actions()

    def random_moves(self, first, second, steps: int, limit: int) -> int:
        """Play on as with a ``RandomPolicy`` in each seat, whose random numbers
        are ``first`` and ``second``: the same moves, faster than one at a time.

        ``steps`` were played so far, and no more than ``limit`` will be. Returns
        the steps so far. The game need not be over then: the policy of the next
        decision has to make it itself, with :meth:`advance`."""
        player = self._block_play
        if (
            player is None
            or not (self.trusted and player.lazy)
            or self.action_mode != "base"
            or not (self.sequential_discards and self.sequential_parties)
            or self._party_pick is not None
            or self._picked_discards
        ):
            return steps
        played = player.random_moves(
            self._game, first, second, self.payment_agent, steps, limit
        )
        if played != steps:
            self._party_options = []
            self._list_actions()
        return played

    # ------------------------------------------------------------------
    def render(self):
        if self.render_mode is None:
            gymnasium.logger.warn(
                "You are calling render() without specifying any render mode."
            )
            return None
        assert self.game is not None
        viewer = self.viewer
        if viewer is None:
            # Default: render for the agent whose turn it is to act.
            viewer = self.possible_agents.index(self.agent_selection)
        mode = self.reveal_modes[viewer]
        if self.renderer is None:
            from ..engine.render import PygameRenderer

            self.renderer = PygameRenderer(
                self.game,
                render_mode=self.render_mode,
                reveal_mode=mode,
                viewer=viewer,
            )
        self.renderer.inner.set_visibility(viewer=viewer, reveal_mode=mode)
        return self.renderer.render()

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None


def env(
    decks: Sequence[Sequence[Card]],
    render_mode: str | None = None,
    seed: int | None = None,
    rules: GameRules | None = None,
    reveal_all: bool | Iterable | Mapping = False,
    viewer: int | str | None = None,
    **options,
) -> FFTCGAECEnv:
    """Build the env; ``options`` are the keyword-only harness options."""
    return FFTCGAECEnv(
        decks,
        render_mode=render_mode,
        seed=seed,
        rules=rules,
        reveal_all=reveal_all,
        viewer=viewer,
        **options,
    )
