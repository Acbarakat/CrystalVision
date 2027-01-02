"""What PettingZoo's AEC API asks for on top of ``pettingzoo.GameEnv``: its base class,
spaces, observations and the steps of a player whose game is over.

Import the names from ``envs.pettingzoo``, which loads this module, and with it
PettingZoo and Gymnasium, only when somebody asks for one of them.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import numpy as np
from gymnasium import spaces
from pettingzoo import AECEnv

from ..engine.cards import Card
from ..engine.rules import Game, GameRules
from .pettingzoo import (
    DEFAULT_REVEAL_MODE,
    INFO_SET_PHASES,
    INFO_SET_SIZE,
    MAX_ACTIONS,
    OBS_SIZE,
    GameEnv,
    first_player_of,
    opponent_hand_known,
)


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

    phase = [float(state.phase is value) for value in INFO_SET_PHASES]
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


class FFTCGAECEnv(GameEnv, AECEnv):
    """Two-player FFTCG environment for PettingZoo's AEC API."""

    metadata = {
        "render_modes": ["human", "rgb_array"],
        "name": "fftcg_v0",
        "is_parallelizable": False,
        "render_fps": 2,
    }

    #: Built on first use: self-play and search never read them.
    _action_spaces: dict | None = None
    _observation_spaces: dict | None = None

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

    def step(self, action: int | None) -> None:
        if (
            self.terminations[self.agent_selection]
            or self.truncations[self.agent_selection]
        ):
            self._was_dead_step(action)
        else:
            super().step(action)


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
