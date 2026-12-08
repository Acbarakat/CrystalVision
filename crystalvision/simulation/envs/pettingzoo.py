"""PettingZoo AEC environment wrapping the basic FFTCG engine.

The observation is a small numeric summary of the game plus an action mask;
the action space is a padded Discrete space over the legal actions.

Rendering is no-reveal by default (issue #19, FFTCG CR ver.3.3): each frame
shows only what the currently selected agent's seat may see, or a fixed
seat when ``viewer`` (a seat index or agent name) is given.
``reveal_all=True`` is the explicit debug/spectator opt-in that shows both
hands. Observations and action masks are unaffected.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Sequence

import gymnasium
import numpy as np
from gymnasium import spaces
from pettingzoo import AECEnv
from pettingzoo.utils.agent_selector import AgentSelector

from ..engine.cards import Card
from ..engine.abilities import ActivateAbility
from ..engine.actions import PlayCard
from ..engine.rules import Game, GameRules

MAX_ACTIONS = 1024
OBS_SIZE = 12
PLAYERS = ("player_0", "player_1")


class FFTCGAECEnv(AECEnv):
    """Two-player FFTCG environment for PettingZoo's AEC API."""

    metadata = {
        "render_modes": ["human", "rgb_array"],
        "name": "fftcg_v0",
        "is_parallelizable": False,
        "render_fps": 2,
    }

    def __init__(
        self,
        decks: Sequence[Sequence[Card]],
        render_mode: str | None = None,
        seed: int | None = None,
        rules: GameRules | None = None,
        reveal_all: bool = False,
        viewer: int | str | None = None,
    ) -> None:
        super().__init__()
        self.decks = decks
        self.rules = rules
        self.seed = seed
        self.render_mode = render_mode
        if isinstance(viewer, str):
            if viewer not in PLAYERS:
                raise ValueError(f"viewer must be one of {PLAYERS}, got {viewer!r}")
            viewer = PLAYERS.index(viewer)
        if viewer is not None and (
            isinstance(viewer, bool)
            or not isinstance(viewer, int)
            or not 0 <= viewer < len(PLAYERS)
        ):
            raise ValueError(
                f"viewer must be a seat index or agent name, got {viewer!r}"
            )
        self.reveal_all = reveal_all
        self.viewer = viewer

        self.possible_agents = list(PLAYERS)
        self.agents = list(PLAYERS)
        self.action_spaces = {
            agent: spaces.Discrete(MAX_ACTIONS) for agent in self.possible_agents
        }
        self.observation_spaces = {
            agent: spaces.Dict(
                {
                    "observation": spaces.Box(
                        low=-1e6, high=1e6, shape=(OBS_SIZE,), dtype=np.float32
                    ),
                    "action_mask": spaces.Box(
                        low=0, high=1, shape=(MAX_ACTIONS,), dtype=np.int8
                    ),
                }
            )
            for agent in self.possible_agents
        }

        self.game: Game | None = None
        self._actions = []
        self._agent_selector = AgentSelector(self.agents)
        self.agent_selection = self._agent_selector.reset()
        self.rewards = {agent: 0 for agent in self.agents}
        self._cumulative_rewards = {agent: 0 for agent in self.agents}
        self.terminations = {agent: False for agent in self.agents}
        self.truncations = {agent: False for agent in self.agents}
        self.infos = {agent: {} for agent in self.agents}
        self.renderer = None

    # ------------------------------------------------------------------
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

        mask = np.zeros(MAX_ACTIONS, dtype=np.int8)
        if agent == self.agent_selection:
            for index in range(len(self._actions)):
                mask[index] = 1

        return {"observation": observation, "action_mask": mask}

    # ------------------------------------------------------------------
    def reset(self, seed=None, options=None) -> None:
        if seed is not None:
            self.seed = seed

        self.game = Game(
            self.decks,
            names=self.possible_agents,
            seed=self.seed,
            rules=self.rules,
        )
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

    def _decision_actions(self):
        """Expose each explicit payment choice as a distinct discrete action."""
        assert self.game is not None
        actions = []
        for action in self.game.legal_actions():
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

    def step(self, action: int) -> None:
        if (
            self.terminations[self.agent_selection]
            or self.truncations[self.agent_selection]
        ):
            return self._was_dead_step(action)

        assert self.game is not None
        if action >= len(self._actions):
            raise ValueError(f"Illegal action index: {action}")

        player_index = self.possible_agents.index(self.agent_selection)
        self.game.apply(self._actions[action], player_index=player_index)

        if self.game.over:
            rewards = {agent: 0 for agent in self.agents}
            if self.game.state.winner is not None:
                winner = self.possible_agents[self.game.state.winner]
                for agent in self.agents:
                    rewards[agent] = 1 if agent == winner else -1
            self.rewards = rewards
            self.terminations = {agent: True for agent in self.agents}
        else:
            self.agent_selection = self.possible_agents[self.game.decision_player]
            self._actions = self._decision_actions()

        self._accumulate_rewards()

        if self.render_mode == "human":
            self.render()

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
        if self.renderer is None:
            from ..engine.render import PygameRenderer

            self.renderer = PygameRenderer(
                self.game,
                render_mode=self.render_mode,
                reveal_all=self.reveal_all,
                viewer=viewer,
            )
        self.renderer.inner.set_visibility(self.reveal_all, viewer)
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
    reveal_all: bool = False,
    viewer: int | str | None = None,
) -> FFTCGAECEnv:
    return FFTCGAECEnv(
        decks,
        render_mode=render_mode,
        seed=seed,
        rules=rules,
        reveal_all=reveal_all,
        viewer=viewer,
    )
