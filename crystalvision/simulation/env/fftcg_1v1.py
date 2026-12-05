from typing import List

import pygame
import numpy as np
import pandas as pd
import gymnasium
from gymnasium import spaces
from gymnasium.utils import EzPickle
from pettingzoo.classic.rlcard_envs.rlcard_base import RLCardBase
from pettingzoo.utils import wrappers
import rlcard

from .render import FFTCG1v1Render

from rlcard.envs.registration import register

register(
    env_id="fftcg_1v1",
    entry_point="crystalvision.simulation.envs.fftcg:FFTCGRLCardEnv",
)


def env(**kwargs):
    env = FFTCGEnv(**kwargs)
    # env = wrappers.TerminateIllegalWrapper(env, illegal_reward=-1)
    env = wrappers.AssertOutOfBoundsWrapper(env)
    env = wrappers.OrderEnforcingWrapper(env)
    return env


class FFTCGEnv(RLCardBase, EzPickle):
    metadata = {
        "name": "fftcg_1v1",
        "render_modes": ["human"],
        "is_parallelizable": False,
        "render_fps": 1,
    }

    def __init__(
        self,
        decks: List[pd.DataFrame],
        opponents_hand_visible: bool | None = False,
        render_mode: str | None = None,
        screen_height: int | None = 1200,
        **kwargs,
    ):
        num_players = len(decks)
        if num_players != 2:
            raise RuntimeError("Only 2 players are supported in fftcg_1v1")

        EzPickle.__init__(
            self,
            render_mode=render_mode,
        )
        self._opponents_hand_visible = opponents_hand_visible
        self._decks = decks
        num_planes = 5 if self._opponents_hand_visible else 4
        obs_shape = (num_planes, 52)
        # RLCardBase.__init__(self, "fftcg_1v1", num_players, (num_planes, 52))
        self.name = "fftcg_1v1"
        self.num_players = num_players
        self.showdown_mode: bool = kwargs.get("showdown_mode", False)

        self.env = rlcard.make(
            "fftcg_1v1",
            {
                "allow_step_back": False,
                "seed": None,
                "game_num_players": num_players,
                "decks": decks,
                "showdown_mode": self.showdown_mode,
            },
        )
        self.screen = None
        if not hasattr(self, "agents"):
            self.agents = [f"player_{i}" for i in range(num_players)]
        self.possible_agents = self.agents[:]

        dtype = self.env.reset()[0]["obs"].dtype
        if dtype == np.dtype(np.int64):
            self._dtype = np.dtype(np.int8)
        elif dtype == np.dtype(np.float64):
            self._dtype = np.dtype(np.float32)
        else:
            self._dtype = dtype

        self.observation_spaces = self._convert_to_dict(
            [
                spaces.Dict(
                    {
                        "observation": spaces.Box(
                            low=0.0, high=1.0, shape=obs_shape, dtype=self._dtype
                        ),
                        "action_mask": spaces.Box(
                            low=0, high=1, shape=(self.env.num_actions,), dtype=np.int8
                        ),
                    }
                )
                for _ in range(self.num_agents)
            ]
        )
        self.action_spaces = self._convert_to_dict(
            [spaces.Discrete(self.env.num_actions) for _ in range(self.num_agents)]
        )

        self.render_mode = render_mode
        self.renderer = None
        self.screen_height = screen_height
        # self.save_states = None  # Used for rendering when agents are terminated.

        # self.agents = [f"player_{i}" for i in range(num_players)]
        # self.possible_agents = self.agents[:]
        # self.agent_selection = self.agents[0]
        # self.infos = defaultdict(dict)
        # self._cumulative_rewards = defaultdict(int)
        # self.terminations = defaultdict(bool)
        # self.truncations = defaultdict(bool)
        # self.action_spaces = defaultdict(lambda: spaces.Discrete(1))

        if self.render_mode == "human":
            self.clock = pygame.time.Clock()

    def __repr__(self) -> str:
        game = f"<FFTCGEnv {self.env}"
        if self.showdown_mode:
            game += " (showdown mode)"
        game += ">"
        return game

    def __str__(self) -> str:
        return repr(self)

    def _seed(self, seed=None):
        config = {
            "allow_step_back": False,
            "seed": seed,
            "game_num_players": self.num_players,
            "decks": self._decks,
            "showdown_mode": self.showdown_mode,
        }
        self.env = rlcard.make(self.name, config)

    def render(self):
        if self.render_mode is None:
            gymnasium.logger.warn(
                "You are calling render method without specifying any render mode."
            )
            return

        if self.renderer is None:
            pygame.init()

            self.renderer = FFTCG1v1Render(
                self.screen_height, render_mode=self.render_mode
            )

        self.renderer.render(
            self.env.game.get_state(self._name_to_int(self.possible_agents[0])),
            self.env.game.get_state(self._name_to_int(self.possible_agents[1])),
        )

        if self.render_mode == "human":
            pygame.display.update()
            self.clock.tick(self.metadata["render_fps"])

        observation = np.array(pygame.surfarray.pixels3d(self.renderer.screen))

        return (
            np.transpose(observation, axes=(1, 0, 2))
            if self.render_mode == "rgb_array"
            else None
        )

    def observe(self, agent):
        obs = self.env.get_state(self._name_to_int(agent))
        observation = obs["obs"].astype(self._dtype)

        legal_moves = self.next_legal_moves
        action_mask = np.zeros(self.env.num_actions, "int8")
        for i in legal_moves:
            action_mask[i] = 1

        return {"observation": observation, "action_mask": action_mask}
