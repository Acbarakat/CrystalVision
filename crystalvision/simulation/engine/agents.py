"""Simple agents for the basic FFTCG engine."""

from __future__ import annotations

import random
from typing import Sequence

from .actions import Action


class RandomAgent:
    """Choose uniformly from the legal actions."""

    def __init__(self, seed: int | None = None) -> None:
        self.rng = random.Random(seed)

    def choose(self, game, actions: Sequence[Action]) -> Action:
        return self.rng.choice(list(actions))

    def choose_mulligan(self, game, player_index: int) -> bool:
        """Mulligan a hand with no zero-cost play, without seeing another hand."""
        return not any(card.cost == 0 for card in game.state.players[player_index].hand)


class HumanAgent:
    """Prompt for an action on the terminal."""

    def choose(self, game, actions: Sequence[Action]) -> Action:
        print(game.render())
        for index, action in enumerate(actions):
            print(f"  [{index}] {action}")

        while True:
            try:
                choice = int(input("Choose an action: "))
                return actions[choice]
            except (ValueError, IndexError):
                print("Invalid choice, try again.")
