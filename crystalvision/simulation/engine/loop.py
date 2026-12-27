"""The loop of a game: list the legal actions, let somebody choose, apply the choice.

:class:`Loop` plays the same game as ``game.legal_actions()`` and ``game.apply(...)``,
but on the game's block where that is faster (``flat/play.py``). While it does, nothing
else may change the game, though anybody may look at it.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

from .flat.play import BlockPlay, plays_on_block
from .rules import Game


class Loop:
    """Plays the moves of ``game``."""

    def __init__(self, game: Game) -> None:
        self.game = game
        self.player: BlockPlay | None = None
        if plays_on_block():
            self.player = BlockPlay()
            self.player.alone = True

    def legal_actions(self) -> list:
        """``game.legal_actions()``."""
        actions = None if self.player is None else self.player.actions()
        return self.game.legal_actions() if actions is None else list(actions)

    def apply(self, action: Any, player_index: int | None = None) -> None:
        """``game.apply(action, player_index)``."""
        game, player = self.game, self.player
        if (
            player is None
            or game.over
            or (player_index is not None and player_index != game.decision_player)
        ):
            game.apply(action, player_index=player_index)
            if player is not None:
                player.forget()
        else:
            player.apply(game, action)


def play(
    game: Game,
    agents: Sequence,
    limit: int,
    after: Callable[[Any], Any] | None = None,
) -> int:
    """Let ``agents[seat].choose(game, actions)`` play until the game is over or
    ``limit`` actions were applied. Returns how many were.

    ``after(action)`` is called after each; the loop ends if it returns True."""
    loop, steps = Loop(game), 0
    while not game.over and steps < limit:
        if loop.player is not None and after is None:
            moved = loop.player.agent_moves(game, agents, limit - steps)
            if moved:
                steps += moved
                continue
        actions = loop.legal_actions()
        if not actions:
            break
        seat = game.decision_player
        action = agents[seat].choose(game, actions)
        loop.apply(action, seat)
        steps += 1
        if after is not None and after(action):
            break
    return steps
