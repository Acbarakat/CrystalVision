"""Simple agents for the basic FFTCG engine."""

from __future__ import annotations

import random
from typing import Sequence

from dataclasses import replace

from .actions import Action, PlayCard
from .abilities import ActivateAbility


class RandomAgent:
    """Choose uniformly from the legal actions."""

    def __init__(self, seed: int | None = None) -> None:
        self.rng = random.Random(seed)

    def choose(self, game, actions: Sequence[Action]) -> Action:
        action = self.rng.choice(list(actions))
        if isinstance(action, (PlayCard, ActivateAbility)):
            return self.choose_payment(game, action)
        return action

    def choose_payment(self, game, action: PlayCard | ActivateAbility):
        """Choose one explicit legal source/declaration/payment combination."""
        options = game.payment_options_for_action(action)
        if not options:
            raise ValueError(f"No legal payment available for {action!r}")
        return replace(action, payment=self.rng.choice(options))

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
                action = actions[choice]
                if isinstance(action, (PlayCard, ActivateAbility)):
                    return self.choose_payment(game, action)
                return action
            except (ValueError, IndexError):
                print("Invalid choice, try again.")

    def choose_payment(self, game, action):
        options = game.payment_options_for_action(action)
        if not options:
            raise ValueError("No legal payment options")
        for index, payment in enumerate(options):
            print(f"  [{index}] {format_payment(game, action, payment)}")
        while True:
            try:
                choice = int(input("Choose payment: "))
                return replace(action, payment=options[choice])
            except (ValueError, IndexError):
                print("Invalid payment, try again.")


def format_payment(game, action, payment) -> str:
    payer = (
        action.source.player
        if isinstance(action, ActivateAbility)
        else game.decision_player
    )
    player = game.state.players[payer]
    produced = []
    produced.extend(
        f"Backup {index + 1} -> {element}"
        for index, element in zip(payment.backups, payment.backup_elements)
    )
    produced.extend(
        f"discard {player.hand[index].code} -> 2 {element}"
        for index, element in zip(payment.discards, payment.discard_elements)
    )
    spent = ", ".join(payment.spent_cp) or "no CP"
    special = (
        f"; discard {player.hand[payment.special_discard].code} for Special cost"
        if payment.special_discard is not None
        else ""
    )
    if payment.cost_discard is not None:
        special += f"; discard {player.hand[payment.cost_discard].code} as cost"
    generated = "; ".join(produced) or "no sources"
    unused = (
        sum(1 if index in payment.backups else 0 for index in payment.backups)
        + sum(2 for _ in payment.discards)
        - len(payment.spent_cp)
    )
    suffix = f" ({unused} CP expires)" if unused else ""
    return f"{generated}; spend {spent}{suffix}{special}"
