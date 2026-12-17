"""Simple agents for the basic FFTCG engine."""

from __future__ import annotations

import random
from typing import Sequence

from dataclasses import replace

from .actions import Action, Block, DiscardToHandLimit, PlayCard
from .abilities import ActivateAbility
from .state import Phase, Step


class RandomAgent:
    """Choose uniformly from the legal actions.

    The one exception is a defender one damage from losing: it never declines
    to block (or fails to turn a Monster into a blocking Forward) while a
    block is available, since an unblocked attack deals 1 damage and ends the
    game.
    """

    def __init__(self, seed: int | None = None) -> None:
        self.rng = random.Random(seed)

    def choose(self, game, actions: Sequence[Action]) -> Action:
        action = self.rng.choice(self._avoid_lethal_pass(game, list(actions)))
        if isinstance(action, (PlayCard, ActivateAbility)):
            return self.choose_payment(game, action)
        return action

    @staticmethod
    def _avoid_lethal_pass(game, actions: list[Action]) -> list[Action]:
        """Narrow ``actions`` to blocking ones when the next hit is lethal."""
        state = game.state
        blocking_step = state.step is Step.BLOCKER_DECLARATION
        # Defender priority before the block: after the attack is declared, or
        # while the turn player's Attack shortcut passes priority first (the
        # Main Phase / Attack Preparation Step), when conversion cannot wait.
        priority_window = state.step is Step.ATTACK_RESPONSE or (
            state.step is None
            and state.phase in (Phase.MAIN_1, Phase.ATTACK)
            and state.intent is not None
            and state.intent[0] == "attack"
        )
        defender_index = 1 - state.turn_player
        if not (blocking_step or priority_window):
            return actions
        if game.decision_player != defender_index:
            return actions
        defender = state.players[defender_index]
        if defender.damage < game.rules.damage_to_lose - 1:
            return actions

        if blocking_step:
            blocks = [action for action in actions if isinstance(action, Block)]
            return blocks or actions
        # Last chances to turn a Monster into a Forward that can block. Skip
        # them if a Forward can already block or a conversion is on the stack.
        attacker = state.attacker
        if state.stack or any(
            forward.is_forward
            and not forward.dull
            and (attacker is None or game._is_block_legal(attacker, forward))
            for forward in defender.forwards
        ):
            return actions
        conversions = [
            action
            for action in actions
            if isinstance(action, ActivateAbility)
            and action.source.player == defender_index
            and action.source.zone == "monsters"
            and "becomes a forward"
            in defender.monsters[action.source.index].card.text.lower()
        ]
        return conversions or actions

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
        if actions and all(isinstance(a, DiscardToHandLimit) for a in actions):
            return self.choose_discards(game, actions)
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

    def choose_mulligan(self, game, player_index: int) -> bool:
        """Show the opening hand and ask whether to replace it."""
        print(f"Opening hand of {game.state.players[player_index].name}:")
        for index, card in enumerate(game.state.players[player_index].hand):
            print(f"  [{index}] {card.code} {card.name} (cost {card.cost})")
        while True:
            answer = input("Keep this hand or mulligan? [k/m]: ").strip().lower()
            if answer in ("k", "keep"):
                return False
            if answer in ("m", "mulligan"):
                return True
            print("Answer k (keep) or m (mulligan).")

    def choose_discards(self, game, actions) -> DiscardToHandLimit:
        """Prompt for exactly the excess hand cards to discard (End Phase)."""
        hand = game.state.players[game.state.turn_player].hand
        count = len(actions[0].hand_indices)
        legal = {action.hand_indices: action for action in actions}
        for index, card in enumerate(hand):
            print(f"  [{index}] {card.code} {card.name}")
        while True:
            try:
                picked = tuple(
                    sorted(
                        int(part)
                        for part in input(
                            f"Discard {count} card(s), indices separated by spaces: "
                        ).split()
                    )
                )
                return legal[picked]
            except (ValueError, KeyError):
                print(f"Invalid discard; choose exactly {count} distinct cards.")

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
