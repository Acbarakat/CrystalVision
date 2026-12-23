"""A stateless scripted player for the record/replay tests.

Every choice is a pure function of ``(seed, game state, decision)``, so a game
resumed from a save continues exactly as the uninterrupted one would: no RNG
state has to survive the save. It drives actions, payments, mulligans and
every in-resolution selector.
"""

from __future__ import annotations

import random
from dataclasses import replace

from crystalvision.simulation.decks import load_deck
from crystalvision.simulation.engine.abilities import ActivateAbility
from crystalvision.simulation.engine.actions import PlayCard
from crystalvision.simulation.engine.cards import deck_cards, load_card_database
from crystalvision.simulation.engine.rules import Game, GameRules

DECKS = ("2016_FFVII", "2016_FFX")


class Scripted:
    """Chooses pseudo-randomly from a state-keyed RNG (see module doc)."""

    def __init__(self, seed: int) -> None:
        self.seed = seed
        self.calls: list[str] = []  # selector kinds consulted, for coverage

    def rng(self, game, tag: str, *extra) -> random.Random:
        state = game.state
        key = (self.seed, tag, len(state.log), state.turn, state.turn_player, *extra)
        return random.Random(repr(key))

    # -- the turn loop ---------------------------------------------------------
    def choose(self, game, actions):
        rng = self.rng(game, "action", len(actions), game.decision_player)
        # Prefer doing something over passing, so games reach combat and EX Burst.
        busy = [a for a in actions if type(a).__name__ not in ("Pass", "EndTurn")]
        pool = busy if busy and rng.random() < 0.8 else actions
        action = rng.choice(pool)
        if isinstance(action, (PlayCard, ActivateAbility)):
            options = game.payment_options_for_action(action)
            if options:
                action = replace(action, payment=rng.choice(options))
        return action

    def choose_mulligan(self, game, player_index: int) -> bool:
        return self.rng(game, "mulligan", player_index).random() < 0.5

    # -- in-resolution choices -------------------------------------------------
    def install(self, game) -> None:
        resolver = game.ability_resolver
        resolver.target_selector = self.target
        resolver.multi_target_selector = self.multi_target
        game.ex_burst_selector = self.ex_burst
        game.discard_selector = self.discard
        game.optional_selector = self.optional
        game.backup_overflow_selector = self.overflow
        game.search_choice_selector = self.search
        game.trigger_order_selector = self.trigger_order
        game.mode_selector = self.mode
        game.element_selector = self.element

    def _seen(self, kind: str) -> None:
        self.calls.append(kind)

    def target(self, game, controller, source, refs):
        self._seen("target")
        rng = self.rng(game, "target", controller, len(refs))
        if game.ability_resolver.target_declinable and rng.random() < 0.3:
            return None
        return rng.choice(refs)

    def multi_target(self, game, controller, source, refs, low, high):
        self._seen("multi_target")
        rng = self.rng(game, "multi", controller, len(refs), low, high)
        count = rng.randint(min(low, len(refs)), min(high, len(refs)))
        return tuple(rng.sample(list(refs), count))

    def ex_burst(self, game, player, card):
        self._seen("ex_burst")
        return self.rng(game, "ex", player, card.code).random() < 0.75

    def discard(self, game, player, hand):
        self._seen("discard")
        rng = self.rng(game, "discard", player, len(hand))
        if game.discard_optional and rng.random() < 0.4:
            return None
        return rng.randrange(len(hand)) if hand else None

    def optional(self, game, player, source):
        self._seen("optional")
        return self.rng(game, "optional", player).random() < 0.6

    def overflow(self, game, player, choices):
        self._seen("backup_overflow")
        rng = self.rng(game, "overflow", player, len(choices))
        return rng.choice(choices) if choices else None

    def search(self, game, controller, source, cards, requirement, required):
        self._seen("search_choice")
        rng = self.rng(game, "search", controller, len(cards))
        if not cards or (not required and rng.random() < 0.3):
            return None
        return rng.choice(cards)

    def trigger_order(self, game, controller, triggers):
        self._seen("trigger_order")
        rng = self.rng(game, "order", controller, len(triggers))
        order = list(range(len(triggers)))
        rng.shuffle(order)
        return order

    def mode(self, game, controller, source, labels):
        self._seen("mode")
        return self.rng(game, "mode", controller, len(labels)).randrange(len(labels))

    def element(self, game, player, source, elements):
        self._seen("element")
        return self.rng(game, "element", player).choice(list(elements))


def build_game(seed: int, decks=DECKS, *, rules: GameRules | None = None) -> Game:
    """A game of the two named decks, not yet started (mulligans are open)."""
    database = load_card_database()
    cards = [deck_cards(load_deck(name)["code"].tolist(), database) for name in decks]
    return Game(
        cards,
        names=("Player 1", "Player 2"),
        seed=seed,
        rules=rules or GameRules(max_turns=30),
        auto_start=False,
    )


def finish_opening(game: Game, script: Scripted) -> None:
    """Turn 0: each seat (first player first) decides its mulligan, then start.

    Safe to call again after a save in the middle of turn 0: a seat that
    already took its mulligan is skipped, and a seat that kept is asked again
    with the same state, so the stateless script answers the same.
    """
    if game.started:
        return
    first = game.state.turn_player
    for seat in (first, 1 - first):
        if not game._mulligans[seat] and script.choose_mulligan(game, seat):
            game.mulligan(seat)
    game.start()


def play(game: Game, script: Scripted, *, max_steps: int = 2000) -> int:
    """Turn 0, then actions until the game ends."""
    finish_opening(game, script)
    return play_on(game, script, max_steps=max_steps)


def play_on(game: Game, script: Scripted, *, max_steps: int = 2000) -> int:
    steps = 0
    while not game.over and steps < max_steps:
        actions = game.legal_actions()
        if not actions:
            break
        player = game.decision_player
        game.apply(script.choose(game, actions), player_index=player)
        steps += 1
    return steps
