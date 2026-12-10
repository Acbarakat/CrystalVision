"""Delayed break watches are kept per (target, source)."""

from crystalvision.simulation.engine.cards import load_card_database
from crystalvision.simulation.engine.rules import Game, GameRules
from crystalvision.simulation.engine.state import Permanent


def _game():
    cards = load_card_database()
    filler = cards.get("1-105C")
    return Game(
        [[filler] * 30, [filler] * 30], seed=2, rules=GameRules(starting_hand=0)
    )


def test_two_sources_watching_one_target_both_fire():
    cards = load_card_database()
    game = _game()
    cid = Permanent(cards.get("1-192S"), entered_turn=0)
    rygdea = Permanent(cards.get("1-211S"), entered_turn=0)
    target = Permanent(cards.get("1-132C"), entered_turn=0)
    survivor = Permanent(cards.get("1-014C"), entered_turn=0)
    game.state.players[0].forwards = [cid, rygdea]
    game.state.players[1].forwards = [target, survivor]
    game.state.players[1].hand = [cards.get("1-014C")]

    game.register_break_watch(target, 0, cid, cid.card.code)
    game.register_break_watch(target, 0, rygdea, rygdea.card.code)
    assert len(game.delayed_break_watches) == 2

    game.break_permanent(game.state.players[1], target)
    game._apply_rule_processes()

    # Cid Raines: opponent discards; Rygdea: an opposing Forward is dulled.
    assert not game.state.players[1].hand
    assert survivor.dull
    assert game.delayed_break_watches == []


def test_same_source_re_marking_replaces_its_watch():
    cards = load_card_database()
    game = _game()
    cid = Permanent(cards.get("1-192S"), entered_turn=0)
    target = Permanent(cards.get("1-132C"), entered_turn=0)
    game.state.players[0].forwards = [cid]
    game.state.players[1].forwards = [target]

    game.register_break_watch(target, 0, cid, cid.card.code)
    game.register_break_watch(target, 0, cid, cid.card.code)

    assert len(game.delayed_break_watches) == 1


def test_watches_from_earlier_turns_are_pruned():
    cards = load_card_database()
    game = _game()
    cid = Permanent(cards.get("1-192S"), entered_turn=0)
    old = Permanent(cards.get("1-132C"), entered_turn=0)
    new = Permanent(cards.get("1-014C"), entered_turn=0)
    game.register_break_watch(old, 0, cid, cid.card.code)
    game.state.turn += 1
    game.register_break_watch(new, 0, cid, cid.card.code)

    assert [watch[1] for watch in game.delayed_break_watches] == [new]
