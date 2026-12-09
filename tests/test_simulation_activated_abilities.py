"""Shared activated/Special ability correctness and target logging tests."""

from __future__ import annotations

from dataclasses import replace

from crystalvision.simulation.engine.abilities import (
    ActivateAbility,
    LuaEffectContext,
    PermanentRef,
    _ability_name,
)
from crystalvision.simulation.engine.cards import Card, deck_cards, load_card_database
from crystalvision.simulation.engine.rules import Game
from crystalvision.simulation.engine.state import Permanent, Phase


def make_card(code: str, kind: str, name: str, cost: int = 0) -> Card:
    return Card(
        code=code,
        name=name,
        elements=("Fire",),
        cost=cost,
        power=1000 if kind == "Forward" else 0,
        card_type=kind,
    )


def make_deck(prefix: str, size: int = 50) -> list[Card]:
    return [
        make_card(f"{prefix}-{i}", "Forward", f"{prefix}-{i}", 1) for i in range(size)
    ]


def test_1_120c_printed_cost_chosen_target_power_and_effect_logs():
    game = Game([make_deck("A"), make_deck("B")], seed=1)
    player = game.active_player()
    player.hand = []
    player.monsters = []
    player.forwards = [
        Permanent(make_card("F1", "Forward", "First Forward"), entered_turn=0),
        Permanent(make_card("F2", "Forward", "Second Forward"), entered_turn=0),
    ]
    source_card = load_card_database().get("1-120C")
    source = Permanent(source_card, entered_turn=0)
    payer = Permanent(
        replace(make_card("PAYER", "Backup", "Payer"), elements=("Earth",)),
        entered_turn=0,
    )
    player.backups = [source, payer]
    game.state.phase = Phase.MAIN_1
    game.state.turn = 1
    assert source_card.text.startswith("《土》《ダル》, put Monk into the Break Zone:")

    actions = [
        action
        for action in game.legal_actions()
        if isinstance(action, ActivateAbility)
        and action.ability_id == "1-120C:lua-activated"
    ]
    assert len(actions) == 1
    offered_refs = []

    def choose_second(_game, controller, chosen_source, refs):
        offered_refs.append((controller, chosen_source, refs))
        return next(ref for ref in refs if ref.index == 1)

    game.ability_resolver.target_selector = choose_second
    payments = game.payment_options_for_action(actions[0], player_index=0)
    assert payments
    game.apply(replace(actions[0], payment=payments[0]), player_index=0)

    chosen_forward = (
        player.forwards[0]
        if player.forwards[0].card.code == "F2"
        else player.forwards[1]
    )
    assert chosen_forward.card.code == "F2"
    assert chosen_forward.power_bonus == 2000
    other_forward = next(
        forward for forward in player.forwards if forward.card.code == "F1"
    )
    assert other_forward.power_bonus == 0
    assert source not in player.backups
    assert source_card.code in [card.code for card in player.break_zone]
    assert offered_refs
    refs = offered_refs[0][2]
    assert PermanentRef(0, "forwards", 0) in refs
    assert PermanentRef(0, "forwards", 1) in refs

    joined_log = "\n".join(game.state.log)
    assert "1-120C Monk" in joined_log
    assert "chooses F2 Second Forward (Forward)" in joined_log
    assert "gives F2 Second Forward (Forward) +2000 power" in joined_log
    assert "put source in Break Zone" in joined_log
    assert _ability_name(source_card) == "《土》《ダル》, put Monk into the Break Zone"


def test_choose_allows_source_and_propagates_source_and_effect():
    game = Game([make_deck("A"), make_deck("B")], seed=1)
    player = game.active_player()
    source = Permanent(make_card("SRC", "Forward", "Source"), entered_turn=0)
    target = Permanent(make_card("TGT", "Forward", "Target"), entered_turn=0)
    player.forwards = [source, target]
    player.backups = []
    player.monsters = []
    context = LuaEffectContext(game, 0, source)
    seen = []

    def choose(_game, _controller, _source, refs):
        seen.append(refs)
        return refs[0]

    game.ability_resolver.target_selector = choose
    result = context._choose(
        (PermanentRef(0, "forwards", 0), PermanentRef(0, "forwards", 1))
    )
    assert result is not None
    # Printed "choose 1 Forward" may pick the source itself (e.g. Red XIII).
    assert result.permanent is source
    assert seen[0] == (PermanentRef(0, "forwards", 0), PermanentRef(0, "forwards", 1))
    assert result.source is source
    assert result.effect == "activated ability"

    source_only_context = LuaEffectContext(game, 0, source)
    only = source_only_context._choose((PermanentRef(0, "forwards", 0),))
    assert only is not None and only.permanent is source
    assert target.damage == 0


def test_special_discard_name_matching_and_action_controller_routing():
    game = Game([make_deck("A"), make_deck("B")], seed=1)
    player = game.state.players[1]
    source_card = load_card_database().get("1-034R")
    source = Permanent(source_card, entered_turn=0)
    ice_payers = [
        Permanent(
            replace(
                make_card(f"ICE{index}", "Backup", f"Ice {index}"), elements=("Ice",)
            ),
            entered_turn=0,
        )
        for index in range(3)
    ]
    player.backups = [source, *ice_payers]
    player.hand = [
        make_card("OTHER", "Backup", "Other"),
        make_card("1-034R-PRINTING", "Backup", source_card.name),
        make_card("PAY", "Backup", "Payment"),
    ]
    source_action = PermanentRef(1, "backups", 0)
    action = ActivateAbility("1-034R:lua-activated", source_action, None, None)

    assert game.payment_spec_for_action(action).special_discard_name == source_card.name
    options = game.payment_options_for_action(action, player_index=1)
    payment = next(option for option in options if option.special_discard is not None)
    assert game.can_pay_action(action, payment, player_index=1) is True
    special_index = payment.special_discard
    assert special_index is not None
    assert player.hand[special_index].name == source_card.name
    # Contamination in the non-acting player's hand cannot pay for player 1.
    game.state.players[0].hand.append(make_card("X", "Backup", source_card.name))
    assert game.can_pay_action(action, payment, player_index=0) is False


def test_shipped_1_120c_is_present_and_card_database_unmodified():
    database = load_card_database()
    assert database.get("1-120C").code == "1-120C"
    assert deck_cards(["1-120C"], database)[0].name == "Monk"
