"""Opus I dynamic power grants: conditional, scaled and element auras."""

from dataclasses import replace

import pytest

from crystalvision.simulation.engine.abilities import (
    CardEnteredField,
    activated_actions,
    resolve_activation,
)
from crystalvision.simulation.engine.cards import Card, load_card_database
from crystalvision.simulation.engine.rules import Game, GameRules
from crystalvision.simulation.engine.state import Permanent

CARDS = load_card_database()


def make_game():
    filler = CARDS.get("1-014C")
    return Game(
        [[filler] * 20, [filler] * 20],
        rules=GameRules(starting_hand=0),
        auto_start=False,
    )


def put(game, code, player=0, **kwargs):
    card = CARDS.get(code) if isinstance(code, str) else code
    permanent = Permanent(card, entered_turn=kwargs.pop("entered_turn", 0), **kwargs)
    zone = {"Forward": "forwards", "Backup": "backups", "Monster": "monsters"}
    getattr(game.state.players[player], zone[card.card_type]).append(permanent)
    return permanent


def enter(game, code, player=0):
    permanent = put(game, code, player, entered_turn=game.state.turn)
    game.ability_resolver.collect(game, CardEnteredField(player, permanent))
    game.ability_resolver.resolve_all(game)
    return permanent


def target_first_of(game, wanted):
    def selector(_game, _player, _source, refs):
        for ref in refs:
            if game.resolve_permanent(ref) is wanted:
                return ref
        return None

    game.ability_resolver.target_selector = selector


def leave(game, player, permanent):
    """Remove a permanent from the field without breaking it."""
    for zone in ("forwards", "backups", "monsters"):
        permanents = getattr(game.state.players[player], zone)
        if permanent in permanents:
            permanents.remove(permanent)


def fake(name, card_type="Forward", element="Fire", power=5000, categories=()):
    return Card(
        code=f"TEST-{name}",
        name=name,
        elements=(element,),
        cost=2,
        power=power,
        card_type=card_type,
        categories=categories,
    )


# ---------------------------------------------------------------- 1-009C Cloud


def test_cloud_gains_2000_only_with_another_category_vii_forward():
    game = make_game()
    cloud = put(game, "1-009C")
    assert game.power_of(cloud) == 5000

    # Category VII Backup (Aerith) is not a Forward.
    aerith = put(game, "1-065C")
    assert game.power_of(cloud) == 5000

    # Other Clouds are excluded by "other than Cloud", whatever the printing.
    other_cloud = put(game, "1-182L")
    assert game.power_of(cloud) == 5000

    # Opponent's Category VII Forward does not count.
    put(game, "1-016C", player=1)
    assert game.power_of(cloud) == 5000

    # Non-VII Forward does not count.
    put(game, "1-041L")
    assert game.power_of(cloud) == 5000

    tifa = put(game, "1-016C")
    assert game.power_of(cloud) == 7000
    # Self-only: Tifa and the other Cloud do not gain it.
    assert game.power_of(tifa) == 4000
    assert game.power_of(other_cloud) == 8000

    leave(game, 0, tifa)
    assert game.power_of(cloud) == 5000
    assert aerith in game.state.players[0].backups


def test_cloud_category_match_includes_dff_dual_category_forwards():
    game = make_game()
    cloud = put(game, "1-009C")
    put(game, fake("Vincent", categories=("DFF &middot; VII", "VII")))
    assert game.power_of(cloud) == 7000


def test_cloud_enters_and_deals_2000_to_an_opponent_forward():
    game = make_game()
    mine = put(game, "1-014C")
    enemy = put(game, "1-016C", player=1)
    game.ability_resolver.target_selector = lambda _g, _p, _s, refs: refs[0]

    enter(game, "1-009C")

    assert mine.damage == 0
    assert enemy.damage == 2000


def test_losing_cloud_bonus_breaks_a_damaged_cloud():
    game = make_game()
    cloud = put(game, "1-009C")
    tifa = put(game, "1-016C")
    game.deal_damage(cloud, 6000)
    game._apply_rule_processes()
    assert cloud in game.state.players[0].forwards

    leave(game, 0, tifa)
    game._apply_rule_processes()
    assert cloud not in game.state.players[0].forwards
    assert cloud.card in game.state.players[0].break_zone


# ----------------------------------------------------------------- 1-012R Zack


def test_zack_gains_2000_only_while_you_control_aerith():
    game = make_game()
    zack = put(game, "1-012R")
    assert game.power_of(zack) == 6000

    put(game, "1-064R", player=1)
    assert game.power_of(zack) == 6000

    aerith = put(game, "1-065C")
    assert game.power_of(zack) == 8000
    ally = put(game, "1-014C")
    assert game.power_of(ally) == ally.card.power

    leave(game, 0, aerith)
    assert game.power_of(zack) == 6000


def test_zack_enters_and_deals_2000_to_an_opponent_forward():
    game = make_game()
    put(game, "1-014C")
    enemy = put(game, "1-016C", player=1)
    game.ability_resolver.target_selector = lambda _g, _p, _s, refs: refs[0]

    enter(game, "1-012R")

    assert enemy.damage == 2000


# ---------------------------------------------------------------- 1-015L Jecht


def test_jecht_gains_1000_per_opponent_forward_and_tracks_the_count():
    game = make_game()
    jecht = put(game, "1-015L")
    put(game, "1-014C")  # own Forwards do not count
    put(game, "1-030R", player=1)  # opponent Backups do not count
    assert game.power_of(jecht) == 8000

    first = put(game, "1-014C", player=1)
    put(game, "1-016C", player=1)
    assert game.power_of(jecht) == 10000

    leave(game, 1, first)
    assert game.power_of(jecht) == 9000


def test_jecht_special_ability_breaks_chosen_forward():
    game = make_game()
    jecht = put(game, "1-015L", entered_turn=game.state.turn - 1)
    game.state.players[0].backups = [
        Permanent(fake("FireB", "Backup", power=0)),
        Permanent(fake("WaterB", "Backup", element="Water", power=0)),
        Permanent(fake("WaterC", "Backup", element="Water", power=0)),
    ]
    target = put(game, "1-187S", player=1)
    game.state.players[0].hand = [CARDS.get("1-015L")]
    target_first_of(game, target)

    action = next(
        action
        for action in activated_actions(game)
        if action.ability_id == "1-015L:lua-activated"
    )
    payment = game.payment_options_for_action(action)[0]
    resolve_activation(game, replace(action, payment=payment))
    game.ability_resolver.resolve_all(game)

    assert jecht.dull
    assert target not in game.state.players[1].forwards
    assert target.card in game.state.players[1].break_zone
    assert CARDS.get("1-015L") in game.state.players[0].break_zone
    assert game.power_of(jecht) == 8000


def test_jecht_special_requires_a_fire_cp_and_a_jecht_to_discard():
    game = make_game()
    put(game, "1-015L", entered_turn=game.state.turn - 1)
    game.state.players[0].backups = [
        Permanent(fake(f"WaterB{i}", "Backup", element="Water", power=0))
        for i in range(3)
    ]
    put(game, "1-014C", player=1)
    game.state.players[0].hand = [CARDS.get("1-015L")]
    actions = [
        action
        for action in activated_actions(game)
        if action.ability_id == "1-015L:lua-activated"
    ]
    assert not actions or not any(
        game.payment_options_for_action(action) for action in actions
    )

    game.state.players[0].backups[0] = Permanent(fake("FireB", "Backup", power=0))
    game.state.players[0].hand = []
    actions = [
        action
        for action in activated_actions(game)
        if action.ability_id == "1-015L:lua-activated"
    ]
    assert not actions or not any(
        game.payment_options_for_action(action) for action in actions
    )


# --------------------------------------------- 1-030R / 1-057R / 1-095R / 1-083H


@pytest.mark.parametrize(
    ("aura", "element", "other_element"),
    [
        ("1-030R", "Fire", "Ice"),
        ("1-057R", "Ice", "Earth"),
        ("1-095R", "Earth", "Fire"),
    ],
)
def test_element_auras_boost_only_own_matching_forwards(aura, element, other_element):
    game = make_game()
    match = put(game, fake("Match", element=element))
    other = put(game, fake("Other", element=other_element))
    enemy_match = put(game, fake("EnemyMatch", element=element), player=1)
    assert game.power_of(match) == 5000

    source = put(game, aura)
    assert game.power_of(match) == 6000
    assert game.power_of(other) == 5000
    assert game.power_of(enemy_match) == 5000
    # Backups (including the aura's own Backup) gain no power.
    assert game.power_of(source) == 0

    second = put(game, aura)
    assert game.power_of(match) == 7000

    leave(game, 0, source)
    leave(game, 0, second)
    assert game.power_of(match) == 5000


def test_opponent_element_aura_boosts_only_opponent_forwards():
    game = make_game()
    mine = put(game, fake("Mine", element="Fire"))
    theirs = put(game, fake("Theirs", element="Fire"), player=1)
    put(game, "1-030R", player=1)
    assert game.power_of(mine) == 5000
    assert game.power_of(theirs) == 6000


def test_maria_boosts_every_forward_you_control_and_stacks_with_element_auras():
    game = make_game()
    fire = put(game, fake("FireF", element="Fire"))
    water = put(game, fake("WaterF", element="Water"))
    enemy = put(game, fake("Enemy"), player=1)
    put(game, "1-083H")
    assert game.power_of(fire) == 6000
    assert game.power_of(water) == 6000
    assert game.power_of(enemy) == 5000

    put(game, "1-030R")
    assert game.power_of(fire) == 7000
    assert game.power_of(water) == 6000

    # A Forward entering later is boosted immediately.
    late = put(game, fake("Late", element="Wind"))
    assert game.power_of(late) == 6000


def test_aura_keeps_a_damaged_forward_alive_until_source_is_broken():
    game = make_game()
    forward = put(game, fake("FireF", element="Fire"))
    lebreau = put(game, "1-030R")
    game.deal_damage(forward, 5000)
    game._apply_rule_processes()
    assert forward in game.state.players[0].forwards

    game.break_permanent(game.state.players[0], lebreau)
    game._apply_rule_processes()
    assert forward not in game.state.players[0].forwards
    assert forward.card in game.state.players[0].break_zone


def test_aura_from_a_suppressed_source_does_not_apply():
    game = make_game()
    forward = put(game, fake("All"))
    maria = put(game, "1-083H")
    assert game.power_of(forward) == 6000
    maria.abilities_suppressed_turn = game.state.turn
    assert game.power_of(forward) == 5000


def test_aura_power_decides_battle_outcome():
    from crystalvision.simulation.engine.actions import Attack, Block, Pass

    filler = CARDS.get("1-105C")
    game = Game(
        [[filler] * 30, [filler] * 30], seed=2, rules=GameRules(starting_hand=0)
    )
    game.state.turn_player = 0
    attacker = put(game, fake("Attacker", element="Earth", power=5000))
    put(game, "1-095R")
    blocker = put(game, fake("Blocker", element="Water", power=5000), player=1)

    game.apply(Attack(0))
    game.apply(Block(0))
    game.apply(Pass())

    assert blocker not in game.state.players[1].forwards
    assert attacker in game.state.players[0].forwards
    assert attacker.damage == 5000


# --------------------------------------------------------------- 1-059R Laguna


def test_laguna_gains_2000_only_with_squall():
    game = make_game()
    laguna = put(game, "1-059R")
    put(game, "1-041L", player=1)
    assert game.power_of(laguna) == 7000

    squall = put(game, "1-042R")
    assert game.power_of(laguna) == 9000
    # Squall (1-042R) is scripted too: printed 6000 + 3000 with Laguna.
    assert game.power_of(squall) == 9000

    leave(game, 0, squall)
    assert game.power_of(laguna) == 7000


def test_laguna_entry_dulls_and_freezes_only_with_squall():
    game = make_game()
    enemy = put(game, "1-014C", player=1)
    game.ability_resolver.target_selector = lambda _g, _p, _s, refs: refs[0]
    enter(game, "1-059R")
    assert enemy.dull and not enemy.frozen

    game = make_game()
    enemy = put(game, "1-014C", player=1)
    put(game, "1-041L")
    game.ability_resolver.target_selector = lambda _g, _p, _s, refs: refs[0]
    enter(game, "1-059R")
    assert enemy.dull and enemy.frozen


def test_laguna_entry_only_targets_opponent_forwards():
    game = make_game()
    mine = put(game, "1-014C")
    enemy = put(game, "1-016C", player=1)
    seen = []

    def selector(_g, _p, _s, refs):
        seen.extend(game.resolve_permanent(ref) for ref in refs)
        return refs[0]

    game.ability_resolver.target_selector = selector
    enter(game, "1-059R")
    assert mine not in seen and enemy in seen


def test_laguna_ex_burst_dulls_and_conditionally_freezes():
    assert CARDS.get("1-059R").ex_burst
    game = make_game()
    enemy = put(game, "1-014C", player=1)
    game.ability_resolver.target_selector = lambda _g, _p, _s, refs: refs[0]
    assert game._resolve_ex_burst(0, CARDS.get("1-059R"))
    assert enemy.dull and not enemy.frozen

    game = make_game()
    enemy = put(game, "1-014C", player=1)
    put(game, "1-042R")
    game.ability_resolver.target_selector = lambda _g, _p, _s, refs: refs[0]
    assert game._resolve_ex_burst(0, CARDS.get("1-059R"))
    assert enemy.dull and enemy.frozen
