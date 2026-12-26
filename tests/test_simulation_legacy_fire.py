"""Legacy Collection Fire cards, played by their Re-* code (#66)."""

from __future__ import annotations

from .legacy_support import (
    activate,
    arrive,
    attack,
    backup,
    break_zone,
    choose,
    cp,
    damage,
    deck,
    enter,
    ex_burst,
    field,
    fwd,
    hand,
    has,
    lc,
    new_game,
    play,
    play_in,
    put,
    settle,
    summon,
    to_hand,
    usable,
    vanilla,
    zone,
)


def test_amaterasu_cancels_an_auto_ability():
    game = new_game()
    game.state.turn_player = 1
    game.state.turn = 2
    mine = fwd(game, "Mine", power=20000)
    cp(game, "Fire", 2, player=1)
    cp(game, "Fire", 3)
    to_hand(game, lc("12-002H"))  # a response in hand, so the engine asks
    play(game, "3-018C", player=1, resolve=False)  # Vivi: enter trigger
    assert [item.kind for item in game.state.stack] == ["trigger"]
    summon(game, "12-002H")
    assert mine.damage == 0
    assert any("cancels" in line for line in game.state.log)


def test_ifrit_selects_one_action_or_two_with_five_fire_characters():
    for fire_backups, hit in ((4, 5000), (5, 10000)):
        game = new_game()
        for index in range(fire_backups):
            backup(game, f"F{index}", element="Fire")
        foe = fwd(game, "Foe", player=1, power=20000)
        choose(game, "Foe")
        summon(game, "20-003H")
        assert foe.damage == hit


def test_iroha_dulls_to_deal_1000():
    game = new_game()
    iroha = play_in(game, "8-004R")
    foe = fwd(game, "Foe", player=1)
    choose(game, "Foe")
    activate(game, iroha)
    assert iroha.dull and foe.damage == 1000


def test_edgar_recovers_up_to_two_category_vi_forwards():
    game = new_game()
    break_zone(
        game,
        vanilla("A", categories=("VI",)),
        vanilla("Edgar", categories=("VI",), name="Edgar"),
        vanilla("B", categories=("VI",)),
        vanilla("C", categories=("VII",)),
    )
    arrive(game, "17-002L")
    assert sorted(hand(game)) == ["A", "B"]


def test_elbis_deals_3000_per_morze_member():
    game = new_game()
    backup(game, "M", job="Morze's Soiree Member")
    foe = fwd(game, "Foe", player=1, power=20000)
    arrive(game, "16-003C")  # Elbis is itself a member
    assert foe.damage == 6000


def test_cyan_searches_a_samurai_and_sweeps_when_one_attacks():
    game = new_game(attack_turn=True)
    deck(game, vanilla("Ronin", job="Samurai"))
    arrive(game, "11-003R")
    assert hand(game) == ["Ronin"]
    fwd(game, "Buddy", job="Samurai")
    foe = fwd(game, "Foe", player=1, power=9000)
    attack(game, 1)
    assert foe.damage == 2000  # Cyan and Buddy


def test_goblin_searches_and_sacrifices_itself():
    game = new_game()
    deck(game, vanilla("Gob", job="Goblin"))
    goblin = arrive(game, "17-007C")
    assert hand(game) == ["Gob"]
    foe = fwd(game, "Foe", player=1)
    choose(game, "Foe")
    activate(game, goblin)
    assert foe.damage == 3000
    assert goblin.card.name in zone(game)


def test_princess_goblin_leaves_when_a_light_forward_enters():
    game = new_game()
    deck(game, vanilla("Lux", element="Light"))
    goblin = arrive(game, "12-008R")
    assert hand(game) == ["Lux"]
    enter(game, vanilla("Lux2", element="Light"))
    settle(game)
    assert goblin.card.name in zone(game)


def test_sazh_searches_a_fire_summon_on_entry_and_ex_burst():
    for act in (
        lambda g: arrive(g, "7-008C"),
        lambda g: ex_burst(g, lc("7-008C").code),
    ):
        game = new_game()
        deck(game, vanilla("Flare", card_type="Summon"))
        act(game)
        assert hand(game) == ["Flare"]


def test_squall_promo_pair_boosts_and_locks_blockers():
    game = new_game(attack_turn=True)
    squall = arrive(game, "PR-108")
    assert has(game, squall, "Haste")
    assert game.state.players[0].forwards[0].card.code == "Re-014H"
    damage(game, 0, 3)
    foe = fwd(game, "Foe", player=1)
    choose(game, "Foe")
    attack(game, 0)
    assert has(game, foe, "Cannot Block")


def test_zenos_takes_two_category_xiv_and_buries_the_rest():
    game = new_game()
    twin = vanilla("Twin", categories=("XIV",))
    deck(
        game, twin, vanilla("X"), twin, vanilla("Third", categories=("XIV",)), "1-004C"
    )
    arrive(game, "14-015R")
    assert hand(game) == ["Twin", "Twin"]
    assert len(zone(game)) == 3


def test_selphie_recovers_and_boosts_a_fire_forward():
    game = new_game()
    break_zone(game, vanilla("Ice", element="Ice"), vanilla("Red"))
    arrive(game, "18-007C")
    assert hand(game) == ["Red"]
    selphie = play_in(game, "18-007C")
    ally = fwd(game, "Ally", power=5000)
    choose(game, "Ally")
    activate(game, selphie)
    assert game.power_of(ally) == 8000


def test_terra_recovers_a_summon_and_burns_on_summon_cast():
    game = new_game()
    break_zone(game, vanilla("Flare", card_type="Summon"))
    arrive(game, "10-132S")
    assert hand(game) == ["Flare"]
    foe = fwd(game, "Foe", player=1)
    choose(game, "Foe")
    summon(game, "20-003H")  # Ifrit: 5000, plus Terra's 2000
    assert foe.damage == 7000


def test_hien_haste_threshold_and_attack_twice():
    game = new_game(attack_turn=True)
    hien = play_in(game, "17-016L", entered_turn=game.state.turn)
    assert not has(game, hien, "Haste")
    for index in range(5):
        backup(game, f"F{index}", element="Fire")
    assert has(game, hien, "Haste")
    ally = put(game, vanilla("Ally", categories=("XIV",)), dull=True)
    attack(game, 0)
    assert not ally.dull


def test_faris_sweeps_and_searches_with_three_damage():
    game = new_game()
    damage(game, 0, 3)
    deck(game, vanilla("Light", job="Warrior of Light"))
    foe = fwd(game, "Foe", player=1)
    faris = arrive(game, "18-012L")
    assert foe.damage == 1000 and faris.damage == 1000
    assert hand(game) == ["Light"]


def test_phoinix_deals_9000_on_entry():
    game = new_game()
    foe = fwd(game, "Foe", player=1, power=20000)
    choose(game, "Foe")
    arrive(game, "20-018H")
    assert foe.damage == 9000


def test_firion_discount_crowd_bonus_and_backup_sacrifice():
    game = new_game()
    fwd(game, "Rebel", job="Rebel")
    cp(game, "Fire", (lc("6-019L").cost - 2))
    play(game, lc("6-019L"))
    firion = game.state.players[0].forwards[-1]
    base = game.power_of(firion)
    for index in range(3):
        fwd(game, f"Foe{index}", player=1)
    assert game.power_of(firion) == base + 1000 and has(game, firion, "Haste")
    backups = len(game.state.players[0].backups)
    activate(game, firion)
    assert len(game.state.players[0].backups) == backups - 1
    assert has(game, firion, "First Strike") and has(game, firion, "Brave")


def test_belias_boosts_draws_and_grants_haste_at_four_damage():
    for taken, hasty in ((3, False), (4, True)):
        game = new_game()
        damage(game, 0, taken)
        ally = fwd(game, "Ally", power=5000)
        summon(game, "9-017C")
        assert game.power_of(ally) == 6000
        assert has(game, ally, "First Strike")
        assert has(game, ally, "Haste") is hasty
        assert len(game.state.players[0].hand) == 1


def test_bomb_damages_the_target_and_all_opposing_forwards():
    game = new_game()
    bomb = play_in(game, "7-016C")
    foe = fwd(game, "Foe", player=1, power=20000)
    other = fwd(game, "Other", player=1, power=20000)
    choose(game, "Foe")
    activate(game, bomb)
    assert (foe.damage, other.damage) == (5000, 2000)


def test_magissa_needs_4000_damage_then_plays_a_cost_3_fire_forward():
    game = new_game()
    magissa = play_in(game, "12-017H")
    assert not usable(game, magissa)
    magissa.damage = 4000
    deck(game, vanilla("Recruit", cost=3))
    activate(game, magissa)
    assert "Recruit" in field(game)
    assert not usable(game, magissa)


def test_sabin_specials():
    game = new_game()
    sabin = play_in(game, "17-017H")
    ally = put(game, vanilla("Ally", power=5000), dull=True)
    to_hand(game, lc("17-017H"))
    activate(game, sabin, 1, payment=lambda options: options[0])
    assert not ally.dull and game.power_of(ally) == 7000
    foe = fwd(game, "Foe", player=1, power=20000)
    to_hand(game, lc("17-017H"))
    choose(game, "Foe")
    activate(game, sabin, 2, payment=lambda options: options[0])
    assert foe.damage == 8000


def test_meeth_searches_a_forward_of_the_discarded_cost():
    game = new_game()
    to_hand(game, vanilla("Junk", cost=4))
    game.discard_selector = lambda *_args: 0
    deck(game, vanilla("Two", cost=2), vanilla("Four", cost=4))
    arrive(game, "7-017H")
    assert hand(game) == ["Four"]


def test_ramza_plays_a_knight_of_cost_5_or_less():
    game = new_game()
    break_zone(
        game,
        vanilla("Big", cost=6, job="Knight"),
        vanilla("Squire", cost=5, job="Knight"),
    )
    arrive(game, "18-015R")
    assert "Squire" in field(game) and "Big" not in field(game)


def test_luneth_boosts_a_standard_unit_on_your_turn():
    game = new_game()
    cp(game, "Fire", 1)
    luneth = play_in(game, "13-015C")
    ally = fwd(game, "Unit", power=5000, job="Standard Unit")
    activate(game, luneth)
    assert game.power_of(ally) == 6000 and has(game, ally, "Haste")


def test_alphinaud_searches_only_when_an_effect_brings_it_in():
    game = new_game()
    deck(game, vanilla("Friend"))
    cp(game, "Fire", lc("12-004R").cost)
    play(game, lc("12-004R"))  # cast from the hand
    assert hand(game) == []
    game = new_game()
    deck(game, vanilla("Friend"))
    arrive(game, "12-004R")  # put onto the field by an effect
    assert hand(game) == ["Friend"]


def test_marche_takes_one_copy_of_a_fire_character_and_bottoms_the_rest():
    game = new_game()
    twin = vanilla("Twin")
    deck(game, vanilla("Ice", element="Ice"), twin, twin)
    arrive(game, "8-018R")
    assert hand(game) == ["Twin"]
    # The second copy is bottomed with the rest, not left on top.
    assert sum(made is twin for made in game.state.players[0].deck) == 1
    assert sorted(m.name for m in game.state.players[0].deck[-4:]).count("Twin") == 1
    assert game.state.players[0].deck[0].name == "Deck"
