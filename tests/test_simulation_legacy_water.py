"""Legacy Collection Water cards, played by their Re-* code (#66)."""

from __future__ import annotations

from crystalvision.simulation.engine.actions import EndTurn

from .legacy_support import (
    activate,
    arrive,
    attack,
    backup,
    break_now,
    break_zone,
    choose,
    cp,
    damage,
    deck,
    enter,
    fwd,
    hand,
    lc,
    new_game,
    play_in,
    put,
    settle,
    summon,
    to_hand,
    usable,
    vanilla,
    zone,
)

MORZE = "Morze's Soiree Member"


def names(permanents):
    return [p.card.name for p in permanents]


def test_ashe_shrinks_a_forward_per_water_backup():
    game = new_game()
    for index in range(2):
        backup(game, f"W{index}", element="Water")
    foe = fwd(game, "Foe", player=1, power=9000)
    choose(game, "Foe")
    arrive(game, "18-086H")
    assert game.power_of(foe) == 5000


def test_thordan_vii_searches_and_draws_when_broken():
    game = new_game()
    deck(game, vanilla("Any"))
    thordan = arrive(game, "6-108R")
    assert hand(game) == ["Any"]
    break_now(game, thordan)
    settle(game)
    assert len(hand(game)) == 2


def test_eiko_mills_a_summon_then_takes_it_back():
    game = new_game()
    deck(game, vanilla("Spell", card_type="Summon"))
    cp(game, "Water", 2)
    eiko = arrive(game, "14-099C")
    assert zone(game) == ["Spell"]
    eiko.entered_turn = 0
    activate(game, eiko)
    assert hand(game) == ["Spell"]


def test_aria_iii_searches_a_warrior_of_light():
    game = new_game()
    deck(game, vanilla("Light", job="Warrior of Light"))
    arrive(game, "5-123H")
    assert hand(game) == ["Light"]


def test_glaciela_dance_scales_with_characters():
    game = new_game()
    glaciela = play_in(game, "17-113L")
    foe = fwd(game, "Foe", player=1, power=30000)
    cp(game, "Water", 2)
    to_hand(game, lc("17-113L"))
    choose(game, "Foe")
    activate(game, glaciela)
    assert foe.damage == 2000 * 3  # Glaciela and two Backups


def test_sahagin_activates_two_forwards():
    game = new_game()
    sahagin = play_in(game, "7-110C")
    allies = [put(game, vanilla(f"A{i}", power=5000), dull=True) for i in range(2)]
    game.ability_resolver.multi_target_selector = (
        lambda _g, _c, _s, refs, _low, high: tuple(refs[:high])
    )
    activate(game, sahagin)
    assert not any(made.dull for made in allies)
    assert [game.power_of(made) for made in allies] == [6000, 6000]


def test_sahagin_chief_returns_your_forward():
    game = new_game()
    chief = play_in(game, "11-114R")
    fwd(game, "Ally")
    activate(game, chief)
    assert hand(game) == ["Ally"]


def test_sara_searches_royalty():
    game = new_game()
    deck(game, vanilla("Edgar", job="Prince"))
    arrive(game, "13-093H")
    assert hand(game) == ["Edgar"]


def test_strago_reads_on_entry_and_again_when_broken():
    game = new_game()
    deck(game, vanilla("Relm", categories=("VI",)), vanilla("X"))
    strago = arrive(game, "19-093H")
    assert hand(game) == ["Relm"]
    deck(game, vanilla("Gau", categories=("VI",)))
    break_now(game, strago)
    settle(game)
    assert hand(game) == ["Relm", "Gau"]


def test_strago_stone_scales_with_damage():
    game = new_game()
    strago = play_in(game, "19-093H")
    foe = fwd(game, "Foe", player=1, power=9000)
    damage(game, 0, 2)
    to_hand(game, lc("19-093H"))
    choose(game, "Foe")
    activate(game, strago, payment=lambda options: options[0])
    assert game.power_of(foe) == 5000


def test_sarah_searches_two_and_activates():
    game = new_game()
    deck(
        game,
        vanilla("Mage", categories=("FFL",)),
        vanilla("Sage", categories=("FFL",)),
    )
    sarah = arrive(game, "12-099R")
    assert sorted(hand(game)) == ["Mage", "Sage"]  # both from one of the two groups
    sarah.entered_turn = 0
    ally = put(game, vanilla("Ally"), dull=True)
    choose(game, "Ally")
    activate(game, sarah)
    assert not ally.dull and sarah.card.name in zone(game)


def test_verena_searches_a_goblin():
    game = new_game()
    deck(game, vanilla("Goblin"))
    arrive(game, "10-119R")
    assert hand(game) == ["Goblin"]


def test_cuchulainn_strips_abilities_and_draws():
    game = new_game()
    ifrit_target = put(game, lc("14-095H"), 1)  # Roche: printed Haste
    choose(game, ifrit_target.card.name)
    summon(game, "9-114C")
    assert ifrit_target.abilities_suppressed_turn == game.state.turn
    assert len(hand(game)) == 1


def test_beatrix_buffs_when_a_knight_arrives():
    game = new_game()
    play_in(game, "12-103H")
    ally = fwd(game, "Ally", power=5000)
    enter(game, vanilla("Squire", job="Knight", power=5000))
    settle(game)
    assert game.power_of(ally) == 7000


def test_vesvia_draws_by_troupe_size():
    for members, drawn in ((0, 0), (1, 1), (3, 2)):
        game = new_game()
        for index in range(members):
            backup(game, f"M{index}", job=MORZE)
        arrive(game, "16-121R")  # Vesvia is a member too
        assert len(hand(game)) == drawn


def test_porom_recovers_a_summon_when_broken():
    game = new_game()
    porom = play_in(game, "9-115R")
    break_zone(game, vanilla("Spell", card_type="Summon"))
    break_now(game, porom)
    settle(game)
    assert hand(game) == ["Spell"]


def test_minwu_reveals_a_summon_then_casts_free_when_attacking():
    game = new_game(attack_turn=True)
    deck(game, vanilla("Plain"), lc("15-082H"))
    minwu = arrive(game, "6-123L")
    assert hand(game) == [lc("15-082H").name]
    minwu.entered_turn = 0
    foe = fwd(game, "Foe", player=1, power=30000)
    attack(game, 0)
    assert foe.damage == 0  # cost 8: more than 4, not castable


def test_yuna_party_penalty_and_element_change():
    game = new_game(attack_turn=True)
    play_in(game, "12-105L")
    put(game, vanilla("W", element="Water"))
    foe = fwd(game, "Foe", player=1, power=10000)
    choose(game, "Foe")
    attack(game, 0, 1)
    assert game.power_of(foe) == 2000


def test_yuna_names_an_element():
    game = new_game()
    yuna = play_in(game, "12-105L")
    activate(game, yuna)
    assert yuna.named_element == "Fire" and not usable(game, yuna)


def test_lightning_removes_when_outnumbered_and_returns_at_end_of_turn():
    game = new_game()
    [fwd(game, f"Foe{i}", player=1) for i in range(2)]
    choose(game, "Foe0")
    lightning = arrive(game, "16-124H")
    assert len(game.state.players[1].forwards) == 1
    to_hand(game, lc("16-124H"))
    activate(game, lightning, payment=lambda options: options[0])
    assert game.state.players[0].forwards == []
    game.apply(EndTurn())
    settle(game)
    assert lightning.card.name in names(game.state.players[0].forwards)


def test_leviathan_bounces_and_recovers():
    game = new_game()
    fwd(game, "Foe", player=1)
    break_zone(game, vanilla("Tide", element="Water"))
    game.mode_selector = lambda _g, _c, _s, labels: 0
    summon(game, "14-113R")
    assert game.state.players[1].forwards == []
    assert "Tide" in hand(game)


def test_refia_wakes_the_warriors_and_draws_for_four():
    game = new_game(attack_turn=True)
    play_in(game, "19-102L")
    sleepers = [
        put(game, vanilla(f"W{i}", job="Warrior of Light"), dull=True) for i in range(4)
    ]
    attack(game, 0)  # declaring the first attack begins the Attack Phase
    assert not any(made.dull for made in sleepers) and len(hand(game)) == 1


def test_lightning_may_choose_your_own_forward():
    game = new_game()
    for index in range(3):
        fwd(game, f"Foe{index}", player=1)
    mine = fwd(game, "Mine")
    choose(game, "Mine")
    arrive(game, "16-124H")
    assert mine not in game.state.players[0].forwards
