"""Legacy Collection Earth cards, played by their Re-* code (#66)."""

from __future__ import annotations

from .legacy_support import (
    activate,
    arrive,
    backup,
    break_zone,
    choose,
    cp,
    damage,
    deck,
    fwd,
    hand,
    has,
    lc,
    mode,
    monster,
    new_game,
    play,
    play_in,
    put,
    summon,
    to_hand,
    usable,
    vanilla,
    zone,
)

MORZE = "Morze's Soiree Member"


def test_ahriman_becomes_a_forward_behind_a_9000_forward():
    game = new_game()
    ahriman = play_in(game, "18-052H")
    assert not usable(game, ahriman)
    fwd(game, "Big", power=9000)
    activate(game, ahriman)
    assert game.power_of(ahriman) == 8000


def test_undead_princess_locks_a_forward_unless_paid():
    game = new_game()
    foe = fwd(game, "Foe", player=1)
    choose(game, "Foe")
    arrive(game, "8-071H")
    assert has(game, foe, "Cannot Attack") and has(game, foe, "Cannot Block")


def test_amber_searches_the_troupe():
    game = new_game()
    deck(game, vanilla("Dancer", job=MORZE))
    arrive(game, "16-065C")
    assert hand(game) == ["Dancer"]


def test_delusory_warlock_searches_a_non_lightning_manikin():
    game = new_game()
    deck(
        game,
        vanilla("Volt", element="Lightning", job="Manikin"),
        vanilla("Stone", element="Earth", job="Manikin"),
    )
    arrive(game, "13-070C")
    assert hand(game) == ["Stone"]


def test_ingus_boosts_a_warrior_in_the_main_phase():
    game = new_game()
    ingus = play_in(game, "13-055C")
    ally = fwd(game, "Unit", power=5000, job="Warrior of Light")
    activate(game, ingus)
    assert game.power_of(ally) == 6000 and has(game, ally, "Brave")


def test_cu_sith_recovers_a_forward_or_backup():
    game = new_game()
    break_zone(game, vanilla("S", card_type="Summon"), vanilla("B", card_type="Backup"))
    summon(game, "10-068C")
    assert hand(game) == ["B"]


def test_krile_recovers_a_summon_or_a_category_v_forward():
    for choice, expected in ((0, "Spell"), (1, "Lenna")):
        game = new_game()
        break_zone(
            game,
            vanilla("Spell", card_type="Summon"),
            vanilla("Lenna", categories=("V",)),
        )
        mode(game, choice)
        arrive(game, "18-055R")
        assert hand(game) == [expected]


def test_clarus_searches_a_king():
    game = new_game()
    deck(game, vanilla("Regis", job="King"))
    arrive(game, "11-068R")
    assert hand(game) == ["Regis"]


def test_kolka_searches_an_earth_forward():
    game = new_game()
    deck(game, vanilla("Fire"), vanilla("Rock", element="Earth"))
    arrive(game, "7-069C")
    assert hand(game) == ["Rock"]


def test_cecil_paladin_search_and_tenebrous_blast():
    game = new_game()
    cecil = play_in(game, "20-075L")
    deck(game, vanilla("Cecil", job="Paladin", name="Cecil"))
    foe = fwd(game, "Foe", player=1, power=20000)
    cp(game, "Earth", 1)
    to_hand(game, lc("20-075L"))
    choose(game, "Foe")
    activate(game, cecil, 2)
    assert foe.damage == 8000
    activate(game, cecil, 1)
    assert [p.card.job for p in game.state.players[0].forwards] == ["Paladin"]


def test_tifa_discount_and_final_heaven():
    game = new_game()
    fwd(game, "Cloud")
    cp(game, "Earth", lc("8-144S").cost - 2)
    play(game, lc("8-144S"))
    tifa = game.state.players[0].forwards[-1]
    assert has(game, tifa, "Brave")
    foe = put(game, vanilla("Foe", power=20000), 1, dull=True)
    cp(game, "Earth", 1)
    to_hand(game, lc("8-144S"))
    tifa.entered_turn = 0
    choose(game, "Foe")
    activate(game, tifa)
    assert foe.damage == 10000


def test_tyro_searches_produces_any_cp_and_boosts_at_five_damage():
    game = new_game()
    deck(game, vanilla("Pal"))
    tyro = arrive(game, "11-072R")
    assert hand(game) == ["Pal"]
    tyro.entered_turn = 0
    assert not usable(game, tyro)
    damage(game, 0, 5)
    ally = fwd(game, "Ally", power=5000)
    choose(game, "Ally")
    activate(game, tyro)
    assert game.power_of(ally) == 7000
    tyro.dull = False
    game.state.players[0].hand.clear()
    play(game, vanilla("Iced", cost=1, element="Ice"))  # paid by Tyro
    assert tyro.dull


def test_mist_dragon_empties_the_opposing_break_zone():
    game = new_game()
    break_zone(game, vanilla("Gone"), vanilla("Too"), player=1)
    offered = []
    game.mode_selector = lambda _g, _c, _s, labels: offered.extend(labels) or (
        len(labels) - 1
    )
    summon(game, "9-068H")
    assert zone(game, 1) == [] and len(hand(game)) == 1
    assert [label.split()[0] for label in offered] == ["Remove"]


def test_luminous_puma_recovers_on_entry_and_on_sacrifice():
    game = new_game()
    break_zone(game, vanilla("Fwd"), vanilla("Bk", card_type="Backup"))
    puma = arrive(game, "8-080C")
    assert hand(game) == ["Fwd"]
    activate(game, puma)
    assert sorted(hand(game)) == ["Bk", "Fwd"]


def test_fenrir_does_two_of_four_actions():
    game = new_game()
    light = fwd(game, "Light", player=1, element="Light")
    pricey = backup(game, "Pricey", player=1, cost=4)
    beast = monster(game, "Beast", player=1)
    game.mode_selector = lambda _g, _c, _s, labels: 0
    summon(game, "12-068H")
    assert light not in game.state.players[1].forwards
    assert pricey not in game.state.players[1].backups
    assert beast in game.state.players[1].monsters


def test_fenrir_plays_a_cost_2_earth_forward_dull():
    game = new_game()
    break_zone(game, vanilla("Pup", cost=2, element="Earth"))
    summon(game, "12-068H")
    [pup] = game.state.players[0].forwards
    assert pup.card.name == "Pup" and pup.dull


def test_flan_locks_a_forward_unless_paid():
    game = new_game()
    flan = play_in(game, "7-081C")
    foe = fwd(game, "Foe", player=1)
    choose(game, "Foe")
    activate(game, flan)
    assert has(game, foe, "Cannot Attack") and has(game, foe, "Cannot Block")


def test_maat_cannot_be_dulled_by_the_opponent_and_searches_a_monk():
    game = new_game()
    deck(game, vanilla("Pupil", job="Monk"))
    maat = arrive(game, "6-078R")
    assert hand(game) == ["Pupil"]
    game.state.turn_player = 1
    game.ability_resolver.multi_target_selector = (
        lambda _g, _c, _s, refs, _low, high: tuple(refs[:high])
    )
    summon(game, "8-032R", player=1)  # their Shiva
    assert not maat.dull


def test_madam_edel_returns_a_member_to_the_field():
    game = new_game()
    break_zone(game, vanilla("Dancer", job=MORZE))
    arrive(game, "16-080H")
    assert "Dancer" in [p.card.name for p in game.state.players[0].forwards]


def test_marlene_recovers_a_named_friend():
    game = new_game()
    break_zone(game, vanilla("Rude"), vanilla("Barret"))
    arrive(game, "8-085C")
    assert hand(game) == ["Barret"]


def test_shadow_lord_breaks_the_named_job_and_standard_units():
    game = new_game()
    for tag, job in (("K1", "Knight"), ("U", "Standard Unit"), ("K2", "Knight")):
        fwd(game, tag, player=1, job=job)
    bystander = fwd(game, "Sage", player=1, job="Sage")
    game.job_selector = lambda *_args: "Knight"
    arrive(game, "17-079L")
    assert game.state.players[1].forwards == [bystander]
    assert game.state.players[0].damage == 1  # three went to the Break Zone


def test_shadow_lord_damage_five_gives_power_and_brave():
    game = new_game()
    lord = play_in(game, "17-079L")
    base = game.power_of(lord)
    damage(game, 0, 5)
    assert game.power_of(lord) == base + 1000 and has(game, lord, "Brave")


def test_leo_counts_your_other_characters():
    game = new_game()
    leo = play_in(game, "6-084L")
    base = game.power_of(leo)
    backup(game, "B")
    fwd(game, "F")
    assert game.power_of(leo) == base + 2000


def test_regis_searches_a_category_xv_forward():
    game = new_game()
    deck(game, vanilla("Noct", categories=("XV",)))
    arrive(game, "9-080C")
    assert hand(game) == ["Noct"]
