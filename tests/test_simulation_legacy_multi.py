"""Legacy Collection Light, Dark and multi-element cards, by Re-* code (#66)."""

from __future__ import annotations

from .legacy_support import (
    Attack,
    Block,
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
    fwd,
    hand,
    has,
    lc,
    mode,
    new_game,
    pass_until,
    play,
    play_in,
    put,
    settle,
    to_hand,
    usable,
    vanilla,
    zone,
)


def names(permanents):
    return [p.card.name for p in permanents]


def take_all(game):
    game.ability_resolver.multi_target_selector = (
        lambda _g, _c, _s, refs, _low, high: tuple(refs[:high])
    )


def test_aerith_recovers_two_vii_characters_and_breaks_a_dark_forward():
    game = new_game()
    break_zone(
        game,
        vanilla("Aerith", categories=("VII",)),
        vanilla("Barret", categories=("VII",)),
        vanilla("Red", categories=("VII",)),
    )
    cp(game, "Fire", 1)
    aerith = arrive(game, "11-139S")
    assert sorted(hand(game)) == ["Barret", "Red"]
    aerith.entered_turn = 0
    fwd(game, "Shade", player=1, element="Dark")
    activate(game, aerith)
    assert game.state.players[1].forwards == []


def test_shinryu_searches_and_tidal_wave_clears_their_side():
    game = new_game()
    deck(game, vanilla("Any"))
    shinryu = arrive(game, "20-127L")
    assert hand(game) == ["Any"]
    mine = fwd(game, "Mine")
    fwd(game, "Theirs", player=1)
    cp(game, "Fire", 6)
    to_hand(game, lc("20-127L"))
    activate(game, shinryu)
    assert game.state.players[1].forwards == []
    assert mine in game.state.players[0].forwards


def test_ark_breaks_and_discards_two():
    game = new_game()
    fwd(game, "Foe", player=1)
    for tag in "abc":
        to_hand(game, vanilla(tag), 1)
    cp(game, "Fire", 9)  # Dark cards cannot be discarded for their own CP
    play(game, lc("19-105H"))
    assert game.state.players[1].forwards == []
    assert len(game.state.players[1].hand) == 1


def test_kadaj_three_modes():
    for choice in (0, 1, 2):
        game = new_game()
        foe = fwd(game, "Foe", player=1, power=5000)
        break_zone(game, vanilla("Gone"), player=1)
        mode(game, choice)
        choose(game, "Foe")
        arrive(game, "11-140S")
        assert foe.dull is (choice == 0)
        assert (zone(game, 1) == []) is (choice == 1)
        assert (game.power_of(foe) == 7000) is (choice == 2)


def test_vaan_damages_or_activates_backups():
    for choice in (0, 1):
        game = new_game()
        sleeper = backup(game, "B", dull=True)
        foe = fwd(game, "Foe", player=1, power=9000)
        mode(game, choice)
        choose(game, "Foe")
        arrive(game, "19-107C")
        assert foe.damage == (5000 if choice == 0 else 0)
        assert sleeper.dull is (choice == 0)


def test_zidane_takes_a_card_from_their_hand():
    game = new_game()
    to_hand(game, vanilla("Prize"), 1)
    arrive(game, "19-108L")
    assert [c.name for c in game.state.players[1].removed_from_game] == ["Prize"]
    assert len(game.state.players[1].hand) == 1  # the draw


def test_tifa_searches_cloud_and_boosts_other_attackers():
    game = new_game(attack_turn=True)
    deck(game, vanilla("Cloud"))
    arrive(game, "14-120H")
    assert hand(game) == ["Cloud"]
    ally = fwd(game, "Ally", power=5000)
    attack(game, 1)
    assert game.power_of(ally) == 6000


def test_tifa_damage_six_plays_a_vii_character():
    game = new_game()
    damage(game, 0, 6)
    to_hand(game, vanilla("Yuffie", categories=("VII",)))
    arrive(game, "14-120H")
    assert "Yuffie" in names(game.state.players[0].forwards)


def test_basch_pays_damage_to_search_and_strikes_at_five():
    game = new_game(attack_turn=True)
    # The point of damage takes the top card; the search finds the next.
    deck(game, vanilla("Spent"), vanilla("Ashe", element="Earth"))
    basch = arrive(game, "18-111L")
    assert hand(game) == ["Ashe"] and game.state.players[0].damage == 1
    base = game.power_of(basch)
    damage(game, 0, 4)
    assert game.power_of(basch) == base + 1000 and has(game, basch, "Brave")
    basch.entered_turn = 0
    foe = fwd(game, "Foe", player=1, power=30000)
    choose(game, "Foe")
    attack(game, 0)
    assert foe.damage == 8000


def test_sephiroth_breaks_a_dull_forward_and_picks_an_attack_mode():
    game = new_game(attack_turn=True)
    put(game, vanilla("Napper"), 1, dull=True)
    to_hand(game, vanilla("Card"), 1)
    sephiroth = arrive(game, "18-116L")
    assert game.state.players[1].forwards == []
    sephiroth.entered_turn = 0
    mode(game, 0)
    attack(game, 0)
    assert hand(game, 1) == []


def test_lightning_savior_abilities_only_while_attacking():
    game = new_game(attack_turn=True)
    lightning = play_in(game, "18-117H")
    foe = fwd(game, "Foe", player=1)
    cp(game, "Ice", 2)
    cp(game, "Lightning", 2)
    assert not usable(game, lightning, 1) and not usable(game, lightning, 2)
    assert usable(game, lightning, 3)
    game.apply(Attack(0))
    pass_until(game, lambda: not game.state.stack and usable(game, lightning, 1))
    choose(game, "Foe")
    activate(game, lightning, 1)
    assert foe.dull
    activate(game, lightning, 2)
    assert foe not in game.state.players[1].forwards


def test_yshtola_printed_haste_and_block_restriction_only():
    game = new_game(attack_turn=True)
    yshtola = play_in(game, "12-119L")
    assert has(game, yshtola, "Haste")
    fwd(game, "Big", player=1, cost=4)
    small = fwd(game, "Small", player=1, cost=3)
    attack(game, 0)
    blocks = {a.forward_index for a in game.legal_actions() if isinstance(a, Block)}
    assert blocks == {game.state.players[1].forwards.index(small)}


def test_kain_printed_haste():
    game = new_game()
    kain = play_in(game, "13-073H", entered_turn=game.state.turn)
    assert has(game, kain, "Haste")


def test_cloud_breaks_one_small_and_one_large_forward():
    game = new_game()
    fwd(game, "Small", player=1, cost=4)
    fwd(game, "Large", player=1, cost=5)
    spare = fwd(game, "Spare", player=1, cost=2)
    choose(game, "Small", "Large")
    arrive(game, "19-114L")
    assert game.state.players[1].forwards == [spare]


def test_noctis_recovers_and_leads_a_party():
    game = new_game(attack_turn=True)
    break_zone(game, vanilla("Ignis", categories=("XV",)))
    noctis = arrive(game, "12-121R")
    assert hand(game) == ["Ignis"]
    noctis.entered_turn = 0
    ally = put(game, vanilla("Ally", power=5000, element=noctis.card.elements[0]))
    attack(game, 0, 1)
    assert game.power_of(ally) == 7000 and has(game, ally, "Haste")


def test_garnet_recovers_a_summon():
    game = new_game()
    break_zone(game, vanilla("Spell", card_type="Summon"))
    arrive(game, "19-120C")
    assert hand(game) == ["Spell"]


def test_nine_shrinks_per_class_zero_cadet():
    game = new_game()
    backup(game, "C", job="Class Zero Cadet")
    foe = fwd(game, "Foe", player=1, power=9000)
    choose(game, "Foe")
    arrive(game, "13-123L")  # Nine is a cadet too
    assert game.power_of(foe) == 5000


def test_onion_knight_modes_and_replacement():
    game = new_game()
    foe = fwd(game, "Foe", player=1, power=9000)
    foe.damage = 1000
    cp(game, "Water", 1)
    deck(game, lc("18-125H"))
    mode(game, 0)
    knight = arrive(game, "18-125H")
    assert game.state.players[1].forwards == []
    break_now(game, knight)
    settle(game)
    assert lc("18-125H").name in names(game.state.players[0].forwards)


def test_gawain_searches_a_fire_and_a_water_knight():
    game = new_game()
    deck(
        game,
        vanilla("Lancelot", job="Knight"),
        vanilla("Kay", job="Knight", element="Water"),
    )
    arrive(game, "12-126R")
    assert sorted(hand(game)) == ["Kay", "Lancelot"]


def test_steiner_buffs_or_bounces():
    for choice in (0, 1):
        game = new_game()
        ally = fwd(game, "Ally", power=5000)
        foe = fwd(game, "Foe", player=1, cost=3)
        mode(game, choice)
        choose(game, "Foe")
        arrive(game, "12-127C")
        assert game.power_of(ally) == (7000 if choice == 0 else 5000)
        assert (foe in game.state.players[1].forwards) is (choice == 0)


def test_chime_returns_the_first_and_freezes_the_second():
    game = new_game()
    first = fwd(game, "First", player=1)
    second = fwd(game, "Second", player=1)
    take_all(game)
    arrive(game, "13-127H")
    assert game.state.players[1].forwards == [second] and first
    assert second.dull and second.frozen


def test_mog_vi_first_strike_and_damage_three_entry():
    game = new_game(attack_turn=True)
    damage(game, 0, 3)
    foe = fwd(game, "Foe", player=1)
    choose(game, "Foe")
    mog = arrive(game, "19-125H")
    assert foe.dull and foe.frozen and len(hand(game)) == 1
    mog.entered_turn = 0
    attack(game, 0)
    assert has(game, mog, "First Strike")


def test_warrior_of_light_dulls_to_deal_5000():
    game = new_game()
    warrior = play_in(game, "19-128L")
    for keyword in ("Haste", "First Strike", "Brave"):
        assert has(game, warrior, keyword)
    foe = fwd(game, "Foe", player=1, power=9000)
    choose(game, "Foe")
    activate(game, warrior)
    assert foe.damage == 5000
