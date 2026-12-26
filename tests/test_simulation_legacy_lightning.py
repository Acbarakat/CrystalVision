"""Legacy Collection Lightning cards, played by their Re-* code (#66)."""

from __future__ import annotations

from .legacy_support import (
    Phase,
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
    has,
    lc,
    mode,
    new_game,
    play_in,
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


def test_axis_mills_three_and_recovers_a_forward():
    game = new_game()
    deck(game, vanilla("Ren"), vanilla("Axis"), vanilla("B", card_type="Backup"))
    axis = arrive(game, "15-086R")
    assert sorted(zone(game)) == ["Axis", "B", "Ren"]
    activate(game, axis)
    assert hand(game) == ["Ren"]


def test_alisaie_returns_a_scion_and_dulls_once_per_turn():
    game = new_game()
    break_zone(
        game, vanilla("Scion", cost=3, job="Scion of the Seventh Dawn", element="Fire")
    )
    foe = fwd(game, "Foe", player=1)
    arrive(game, "20-086H")
    assert "Scion" in names(game.state.players[0].forwards)
    assert not foe.dull
    enter(game, vanilla("Tide", element="Water"))
    settle(game)
    assert foe.dull
    foe.dull = False
    enter(game, vanilla("Tide2", element="Water"))
    settle(game)
    assert not foe.dull


def test_aldo_searches_a_lightning_forward():
    game = new_game()
    deck(game, vanilla("Fire"), vanilla("Spark", element="Lightning"))
    arrive(game, "10-086C")
    assert hand(game) == ["Spark"]


def test_ixion_breaks_every_forward_of_cost_2_or_less():
    game = new_game()
    fwd(game, "Mine", cost=2)
    keeper = fwd(game, "Keeper", player=1, cost=3)
    fwd(game, "Small", player=1, cost=1)
    summon(game, "17-090R")
    assert game.state.players[0].forwards == []
    assert game.state.players[1].forwards == [keeper]


def test_urianger_adds_a_category_xiv_character():
    game = new_game()
    twin = vanilla("Scion", categories=("XIV",))
    to_hand(game, vanilla("Other"))
    deck(game, vanilla("Plain"), twin)
    arrive(game, "13-135S")
    assert hand(game) == ["Other", "Scion"]
    assert game.state.players[0].deck[-1].name == "Plain"


def test_exdeath_empties_break_zones_and_grows_with_removed_cards():
    game = new_game()
    break_zone(game, *(vanilla(f"C{i}") for i in range(10)), player=0)
    break_zone(game, vanilla("Theirs"), vanilla("S", card_type="Summon"), player=1)
    exdeath = arrive(game, "17-091L")
    assert zone(game, 0) == [] and zone(game, 1) == ["S"]
    # 11 removed cards, counting both players.
    assert game.power_of(exdeath) == lc("17-091L").power + 2000


def test_estinien_gains_10000_and_first_strike_when_attacking():
    game = new_game(attack_turn=True)
    estinien = play_in(game, "20-088L")
    base = game.power_of(estinien)
    attack(game, 0)
    assert game.power_of(estinien) == base + 10000
    assert has(game, estinien, "First Strike") and has(game, estinien, "Haste")


def test_cid_of_clan_gully_searches_an_ffta2_forward():
    game = new_game()
    deck(game, vanilla("Adel", categories=("FFTA2",)))
    arrive(game, "5-103R")
    assert hand(game) == ["Adel"]


def test_garuda_iii_breaks_every_other_forward():
    game = new_game()
    fwd(game, "Mine")
    fwd(game, "Theirs", player=1)
    garuda = arrive(game, "18-073H")
    assert game.state.players[0].forwards == [garuda]
    assert game.state.players[1].forwards == []


def test_coeurl_grants_power_and_three_keywords():
    game = new_game()
    coeurl = play_in(game, "7-089C")
    ally = fwd(game, "Ally", power=5000)
    choose(game, "Ally")
    activate(game, coeurl)
    assert game.power_of(ally) == 8000
    for keyword in ("Haste", "First Strike", "Brave"):
        assert has(game, ally, keyword)


def test_graha_tia_pays_x_and_plays_a_scion_of_cost_x():
    game = new_game()
    cp(game, "Lightning", 2)
    deck(
        game,
        vanilla("Three", cost=3, job="Scion of the Seventh Dawn"),
        vanilla("Two", cost=2, job="Scion of the Seventh Dawn"),
    )
    mode(game, 1)  # X = 2
    arrive(game, "20-090H")
    assert "Two" in names(game.state.players[0].forwards)
    tia = game.state.players[0].forwards[0]
    base = lc("20-090H").power
    assert game.power_of(tia) == base
    backup(game, "U", job="Standard Unit", categories=("XIV",))
    assert game.power_of(tia) == base + 3000


def test_man_in_black_locks_a_forward_when_you_cast_a_summon():
    game = new_game()
    play_in(game, "17-096H")
    foe = fwd(game, "Foe", player=1, power=30000)
    game.ability_resolver.multi_target_selector = lambda _g, _c, _s, refs, lo, hi: (
        tuple(r for r in refs if _g.resolve_permanent(r).card.name == "Foe")[:hi]
    )
    summon(game, "15-082H")
    assert has(game, foe, "Cannot Attack") and has(game, foe, "Cannot Block")


def test_zemus_plays_a_lightning_forward_of_cost_x():
    game = new_game()
    zemus = play_in(game, "5-108L")
    break_zone(game, vanilla("Bolt", cost=2, element="Lightning"))
    cp(game, "Lightning", 2)
    to_hand(game, vanilla("Held", cost=3))  # X is offered up to a hand cost
    activate(
        game,
        zemus,
        payment=lambda options: next(o for o in options if len(o.spent_cp) == 2),
    )
    assert "Bolt" in names(game.state.players[0].forwards)


def test_zemus_only_in_the_main_phase():
    game = new_game()
    zemus = play_in(game, "5-108L")
    break_zone(game, vanilla("Bolt", cost=1, element="Lightning"))
    cp(game, "Lightning", 2)
    to_hand(game, vanilla("Held", cost=3))
    assert usable(game, zemus)
    game.state.phase = Phase.ATTACK
    assert not usable(game, zemus)


def test_diana_searches_a_cost_1_forward():
    game = new_game()
    deck(game, vanilla("Two", cost=2), vanilla("One", cost=1))
    arrive(game, "12-082R")
    assert hand(game) == ["One"]


def test_merald_haste_and_break_thresholds():
    for members, broken in ((1, False), (3, True)):
        game = new_game()
        for index in range(members):
            backup(game, f"M{index}", job=MORZE)
        foe = fwd(game, "Foe", player=1)
        merald = arrive(game, "16-099C")  # Merald is a member too
        assert has(game, merald, "Haste")
        assert (foe not in game.state.players[1].forwards) is broken


def test_melusine_also_becomes_a_forward():
    game = new_game()
    melusine = play_in(game, "18-081H")
    activate(game, melusine)
    assert game.power_of(melusine) == 7000
    assert not usable(game, melusine)


def test_ranperre_plays_a_category_xi_forward_when_broken():
    game = new_game()
    ranperre = play_in(game, "10-104R")
    to_hand(game, vanilla("Trion", categories=("XI",)))
    break_now(game, ranperre)
    settle(game)
    assert "Trion" in names(game.state.players[0].forwards)


def test_reeve_searches_vincent():
    game = new_game()
    deck(game, vanilla("Vincent"))
    arrive(game, "9-098C")
    assert hand(game) == ["Vincent"]


def test_ricard_takes_a_lightning_card_and_grants_first_strike():
    game = new_game()
    deck(game, vanilla("Fire"), vanilla("Spark", element="Lightning"))
    ricard = arrive(game, "19-084R")
    assert hand(game) == ["Spark"]
    ricard.entered_turn = 0
    ally = fwd(game, "Ally")
    choose(game, "Ally")
    activate(game, ricard)
    assert has(game, ally, "First Strike") and ricard.card.name in zone(game)


def test_louisoix_searches_alphinaud():
    game = new_game()
    deck(game, vanilla("Alphinaud"))
    arrive(game, "5-120C")
    assert hand(game) == ["Alphinaud"]


def test_lumina_searches_a_category_xiii_forward():
    game = new_game()
    deck(game, vanilla("Snow", categories=("XIII",)))
    arrive(game, "13-085R")
    assert hand(game) == ["Snow"]


def test_roche_power_at_three_damage():
    game = new_game()
    roche = play_in(game, "14-095H")
    base = game.power_of(roche)
    damage(game, 0, 3)
    assert game.power_of(roche) == base + 3000 and has(game, roche, "Haste")
