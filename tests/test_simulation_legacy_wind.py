"""Legacy Collection Wind cards, played by their Re-* code (#66)."""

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
    ex_burst,
    fwd,
    has,
    hand,
    lc,
    mode,
    monster_card,
    new_game,
    play_in,
    put,
    searcher,
    summon,
    to_hand,
    usable,
    vanilla,
    zone,
)


def test_atomos_needs_three_damage_and_wakes_backups_on_attack():
    game = new_game(attack_turn=True)
    atomos = play_in(game, "16-043H")
    assert not usable(game, atomos)
    damage(game, 0, 3)
    sleeper = backup(game, "B", dull=True)
    activate(game, atomos)
    assert game.power_of(atomos) == 7000
    attack(game, 0)
    assert not sleeper.dull


def test_arc_takes_a_fire_earth_or_water_card():
    game = new_game()
    deck(
        game,
        vanilla("Wind", element="Wind"),
        vanilla("Fire"),
        vanilla("Ice", element="Ice"),
    )
    arrive(game, "18-035R")
    assert hand(game) == ["Fire"]
    assert [c.name for c in game.state.players[0].deck[-4:]][:2] == ["Wind", "Ice"]


def test_arc_buffs_forwards_of_four_elements():
    game = new_game()
    arc = play_in(game, "18-035R")
    base = game.power_of(arc)
    for element in ("Fire", "Ice", "Earth"):
        fwd(game, element, element=element)
    assert game.power_of(arc) == base + 2000


def test_alexander_breaks_a_character_of_cost_4_or_more():
    game = new_game()
    cheap = fwd(game, "Cheap", player=1, cost=3)
    big = fwd(game, "Big", player=1, cost=4)
    summon(game, "8-046R")
    assert game.state.players[1].forwards == [cheap] and big.card.name in zone(game, 1)


def test_waltrill_cycles_two_cards_then_draws_with_norschtalen():
    game = new_game()
    to_hand(game, vanilla("A"))
    to_hand(game, vanilla("B"))
    searcher(game, "A", "B")
    waltrill = arrive(game, "8-047C")
    assert sorted(hand(game)) == ["Deck", "Deck"]
    assert sorted(c.name for c in game.state.players[0].deck[-2:]) == ["A", "B"]
    assert not usable(game, waltrill)
    play_in(game, "8-058R")
    waltrill.entered_turn = 0
    activate(game, waltrill)
    assert len(hand(game)) == 2 and waltrill.card.name in zone(game)


def test_cid_pollendina_searches_a_category_iv_forward():
    game = new_game()
    deck(game, vanilla("No"), vanilla("Yes", categories=("IV",)))
    arrive(game, "17-049C")
    assert hand(game) == ["Yes"]


def test_zu_activates_backups():
    game = new_game()
    zu = play_in(game, "7-053C")
    sleeper = backup(game, "B", dull=True)
    activate(game, zu)
    assert not sleeper.dull and zu.card.name in zone(game)


def test_stiltzkin_searches_a_cost_1_monster():
    game = new_game()
    deck(game, vanilla("Two", cost=2), monster_card("One", cost=1))
    arrive(game, "13-043C")
    assert hand(game) == ["One"]


def test_cecil_plays_a_category_iv_character_and_activates_backups():
    game = new_game()
    sleeper = backup(game, "B", dull=True)
    to_hand(game, vanilla("Rosa", cost=4, categories=("IV",)))
    arrive(game, "16-051L")
    assert "Rosa" in [p.card.name for p in game.state.players[0].forwards]
    assert not sleeper.dull


def test_cecil_taxes_a_choice_of_your_forwards():
    game = new_game()
    cecil = play_in(game, "16-051L")
    game.optional_selector = lambda _game, chooser, _source: chooser == 0
    choose(game, cecil.card.name)
    summon(game, "8-046R", player=1)  # their Alexander chooses Cecil
    assert cecil in game.state.players[0].forwards


def test_chocobo_returns_your_forward_and_draws():
    game = new_game()
    fwd(game, "Mine")
    summon(game, "10-055H")
    assert "Mine" in hand(game) and len(hand(game)) == 2


def test_choco_mog_searches_a_moogle():
    game = new_game()
    deck(game, vanilla("Kupo", job="Moogle"))
    summon(game, "6-051C")
    assert hand(game) == ["Kupo"]


def test_norschtalen_searches_an_ffcc_backup():
    game = new_game()
    deck(game, vanilla("Clavat", card_type="Backup", categories=("FFCC",)))
    arrive(game, "8-058R")
    assert hand(game) == ["Clavat"]


def test_bartz_activates_two_category_v_characters_on_entry():
    game = new_game()
    sleepers = [backup(game, f"B{i}", dull=True, categories=("V",)) for i in range(2)]
    choose(game, "B0", "B1")
    arrive(game, "7-059L")
    assert not any(made.dull for made in sleepers)


def test_bartz_rapid_fire_needs_both_other_specials_this_turn():
    game = new_game()
    bartz = play_in(game, "7-059L")
    foe = fwd(game, "Foe", player=1, power=20000)
    for _ in range(4):
        to_hand(game, lc("7-059L"))
    first = {"payment": lambda options: options[0]}
    activate(game, bartz, 3, **first)
    assert not has(game, bartz, "Brave")
    choose(game, "Foe")
    activate(game, bartz, 1, **first)
    assert foe.damage == 5000
    activate(game, bartz, 2, **first)
    assert game.power_of(bartz) == 10000 and has(game, bartz, "First Strike")
    activate(game, bartz, 3, **first)
    assert has(game, bartz, "Haste") and has(game, bartz, "Brave")


def test_balthier_plays_a_cheap_sky_pirate_from_the_break_zone():
    game = new_game()
    break_zone(
        game,
        vanilla("Dear", cost=3, job="Sky Pirate"),
        vanilla("Fran", cost=2, job="Sky Pirate"),
    )
    arrive(game, "13-048H")
    assert "Fran" in [p.card.name for p in game.state.players[0].forwards]
    assert zone(game) == ["Dear"]


def test_pecciotta_activates_the_members():
    game = new_game()
    member = backup(game, "M", dull=True, job="Morze's Soiree Member")
    other = backup(game, "O", dull=True)
    ex_burst(game, lc("16-059C").code)
    assert not member.dull and other.dull


def test_maina_searches_a_ninja_forward():
    game = new_game()
    deck(game, vanilla("Shadow", job="Ninja"))
    arrive(game, "11-060C")
    assert hand(game) == ["Shadow"]


def test_moogle_xi_retrieves_any_card():
    game = new_game()
    moogle = play_in(game, "6-058R")
    deck(game, vanilla("Anything"))
    to_hand(game, lc("6-058R"))
    activate(game, moogle, payment=lambda options: options[0])
    assert "Anything" in hand(game)


def test_yuffie_attack_wakes_your_forwards_and_protects_her():
    game = new_game(attack_turn=True)
    yuffie = play_in(game, "18-050L")
    sleeper = put(game, vanilla("S"), dull=True)
    base = game.power_of(yuffie)
    attack(game, 0)
    assert not sleeper.dull
    assert game.power_of(yuffie) == base + 1000
    assert has(game, yuffie, "Cannot Be Chosen By Opponent")


def test_yuffie_doom_of_the_living_divides_24000():
    game = new_game()
    yuffie = play_in(game, "18-050L")
    foes = [fwd(game, f"Foe{i}", player=1, power=30000) for i in range(2)]
    cp(game, "Wind", 2)
    to_hand(game, lc("18-050L"))
    game.ability_resolver.multi_target_selector = (
        lambda _g, _c, _s, refs, _low, high: tuple(
            r for r in refs if _g.resolve_permanent(r).card.name.startswith("Foe")
        )
    )
    activate(game, yuffie)
    assert sum(made.damage for made in foes) == 24000


def test_lexa_protects_madam_edel_and_boosts_her():
    game = new_game()
    lexa = play_in(game, "16-062C")
    edel = fwd(game, "Edel", power=5000, cost=4, name="Madam Edel")
    choose(game, "Madam Edel")
    activate(game, lexa)
    assert game.power_of(edel) == 6000
    summon(game, "8-046R", player=1)  # their Summon cannot choose Madam Edel
    assert edel in game.state.players[0].forwards


def test_edge_selects_one_of_three_actions():
    for choice in (0, 1, 2):
        game = new_game()
        ally = fwd(game, "Ally", power=5000)
        break_zone(game, vanilla("Gone"), player=1)
        mode(game, choice)
        choose(game, "Ally")
        edge = arrive(game, "20-044L")
        assert game.power_of(ally) == (7000 if choice == 0 else 5000)
        assert (zone(game, 1) == []) is (choice == 1)
        assert has(game, edge, "Haste") is (choice == 2)
