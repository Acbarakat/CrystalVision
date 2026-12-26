"""Legacy Collection Ice cards, played by their Re-* code (#66)."""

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
    fwd,
    has,
    hand,
    lc,
    mode,
    monster,
    monster_card,
    new_game,
    play,
    play_in,
    put,
    searcher,
    settle,
    summon,
    to_hand,
    usable,
    vanilla,
)

MORZE = "Morze's Soiree Member"


def test_erwin_discards_and_picks_the_card_with_four_members():
    for members, expected in ((0, ["Keep"]), (4, ["Keep"])):
        game = new_game()
        for index in range(members):
            backup(game, f"M{index}", job=MORZE)
        to_hand(game, vanilla("Keep"), 1)
        to_hand(game, vanilla("Toss"), 1)
        game.discard_selector = lambda *_args: 1
        searcher(game, "Toss")
        arrive(game, "16-022R")
        assert hand(game, 1) == expected


def test_agrias_power_and_discard_when_chosen():
    game = new_game()
    agrias = play_in(game, "16-023H")
    base = game.power_of(agrias)
    backup(game, "B", categories=("FFT",))
    assert game.power_of(agrias) == base + 3000
    to_hand(game, vanilla("Card"), 1)
    game.state.turn_player = 1
    cp(game, "Fire", 3, player=1)
    choose(game, "Agrias")
    enter(game, "PR-108", 1)  # their Squall chooses a Forward
    settle(game)
    assert hand(game, 1) == []


def test_ysayle_searches_an_ice_forward():
    game = new_game()
    deck(game, vanilla("Fire"), vanilla("Frost", element="Ice"))
    arrive(game, "6-022R")
    assert hand(game) == ["Frost"]


def test_weiss_gains_power_at_five_damage():
    game = new_game()
    weiss = play_in(game, "18-019R")
    base = game.power_of(weiss)
    damage(game, 0, 5)
    assert game.power_of(weiss) == base + 1000


def test_vincent_freezes_backups_then_a_character_and_shoots():
    game = new_game()
    backups = [backup(game, f"B{i}", player=1) for i in range(3)]
    arrive(game, "19-019R")
    assert all(made.frozen for made in backups)
    vincent = game.state.players[0].forwards[0]
    vincent.entered_turn = 0
    foe = fwd(game, "Foe", player=1, power=20000)
    choose(game, "Foe")
    activate(game, vincent, 1)
    assert foe.frozen
    vincent.dull = False
    cp(game, "Ice", 1)
    to_hand(game, lc("19-019R"))
    activate(game, vincent, 2)
    assert foe.damage == 8000


def test_unei_flickers_a_forward_on_your_summon():
    game = new_game()
    ally = fwd(game, "Ally")
    ally.damage = 2000
    play_in(game, "10-023H")
    choose(game, "Ally")
    summon(game, "15-082H")  # Hecatoncheir: any Summon
    back = [p for p in game.state.players[0].forwards if p.card.name == "Ally"]
    assert back and back[0].dull


def test_gilgamesh_ffbe_scales_with_break_zone_elements():
    game = new_game()
    gil = play_in(game, "14-023L")
    base = game.power_of(gil)
    for element in ("Fire", "Ice", "Wind"):
        break_zone(game, vanilla(element, element=element))
    assert game.power_of(gil) == base + 1000
    assert has(game, gil, "Haste") and has(game, gil, "First Strike")
    assert not has(game, gil, "Brave")
    for element in ("Earth", "Lightning", "Water", "Light"):
        break_zone(game, vanilla(element, element=element))
    assert has(game, gil, "Brave")


def test_gilgamesh_ffbe_attack_freezes_with_five_elements():
    game = new_game(attack_turn=True)
    play_in(game, "14-023L")
    for element in ("Fire", "Ice", "Wind", "Earth", "Water"):
        break_zone(game, vanilla(element, element=element))
    foe = fwd(game, "Foe", player=1)
    choose(game, "Foe")
    attack(game, 0)
    assert foe.dull and foe.frozen


def test_cait_sith_removes_a_non_backup_from_the_hand():
    game = new_game()
    to_hand(game, vanilla("Back", card_type="Backup"), 1)
    to_hand(game, vanilla("Unit"), 1)
    arrive(game, "11-133S")
    removed = [c.name for c in game.state.players[1].removed_from_game]
    assert removed == ["Unit"]
    assert len(game.state.players[1].hand) == 2  # the Backup plus the draw


def test_goblin_ice_searches_a_monster():
    game = new_game()
    deck(game, monster_card("Beast"))
    goblin = play_in(game, "7-030C")
    activate(game, goblin)
    assert hand(game) == ["Beast"]


def test_cid_randell_power_with_remedi():
    game = new_game()
    cid = play_in(game, "13-022H")
    base = game.power_of(cid)
    backup(game, "R", name="Remedi")
    assert game.power_of(cid) == base + 2000


def test_charlotte_must_be_chosen_and_gains_power_when_hurt():
    game = new_game()
    charlotte = put(game, lc("13-023R"), 1)
    fwd(game, "Other", player=1)
    squall_target = []
    game.ability_resolver.target_selector = lambda g, _c, _s, refs: (
        squall_target.append([g.resolve_permanent(r).card.name for r in refs])
        or refs[0]
    )
    base = game.power_of(charlotte)
    arrive(game, "PR-108")
    assert squall_target[0] == [charlotte.card.name]
    damage(game, 1, 3)
    # Damage 3 (+2000) on top of the +2000 Squall had to give her.
    assert game.power_of(charlotte) == base + 4000


def test_shantotto_discount_and_recovery():
    game = new_game()
    break_zone(game, vanilla("Friend"))
    cp(game, "Ice", lc("16-030L").cost - 3)
    play(game, lc("16-030L"))
    assert hand(game) == ["Friend"]


def test_setzer_freezes_when_two_category_vi_forwards_party():
    game = new_game(attack_turn=True)
    play_in(game, "20-030R")  # a Backup
    for tag in ("VIa", "VIb"):
        put(game, vanilla(tag, element="Ice", categories=("VI",)))
    foe = fwd(game, "Foe", player=1)
    choose(game, "Foe")
    attack(game, 0, 1)
    assert foe.dull and foe.frozen


def test_celes_etb_mode_and_party_mode():
    game = new_game(attack_turn=True)
    to_hand(game, vanilla("Card"), 1)
    mode(game, 1)
    arrive(game, "15-036H")
    assert hand(game, 1) == []
    celes = game.state.players[0].forwards[0]
    celes.entered_turn = 0
    put(game, vanilla("VI", element=celes.card.elements[0], categories=("VI",)))
    foe = fwd(game, "Foe", player=1)
    mode(game, 0)
    choose(game, "Foe")
    attack(game, 0, 1)
    assert foe.frozen


def test_nagmolada_searches_a_monster():
    game = new_game()
    deck(game, monster_card("Beast"))
    arrive(game, "10-039C")
    assert hand(game) == ["Beast"]


def test_nero_searches_weiss_and_forces_a_discard_when_weiss_enters():
    game = new_game()
    deck(game, vanilla("Weiss", element="Ice"))
    arrive(game, "18-028C")
    assert hand(game) == ["Weiss"]
    to_hand(game, vanilla("Card"), 1)
    enter(game, lc("18-019R"))
    settle(game)
    assert hand(game, 1) == []


def test_byblos_needs_three_damage_then_attacks_as_a_forward():
    game = new_game(attack_turn=True)
    byblos = play_in(game, "16-038H")
    assert not usable(game, byblos)
    damage(game, 0, 3)
    to_hand(game, vanilla("Card"), 1)
    activate(game, byblos)
    assert game.power_of(byblos) == 7000
    assert not usable(game, byblos)


def test_physalis_power_with_a_small_hand():
    game = new_game()
    physalis = play_in(game, "18-030H")
    base = lc("18-030H").power
    assert game.power_of(physalis) == base + 3000
    to_hand(game, vanilla("A"))
    to_hand(game, vanilla("B"))
    assert game.power_of(physalis) == base


def test_lasswell_freezes_when_a_knight_arrives():
    game = new_game()
    foe = fwd(game, "Foe", player=1)
    choose(game, "Foe")
    arrive(game, "16-042R")
    assert foe.dull and foe.frozen
    foe.dull = foe.frozen = False
    enter(game, vanilla("Squire", job="Knight"))
    settle(game)
    assert foe.dull and foe.frozen


def test_rinoa_replays_a_forward_dull():
    game = new_game()
    ally = fwd(game, "Ally")
    ally.damage = 1000
    arrive(game, "6-041L")
    back = [p for p in game.state.players[0].forwards if p.card.name == "Ally"]
    assert back and back[0].dull and back[0].damage == 0


def test_shiva_dulls_and_freezes_up_to_three_on_your_turn_only():
    for turn_player, expected in ((0, True), (1, False)):
        game = new_game()
        game.state.turn_player = turn_player
        foes = [fwd(game, "Foe", player=1), monster(game, "Mon", player=1)]
        game.ability_resolver.multi_target_selector = (
            lambda _g, _c, _s, refs, _low, high: tuple(refs[:high])
        )
        summon(game, "8-032R")
        assert all(made.dull and made.frozen for made in foes) is expected


def test_hecatoncheir_hits_every_forward_on_your_turn():
    game = new_game()
    mine = fwd(game, "Mine", power=20000)
    theirs = fwd(game, "Theirs", player=1, power=20000)
    summon(game, "15-082H")
    assert (mine.damage, theirs.damage) == (8000, 8000)
