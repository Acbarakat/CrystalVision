"""Opus IV Ice cards (4-026H .. 4-048L) on the real engine (issue #37)."""

from __future__ import annotations

from .opus4_support import (
    Attack,
    activate,
    attack,
    backup,
    block,
    break_now,
    break_zone,
    card,
    cast,
    choose,
    codes,
    cp,
    deck,
    decline_from,
    enter,
    ex_burst,
    fwd,
    has,
    mode,
    new_game,
    no,
    on_field,
    play,
    put,
    searcher,
    settle,
    to_hand,
    usable,
    vanilla,
)


def opp_hand(game, count):
    for index in range(count):
        to_hand(game, vanilla(f"H{index}"), 1)


# -- 4-026H Gestahlian Empire Cid ---------------------------------------------
def test_cid_searches_a_category_vi_forward():
    game = new_game()
    deck(game, "4-040C", vanilla("B", card_type="Backup", categories=("VI",)))
    deck(game, "4-048L")
    enter(game, "4-026H")
    assert codes(game.state.players[0].hand) == ["4-048L"]
    game = new_game()
    deck(game, "4-048L")
    no(game)
    enter(game, "4-026H")
    assert not game.state.players[0].hand


# -- 4-027C / 4-029C dulling abilities ----------------------------------------
def test_bard_and_ghoul_dull_a_forward():
    for code, cps in (("4-027C", 1), ("4-029C", 2)):
        game = new_game()
        source = put(game, code)
        cp(game, "Ice", cps)
        assert not usable(game, source)  # no Forward
        target = fwd(game, "T", player=1)
        activate(game, source)
        assert target.dull
        assert on_field(game, source) is (code == "4-029C")


# -- 4-028C Bard ---------------------------------------------------------------
def test_bard_makes_opponent_discard_two_only_on_own_turn():
    game = new_game()
    bard = put(game, "4-028C")
    cp(game, "Ice", 4)
    opp_hand(game, 3)
    activate(game, bard)
    assert len(game.state.players[1].hand) == 1
    assert not on_field(game, bard)
    game = new_game()
    bard = put(game, "4-028C", player=1)
    cp(game, "Ice", 4, player=1)
    cp(game, "Ice", 2)  # player 0 keeps a window open
    cast(game, "4-003C", resolve=False)
    assert not usable(game, bard)


# -- 4-030C Black Mage -----------------------------------------------------------
def test_black_mage_damages_a_dull_forward_only():
    game = new_game()
    mage = put(game, "4-030C")
    fresh = fwd(game, "Fresh", player=1)
    assert not usable(game, mage)
    tired = fwd(game, "Tired", player=1)
    tired.dull = True
    activate(game, mage)
    assert (tired.damage, fresh.damage) == (4000, 0)
    assert not on_field(game, mage)


# -- 4-031C Sage ------------------------------------------------------------------
def test_sage_freezes_up_to_two_opposing_forwards():
    game = new_game()
    sage = put(game, "4-031C")
    cp(game, "Ice", 2)
    a, b, c = (fwd(game, tag, player=1) for tag in "ABC")
    choose(game, "B", "C")
    activate(game, sage)
    assert (a.frozen, b.frozen, c.frozen) == (False, True, True)


# -- 4-032C Arithmetician ------------------------------------------------------------
def test_arithmetician_dulls_and_freezes_the_selected_cost():
    game = new_game()
    three_mine = fwd(game, "Mine3", cost=3)
    three = fwd(game, "Theirs3", player=1, cost=3)
    two = fwd(game, "Theirs2", player=1, cost=2)
    mode(game, 3)  # the number 3
    enter(game, "4-032C")
    assert (three.dull, three.frozen, three_mine.dull, three_mine.frozen) == (True,) * 4
    assert not two.dull and not two.frozen


# -- 4-033C Shiva --------------------------------------------------------------------
def test_shiva_damage_counts_shivas_in_break_zone():
    game = new_game()
    break_zone(game, "4-033C", "4-033C")
    break_zone(game, "4-033C", player=1)
    standing = fwd(game, "Standing", player=1, power=20000)
    target = fwd(game, "Dull", player=1, power=20000)
    target.dull = True
    cast(game, "4-033C")
    assert (target.damage, standing.damage) == (8000, 0)


def test_shiva_needs_a_dull_forward():
    game = new_game()
    standing = fwd(game, "Standing", player=1)
    assert ex_burst(game, "4-033C")
    assert standing.damage == 0


# -- 4-034R Cid (WOFF) ------------------------------------------------------------------
def test_cid_woff_plays_a_cheap_monster_from_the_break_zone():
    game = new_game()
    cid = put(game, "4-034R")
    assert not usable(game, cid)  # no cheap Monster in the Break Zone
    break_zone(game, "4-124C", "4-025H")
    activate(game, cid)
    assert codes(m.card for m in game.state.players[0].monsters) == ["4-124C"]
    assert not on_field(game, cid)


# -- 4-035R Cid Randell --------------------------------------------------------------
def test_cid_randell_bonus_with_remedi():
    game = new_game()
    cid = put(game, "4-035R")
    base = card("4-035R").power
    put(game, "4-047R", player=1)
    assert game.power_of(cid) == base
    put(game, "4-047R")
    assert game.power_of(cid) == base + 1000


def test_cid_randell_dulls_entering_opposing_forward_unless_paid():
    for pays in (False, True):
        game = new_game()
        put(game, "4-035R")
        cp(game, "Ice", 1, player=1)
        game.optional_selector = lambda *_a, pays=pays: pays
        theirs = enter(game, vanilla("Theirs"), player=1)
        assert theirs.dull is (not pays)
        assert game.state.players[1].backups[0].dull is pays
    game = new_game()
    put(game, "4-035R")
    mine = enter(game, vanilla("Mine"))
    helper = enter(game, vanilla("Helper", card_type="Backup"), player=1)
    assert not mine.dull and not helper.dull


# -- 4-036H Setzer ---------------------------------------------------------------------
def test_setzer_search_and_leave_trigger():
    game = new_game()
    deck(game, "4-048L")
    setzer = enter(game, "4-036H")
    assert codes(game.state.players[0].hand) == ["4-048L"]
    target = fwd(game, "T", player=1)
    break_now(game, setzer)
    assert target.dull and target.frozen


def test_setzer_no_trigger_when_returned_to_hand():
    game = new_game()
    setzer = put(game, "4-036H")
    target = fwd(game, "T", player=1)
    mine = fwd(game, "Mine")
    choose(game, "Setzer", "T")
    game.state.players[0].hand.clear()
    cast(game, "4-143R")  # Leviathan returns Setzer and T to hand
    assert not on_field(game, setzer)
    assert not mine.dull
    assert target.dull is False


# -- 4-037H Serah ----------------------------------------------------------------------
def test_serah_enter_needs_another_xiii_forward():
    for helper in (False, True):
        game = new_game()
        if helper:
            fwd(game, "Ally", categories=("XIII",))
        target = fwd(game, "T", player=1)
        enter(game, "4-037H")
        assert (target.dull, target.frozen) == (helper, helper)


def test_serah_attack_pays_to_make_opponent_discard():
    for pays in (True, False):
        game = new_game(attack_turn=True)
        put(game, "4-037H")
        cp(game, "Ice", 2)
        opp_hand(game, 2)
        game.optional_selector = lambda *_a, pays=pays: pays
        attack(game, 0)
        assert len(game.state.players[1].hand) == (1 if pays else 2)


# -- 4-038L Celes ----------------------------------------------------------------------
def test_celes_freezes_on_enter_and_punishes_on_damage():
    game = new_game(attack_turn=True)
    other = backup(game, "B", player=1)
    choose(game, "B")
    celes = enter(game, "4-038L")
    assert other.frozen
    celes.entered_turn = 0
    tired = fwd(game, "Tired", player=1, power=4000)
    tired.dull = True
    attack(game, 0)
    block(game)
    assert game.state.players[1].damage == 1
    assert not on_field(game, tired)


def test_celes_chooses_which_character_to_freeze():
    game = new_game()
    target = backup(game, "B", player=1)
    choose(game, "B")
    enter(game, "4-038L")
    assert target.frozen


def test_celes_runic_cancels_a_summon_and_reactivates():
    game = new_game()
    celes = put(game, "4-038L", player=1, dull=True)
    cp(game, "Ice", 1, player=1)
    to_hand(game, "4-038L", 1)
    assert not usable(game, celes)
    victim = fwd(game, "V", player=1)
    choose(game, "V")
    cast(game, "4-003C", resolve=False)
    activate(game, celes)
    assert victim.damage == 0
    assert not celes.dull
    assert "4-003C" in codes(game.state.players[0].break_zone)


# -- 4-041R Swampmonk ----------------------------------------------------------------
def test_swampmonk_transforms_and_dulls_on_attack():
    game = new_game(attack_turn=True)
    monk = put(game, "4-041R")
    cp(game, "Ice", 2)
    target = fwd(game, "T", player=1)
    activate(game, monk)
    assert monk.is_forward and game.power_of(monk) == 5000
    assert not usable(game, monk)
    choose(game, "T")
    game.apply(Attack(0))
    settle(game)
    assert target.dull
    block(game)
    game._finish_end_turn()
    assert not monk.is_forward


# -- 4-043C Flan ------------------------------------------------------------------------
def test_flan_search_and_sacrifice_discard():
    game = new_game()
    flan = put(game, "4-043C")
    cp(game, "Ice")
    deck(game, "4-043C")
    activate(game, flan, 1)
    assert codes(game.state.players[0].hand) == ["4-043C"]
    flan.dull = False
    opp_hand(game, 2)
    activate(game, flan, 2)
    assert len(game.state.players[1].hand) == 1
    assert not on_field(game, flan)


# -- 4-044R Mewt -------------------------------------------------------------------------
def test_mewt_finds_cid_randell_or_remedi():
    for wanted in ("4-035R", "4-047R"):
        game = new_game()
        deck(game, wanted)
        searcher(game, wanted)
        enter(game, "4-044R")
        assert codes(game.state.players[0].hand) == [wanted]
        assert ex_burst(game, "4-044R")


# -- 4-045H Mecha Chocobo ---------------------------------------------------------------
def test_mecha_chocobo_cannot_be_chosen_by_summons():
    game = new_game()
    mecha = put(game, "4-045H", player=1)
    other = fwd(game, "Other", player=1)
    cast(game, "4-003C")
    assert mecha.damage == 0 and other.damage == 4000


def test_mecha_chocobo_attack_breaks_cheap_dull_forward_and_self_when_blocked():
    game = new_game(attack_turn=True)
    mecha = put(game, "4-045H")
    cheap = fwd(game, "Cheap", player=1, cost=4)
    cheap.dull = True
    dear = fwd(game, "Dear", player=1, cost=5)
    dear.dull = True
    fwd(game, "Wall", player=1, power=1000)
    attack(game, 0)
    assert not on_field(game, cheap) and on_field(game, dear)
    block(game, 1)
    assert not on_field(game, mecha)


# -- 4-046R Lich -----------------------------------------------------------------------
def test_lich_deals_half_power_rounded_up():
    game = new_game()
    mine = fwd(game, "Mine", power=9000)
    a = fwd(game, "A", player=1, power=9000)
    b = fwd(game, "B", player=1, power=8000)
    c = fwd(game, "C", player=1, power=1000)
    cast(game, "4-046R")
    assert (a.damage, b.damage, mine.damage) == (5000, 4000, 0)
    assert not on_field(game, c)


# -- 4-047R Remedi ---------------------------------------------------------------------
def test_remedi_bonus_with_cid_randell():
    game = new_game()
    remedi = put(game, "4-047R")
    base = card("4-047R").power
    assert game.power_of(remedi) == base
    put(game, "4-035R")
    assert game.power_of(remedi) == base + 1000


def test_remedi_breaks_characters_not_played_from_hand_unless_paid():
    for pays in (False, True):
        game = new_game()
        put(game, "4-047R")
        cp(game, "Ice", 2, player=1)
        game.optional_selector = lambda *_a, pays=pays: pays
        theirs = enter(game, vanilla("Cheat"), player=1)  # not from the hand
        assert on_field(game, theirs) is pays


def test_remedi_ignores_hand_plays_and_own_characters():
    game = new_game()
    put(game, "4-047R")
    decline_from(game, 1)
    mine = enter(game, vanilla("Mine"))
    assert on_field(game, mine)
    theirs = vanilla("FromHand", card_type="Backup")
    to_hand(game, theirs, 1)
    game.deploy_card(
        game.state.players[1], game.state.players[1].hand.pop(), from_zone="hand"
    )
    game.ability_resolver.resolve_all(game)
    assert game.state.players[1].backups[-1].card is theirs


def test_remedi_counts_a_searched_play_as_not_from_hand():
    for pays in (False, True):
        game = new_game()
        put(game, "4-047R", player=1)
        cp(game, "Ice", 2)  # the player whose Character entered pays
        # Player 0 always searches; ``pays`` answers Remedi's 《2》 only.
        game.optional_selector = lambda _g, _p, source, pays=pays: (
            pays or getattr(source, "card", source).code != "4-047R"
        )
        chocobo = vanilla("Chick", cost=2, job="Chocobo")
        deck(game, chocobo)
        for index in range(3):
            to_hand(game, vanilla(f"Fuel{index}", element="Wind"))
        # Played from the hand, so only the searched Chocobo concerns Remedi.
        play(
            game,
            "4-064L",
            payment=lambda options: max(options, key=lambda o: len(o.discards)),
        )
        assert (chocobo in [f.card for f in game.state.players[0].forwards]) is pays


def test_remedi_ignores_a_character_played_from_hand_by_paying():
    game = new_game()
    put(game, "4-047R", player=1)
    made = vanilla("Paid", cost=1)
    cp(game, "Fire", 1)
    play(game, made)
    assert [f.card for f in game.state.players[0].forwards] == [made]


# -- 4-048L Locke -----------------------------------------------------------------------
def test_locke_enter_discard_needs_two_other_vi_characters():
    for others, left in ((1, 2), (2, 1)):
        game = new_game()
        for index in range(others):
            backup(game, f"VI{index}", categories=("VI",))
        opp_hand(game, 2)
        enter(game, "4-048L")
        assert len(game.state.players[1].hand) == left


def test_locke_damage_discard_and_mirage_dive():
    game = new_game(attack_turn=True)
    locke = put(game, "4-048L")
    to_hand(game, "4-048L")
    fwd(game, "Wall", player=1)
    opp_hand(game, 2)
    activate(game, locke)
    assert has(game, locke, "Cannot Be Blocked")
    attack(game, 0)
    blocks = [a for a in game.legal_actions() if type(a).__name__ == "Block"]
    assert not blocks
    if game.decision_player == 1:
        block(game)
    assert len(game.state.players[1].hand) == 1
