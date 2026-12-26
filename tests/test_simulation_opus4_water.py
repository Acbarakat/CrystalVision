"""Opus IV Water, Light and Dark cards (4-121C .. 4-148L) (issue #37)."""

from __future__ import annotations


from .opus4_support import (
    Attack,
    activate,
    attack,
    block,
    break_now,
    break_zone,
    card,
    cast,
    choose,
    codes,
    cp,
    damage,
    deck,
    enter,
    ex_burst,
    fwd,
    has,
    hold_priority,
    mode,
    monster,
    monster_card,
    new_game,
    no,
    on_field,
    put,
    searcher,
    to_hand,
    usable,
    vanilla,
)


def hand(game, player=0):
    return game.state.players[player].hand


# -- 4-121C Adamantoise ------------------------------------------------------
def test_adamantoise_shields_and_draws():
    game = new_game()
    turtle = put(game, "4-121C")
    target = fwd(game, "T", power=9000)
    activate(game, turtle)
    assert len(hand(game)) == 1 and not on_field(game, turtle)
    assert game.deal_damage(target, 5000) == 2000
    assert game.deal_damage(target, 5000) == 5000  # only the next damage


# -- 4-122C Mystic ----------------------------------------------------------
def test_mystic_weakens():
    game = new_game()
    mystic = put(game, "4-122C")
    target = fwd(game, "T", player=1, power=5000)
    activate(game, mystic)
    assert game.power_of(target) == 4000 and not on_field(game, mystic)


# -- 4-123H Gau ------------------------------------------------------------------
def test_gau_power_and_monster_revival():
    game = new_game()
    break_zone(game, "4-025H", "4-124C")
    gau = enter(game, "4-123H")
    assert codes(m.card for m in game.state.players[0].monsters) == ["4-124C"]
    base = card("4-123H").power
    assert game.power_of(gau) == base + 1000
    monster(game, "Theirs", player=1)
    monster(game, "Mine")
    assert game.power_of(gau) == base + 2000


def test_gau_rage_needs_three_monsters():
    game = new_game()
    gau = put(game, "4-123H")
    cp(game, "Water")
    to_hand(game, "4-123H")
    target = fwd(game, "T", player=1)
    pets = [monster(game, f"M{i}") for i in range(2)]
    assert not usable(game, gau)
    third = monster(game, "M2")
    third_count = len(pets) + 1
    assert third_count == 3 and on_field(game, third)
    choose(game, "T")
    activate(game, gau)
    assert not on_field(game, target) and gau.dull


def test_gau_rage_counts_a_monster_that_became_a_forward():
    game = new_game()
    gau = put(game, "4-123H")
    cp(game, "Water", 2)
    to_hand(game, "4-123H")
    fwd(game, "T", player=1)
    monster(game, "M0")
    monster(game, "M1")
    dragon = put(game, "4-124C")
    activate(game, dragon)
    assert dragon.is_forward
    assert usable(game, gau)


# -- 4-124C Green Dragon (already implemented) -------------------------------------
def test_green_dragon_becomes_a_forward_until_end_of_turn():
    game = new_game()
    dragon = put(game, "4-124C")
    cp(game, "Water", 2)
    activate(game, dragon)
    assert dragon.is_forward and game.power_of(dragon) == 7000
    assert not usable(game, dragon)
    game._finish_end_turn()
    assert not dragon.is_forward


# -- 4-125C Clione -----------------------------------------------------------------
def test_clione_cancels_either_players_summon_and_draws():
    for caster in (0, 1):
        game = new_game()
        clione = put(game, "4-125C")
        victim = fwd(game, "V", player=1)
        choose(game, "V")
        cast(game, "4-003C", player=caster)
        assert victim.damage == 0
        assert not on_field(game, clione)
        assert "4-003C" in codes(game.state.players[caster].break_zone)
        assert len(hand(game)) == 1


def test_clione_draws_when_broken():
    game = new_game()
    clione = put(game, "4-125C")
    break_now(game, clione)
    assert len(hand(game)) == 1


# -- 4-126R Gladiator ----------------------------------------------------------------
def test_gladiator_revives_a_cheap_standard_unit():
    game = new_game()
    gladiator = put(game, "4-126R")
    cp(game, "Water")
    dear = vanilla("Dear", cost=4, job="Standard Unit")
    other = vanilla("Other", cost=1, job="Knight")
    break_zone(game, dear, other)
    assert not usable(game, gladiator)
    cheap = vanilla("Cheap", cost=3, job="Standard Unit")
    break_zone(game, cheap)
    activate(game, gladiator)
    assert [f.card for f in game.state.players[0].forwards] == [cheap]
    assert not on_field(game, gladiator)


# -- 4-128C PuPu ------------------------------------------------------------------------
def test_pupu_discards_then_draws_two():
    game = new_game()
    to_hand(game, vanilla("Junk", element="Earth"))
    assert ex_burst(game, "4-128C")
    assert names_of(hand(game)) == ["Deck", "Deck"]
    assert names_of(game.state.players[0].break_zone) == ["Junk"]


def names_of(cards):
    return [made.name for made in cards]


# -- 4-129L Steiner -----------------------------------------------------------------------
def test_steiner_draws_at_three_damage():
    for received, drawn in ((2, 0), (3, 1)):
        game = new_game()
        damage(game, 0, received)
        steiner = enter(game, "4-129L")
        assert len(hand(game)) == drawn
        assert not usable(game, steiner)  # the dull-cost clause is blocked


# -- 4-130H Strago ----------------------------------------------------------------------------
def test_strago_returns_only_with_another_vi_forward():
    for helper in (False, True):
        game = new_game()
        if helper:
            fwd(game, "Ally", categories=("VI",))
        target = monster(game, "M", player=1)
        enter(game, "4-130H")
        assert on_field(game, target) is (not helper)


def test_strago_grand_delta_divides_equally_rounding_up():
    game = new_game()
    strago = put(game, "4-130H")
    cp(game, "Water", 2)
    to_hand(game, "4-130H")
    theirs = [fwd(game, f"T{i}", player=1) for i in range(5)]
    mine = fwd(game, "Mine")
    activate(game, strago)
    assert [t.damage for t in theirs] == [3000] * 5  # 2400 rounded up
    assert mine.damage == 0


# -- 4-131R Tonbetty ---------------------------------------------------------------------------
def test_tonbetty_search():
    for wanted in ("4-137L", "4-132R"):
        game = new_game()
        deck(game, wanted)
        searcher(game, wanted)
        enter(game, "4-131R")
        assert codes(hand(game)) == [wanted]


# -- 4-132R Tonberries -------------------------------------------------------------------------
def test_tonberries_three_weakenings():
    game = new_game()
    target = fwd(game, "T", player=1, power=9000)
    tonberries = enter(game, "4-132R")
    assert game.power_of(target) == 7000
    cp(game, "Water")
    activate(game, tonberries, 2)
    assert game.power_of(target) == 3000 and not on_field(game, tonberries)
    other = put(game, "4-132R")
    activate(game, other, 1)
    assert game.power_of(target) == 1000


# -- 4-133C Viking -------------------------------------------------------------------------------
def test_viking_draws_on_enter_and_any_leave():
    game = new_game()
    viking = enter(game, "4-133C")
    assert len(hand(game)) == 1
    break_now(game, viking)
    assert len(hand(game)) == 2
    game = new_game()
    put(game, "4-133C")
    fwd(game, "T", player=1)
    choose(game, "Viking", "T")
    cast(game, "4-143R")
    assert sorted(codes(hand(game))) == ["4-133C", "T-Deck"]


# -- 4-134C Brahne -----------------------------------------------------------------------------------
def test_brahne_searches_a_standard_unit_forward():
    game = new_game()
    unit = vanilla("Unit", job="Standard Unit")
    deck(game, vanilla("Back", card_type="Backup", job="Standard Unit"), unit)
    enter(game, "4-134C")
    assert hand(game) == [unit]


# -- 4-135R Beatrix -----------------------------------------------------------------------------------
def test_beatrix_bonus_and_attack_weakening():
    game = new_game(attack_turn=True)
    beatrix = put(game, "4-135R")
    base = card("4-135R").power
    assert game.power_of(beatrix) == base
    put(game, "4-129L")
    assert game.power_of(beatrix) == base + 1000
    mine = fwd(game, "Mine", power=9000)
    theirs = fwd(game, "T", player=1, power=9000)
    attack(game, 0)
    assert (game.power_of(theirs), game.power_of(mine)) == (8000, 9000)
    late = fwd(game, "Late", player=1, power=9000)
    assert game.power_of(late) == 9000  # not on the field when it triggered


# -- 4-136C Summoner ------------------------------------------------------------------------------------
def test_summoner_cancels_only_cheap_summons():
    for code, cancels in (("4-003C", True), ("4-073C", False)):
        game = new_game()
        summoner = put(game, "4-136C", player=1)
        hold_priority(game)
        victim = fwd(game, "V", player=1, power=20000)
        assert not usable(game, summoner)
        choose(game, "V")
        cast(game, code, resolve=False)
        assert usable(game, summoner) is cancels
        if cancels:
            activate(game, summoner)
            assert victim.damage == 0 and not on_field(game, summoner)


# -- 4-137L Mira ---------------------------------------------------------------------------------------
def test_mira_reduces_monster_costs_to_no_less_than_one():
    game = new_game()
    put(game, "4-137L")
    me, them = game.state.players
    pet = card("4-124C")
    assert game._play_cost_reduction(me, pet, 2) == 1
    assert game._play_cost_reduction(me, card("4-018R"), 1) == 1
    assert game._play_cost_reduction(me, card("4-145H"), 3) == 3
    assert game._play_cost_reduction(them, pet, 2) == 2


def test_mira_dulls_to_search_the_same_named_monster():
    for dull, expected in ((False, ["4-124C"]), (True, [])):
        game = new_game()
        mira = put(game, "4-137L", dull=dull)
        pet = put(game, "4-124C")
        deck(game, "4-018R", "4-124C")
        break_now(game, pet)
        assert codes(hand(game)) == expected
        assert mira.dull


def test_mira_may_decline_and_ignores_opposing_monsters():
    game = new_game()
    mira = put(game, "4-137L")
    theirs = put(game, "4-124C", player=1)
    deck(game, "4-124C")
    break_now(game, theirs)
    assert not mira.dull
    no(game)
    mine = put(game, "4-124C")
    break_now(game, mine)
    assert not mira.dull and not hand(game)


# -- 4-138R Merlwyb ------------------------------------------------------------------------------------
def test_merlwyb_searches_a_water_forward():
    game = new_game()
    wet = vanilla("Wet", element="Water")
    deck(game, vanilla("Dry"), wet)
    enter(game, "4-138R")
    assert hand(game) == [wet]


# -- 4-139C Moogle (THEATRHYTHM) ----------------------------------------------------------------------------
def test_theatrhythm_moogle_cantrip():
    game = new_game()
    moogle = put(game, "4-139C")
    cp(game, "Water")
    activate(game, moogle)
    assert len(hand(game)) == 1 and not on_field(game, moogle)


# -- 4-140H Mog (VI) ---------------------------------------------------------------------------------
def test_mog_draws():
    game = new_game()
    mog = put(game, "4-140H")
    activate(game, mog)
    assert len(hand(game)) == 1 and mog.dull


# -- 4-141C Mime ------------------------------------------------------------------------------------------
def test_mime_takes_the_weakest_opposing_power():
    game = new_game()
    mime = put(game, "4-141C")
    cp(game, "Water", 2)
    fwd(game, "Mine", power=1000)
    fwd(game, "A", player=1, power=9000)
    fwd(game, "B", player=1, power=7000)
    activate(game, mime)
    assert game.power_of(mime) == 7000
    game._finish_end_turn()
    assert game.power_of(mime) == card("4-141C").power


def test_mime_unchanged_without_opposing_forwards():
    game = new_game()
    mime = put(game, "4-141C")
    cp(game, "Water")
    activate(game, mime)
    assert game.power_of(mime) == card("4-141C").power


# -- 4-142R Malboro ----------------------------------------------------------------------------------
def test_malboro_bad_breath_when_blocked():
    game = new_game(attack_turn=True)
    malboro = put(game, "4-142R")
    cp(game, "Water")
    blocker = fwd(game, "Blocker", player=1, power=9000)
    bystander = fwd(game, "By", player=1, power=9000)
    activate(game, malboro)
    assert malboro.is_forward and game.power_of(malboro) == 6000
    assert not usable(game, malboro)
    attack(game, 0)
    block(game, 0)
    assert game.power_of(bystander) == 7000
    assert not on_field(game, blocker) or blocker.damage == 6000


def test_malboro_bad_breath_when_it_blocks():
    game = new_game(attack_turn=True)
    attacker = fwd(game, "A", power=9000)
    bystander = fwd(game, "By", power=9000)
    malboro = put(game, "4-142R", player=1)
    # A Forward already there, so there is a block to declare at all.
    fwd(game, "Spare", player=1)
    cp(game, "Water", 1, player=1)
    game.apply(Attack(0))  # player 1 may respond before the Attack Phase
    assert game.decision_player == 1
    activate(game, malboro)
    assert malboro.is_forward
    attack(game, 0)
    block(game, game.state.players[1].forwards.index(malboro))
    assert game.power_of(bystander) == 7000
    assert not on_field(game, malboro) and attacker.damage == 6000


# -- 4-143R Leviathan ----------------------------------------------------------------------------------
def test_leviathan_returns_both():
    game = new_game()
    mine = fwd(game, "Mine")
    theirs = fwd(game, "Theirs", player=1)
    cast(game, "4-143R")
    assert not on_field(game, mine) and not on_field(game, theirs)
    assert "T-Mine" in codes(hand(game))
    assert codes(hand(game, 1)) == ["T-Theirs"]


# -- 4-144H Relm -------------------------------------------------------------------------------------------
def test_relm_takes_a_monster_from_the_top_five():
    game = new_game()
    a, b = monster_card("PetA"), monster_card("PetB")
    top = deck(game, vanilla("X"), a, vanilla("Y"), b, vanilla("Z"))
    mode(game, 1)  # the second Monster
    enter(game, "4-144H")
    me = game.state.players[0]
    assert me.hand == [b]
    assert names_of(me.deck[-4:]) == ["X", "PetA", "Y", "Z"]
    assert len(top) == 5 and a in me.deck


def test_relm_without_a_monster_bottoms_all_five():
    game = new_game()
    deck(game, *[vanilla(f"V{i}") for i in range(5)])
    assert ex_burst(game, "4-144H")
    assert not hand(game)
    assert names_of(game.state.players[0].deck[-5:]) == [f"V{i}" for i in range(5)]


def test_relm_animates_a_monster():
    game = new_game()
    relm = put(game, "4-144H")
    assert not usable(game, relm)
    pet = monster(game, "Pet")
    activate(game, relm)
    assert pet.is_forward and game.power_of(pet) == 7000
    game._finish_end_turn()
    assert not pet.is_forward


# -- 4-145H Cloud -------------------------------------------------------------------------------------------
def test_cloud_enter_needs_another_vii_forward():
    for helper, expected in ((False, 0), (True, 7000)):
        game = new_game()
        if helper:
            fwd(game, "Ally", categories=("VII",))
        target = fwd(game, "T", player=1, power=20000)
        enter(game, "4-145H")
        assert target.damage == expected


def test_cloud_blade_beam():
    game = new_game()
    cloud = put(game, "4-145H")
    cp(game, "Fire", 2)
    to_hand(game, "4-145H")
    assert not usable(game, cloud)  # no opposing Forward to choose
    a, b, c = (fwd(game, t, player=1, power=20000) for t in "ABC")
    mine = fwd(game, "Mine")
    choose(game, "B")
    activate(game, cloud)
    assert (a.damage, b.damage, c.damage, mine.damage) == (4000, 8000, 4000, 0)
    assert cloud.dull


# -- 4-146L Terra ----------------------------------------------------------------------------------------
def test_terra_search_and_riot_blade():
    game = new_game()
    dear, cheap = card("4-114L"), card("4-003C")
    deck(game, dear, cheap)
    terra = enter(game, "4-146L")
    assert hand(game) == [cheap]
    terra.entered_turn = 0
    cp(game, "Fire", 2)
    to_hand(game, "4-146L")
    target = fwd(game, "T", player=1, power=20000)
    choose(game, "T")
    activate(game, terra)
    assert target.damage == 6000
    assert dear in hand(game)


# -- 4-147H Kefka ----------------------------------------------------------------------------------------
def test_kefka_searches_and_animates_all_own_monsters():
    game = new_game()
    deck(game, "4-124C")
    kefka = enter(game, "4-147H")
    assert codes(hand(game)) == ["4-124C"]
    kefka.entered_turn = 0
    pets = [monster(game, "A"), monster(game, "B")]
    theirs = monster(game, "T", player=1)
    activate(game, kefka)
    assert [game.power_of(p) for p in pets] == [7000, 7000]
    assert not theirs.is_forward
    late = monster(game, "Late")
    assert not late.is_forward
    game._finish_end_turn()
    assert not any(p.is_forward for p in pets)


# -- 4-148L Shadow Lord ------------------------------------------------------------------------------------
def test_shadow_lord_breaks_cheap_forwards():
    game = new_game()
    mine = fwd(game, "Mine", cost=2)
    cheap = fwd(game, "Cheap", player=1, cost=1)
    big = fwd(game, "Big", player=1, cost=3)
    lord = enter(game, "4-148L")
    assert not on_field(game, mine) and not on_field(game, cheap)
    assert on_field(game, big) and on_field(game, lord)
    assert has(game, lord, "Brave")


# -- vanilla and keyword-only cards need no script -------------------------------------------------------------
def test_textless_and_keyword_only_cards():
    game = new_game(attack_turn=True)
    for code in ("4-040C", "4-084C"):
        assert not card(code).text.strip()
        put(game, code)
    ninja = put(game, "4-108C", entered_turn=2)
    assert has(game, ninja, "Haste")
