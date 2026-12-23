"""Opus III Wind cards (3-049C .. 3-073C, 3-150S): one test group per card.

Real engine, real Lua scripts: abilities are activated with real payments,
triggers come from engine events. Rulings: Game Research (see the PR).
"""

from __future__ import annotations

from crystalvision.simulation.engine.abilities import has_keyword

from .opus3_support import (
    CARDS,
    Block,
    ability_action,
    activate,
    attack,
    block,
    card,
    choose,
    cp,
    enter,
    hold_priority,
    new_game,
    pick_card,
    play,
    put,
    to_hand,
    vanilla,
)


def foe(game, tag="Foe", power=9000, cost=3, player=1, **kw):
    return put(game, vanilla(tag, power, cost, **kw), player)


def cost_of(game, code, player=0):
    return game.card_payment_spec(card(code), None, player).required_total


def cadet(tag, card_type="Forward", **kw):
    return vanilla(tag, job="Class Zero Cadet", card_type=card_type, **kw)


# ------------------------------------------------------------- 3-049C
def test_izana_searches_job_or_name_chocobo():
    game = new_game()
    deck = game.state.players[0].deck
    deck.insert(2, vanilla("Bird", job="Chocobo"))
    game.search_choice_selector = pick_card("Bird")
    enter(game, "3-049C")
    assert [c.name for c in game.state.players[0].hand] == ["Bird"]
    game = new_game()
    game.state.players[0].deck.insert(2, vanilla("C", name="Chocobo"))
    enter(game, "3-049C")
    assert [c.name for c in game.state.players[0].hand] == ["Chocobo"]


def test_izana_finds_nothing_without_a_chocobo():
    game = new_game()
    enter(game, "3-049C")
    assert not game.state.players[0].hand


# ------------------------------------------------------------- 3-050L
def test_aerith_cost_reduction_and_backup_ability_protection():
    game = new_game()
    assert cost_of(game, "3-050L") == 3
    put(game, vanilla("VIIBk", card_type="Backup", categories=("VII",)))
    assert cost_of(game, "3-050L") == 3  # a Forward is required
    put(game, vanilla("VII", categories=("VII",)))
    assert cost_of(game, "3-050L") == 2
    put(game, "3-050L")
    mine = put(game, vanilla("Mine"))
    my_backup = put(game, vanilla("MyBk", card_type="Backup"))
    their_backup = put(game, "3-035R", player=1)
    their_forward = put(game, "3-052C", player=1)
    assert game.is_protected_from(mine, "choose", their_backup, 1)
    assert not game.is_protected_from(mine, "choose", their_forward, 1)
    assert not game.is_protected_from(mine, "choose", card("3-032R"), 1)
    assert not game.is_protected_from(my_backup, "choose", their_backup, 1)
    assert not game.is_protected_from(mine, "choose", put(game, "3-035R"), 0)


def test_aerith_blocks_an_opponent_backup_ability_target():
    game = new_game()
    game.state.turn_player = 1
    put(game, "3-050L")
    mine = put(game, vanilla("Mine"))
    shelke = put(game, "3-035R", player=1)
    cp(game, "Ice", 4, player=1)
    activate(game, shelke)
    assert not mine.dull  # no legal target


# ------------------------------------------------------------- 3-051R
def test_eight_activates_up_to_three_cadet_characters():
    game = new_game()
    cadets = [
        put(game, cadet("C1"), dull=True),
        put(game, cadet("B1", card_type="Backup"), dull=True),
        put(game, cadet("C2"), dull=True),
        put(game, cadet("C3"), dull=True),
    ]
    other = put(game, vanilla("Other"), dull=True)
    theirs = foe(game, "TheirCadet", job="Class Zero Cadet")
    theirs.dull = True
    choose(game, "C1", "B1", "C2", "TheirCadet", "Other")
    enter(game, "3-051R")
    assert [c.dull for c in cadets] == [False, False, False, True]
    assert other.dull and theirs.dull


def test_eight_phantom_rush():
    game = new_game()
    eight = put(game, "3-051R")
    to_hand(game, "3-051R")
    cp(game, "Wind", 1)
    activate(game, eight)
    assert game.is_protected_from(eight, "choose", card("3-032R"), 1)
    assert not game.is_protected_from(eight, "choose", card("3-032R"), 0)
    assert game.deal_damage(eight, 9000) == 0
    assert game.deal_damage(eight, 3000) == 3000  # only the next one


# ------------------------------------------------------------- 3-052C
def test_dancer_pings_all_opponent_forwards():
    game = new_game()
    dancer = put(game, "3-052C")
    a, b = foe(game, "A"), foe(game, "B")
    mine = put(game, vanilla("Mine"))
    activate(game, dancer)
    assert a.damage == b.damage == 1000 and mine.damage == 0
    assert dancer.dull


# ------------------------------------------------------------- 3-053C
def test_ranger_cannot_be_chosen_by_opponent_abilities_only():
    game = new_game()
    ranger = put(game, "3-053C")
    shelke = put(game, "3-035R", player=1)
    assert game.is_protected_from(ranger, "choose", shelke, 1)
    assert not game.is_protected_from(ranger, "choose", card("3-032R"), 1)
    assert not game.is_protected_from(ranger, "choose", put(game, "3-035R"), 0)


# ------------------------------------------------------------- 3-054C
def test_black_chocobo_party_cannot_be_blocked():
    game = new_game(attack_turn=True)
    put(game, "3-054C")
    put(game, vanilla("Mate", element="Wind"))
    foe(game, "Blocker")
    attack(game, 0, 1)
    assert not [a for a in game.legal_actions() if isinstance(a, Block)]


def test_black_chocobo_alone_can_be_blocked():
    game = new_game(attack_turn=True)
    put(game, "3-054C")
    foe(game, "Blocker")
    attack(game, 0)
    assert [a for a in game.legal_actions() if isinstance(a, Block)]


# ------------------------------------------------------------- 3-055C
def test_thief_mills_two_from_opponent():
    game = new_game()
    thief = put(game, "3-055C")
    cp(game, "Wind", 2)
    before = len(game.state.players[1].deck)
    activate(game, thief)
    assert len(game.state.players[1].deck) == before - 2
    assert len(game.state.players[1].break_zone) == 2
    assert thief.card in game.state.players[0].break_zone


# ------------------------------------------------------------- 3-056H
def test_zidane_enter_discards_selected_card_and_power_condition():
    game = new_game()
    keep, lose, extra = vanilla("Keep"), vanilla("Lose"), vanilla("Extra")
    for c in (keep, lose, extra):
        to_hand(game, c, player=1)
    game.search_choice_selector = pick_card("Lose")
    zidane = enter(game, "3-056H")
    assert game.state.players[1].hand == [keep, extra]
    assert lose in game.state.players[1].break_zone
    assert game.power_of(zidane) == 7000  # 2 cards left
    to_hand(game, vanilla("More"), player=1)
    assert game.power_of(zidane) == 3000


# ------------------------------------------------------------- 3-057R
def test_seven_restricts_cadet_blockers_by_cost():
    game = new_game(attack_turn=True)
    put(game, "3-057R")
    put(game, cadet("Cadet"))
    big = foe(game, "Big", cost=4)
    small = foe(game, "Small", cost=3)
    attack(game, 1)
    them = game.state.players[1].forwards
    blocks = {a.forward_index for a in game.legal_actions() if isinstance(a, Block)}
    assert blocks == {them.index(small)}
    assert big in them


def test_seven_snakebite_cancels_an_opponent_auto_ability_on_the_stack():
    game = new_game()
    game.state.turn_player = 1
    game.state.turn = 2
    seven = put(game, "3-057R")
    to_hand(game, "3-057R")
    cp(game, "Fire", 2, player=1)
    mine = put(game, vanilla("Mine", 20000))
    assert ability_action(game, seven, player=0) is None  # nothing to cancel
    play(game, "3-018C", player=1, resolve=False)  # Vivi: enter trigger
    assert [item.kind for item in game.state.stack] == ["trigger"]
    assert game.decision_player == 0
    activate(game, seven)
    assert mine.damage == 0
    assert any("cancels" in line for line in game.state.log)


def test_seven_snakebite_cannot_cancel_a_summon():
    game = new_game()
    game.state.turn_player = 1
    game.state.turn = 2
    seven = put(game, "3-057R")
    to_hand(game, "3-057R")
    cp(game, "Ice", 2, player=1)
    hold_priority(game, player=0)  # so player 0 gets to respond
    put(game, vanilla("Mine"))
    play(game, "3-032R", player=1, resolve=False)  # Shiva: a Summon
    assert game.state.stack and game.decision_player == 0
    assert ability_action(game, seven) is None


# ------------------------------------------------------------- 3-058C
def test_sky_pirate_replica_activates_one_of_my_backups():
    game = new_game(attack_turn=True)
    put(game, "3-058C")
    mine = cp(game, "Wind", 1)[0]
    mine.dull = True
    theirs = cp(game, "Ice", 1, player=1)[0]
    theirs.dull = True
    attack(game, 0)
    assert not mine.dull and theirs.dull


# ------------------------------------------------------------- 3-059H
def test_king_tycoon_searches_faris_or_lenna():
    game = new_game()
    deck = game.state.players[0].deck
    deck.insert(3, card("3-019H"))
    deck.insert(6, card("3-144L"))
    game.search_choice_selector = pick_card("Lenna")
    enter(game, "3-059H")
    assert [c.code for c in game.state.players[0].hand] == ["3-144L"]
    game = new_game()
    game.state.players[0].deck.insert(0, card("3-019H"))
    game._resolve_ex_burst(0, card("3-059H"))
    assert [c.code for c in game.state.players[0].hand] == ["3-019H"]


# ------------------------------------------------------------- 3-060R
def test_tsukinowa_printed_block_restriction_and_edge_haste():
    game = new_game(attack_turn=True)
    tsukinowa = put(game, "3-060R")
    assert not has_keyword(tsukinowa, "Haste", game.state.turn, game)
    edge = next(c for c in CARDS if c.name == "Edge")
    put(game, edge)
    assert has_keyword(tsukinowa, "Haste", game.state.turn, game)
    big = foe(game, "Big", cost=3)
    small = foe(game, "Small", cost=2)
    attack(game, 0)
    them = game.state.players[1].forwards
    blocks = {a.forward_index for a in game.legal_actions() if isinstance(a, Block)}
    assert blocks == {them.index(small)} and big in them


# ------------------------------------------------------------- 3-061R
def test_diablos_counts_characters_and_activates_backups_with_a_cadet():
    game = new_game()
    cp(game, "Wind", 3)
    put(game, cadet("Cadet"))
    target = foe(game, power=20000)
    choose(game, "Foe")
    game.ability_resolver.multi_target_selector = (
        lambda _g, _c, _s, refs, _lo, hi: tuple(refs[:hi])
    )
    play(game, "3-061R")
    assert target.damage == 4000  # 3 Backups + 1 Forward
    assert not any(b.dull for b in game.state.players[0].backups)


def test_diablos_without_a_cadet_leaves_backups_dull():
    game = new_game()
    cp(game, "Wind", 3)
    put(game, vanilla("Plain"))
    target = foe(game, power=20000)
    choose(game, "Foe")
    play(game, "3-061R")
    assert target.damage == 4000
    assert all(b.dull for b in game.state.players[0].backups)


# ------------------------------------------------------------- 3-062C
def test_deuce_concerto_scales_with_cadet_forwards():
    game = new_game()
    deuce = put(game, "3-062C")
    to_hand(game, "3-062C")
    cp(game, "Wind", 1)
    put(game, cadet("C1"))
    put(game, cadet("C2"))
    put(game, cadet("CB", card_type="Backup"))
    target = foe(game, power=20000)
    choose(game, "Foe")
    activate(game, deuce, 2)
    assert target.damage == 8000


def test_deuce_first_ability_needs_an_attacking_forward():
    game = new_game()
    deuce = put(game, "3-062C")
    cp(game, "Wind", 1)
    target = foe(game, power=20000)
    activate(game, deuce)
    assert target.damage == 0


# ------------------------------------------------------------- 3-063H
def test_dorgann_removes_itself_and_a_forward_from_the_game():
    game = new_game()
    dorgann = put(game, "3-063H")
    target = foe(game)
    choose(game, "Foe")
    activate(game, dorgann)
    me, them = game.state.players
    assert dorgann.card in me.removed_from_game
    assert target.card in them.removed_from_game
    assert not me.forwards and not them.forwards


# ------------------------------------------------------------- 3-064H
def test_trey_protection_depends_on_active_or_dull():
    game = new_game()
    trey = put(game, "3-064H")
    shelke = put(game, "3-035R", player=1)
    shiva = card("3-032R")
    assert game.is_protected_from(trey, "choose", shelke, 1)
    assert not game.is_protected_from(trey, "choose", shiva, 1)
    trey.dull = True
    assert not game.is_protected_from(trey, "choose", shelke, 1)
    assert game.is_protected_from(trey, "choose", shiva, 1)


# ------------------------------------------------------------- 3-065L
def test_bartz_three_jobs_haste_and_first_strike():
    game = new_game()
    bartz = put(game, "3-065L")
    turn = game.state.turn
    put(game, vanilla("K", job="Knight"))
    assert not has_keyword(bartz, "Haste", turn, game)
    put(game, vanilla("M", job="Monk"))  # Freelancer + Knight + Monk
    assert has_keyword(bartz, "Haste", turn, game)
    assert has_keyword(bartz, "First Strike", turn, game)
    assert not has_keyword(bartz, "Brave", turn, game)
    assert game.power_of(bartz) == 6000


def test_bartz_five_jobs_power_brave_and_two_attacks():
    game = new_game(attack_turn=True)
    bartz = put(game, "3-065L")
    for job in ("Knight", "Monk", "Thief", "Ninja"):
        put(game, vanilla(job, job=job))
    put(game, vanilla("BkJob", card_type="Backup", job="Dragoon"))  # no
    assert game.power_of(bartz) == 9000
    assert has_keyword(bartz, "Brave", game.state.turn, game)
    attack(game, 0)
    block(game)
    attack(game, 0)  # Brave: still active, may attack again
    block(game)
    assert bartz.attacks_this_turn == 2


# ------------------------------------------------------------- 3-066R
def test_barbariccia_sets_power_to_1000_until_end_of_turn():
    game = new_game()
    target = foe(game, power=9000)
    target.power_bonus = 2000
    enter(game, "3-066R")
    assert game.power_of(target) == 1000


# ------------------------------------------------------------- 3-067R
def test_wind_drake_returns_another_forward_and_itself():
    game = new_game()
    drake = put(game, "3-067R")
    mine = put(game, vanilla("Mine"))
    foe(game)
    activate(game, drake)
    hand = game.state.players[0].hand
    assert drake.card in hand and mine.card in hand
    assert not game.state.players[0].forwards
    assert game.state.players[1].forwards


def test_wind_drake_without_another_forward_stays():
    game = new_game()
    drake = put(game, "3-067R")
    activate(game, drake)
    assert drake in game.state.players[0].forwards and drake.dull


# ------------------------------------------------------------- 3-068C
def test_geomancer_enter_hits_opponent_forwards():
    game = new_game()
    a = foe(game, "A")
    mine = put(game, vanilla("Mine"))
    enter(game, "3-068C")
    assert a.damage == 2000 and mine.damage == 0


# ------------------------------------------------------------- 3-069C
def test_yuffie_free_with_vincent_and_boosts_vincent():
    game = new_game()
    assert cost_of(game, "3-069C") == 2
    vincent = put(game, next(c for c in CARDS if c.name == "Vincent"))
    base = game.power_of(vincent)
    assert cost_of(game, "3-069C") == 0
    put(game, "3-069C")
    assert game.power_of(vincent) == base + 1000
    assert has_keyword(vincent, "Brave", game.state.turn, game)


# ------------------------------------------------------------- 3-070C
def test_oracle_activates_all_my_characters():
    game = new_game()
    oracle = put(game, "3-070C")
    cp(game, "Wind", 2)
    mine = put(game, vanilla("Mine"), dull=True)
    theirs = foe(game)
    theirs.dull = True
    activate(game, oracle)
    assert not mine.dull and theirs.dull
    assert not any(b.dull for b in game.state.players[0].backups)
    assert oracle.card in game.state.players[0].break_zone


# ------------------------------------------------------------- 3-071H
def test_chaos_breaks_and_opponent_may_play_a_forward():
    game = new_game()
    cp(game, "Wind", 3)
    target = foe(game)
    replacement = to_hand(game, vanilla("Spare", cost=7), player=1)
    play(game, "3-071H")
    them = game.state.players[1]
    assert target.card in them.break_zone
    assert [p.card for p in them.forwards] == [replacement]


def test_chaos_opponent_may_decline_and_no_play_if_not_broken():
    game = new_game()
    cp(game, "Wind", 3)
    foe(game)
    to_hand(game, vanilla("Spare"), player=1)
    game.search_choice_selector = lambda *_a: None
    play(game, "3-071H")
    assert not game.state.players[1].forwards
    game = new_game()
    cp(game, "Wind", 3)
    target = foe(game)
    target.cannot_break_turn = game.state.turn
    to_hand(game, vanilla("Spare"), player=1)
    play(game, "3-071H")
    assert game.state.players[1].forwards == [target]


# ------------------------------------------------------------- 3-072R
def test_rem_returns_a_type_0_card_from_break_zone():
    game = new_game()
    bz = game.state.players[0].break_zone
    bz.extend([vanilla("Other", categories=("VII",)), card("3-003R")])
    enter(game, "3-072R")
    assert [c.code for c in game.state.players[0].hand] == ["3-003R"]
    game._resolve_ex_burst(0, card("3-072R"))  # nothing left: no error
    assert len(game.state.players[0].hand) == 1


# ------------------------------------------------------------- 3-073C
def test_ursula_needs_yang_for_power_and_twin_wing_frenzy():
    game = new_game()
    ursula = put(game, "3-073C")
    to_hand(game, "3-073C")
    cp(game, "Earth", 2)
    assert game.power_of(ursula) == 6000
    assert ability_action(game, ursula) is None
    put(game, next(c for c in CARDS if c.name == "Yang"))
    assert game.power_of(ursula) == 9000
    target = foe(game, power=20000)
    choose(game, "Foe")
    activate(game, ursula)
    assert target.damage == 9000


# ------------------------------------------------------------- 3-150S
def test_moogle_boosts_my_cadet_forwards():
    game = new_game()
    put(game, "3-150S")
    mine = put(game, cadet("C"))
    plain = put(game, vanilla("P"))
    theirs = foe(game, "TC", job="Class Zero Cadet")
    assert game.power_of(mine) == 6000 and game.power_of(plain) == 5000
    assert game.power_of(theirs) == 9000
