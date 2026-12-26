"""Opus IV Earth cards (4-073C .. 4-096H) on the real engine (issue #37)."""

from __future__ import annotations


from .opus4_support import (
    activate,
    backup,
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
    forwards,
    fwd,
    has,
    mode,
    monster,
    new_game,
    on_field,
    put,
    to_hand,
    usable,
    vanilla,
)


# -- 4-073C Atomos --------------------------------------------------------------
def test_atomos_modes():
    game = new_game()
    dull = fwd(game, "Dull", player=1, power=12000)
    dull.dull = True
    mode(game, 0)
    cast(game, "4-073C")
    assert not on_field(game, dull)
    game = new_game()
    standing = fwd(game, "Up", player=1, power=9000)
    cast(game, "4-073C")  # no dull Forward: only the damage mode
    assert standing.damage == 8000


# -- 4-074C Dark Knight ------------------------------------------------------------
def test_dark_knight_pumps_by_damage_received():
    game = new_game()
    damage(game, 0, 3)
    damage(game, 1, 5)
    target = fwd(game, "T", power=5000)
    choose(game, "T")
    enter(game, "4-074C")
    assert game.power_of(target) == 8000


# -- 4-075H Vincent --------------------------------------------------------------------
def test_vincent_search_and_galian_beast():
    game = new_game()
    deck(game, "4-075H")
    vincent = enter(game, "4-075H")
    assert codes(game.state.players[0].hand) == ["4-075H"]
    cp(game, "Earth")
    activate(game, vincent)
    assert game.power_of(vincent) == card("4-075H").power + 4000
    assert codes(game.state.players[0].break_zone) == ["4-075H"]


# -- 4-076R Wedge --------------------------------------------------------------------------
def test_wedge_searches_an_avalanche_forward():
    game = new_game()
    deck(game, "4-089R", "4-090R")
    enter(game, "4-076R")
    assert codes(game.state.players[0].hand) == ["4-089R"]
    game = new_game()
    deck(game, "4-090R")  # a Backup is not a Forward
    enter(game, "4-076R")
    assert not game.state.players[0].hand


# -- 4-077R Pugilist ---------------------------------------------------------------------------
def test_pugilist_counts_other_standard_units():
    game = new_game()
    pugilist = put(game, "4-077R")
    base = card("4-077R").power
    fwd(game, "A", job="Standard Unit")
    fwd(game, "B", job="Standard Unit")
    fwd(game, "Theirs", player=1, job="Standard Unit")
    backup(game, "C", job="Standard Unit")
    assert game.power_of(pugilist) == base + 4000


# -- 4-078C Black Belt ------------------------------------------------------------------------
def test_black_belt_pumps_own_forward():
    game = new_game()
    fwd(game, "Theirs", player=1)
    mine = fwd(game, "Mine", power=5000)
    enter(game, "4-078C")
    assert game.power_of(mine) == 10000


# -- 4-080L Kefka ----------------------------------------------------------------------------------
def test_kefka_breaks_an_opposing_forward_or_monster():
    for make in (fwd, monster):
        game = new_game()
        fwd(game, "Mine")
        target = make(game, "T", player=1)
        enter(game, "4-080L")
        assert not on_field(game, target)


# -- 4-081C Goblin ---------------------------------------------------------------------------------
def test_goblin_sacrifices_for_power():
    game = new_game()
    goblin = put(game, "4-081C")
    assert not usable(game, goblin)
    target = fwd(game, "T", power=5000)
    activate(game, goblin)
    assert game.power_of(target) == 7000 and not on_field(game, goblin)


# -- 4-082C Jessie -------------------------------------------------------------------------------------
def test_jessie_reduces_only_your_cloud_and_barret():
    game = new_game()
    put(game, "4-082C")
    me, them = game.state.players
    barret = card("4-089R")
    assert game._play_cost_reduction(me, barret, 4) == 3
    assert game._play_cost_reduction(me, card("4-145H"), 3) == 2
    assert game._play_cost_reduction(me, card("4-096H"), 4) == 4
    assert game._play_cost_reduction(them, barret, 4) == 4


# -- 4-083L Shantotto ----------------------------------------------------------------------------
def test_shantotto_colossal():
    game = new_game()
    shantotto = put(game, "4-083L")
    cp(game, "Earth", 3)
    to_hand(game, "4-083L")
    small = fwd(game, "Small", player=1, power=5000)
    mine = fwd(game, "Mine", power=6000)
    activate(game, shantotto)
    assert not on_field(game, small)
    assert mine.damage == 5000 and shantotto.damage == 5000


# -- 4-085H Dadaluma ------------------------------------------------------------------------------
def test_dadaluma_retaliates_when_chosen_by_opponent_only():
    game = new_game()
    put(game, "4-085H", player=1)
    mine = fwd(game, "Mine")
    choose(game, "Dadaluma", "Mine")
    cast(game, "4-003C")
    assert mine.damage == 4000
    game = new_game()
    put(game, "4-085H")
    theirs = fwd(game, "Theirs", player=1)
    choose(game, "Dadaluma")
    cast(game, "4-003C")
    assert theirs.damage == 0


# -- 4-086H Tama ---------------------------------------------------------------------------------------
def test_tama_revives_on_enter_and_dull_from_ability():
    game = new_game()
    big = vanilla("Big", cost=6, element="Earth")
    small = vanilla("Small", cost=5, element="Earth")
    wrong = vanilla("Wrong", cost=2, element="Fire")
    break_zone(game, big, wrong, small)
    tama = enter(game, "4-086H")
    [revived] = game.state.players[0].forwards
    assert revived.card is small and not revived.dull
    other = vanilla("Other", cost=1, element="Earth")
    break_zone(game, other)
    tama.entered_turn = 0
    cp(game, "Earth", 5)
    to_hand(game, "4-086H")
    activate(game, tama, payment=lambda options: options[0])
    assert game.state.players[0].forwards[-1].card is other
    assert game.state.players[0].forwards[-1].dull
    assert not on_field(game, tama)


# -- 4-087R Delita ------------------------------------------------------------------------------------------
def test_delita_trades_a_same_cost_forward_and_may_decline():
    for accept in (True, False):
        game = new_game()
        mine = fwd(game, "Mine", cost=4)
        fwd(game, "Cheap", cost=2)
        target = fwd(game, "T", player=1, cost=4, power=20000)

        def selector(game, _controller, _source, refs, accept=accept):
            own = [r for r in refs if r.player == 0]
            if own and len(own) == len(refs):
                assert [game.resolve_permanent(r).card.name for r in refs] == ["Mine"]
                return refs[0] if accept else None
            return refs[0]

        game.ability_resolver.target_selector = selector
        enter(game, "4-087R")
        assert on_field(game, mine) is (not accept)
        assert on_field(game, target) is (not accept)


def test_delita_pumps_when_chosen_by_either_player():
    for caster in (0, 1):
        game = new_game()
        delita = put(game, "4-087R")
        choose(game, "Delita")
        cast(game, "4-003C", player=caster)
        assert game.power_of(delita) == card("4-087R").power + 1000


# -- 4-088C Bangaa Thief --------------------------------------------------------------------------------
def test_bangaa_thief_becomes_a_brave_forward_once():
    game = new_game()
    thief = put(game, "4-088C")
    cp(game, "Earth", 2)
    activate(game, thief)
    assert thief.is_forward and game.power_of(thief) == 7000
    assert has(game, thief, "Brave")
    assert not usable(game, thief)
    game._finish_end_turn()
    assert not thief.is_forward and not has(game, thief, "Brave")


# -- 4-089R Barret -----------------------------------------------------------------------------------
def test_barret_punishes_loss_of_other_avalanche_operatives():
    game = new_game()
    barret = put(game, "4-089R")
    biggs = put(game, "4-090R")
    plain = fwd(game, "Plain")
    theirs = fwd(game, "T", player=1)
    assert has(game, barret, "Brave")
    break_now(game, plain)
    assert theirs.damage == 0
    break_now(game, biggs)
    assert theirs.damage == 2000


def test_barret_ignores_opposing_operatives_and_fires_satellite_beam():
    game = new_game()
    barret = put(game, "4-089R")
    their_biggs = put(game, "4-090R", player=1)
    theirs = fwd(game, "T", player=1)
    break_now(game, their_biggs)
    assert theirs.damage == 0
    cp(game, "Earth", 2)
    to_hand(game, "4-089R")
    activate(game, barret)
    assert theirs.damage == 5000 and barret.damage == 0


# -- 4-090R Biggs ---------------------------------------------------------------------------------------
def test_biggs_pumps_more_with_wedge():
    for wedge, gain in ((False, 1000), (True, 2000)):
        game = new_game()
        biggs = put(game, "4-090R")
        barret = put(game, "4-089R")
        if wedge:
            put(game, "4-076R")
        choose(game, "Barret")
        activate(game, biggs)
        assert game.power_of(barret) == card("4-089R").power + gain


# -- 4-091C Geomancer ------------------------------------------------------------------------------------
def test_geomancer_grants_brave():
    game = new_game()
    geo = put(game, "4-091C")
    cp(game, "Earth", 2)
    assert not usable(game, geo)
    target = fwd(game, "T")
    activate(game, geo)
    assert has(game, target, "Brave") and geo.dull


# -- 4-092H Prishe --------------------------------------------------------------------------------------
def test_prishe_needs_four_earth_backups():
    game = new_game()
    prishe = put(game, "4-092H")
    base = card("4-092H").power
    for index in range(3):
        backup(game, f"E{index}", element="Earth")
    backup(game, "F", element="Fire")
    assert game.power_of(prishe) == base and not has(game, prishe, "Brave")
    backup(game, "E3", element="Earth")
    assert game.power_of(prishe) == base + 2000 and has(game, prishe, "Brave")


def test_prishe_replays_from_hand_when_paid():
    for pays in (True, False):
        game = new_game()
        prishe = put(game, "4-092H")
        cp(game, "Earth")
        to_hand(game, "4-092H")
        game.optional_selector = lambda *_a, pays=pays: pays
        # Pay with the Backup, not by discarding the Prishe in hand.
        game.effect_payment_selector = lambda _g, _p, _s, payments: next(
            payment for payment in payments if not payment.discards
        )
        break_now(game, prishe)
        assert forwards(game, 0) == (["Prishe"] if pays else [])
        if pays:
            assert game.state.players[0].forwards[0].dull


# -- 4-093R Hecatoncheir ----------------------------------------------------------------------------
def test_hecatoncheir_trades_power_as_damage():
    game = new_game()
    mine = fwd(game, "Mine", power=7000)
    theirs = fwd(game, "Theirs", player=1, power=9000)
    cast(game, "4-093R")
    assert theirs.damage == 7000
    assert not on_field(game, mine)


def test_hecatoncheir_needs_both():
    game = new_game()
    theirs = fwd(game, "Theirs", player=1)
    ex = cast(game, "4-093R", player=1)
    assert ex.code == "4-093R" and theirs.damage == 0


# -- 4-095C Monk -------------------------------------------------------------------------------------
def test_monk_protects_a_dull_forward():
    game = new_game()
    monk = put(game, "4-095C")
    cp(game, "Earth", 2)
    mine = fwd(game, "Mine")
    assert not usable(game, monk)
    mine.dull = True
    activate(game, monk)
    game.break_permanent(game.state.players[0], mine)
    assert on_field(game, mine) and not on_field(game, monk)


# -- 4-096H Raubahn -------------------------------------------------------------------------------------
def test_raubahn_damages_the_target_and_himself():
    game = new_game()
    target = fwd(game, "T", player=1, power=10000)
    raubahn = enter(game, "4-096H")
    game._apply_rule_processes()
    assert target.damage == 9000 and on_field(game, target)
    assert not on_field(game, raubahn)  # 8000 power
