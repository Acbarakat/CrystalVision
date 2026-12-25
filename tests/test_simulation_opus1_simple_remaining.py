"""Opus I remaining simple cards (issue #34): 1-075C, 1-076C, 1-080H, 1-193S,
1-199S, 1-200S and 1-208S, plus the shared ``party_members`` / ``all_matching``
Lua primitives they rely on."""

import pytest

from crystalvision.simulation.engine.abilities import (
    CardEnteredField,
    activated_actions,
    has_keyword,
    resolve_activation,
)
from crystalvision.simulation.engine.actions import Attack, PartyAttack
from crystalvision.simulation.engine.cards import load_card_database
from crystalvision.simulation.engine.rules import Game, GameRules
from crystalvision.simulation.engine.state import Permanent

CARDS = load_card_database()


def make_game() -> Game:
    filler = CARDS.get("1-014C")
    return Game(
        [[filler] * 20, [filler] * 20],
        rules=GameRules(starting_hand=0),
        auto_start=False,
    )


def put(game, code, zone="forwards", player=0, *, dull=False) -> Permanent:
    permanent = Permanent(CARDS.get(code), entered_turn=0, dull=dull)
    getattr(game.state.players[player], zone).append(permanent)
    return permanent


def enter(game, code, controller=0) -> Permanent:
    card = CARDS.get(code)
    permanent = Permanent(card, entered_turn=game.state.turn)
    zone = {"Forward": "forwards", "Backup": "backups", "Monster": "monsters"}
    getattr(game.state.players[controller], zone[card.card_type]).append(permanent)
    game.ability_resolver.collect(game, CardEnteredField(controller, permanent))
    game.ability_resolver.resolve_all(game)
    return permanent


def attack_game() -> Game:
    """Fresh started game where player 0 may attack on turn 1 main phase."""
    filler = CARDS.get("1-014C")
    game = Game([[filler] * 20, [filler] * 20], seed=3)
    game.state.turn = 2
    game.state.players[0].forwards = []
    return game


def declare(game, *indices) -> None:
    if len(indices) == 1:
        game.apply(Attack(indices[0]))
    else:
        game.apply(PartyAttack(tuple(indices)))


def pick_last(game, _p, _s, refs):
    return refs[-1]


# ----------------------------------------------------- party_members primitive
def test_party_members_primitive_lists_whole_party_solo_and_none():
    from crystalvision.simulation.engine.abilities import LuaEffectContext

    game = attack_game()
    a = put(game, "1-075C")
    b = put(game, "1-069C")
    ctx = LuaEffectContext(game, 0, a, None)
    assert len(ctx.party_members()) == 0
    declare(game, 0, 1)
    assert [m.permanent for m in ctx.party_members().values()] == [a, b]
    game.state.players[0].forwards.remove(b)  # left the field: not a member
    assert [m.permanent for m in ctx.party_members().values()] == [a]


# ------------------------------------------------------------------ 1-075C
def test_chocobo_075c_has_haste_and_076c_does_not():
    game = attack_game()
    assert has_keyword(put(game, "1-075C"), "Haste", game.state.turn, game)
    assert not has_keyword(put(game, "1-076C"), "Haste", game.state.turn, game)


def test_chocobo_075c_party_gives_everyone_in_party_3000_until_end_of_turn():
    game = attack_game()
    chocobo = put(game, "1-075C")
    partner = put(game, "1-069C")
    third = put(game, "1-069C")
    bystander = put(game, "1-069C")
    foe = put(game, "1-069C", player=1)
    base = partner.card.power
    declare(game, 0, 1, 2)
    assert game.power_of(chocobo) == chocobo.card.power + 3000
    assert game.power_of(partner) == base + 3000
    assert game.power_of(third) == base + 3000
    assert game.power_of(bystander) == base
    assert game.power_of(foe) == base


def test_chocobo_075c_solo_attack_gets_no_bonus():
    game = attack_game()
    chocobo = put(game, "1-075C")
    declare(game, 0)
    assert game.power_of(chocobo) == chocobo.card.power


def test_chocobo_075c_not_attacking_in_party_gives_nothing_to_party_without_it():
    game = attack_game()
    chocobo = put(game, "1-075C")
    a = put(game, "1-069C")
    b = put(game, "1-069C")
    declare(game, 1, 2)
    assert game.power_of(chocobo) == chocobo.card.power
    assert game.power_of(a) == a.card.power and game.power_of(b) == b.card.power


def test_two_chocobos_in_one_party_each_trigger_stacks():
    game = attack_game()
    one = put(game, "1-075C")
    two = put(game, "1-076C")
    partner = put(game, "1-069C")
    declare(game, 0, 1, 2)
    assert game.power_of(one) == one.card.power + 5000
    assert game.power_of(two) == two.card.power + 5000
    assert game.power_of(partner) == partner.card.power + 5000


# ------------------------------------------------------------------ 1-076C
def test_chocobo_076c_party_gives_2000_to_all_members_only():
    game = attack_game()
    chocobo = put(game, "1-076C")
    partner = put(game, "1-069C")
    bystander = put(game, "1-069C")
    declare(game, 0, 1)
    assert game.power_of(chocobo) == chocobo.card.power + 2000
    assert game.power_of(partner) == partner.card.power + 2000
    assert game.power_of(bystander) == bystander.card.power


def test_chocobo_076c_solo_attack_no_bonus():
    game = attack_game()
    chocobo = put(game, "1-076C")
    declare(game, 0)
    assert game.power_of(chocobo) == chocobo.card.power


def test_chocobo_party_bonus_expires_at_end_of_turn():
    game = attack_game()
    chocobo = put(game, "1-076C")
    partner = put(game, "1-069C")
    declare(game, 0, 1)
    assert chocobo.power_bonus == 2000
    game.active_player().hand = []  # at or under the hand limit
    game._end_turn()
    assert chocobo.power_bonus == 0 and partner.power_bonus == 0


# ------------------------------------------------------------------ 1-080H
@pytest.mark.parametrize("burst", [False, True])
def test_bartz_activates_all_your_wind_characters_only(burst):
    game = make_game()
    wind_forward = put(game, "1-069C", dull=True)
    wind_backup = put(game, "1-065C", "backups", dull=True)
    fire_forward = put(game, "1-014C", dull=True)
    earth_backup = put(game, "1-105C", "backups", dull=True)
    foe_wind = put(game, "1-069C", player=1, dull=True)
    if burst:
        assert game._resolve_ex_burst(0, CARDS.get("1-080H"))
    else:
        enter(game, "1-080H").dull = True
    assert not wind_forward.dull and not wind_backup.dull
    assert fire_forward.dull and earth_backup.dull and foe_wind.dull


def test_bartz_activates_dull_bartz_himself_on_entry_and_handles_empty_field():
    game = make_game()
    assert game._resolve_ex_burst(0, CARDS.get("1-080H"))  # nothing to activate
    bartz = Permanent(CARDS.get("1-080H"), entered_turn=0, dull=True)
    game.state.players[0].forwards.append(bartz)
    game.ability_resolver.collect(game, CardEnteredField(0, bartz))
    game.ability_resolver.resolve_all(game)
    assert not bartz.dull  # Bartz is a Wind Character you control


def test_bartz_activation_is_not_a_choice():
    """ "All" is not targeting, so cannot-be-chosen protection is irrelevant."""
    game = make_game()
    wind = put(game, "1-069C", dull=True)
    original = game.filter_target_refs
    game.filter_target_refs = lambda *_a, **_k: ()
    try:
        assert game._resolve_ex_burst(0, CARDS.get("1-080H"))
    finally:
        game.filter_target_refs = original
    assert not wind.dull


# ------------------------------------------------------------------ 1-193S
@pytest.mark.parametrize("burst", [False, True])
def test_jihl_freezes_up_to_two_forwards_default_picks_two_of_three(burst):
    game = make_game()
    fs = [put(game, "1-014C") for _ in range(2)] + [put(game, "1-014C", player=1)]
    if burst:
        assert game._resolve_ex_burst(0, CARDS.get("1-193S"))
    else:
        enter(game, "1-193S")
    assert sum(f.frozen for f in fs) == 2


def test_jihl_up_to_two_may_choose_one_or_zero_and_can_target_opponent():
    game = make_game()
    mine = put(game, "1-014C")
    foe = put(game, "1-014C", player=1)
    picks = iter([PermRef(1), None])
    game.ability_resolver.target_selector = lambda _g, _p, _s, refs: next(picks)
    assert game._resolve_ex_burst(0, CARDS.get("1-193S"))
    assert foe.frozen and not mine.frozen

    foe.frozen = False
    game.ability_resolver.target_selector = lambda *_a: None
    assert game._resolve_ex_burst(0, CARDS.get("1-193S"))
    assert not foe.frozen and not mine.frozen


def PermRef(player):
    from crystalvision.simulation.engine.abilities import PermanentRef

    return PermanentRef(player, "forwards", 0)


def test_jihl_with_no_forwards_does_nothing():
    game = make_game()
    assert game._resolve_ex_burst(0, CARDS.get("1-193S"))


# ------------------------------------------------------------------ 1-199S
def _paine_game(backups, *, yuna=False, rikku=False):
    game = make_game()
    if yuna:
        put(game, "1-177R", "backups")
    if rikku:
        put(game, "1-201S")
    bs = [put(game, "1-105C", "backups", dull=True) for _ in range(backups)]
    return game, bs


def test_paine_draws_only_with_yuna_and_activates_nothing_without_rikku():
    game, backups = _paine_game(2, yuna=True)
    game.state.players[0].deck = [CARDS.get("1-014C")]
    enter(game, "1-199S")
    assert len(game.state.players[0].hand) == 1
    assert all(b.dull for b in backups)


def test_paine_without_yuna_does_not_draw():
    game, _ = _paine_game(1, rikku=True)
    game.state.players[0].deck = [CARDS.get("1-014C")]
    enter(game, "1-199S")
    assert game.state.players[0].hand == []


def test_paine_with_rikku_activates_up_to_three_backups_of_four():
    game, backups = _paine_game(4, rikku=True)
    enter(game, "1-199S")
    assert [b.dull for b in backups].count(False) == 3


def test_paine_up_to_allows_choosing_fewer_and_ignores_opponent_backups():
    game, backups = _paine_game(3, rikku=True)
    foe = put(game, "1-105C", "backups", player=1, dull=True)
    from crystalvision.simulation.engine.abilities import PermanentRef

    chosen = iter([PermanentRef(0, "backups", 1), None])
    game.ability_resolver.target_selector = lambda *_a: next(chosen)
    enter(game, "1-199S")
    assert [b.dull for b in backups] == [True, False, True]
    assert foe.dull


def _recording_selector(game, picks):
    """Target selector that records every Backup choice offered and answers
    from ``picks`` (``None`` stops the up-to choice)."""
    offered = []
    answers = iter(picks)

    def select(_game, _player, _source, refs):
        offered.append(list(refs))
        return next(answers)

    game.ability_resolver.target_selector = select
    return offered


def test_paine_without_rikku_still_chooses_but_activates_nothing():
    from crystalvision.simulation.engine.abilities import PermanentRef

    game, backups = _paine_game(3)
    offered = _recording_selector(
        game, [PermanentRef(0, "backups", 0), PermanentRef(0, "backups", 2), None]
    )
    enter(game, "1-199S")
    assert len(offered) == 3
    assert all(ref.zone == "backups" and ref.player == 0 for ref in offered[0])
    assert all(b.dull for b in backups)


def test_paine_with_rikku_activates_only_the_chosen_backups():
    from crystalvision.simulation.engine.abilities import PermanentRef

    game, backups = _paine_game(4, rikku=True)
    _recording_selector(
        game,
        [
            PermanentRef(0, "backups", 0),
            PermanentRef(0, "backups", 2),
            PermanentRef(0, "backups", 3),
        ],
    )
    enter(game, "1-199S")
    assert [b.dull for b in backups] == [False, True, False, False]


def test_paine_with_rikku_choosing_zero_activates_nothing():
    game, backups = _paine_game(3, rikku=True)
    offered = _recording_selector(game, [None])
    enter(game, "1-199S")
    assert len(offered) == 1
    assert all(b.dull for b in backups)


def test_paine_with_rikku_and_no_backups_is_a_noop():
    game, _ = _paine_game(0, rikku=True)
    enter(game, "1-199S")


def test_paine_opponent_yuna_does_not_count():
    game = make_game()
    put(game, "1-177R", "backups", player=1)
    game.state.players[0].deck = [CARDS.get("1-014C")]
    enter(game, "1-199S")
    assert game.state.players[0].hand == []


# ------------------------------------------------------------------ 1-200S
def _baralai_action(game):
    return next(
        a for a in activated_actions(game) if a.ability_id == "1-200S:lua-activated"
    )


def test_baralai_activates_up_to_two_forwards_and_breaks_itself_as_cost():
    game = make_game()
    game.state.turn = 3
    baralai = Permanent(CARDS.get("1-200S"), entered_turn=0)
    game.state.players[0].forwards.append(baralai)
    others = [put(game, "1-014C", dull=True) for _ in range(3)]
    action = _baralai_action(game)
    resolve_activation(game, action)
    assert baralai not in game.state.players[0].forwards
    assert CARDS.get("1-200S") in game.state.players[0].break_zone
    assert sum(not o.dull for o in others) == 2


def test_baralai_can_choose_fewer_than_two_and_needs_to_be_active():
    game = make_game()
    game.state.turn = 3
    baralai = Permanent(CARDS.get("1-200S"), entered_turn=0)
    game.state.players[0].forwards.append(baralai)
    foe = put(game, "1-014C", player=1, dull=True)
    mine = put(game, "1-014C", dull=True)
    from crystalvision.simulation.engine.abilities import PermanentRef

    chosen = iter([PermanentRef(1, "forwards", 0), None])
    game.ability_resolver.target_selector = lambda *_a: next(chosen)
    resolve_activation(game, _baralai_action(game))
    assert not foe.dull and mine.dull
    baralai2 = Permanent(CARDS.get("1-200S"), entered_turn=0, dull=True)
    game.state.players[0].forwards = [baralai2]
    assert not [
        a for a in activated_actions(game) if a.ability_id == "1-200S:lua-activated"
    ]


# ------------------------------------------------------------------ 1-208S
def test_noel_haste_and_conditional_power_with_serah():
    game = make_game()
    noel = put(game, "1-208S")
    assert has_keyword(noel, "Haste", game.state.turn, game)
    assert game.power_of(noel) == noel.card.power
    put(game, "1-195S")
    assert game.power_of(noel) == noel.card.power + 2000


def test_noel_ignores_opponent_serah_and_loses_bonus_when_serah_leaves():
    game = make_game()
    noel = put(game, "1-208S")
    put(game, "1-195S", player=1)
    assert game.power_of(noel) == noel.card.power
    serah = put(game, "1-195S")
    assert game.power_of(noel) == noel.card.power + 2000
    game.state.players[0].forwards.remove(serah)
    assert game.power_of(noel) == noel.card.power


@pytest.mark.python_engine  # replaces a function of the engine
def test_all_matching_ignores_cannot_be_chosen_but_choose_targets_respects_it():
    from crystalvision.simulation.engine.abilities import LuaEffectContext

    game = make_game()
    wind = put(game, "1-069C")
    ctx = LuaEffectContext(game, 0, wind, None)
    game.filter_target_refs = lambda *_a, **_k: ()
    spec = {"kind": "Forward", "scope": "mine"}
    assert len(ctx.all_matching(spec)) == 1
    assert ctx.target_candidates(spec) == ()
