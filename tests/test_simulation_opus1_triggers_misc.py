"""Opus I triggers/misc slice (issue #34) on the real engine.

Squall 1-041L, Summoner 1-053C, Leon 1-060H, Yuffie 1-085R, Vanille 1-093H,
Gabranth 1-098R, Bartz 1-081R, Kimahri 1-103C / 1-102H and Lightning 1-141L,
plus the shared primitives they use: ``on_blocked``, Summon cancel,
opponent-side play from hand, divided damage, search -> remove from game,
return self from the Break Zone, threshold keywords, ``all_jobs``,
``opponent_elements``, granted auto-abilities and copied Special Abilities.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from crystalvision.simulation.engine.abilities import (
    ActivateAbility,
    LuaEffectContext,
    PermanentRef,
    has_keyword,
)
from crystalvision.simulation.engine.actions import Attack, Block, PartyAttack, Pass
from crystalvision.simulation.engine.actions import PlayCard
from crystalvision.simulation.engine.cards import load_card_database
from crystalvision.simulation.engine.rules import Game, GameRules
from crystalvision.simulation.engine.scripting import get_registry
from crystalvision.simulation.engine.state import Permanent, Step

CARDS = load_card_database()
FILLER = CARDS.get("1-105C")  # Evoker: vanilla Earth Backup


def card(base_code, **changes):
    base = CARDS.get(base_code)
    return replace(base, **changes) if changes else base


def perm(code_or_card, **changes):
    c = card(code_or_card, **changes) if isinstance(code_or_card, str) else code_or_card
    return Permanent(c, entered_turn=0)


def vanilla_forward(tag, element="Fire", cost=3, power=6000, job="Standard Unit"):
    return card(
        "1-014C",
        code=f"T-{tag}",
        name=tag,
        elements=(element,),
        cost=cost,
        power=power,
        job=job,
        text="",
    )


def backup_of(element, tag=None):
    tag = tag or element
    return perm(card("1-105C", code=f"B-{tag}", name=f"B{tag}", elements=(element,)))


def _game(**kwargs) -> Game:
    get_registry().reload()
    game = Game(
        [[FILLER] * 30, [FILLER] * 30],
        seed=3,
        rules=GameRules(starting_hand=0),
        **kwargs,
    )
    game.optional_selector = lambda *_args: True
    return game


def pick(*wanted):
    """Target selector choosing the first listed permanent that is legal."""

    def selector(game, _controller, _source, refs):
        by_perm = {id(game.resolve_permanent(ref)): ref for ref in refs}
        for permanent in wanted:
            if id(permanent) in by_perm:
                return by_perm[id(permanent)]
        return refs[0] if refs else None

    return selector


def _pay(game, action):
    options = game.payment_options_for_action(action)
    assert options, f"no payment for {action!r}"
    return replace(action, payment=options[0])


def _activations(game, prefix):
    return [
        action
        for action in game.legal_actions()
        if isinstance(action, ActivateAbility) and action.ability_id.startswith(prefix)
    ]


def _pass_until(game, done, limit=40):
    for _ in range(limit):
        if done(game):
            return
        game.apply(Pass(), player_index=game.decision_player)
    raise AssertionError("condition never reached")


def _stack_empty(game):
    return not game.state.stack and not game.ability_resolver.stack


def _to_block_step(game):
    _pass_until(game, lambda g: g.state.step is Step.BLOCKER_DECLARATION)


# ====================================================================
# Shared primitive: on_blocked (CardBlocked for blocked attackers)
# ====================================================================
@pytest.mark.python_engine
def test_card_blocked_event_lists_every_party_attacker():
    game = _game()
    a = perm(vanilla_forward("A", element="Ice"))
    b = perm(vanilla_forward("B", element="Ice"))
    blocker = perm(vanilla_forward("X"))
    game.state.players[0].forwards = [a, b]
    game.state.players[1].forwards = [blocker]
    seen = []
    original = game.ability_resolver.collect

    def spy(g, event):
        seen.append(event)
        original(g, event)

    game.ability_resolver.collect = spy
    game.apply(PartyAttack((0, 1)))
    _to_block_step(game)
    game.apply(Block(0), player_index=1)
    blocked = [e for e in seen if type(e).__name__ == "CardBlocked"]
    assert len(blocked) == 1
    assert blocked[0].blocked(a) and blocked[0].blocked(b)
    assert not blocked[0].blocked(blocker)


# ====================================================================
# 1-041L Squall
# ====================================================================
def _squall_defends():
    game = _game()
    # 13000 power survives the 6000 trigger plus Squall's 6000 combat damage.
    attacker = perm(vanilla_forward("Att", power=13000))
    squall = perm("1-041L")
    game.state.players[0].forwards = [attacker]
    game.state.players[1].forwards = [squall]
    game.ability_resolver.target_selector = pick(attacker)
    return game, attacker, squall


def test_squall_blocks_chooses_forward_and_may_deal_6000():
    game, attacker, squall = _squall_defends()
    game.apply(Attack(0))
    _to_block_step(game)
    game.apply(Block(0), player_index=1)
    _pass_until(game, _stack_empty)
    assert attacker.damage == 6000 + 6000  # trigger + combat damage
    assert game.state.players[0].forwards == [attacker]
    log = game.state.log
    trigger_at = next(i for i, line in enumerate(log) if "6000 requested" in line)
    combat_at = next(i for i, line in enumerate(log) if "breaks" in line)
    assert trigger_at < combat_at


def test_squall_block_trigger_breaks_7000_attacker_before_combat_damage():
    game = _game()
    attacker = perm(vanilla_forward("Att", power=6000))
    squall = perm("1-041L")
    game.state.players[0].forwards = [attacker]
    game.state.players[1].forwards = [squall]
    game.ability_resolver.target_selector = pick(attacker)
    game.apply(Attack(0))
    _to_block_step(game)
    game.apply(Block(0), player_index=1)
    _pass_until(game, _stack_empty)
    assert attacker.card in game.state.players[0].break_zone
    assert not game.state.players[0].forwards
    _pass_until(game, lambda g: g.state.step is Step.ATTACK_DECLARATION)
    assert squall.damage == 0  # attacker gone before damage resolution
    assert game.state.players[1].damage == 0


def test_squall_block_damage_is_optional():
    game, attacker, squall = _squall_defends()
    asked = []
    game.optional_selector = lambda _g, player, _s: asked.append(player) or False
    game.apply(Attack(0))
    _to_block_step(game)
    game.apply(Block(0), player_index=1)
    _pass_until(game, _stack_empty)
    assert asked == [1]  # Squall's controller decides
    assert attacker.damage == 6000  # combat damage only


def test_squall_choice_is_any_forward_including_own():
    game, attacker, squall = _squall_defends()
    seen = []

    def selector(g, controller, _source, refs):
        seen.append((controller, {id(g.resolve_permanent(r)) for r in refs}))
        return next(r for r in refs if g.resolve_permanent(r) is squall)

    game.ability_resolver.target_selector = selector
    game.optional_selector = lambda *_a: False
    game.apply(Attack(0))
    _to_block_step(game)
    game.apply(Block(0), player_index=1)
    _pass_until(game, _stack_empty)
    assert seen == [(1, {id(attacker), id(squall)})]


def test_squall_is_blocked_trigger_hits_the_blocker():
    game = _game()
    squall = perm("1-041L")
    blocker = perm(vanilla_forward("Blk", power=6000))
    game.state.players[0].forwards = [squall]
    game.state.players[1].forwards = [blocker]
    game.ability_resolver.target_selector = pick(blocker)
    game.apply(Attack(0))
    _to_block_step(game)
    game.apply(Block(0), player_index=1)
    _pass_until(game, _stack_empty)
    assert blocker.card in game.state.players[1].break_zone
    _pass_until(game, lambda g: g.state.step is Step.ATTACK_DECLARATION)
    assert game.state.players[1].damage == 0  # still a blocked attack


def test_squall_unblocked_attack_does_not_trigger():
    game = _game()
    squall = perm("1-041L")
    other = perm(vanilla_forward("Other"))
    game.state.players[0].forwards = [squall]
    game.state.players[1].forwards = [other]
    asked = []
    game.optional_selector = lambda *_a: asked.append(1) or True
    game.apply(Attack(0))
    _to_block_step(game)
    game.apply(Pass(), player_index=1)
    _pass_until(game, lambda g: g.state.step is Step.ATTACK_DECLARATION)
    assert not asked and other.damage == 0
    assert game.state.players[1].damage == 1


def test_squall_does_not_trigger_when_another_forward_blocks():
    game = _game()
    attacker = perm(vanilla_forward("Att", power=3000))
    squall = perm("1-041L")
    other = perm(vanilla_forward("Other", power=9000))
    game.state.players[0].forwards = [attacker]
    game.state.players[1].forwards = [squall, other]
    asked = []
    game.optional_selector = lambda *_a: asked.append(1) or True
    game.apply(Attack(0))
    _to_block_step(game)
    game.apply(Block(1), player_index=1)
    assert game.state.stack == []
    assert not asked


def test_squall_in_blocked_party_triggers():
    game = _game()
    squall = perm("1-041L")
    mate = perm(vanilla_forward("Mate", element="Ice", power=3000))
    blocker = perm(vanilla_forward("Blk", power=6000))
    game.state.players[0].forwards = [squall, mate]
    game.state.players[1].forwards = [blocker]
    game.ability_resolver.target_selector = pick(blocker)
    game.apply(PartyAttack((0, 1)))
    _to_block_step(game)
    game.apply(Block(0), player_index=1)
    _pass_until(game, _stack_empty)
    assert blocker.card in game.state.players[1].break_zone


def test_squall_renzokuken_grants_first_strike_until_end_of_turn():
    game = _game()
    squall = perm("1-041L")
    me = game.state.players[0]
    me.forwards = [squall]
    me.backups = [backup_of("Ice")]
    me.hand = [card("1-041L")]
    action = _activations(game, "1-041L:lua-activated")[0]
    game.apply(_pay(game, action))
    _pass_until(game, _stack_empty)
    assert has_keyword(squall, "First Strike", game.state.turn, game)
    assert card("1-041L") in me.break_zone  # Special discard
    game._end_turn()
    assert not has_keyword(squall, "First Strike", game.state.turn, game)


# ====================================================================
# 1-053C Summoner
# ====================================================================
def _summoner_setup():
    game = _game()
    me, them = game.state.players
    target = perm(vanilla_forward("Tgt", power=5000))
    them.forwards = [target]
    them.backups = [perm("1-053C"), backup_of("Ice")]
    me.forwards = [perm(vanilla_forward("Mine", power=9000))]
    me.backups = [backup_of("Fire")]
    me.hand = [card("1-004C")]  # Ifrit: choose 1 Forward, deal it 4000
    game.ability_resolver.target_selector = pick(target)
    return game, target


def test_summoner_not_offered_without_a_summon_on_the_stack():
    game, _ = _summoner_setup()
    game.state.turn_player = 1
    assert not _activations(game, "1-053C")


def test_summoner_cancels_opponent_summon_on_the_stack():
    game, target = _summoner_setup()
    me, them = game.state.players
    game.apply(_pay(game, PlayCard(0)))
    assert [item.kind for item in game.state.stack] == ["summon"]
    assert game.decision_player == 1
    action = _activations(game, "1-053C")[0]
    game.apply(_pay(game, action), player_index=1)
    _pass_until(game, _stack_empty)
    assert card("1-053C") in them.break_zone  # cost: put into Break Zone
    assert all(b.card.code != "1-053C" for b in them.backups)
    assert target.damage == 0  # Ifrit's effect cancelled
    assert card("1-004C") in me.break_zone  # caster's Break Zone
    assert card("1-004C") not in them.break_zone


def test_summoner_can_cancel_its_controllers_own_summon():
    game, target = _summoner_setup()
    me, them = game.state.players
    # Swap sides: player 0 owns Summoner and casts Ifrit itself.
    me.backups, them.backups = them.backups, me.backups
    me.backups.append(backup_of("Fire", "F2"))
    game.apply(_pay(game, PlayCard(0)))
    action = _activations(game, "1-053C")[0]
    assert action.source.player == 0
    game.apply(_pay(game, action))
    _pass_until(game, _stack_empty)
    assert target.damage == 0
    assert card("1-004C") in me.break_zone


def _opposing_side(game, controller, _source, refs):
    return next((r for r in refs if r.player != controller), None)


def test_summoner_chooses_which_summon_to_cancel():
    game = _game()
    me, them = game.state.players
    mine = perm(vanilla_forward("Mine", power=9000))
    target = perm(vanilla_forward("Tgt", power=9000))
    me.forwards, them.forwards = [mine], [target]
    me.backups = [backup_of("Fire"), perm("1-053C"), backup_of("Ice")]
    me.hand = [card("1-004C")]
    them.backups = [backup_of("Fire", "F2")]
    them.hand = [card("1-004C", code="T-IFRIT2")]
    game.ability_resolver.target_selector = _opposing_side
    game.apply(_pay(game, PlayCard(0)))  # player 0 Ifrit -> target
    assert game.decision_player == 0  # holds priority with Summoner available
    game.apply(Pass(), player_index=0)
    game.apply(_pay(game, PlayCard(0)), player_index=1)  # Ifrit 2 -> mine
    assert game.decision_player == 0 and len(game.state.stack) == 2
    seen = []

    def chooser(_g, controller, _s, choices, requirement, required):
        seen.append((controller, [c.code for c in choices], requirement, required))
        return next(c for c in choices if c.code == "T-IFRIT2")

    game.search_choice_selector = chooser
    action = _activations(game, "1-053C")[0]
    game.apply(_pay(game, action))
    _pass_until(game, _stack_empty)
    assert seen == [(0, ["T-IFRIT2", "1-004C"], "Summon", True)]
    assert mine.damage == 0  # player 1's Ifrit cancelled
    assert target.damage == 4000  # player 0's Ifrit still resolved
    assert card("1-004C", code="T-IFRIT2") in them.break_zone
    assert card("1-004C") in me.break_zone


def test_cancel_summon_primitive_without_summon_is_noop():
    game = _game()
    ctx = LuaEffectContext(game, 0, card("1-053C"))
    assert ctx.summons_on_stack() == 0
    assert ctx.cancel_summon() is False


# ====================================================================
# 1-060H Leon
# ====================================================================
def _enter_leon(game):
    leon = card("1-060H")
    game.deploy_card(game.state.players[0], leon)
    return game.state.players[0].forwards[-1]


def test_leon_opponent_may_play_character_from_their_hand():
    game = _game()
    me, them = game.state.players
    fwd = vanilla_forward("OppF")
    them.hand = [card("1-004C"), fwd]
    me.hand = [vanilla_forward("MyF")]
    seen = []

    def chooser(_g, controller, _s, choices, requirement, required):
        seen.append((controller, [c.code for c in choices], required))
        return choices[0]

    game.search_choice_selector = chooser
    _enter_leon(game)
    assert seen == [(1, ["T-OppF"], False)]  # opponent, Characters only, optional
    assert [p.card for p in them.forwards] == [fwd]
    assert them.hand == [card("1-004C")]
    assert len(me.forwards) == 1 and len(me.hand) == 1  # Leon's side untouched


def test_leon_opponent_may_decline():
    game = _game()
    them = game.state.players[1]
    them.hand = [vanilla_forward("OppF")]
    game.search_choice_selector = lambda *_a: None
    _enter_leon(game)
    assert not them.forwards and len(them.hand) == 1


def test_leon_backup_is_a_character_and_enters_dull():
    game = _game()
    them = game.state.players[1]
    backup = card("1-105C", code="T-BK", name="BK")
    them.hand = [backup]
    _enter_leon(game)
    assert [p.card for p in them.backups] == [backup] and them.backups[0].dull


@pytest.mark.parametrize("hand", [[], [card("1-004C")]])
def test_leon_opponent_without_character_does_nothing(hand):
    game = _game()
    them = game.state.players[1]
    them.hand = list(hand)
    asked = []
    game.search_choice_selector = lambda *_a: asked.append(1)
    _enter_leon(game)
    assert not asked and not them.forwards and them.hand == hand


def test_leon_played_from_hand_triggers_through_the_stack():
    game = _game()
    me, them = game.state.players
    me.backups = [
        backup_of("Ice", "I1"),
        backup_of("Ice", "I2"),
        backup_of("Ice", "I3"),
    ]
    me.hand = [card("1-060H")]
    fwd = vanilla_forward("OppF")
    them.hand = [fwd]
    game.apply(_pay(game, PlayCard(0)))
    _pass_until(game, _stack_empty)
    assert [p.card for p in them.forwards] == [fwd]
    assert them.forwards[0].entered_turn == game.state.turn


def test_play_from_hand_rejects_unknown_scope():
    game = _game()
    with pytest.raises(ValueError):
        LuaEffectContext(game, 0, card("1-060H")).play_from_hand(scope="both")


# ====================================================================
# 1-085R Yuffie
# ====================================================================
def test_yuffie_cannot_be_blocked_by_cost_4_or_more():
    game = _game()
    yuffie = perm("1-085R")
    big = perm(vanilla_forward("Big", cost=4))
    small = perm(vanilla_forward("Small", cost=3))
    game.state.players[0].forwards = [yuffie]
    game.state.players[1].forwards = [big, small]
    assert not game._is_block_legal(yuffie, big)
    assert game._is_block_legal(yuffie, small)


def _yuffie_game(n_targets=3):
    game = _game()
    me, them = game.state.players
    yuffie = perm("1-085R")
    me.forwards = [yuffie]
    me.hand = [card("1-085R")]
    targets = [perm(vanilla_forward(f"T{i}", power=9000)) for i in range(n_targets)]
    them.forwards = list(targets)
    return game, yuffie, targets


def _use_bloodfest(game):
    action = _activations(game, "1-085R:lua-activated")[0]
    game.apply(_pay(game, action))
    _pass_until(game, _stack_empty)


def test_yuffie_bloodfest_divides_6000_as_chosen():
    game, yuffie, targets = _yuffie_game()
    game.ability_resolver.multi_target_selector = lambda g, c, s, refs, lo, hi: tuple(
        r for r in refs if g.resolve_permanent(r) in targets
    )[:3]
    seen = []

    def divide(_g, controller, _s, perms, total, unit):
        seen.append((controller, len(perms), total, unit))
        return [4000, 1000, 1000]

    game.damage_division_selector = divide
    _use_bloodfest(game)
    assert seen == [(0, 3, 6000, 1000)]
    assert [t.damage for t in targets] == [4000, 1000, 1000]
    assert yuffie.dull  # 《ダル》 cost
    assert card("1-085R") in game.state.players[0].break_zone


def test_yuffie_bloodfest_single_target_takes_all_6000():
    game, _, targets = _yuffie_game(1)
    game.ability_resolver.multi_target_selector = lambda g, c, s, refs, lo, hi: tuple(
        r for r in refs if g.resolve_permanent(r) is targets[0]
    )
    _use_bloodfest(game)
    assert targets[0].damage == 6000


def test_yuffie_bloodfest_default_division_is_even_units():
    game, _, targets = _yuffie_game()
    game.ability_resolver.multi_target_selector = lambda g, c, s, refs, lo, hi: tuple(
        r for r in refs if g.resolve_permanent(r) in targets
    )
    _use_bloodfest(game)
    assert [t.damage for t in targets] == [2000, 2000, 2000]


def test_yuffie_bloodfest_up_to_allows_zero_targets():
    game, _, targets = _yuffie_game()
    game.ability_resolver.multi_target_selector = lambda *_a: ()
    _use_bloodfest(game)
    assert [t.damage for t in targets] == [0, 0, 0]


@pytest.mark.parametrize(
    "amounts",
    [[3000, 3000, 1000], [6000, 0, 0], [5500, 500, 0], [3000, 3000]],
)
def test_divide_damage_rejects_illegal_division(amounts):
    game, yuffie, targets = _yuffie_game()
    game.damage_division_selector = lambda *_a: amounts
    ctx = LuaEffectContext(game, 0, yuffie)
    wrapped = [ctx._wrap_target(t) for t in targets]
    with pytest.raises(ValueError):
        ctx.divide_damage(wrapped, 6000, 1000)
    assert [t.damage for t in targets] == [0, 0, 0]


def test_yuffie_bloodfest_breaks_simultaneously_lethal_targets():
    game, _, _ = _yuffie_game(0)
    weak = [perm(vanilla_forward(f"W{i}", power=3000)) for i in range(2)]
    game.state.players[1].forwards = list(weak)
    game.ability_resolver.multi_target_selector = lambda g, c, s, refs, lo, hi: tuple(
        r for r in refs if g.resolve_permanent(r) in weak
    )
    _use_bloodfest(game)
    assert not game.state.players[1].forwards


# ====================================================================
# 1-093H Vanille
# ====================================================================
HECATONCHEIR = card("1-117R")


def _vanille_game(deck):
    game = _game()
    me = game.state.players[0]
    vanille = perm("1-093H")
    me.forwards = [vanille]
    me.deck = list(deck)
    return game, vanille


def test_vanille_breaks_removes_hecatoncheir_and_returns_dull():
    game, vanille = _vanille_game([FILLER, HECATONCHEIR, FILLER])
    me = game.state.players[0]
    game.break_permanent(me, vanille)
    assert HECATONCHEIR in me.removed_from_game
    assert HECATONCHEIR not in me.deck and len(me.deck) == 2
    assert card("1-093H") not in me.break_zone
    returned = me.forwards[0]
    assert returned.card == card("1-093H") and returned.dull
    assert returned is not vanille  # a new object
    assert returned.entered_turn == game.state.turn


def test_vanille_without_hecatoncheir_stays_in_break_zone():
    game, vanille = _vanille_game([FILLER, FILLER])
    me = game.state.players[0]
    game.break_permanent(me, vanille)
    assert card("1-093H") in me.break_zone and not me.forwards
    assert not me.removed_from_game


def test_vanille_controller_may_fail_to_find():
    game, vanille = _vanille_game([HECATONCHEIR])
    me = game.state.players[0]
    seen = []

    def chooser(_g, controller, _s, choices, requirement, required):
        seen.append((controller, [c.code for c in choices], required))

    game.search_choice_selector = chooser
    game.break_permanent(me, vanille)
    assert seen == [(0, ["1-117R"], False)]
    assert HECATONCHEIR in me.deck and card("1-093H") in me.break_zone


def test_vanille_returned_to_hand_does_not_trigger():
    game, vanille = _vanille_game([HECATONCHEIR])
    me = game.state.players[0]
    ctx = LuaEffectContext(game, 1, card("1-004C"))
    ctx._wrap_target(vanille).return_to_hand()
    assert HECATONCHEIR in me.deck and card("1-093H") in me.hand


def test_vanille_broken_by_combat_damage_on_the_real_engine():
    game, vanille = _vanille_game([HECATONCHEIR])
    game.state.turn_player = 1
    attacker = perm(vanilla_forward("Att", power=9000))
    game.state.players[1].forwards = [attacker]
    game.apply(Attack(0))
    _to_block_step(game)
    game.apply(Block(0), player_index=0)
    _pass_until(
        game, lambda g: g.state.step is Step.ATTACK_DECLARATION and _stack_empty(g)
    )
    me = game.state.players[0]
    assert HECATONCHEIR in me.removed_from_game
    assert me.forwards and me.forwards[0].card == card("1-093H") and me.forwards[0].dull


def test_return_source_to_field_requires_card_in_break_zone():
    game = _game()
    ctx = LuaEffectContext(game, 0, perm("1-093H"))
    assert ctx.return_source_to_field(True) is None
    assert not game.state.players[0].forwards


# ====================================================================
# 1-098R Gabranth
# ====================================================================
@pytest.mark.parametrize("damage", [0, 1, 5, 6, 7])
def test_gabranth_power_per_damage_received(damage):
    game = _game()
    gabranth = perm("1-098R")
    game.state.players[0].forwards = [gabranth]
    game.state.players[0].damage_zone = [FILLER] * damage
    game.state.players[1].damage_zone = [FILLER] * 3  # opponent's do not count
    assert game.power_of(gabranth) == 8000 + 1000 * damage
    assert has_keyword(gabranth, "Brave", game.state.turn, game) is (damage >= 6)


def test_gabranth_brave_at_six_damage_attacks_without_dulling():
    game = _game()
    gabranth = perm("1-098R")
    me = game.state.players[0]
    me.forwards = [gabranth]
    me.damage_zone = [FILLER] * 6
    game.apply(Attack(0))
    assert not gabranth.dull


def test_gabranth_below_six_damage_dulls_on_attack():
    game = _game()
    gabranth = perm("1-098R")
    me = game.state.players[0]
    me.forwards = [gabranth]
    me.damage_zone = [FILLER] * 5
    game.apply(Attack(0))
    assert gabranth.dull


def test_gabranth_loses_brave_when_abilities_are_lost():
    game = _game()
    gabranth = perm("1-098R")
    game.state.players[0].forwards = [gabranth]
    game.state.players[0].damage_zone = [FILLER] * 6
    gabranth.abilities_suppressed_turn = game.state.turn
    assert not has_keyword(gabranth, "Brave", game.state.turn, game)
    assert game.power_of(gabranth) == 8000


# ====================================================================
# 1-081R Bartz
# ====================================================================
def test_bartz_matches_any_job_filter_on_the_field():
    game = _game()
    bartz = perm("1-081R")
    other = perm(vanilla_forward("Knightly", job="Knight"))
    game.state.players[0].forwards = [bartz, other]
    ctx = LuaEffectContext(game, 0, card("1-004C"))
    for job in ("Warrior", "Knight", "Standard Unit", "Wanderer"):
        refs = ctx.target_candidates({"kind": "Forward", "job": job})
        chosen = {id(game.resolve_permanent(r)) for r in refs}
        assert id(bartz) in chosen
    assert game.has_job(bartz, "Dragoon")
    assert not game.has_job(other, "Dragoon")


def test_bartz_gains_job_based_static_grants():
    game = _game()
    bartz = perm("1-081R")
    game.state.players[0].forwards = [bartz]
    game.state.players[0].backups = [perm("1-155R")]  # Standard Unit grants
    game.state.players[0].backups.append(perm("1-156C"))  # Knight +1000
    assert game.power_of(bartz) == 8000 + 2000 + 1000
    assert has_keyword(bartz, "First Strike", game.state.turn, game)


def test_bartz_has_no_extra_jobs_while_abilities_are_lost():
    game = _game()
    bartz = perm("1-081R")
    game.state.players[0].forwards = [bartz]
    bartz.abilities_suppressed_turn = game.state.turn
    assert game.has_job(bartz, "Wanderer")  # printed Job remains
    assert not game.has_job(bartz, "Knight")


def test_bartz_all_jobs_is_a_field_ability_not_found_by_job_search():
    game = _game()
    me = game.state.players[0]
    me.deck = [card("1-081R")]
    ctx = LuaEffectContext(game, 0, card("1-004C"))
    assert ctx.search_card_job("Knight") is False
    assert me.deck == [card("1-081R")]


# ====================================================================
# 1-103C Kimahri
# ====================================================================
def test_kimahri_gains_opponent_elements_except_light_and_dark():
    game = _game()
    kimahri = perm("1-103C")
    game.state.players[0].backups = [kimahri]
    game.state.players[0].forwards = [perm(vanilla_forward("MineW", element="Water"))]
    them = game.state.players[1]
    them.forwards = [
        perm(vanilla_forward("F", element="Fire")),
        perm(card("1-014C", code="T-LD", name="LD", elements=("Light", "Wind"))),
        perm(card("1-014C", code="T-DK", name="DK", elements=("Dark",))),
    ]
    them.backups = [backup_of("Ice")]
    assert set(game.elements_of(kimahri)) == {"Earth", "Fire", "Wind", "Ice"}


def test_kimahri_with_empty_opposing_field_is_earth_only():
    game = _game()
    kimahri = perm("1-103C")
    game.state.players[0].backups = [kimahri]
    assert game.elements_of(kimahri) == ("Earth",)


def test_kimahri_tracks_the_opposing_field():
    game = _game()
    kimahri = perm("1-103C")
    game.state.players[0].backups = [kimahri]
    fire = perm(vanilla_forward("F", element="Fire"))
    game.state.players[1].forwards = [fire]
    assert "Fire" in game.elements_of(kimahri)
    game.state.players[1].forwards = []
    assert "Fire" not in game.elements_of(kimahri)


def test_kimahri_produces_cp_of_gained_elements():
    game = _game()
    me = game.state.players[0]
    me.backups = [perm("1-103C")]
    me.hand = [card("1-026C")]  # Squire: Fire, cost 1
    assert not game.payment_options_for_action(PlayCard(0))
    game.state.players[1].forwards = [perm(vanilla_forward("F", element="Fire"))]
    options = game.payment_options_for_action(PlayCard(0))
    assert any(option.backups == (0,) for option in options)
    payment = next(option for option in options if option.backups == (0,))
    game.apply(PlayCard(0, payment))
    assert [p.card.code for p in me.forwards] == ["1-026C"]


def test_two_opposing_kimahris_do_not_loop():
    game = _game()
    mine, theirs = perm("1-103C"), perm("1-103C")
    game.state.players[0].backups = [mine, backup_of("Ice")]
    game.state.players[1].backups = [theirs, backup_of("Fire")]
    assert set(game.elements_of(mine)) == {"Earth", "Fire"}
    assert set(game.elements_of(theirs)) == {"Earth", "Ice"}


# ====================================================================
# 1-102H Kimahri
# ====================================================================
def _ronso_game(opposing):
    game = _game()
    me, them = game.state.players
    kimahri = perm("1-102H")
    me.forwards = [kimahri]
    me.backups = [backup_of("Earth", "E1"), backup_of("Earth", "E2")]
    me.hand = [card("1-102H")]
    them.forwards = [opposing]
    game.ability_resolver.target_selector = pick(opposing)
    return game, kimahri


def _ronso_rage(game):
    action = _activations(game, "1-102H:lua-activated")[0]
    game.apply(_pay(game, action))
    _pass_until(game, _stack_empty)


def test_kimahri_gains_squall_special_and_uses_it_free_once():
    game, kimahri = _ronso_game(perm("1-041L"))
    me = game.state.players[0]
    _ronso_rage(game)
    gained = _activations(game, "granted:1-041L:lua-activated")
    assert len(gained) == 1
    assert game.payment_spec_for_action(gained[0]).required_total == 0
    assert all(b.dull for b in me.backups) and not me.hand  # nothing left to pay
    game.apply(gained[0])
    _pass_until(game, _stack_empty)
    assert has_keyword(kimahri, "First Strike", game.state.turn, game)
    assert not _activations(game, "granted:")  # only once
    assert not kimahri.granted_abilities


def test_kimahri_gained_special_expires_at_end_of_turn():
    game, kimahri = _ronso_game(perm("1-041L"))
    _ronso_rage(game)
    assert _activations(game, "granted:")
    labels = [e.value for e in game.applied_effects(kimahri) if e.kind == "other"]
    assert labels == ["Gains Special Ability of Squall (1-041L)"]
    game._end_turn()
    assert not kimahri.granted_abilities and not kimahri.granted_uses_left
    assert not game.applied_effects(kimahri)


def test_kimahri_gains_nothing_from_forward_without_special():
    game, kimahri = _ronso_game(perm(vanilla_forward("Plain")))
    _ronso_rage(game)
    assert not kimahri.granted_abilities
    assert not _activations(game, "granted:")


def test_kimahri_free_use_ignores_dull_cost_of_copied_special():
    game, kimahri = _ronso_game(perm("1-085R"))  # Bloodfest: 《S》《ダル》
    them = game.state.players[1]
    kimahri.dull = True
    gained = _activations(game, "granted:")
    assert not gained  # not yet gained
    kimahri.dull = False
    _ronso_rage(game)
    kimahri.dull = True
    gained = _activations(game, "granted:1-085R")
    assert len(gained) == 1
    game.ability_resolver.multi_target_selector = lambda g, c, s, refs, lo, hi: tuple(
        r for r in refs if g.resolve_permanent(r) is them.forwards[0]
    )
    game.apply(gained[0])
    _pass_until(game, _stack_empty)
    assert card("1-085R") in them.break_zone  # 6000 to Yuffie (6000 power)


def test_kimahri_copied_special_keeps_its_use_condition():
    game, kimahri = _ronso_game(perm("1-207S"))  # Divider: needs 4 damage
    me = game.state.players[0]
    _ronso_rage(game)
    assert kimahri.granted_abilities
    assert not _activations(game, "granted:")
    me.damage_zone = [FILLER] * 4
    assert _activations(game, "granted:1-207S:lua-activated2")


def test_kimahri_copies_army_of_one_with_its_granted_trigger():
    lightning = perm("1-141L")
    game, kimahri = _ronso_game(lightning)
    them = game.state.players[1]
    _ronso_rage(game)
    gained = _activations(game, "granted:1-141L")
    game.apply(gained[0])
    _pass_until(game, _stack_empty)
    assert has_keyword(kimahri, "Haste", game.state.turn, game)
    assert has_keyword(kimahri, "First Strike", game.state.turn, game)
    game.apply(Attack(0))
    _pass_until(game, lambda g: g.state.step is Step.BLOCKER_DECLARATION)
    assert lightning.must_block_attacker is kimahri
    assert game.legal_actions() == [Block(0)]
    assert them.forwards == [lightning]


def test_granted_action_rejected_after_use():
    game, kimahri = _ronso_game(perm("1-041L"))
    _ronso_rage(game)
    action = _activations(game, "granted:")[0]
    game.apply(action)
    _pass_until(game, _stack_empty)
    from crystalvision.simulation.engine.rules import IllegalAction

    with pytest.raises(IllegalAction):
        game.apply(action)


# ====================================================================
# 1-141L Lightning
# ====================================================================
ODIN = card("1-123R")


def test_lightning_enters_may_search_odin():
    game = _game()
    me = game.state.players[0]
    me.deck, me.hand = [FILLER, ODIN], []
    game.deploy_card(me, card("1-141L"))
    assert me.hand == [ODIN] and ODIN not in me.deck


def test_lightning_enter_search_declined():
    game = _game()
    me = game.state.players[0]
    me.deck, me.hand = [ODIN], []
    game.optional_selector = lambda *_a: False
    game.deploy_card(me, card("1-141L"))
    assert me.hand == [] and me.deck == [ODIN]


def _army_game(entered_turn=0):
    game = _game()
    me, them = game.state.players
    lightning = Permanent(card("1-141L"), entered_turn=entered_turn)
    me.forwards = [lightning]
    me.backups = [backup_of("Lightning")]
    me.hand = [card("1-141L")]
    defender = perm(vanilla_forward("Def", power=3000))
    other = perm(vanilla_forward("Other", power=3000))
    them.forwards = [other, defender]
    game.ability_resolver.target_selector = pick(defender)
    return game, lightning, defender, other


def _army_of_one(game):
    action = _activations(game, "1-141L:lua-activated")[0]
    game.apply(_pay(game, action))
    _pass_until(game, _stack_empty)


def test_army_of_one_grants_haste_first_strike_and_delayed_must_block():
    game, lightning, defender, other = _army_game(entered_turn=1)
    assert not any(isinstance(a, Attack) for a in game.legal_actions())
    _army_of_one(game)
    turn = game.state.turn
    assert has_keyword(lightning, "Haste", turn, game)
    assert has_keyword(lightning, "First Strike", turn, game)
    # The block requirement comes from the gained auto-ability, not now.
    assert defender.must_block_attacker is None
    labels = {e.value for e in game.applied_effects(lightning) if e.kind == "other"}
    assert "Gains auto-ability" in labels
    game.apply(Attack(0))  # Haste: entered this turn
    _pass_until(game, lambda g: g.state.step is Step.BLOCKER_DECLARATION)
    assert defender.must_block_attacker is lightning
    assert game.legal_actions() == [Block(1)]


def test_army_of_one_trigger_chooses_up_to_one():
    game, lightning, defender, other = _army_game()
    _army_of_one(game)
    game.ability_resolver.target_selector = lambda *_a: None
    game.ability_resolver.multi_target_selector = lambda *_a: ()
    game.apply(Attack(0))
    _pass_until(game, lambda g: g.state.step is Step.BLOCKER_DECLARATION)
    assert defender.must_block_attacker is None
    assert Pass() in game.legal_actions()


def test_army_of_one_forced_block_only_if_possible():
    game, lightning, defender, other = _army_game()
    _army_of_one(game)
    game.apply(Attack(0))
    _pass_until(game, lambda g: g.state.step is Step.BLOCKER_DECLARATION)
    defender.dull = True  # can no longer block
    actions = game.legal_actions()
    assert Block(0) in actions and Pass() in actions


def test_army_of_one_without_attack_never_forces_block():
    game, lightning, defender, _ = _army_game()
    _army_of_one(game)
    game._end_turn()
    assert not lightning.granted_triggers
    assert defender.must_block_attacker is None
    labels = {e.value for e in game.applied_effects(lightning) if e.kind == "other"}
    assert "Gains auto-ability" not in labels


def test_granted_trigger_lost_with_abilities():
    game, lightning, defender, _ = _army_game()
    _army_of_one(game)
    lightning.abilities_suppressed_turn = game.state.turn
    game.apply(Attack(0))
    assert game.state.stack == []
    assert defender.must_block_attacker is None


def test_grant_trigger_primitive_scopes_attack_to_its_holder():
    game = _game()
    holder = perm(vanilla_forward("Holder"))
    bystander = perm(vanilla_forward("By"))
    game.state.players[0].forwards = [bystander, holder]
    fired = []
    ctx = LuaEffectContext(game, 0, holder)
    ctx.source().grant_trigger("on_attack", lambda _ctx: fired.append(1))
    game.apply(Attack(0))  # bystander attacks
    _pass_until(game, lambda g: g.state.step is Step.BLOCKER_DECLARATION)
    assert fired == []


def test_activation_id_and_ability_names_unchanged_for_printed_abilities():
    game = _game()
    me = game.state.players[0]
    me.forwards = [perm("1-041L")]
    me.backups = [backup_of("Ice")]
    me.hand = [card("1-041L")]
    ids = [a.ability_id for a in _activations(game, "")]
    assert ids == ["1-041L:lua-activated"]
    assert PermanentRef(0, "forwards", 0) == _activations(game, "")[0].source
