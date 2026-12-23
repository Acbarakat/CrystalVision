"""Targets are chosen when a Summon/ability goes on the stack, not on resolution.

CR v3.3: 11.3.3 / 11.6.5 / 11.7.5 / 11.8.9 ("choose" needs a legal target, so
the target is declared when the Summon is cast / the ability is used or
placed), 11.1.5-11.1.7 (the opponent gets priority to respond before the top
object resolves, LIFO) and 11.11.2 / 11.11.2.1 (resolution only re-checks that
the declared targets are still valid; it never re-chooses). Only "select"
effects are decided on resolution (11.11.5.1).

Owner scenario: a Summon deals damage to the opponent's small Forward. The
defender must see the target while the Summon is still on the stack and may
respond with a power boost that resolves first and saves the Forward.
"""

from __future__ import annotations

import threading
from dataclasses import replace

from crystalvision.simulation.engine.abilities import ActivateAbility
from crystalvision.simulation.engine.actions import Pass, PlayCard
from crystalvision.simulation.engine.cards import load_card_database
from crystalvision.simulation.engine.rules import Game, GameRules
from crystalvision.simulation.engine.scripting import get_registry
from crystalvision.simulation.engine.state import Permanent

CARDS = load_card_database()
FILLER = CARDS.get("1-105C")  # Evoker: vanilla Earth Backup
IFRIT = CARDS.get("1-004C")  # Summon: choose 1 Forward, deal it 4000 damage
GOLEM = CARDS.get("1-106C")  # Summon: choose 1 Forward, it gains +2000 power


def forward(tag, power, cost=3, element="Ice"):
    base = CARDS.get("1-014C")
    card = replace(
        base,
        code=f"T-{tag}",
        name=tag,
        elements=(element,),
        cost=cost,
        power=power,
        text="",
    )
    return Permanent(card, entered_turn=0)


def backup(element, tag):
    base = CARDS.get("1-105C")
    return Permanent(
        replace(base, code=f"B-{tag}", name=tag, elements=(element,)), entered_turn=0
    )


def make_game():
    get_registry().reload()
    game = Game(
        [[FILLER] * 30, [FILLER] * 30], seed=3, rules=GameRules(starting_hand=0)
    )
    game.optional_selector = lambda *_args: True
    return game


def pay(game, action, player_index=None):
    options = game.payment_options_for_action(action, player_index=player_index)
    assert options, f"no payment for {action!r}"
    return replace(action, payment=options[0])


def settle(game, limit=12):
    """Both players pass until the stack is empty."""
    for _ in range(limit):
        if not game.state.stack:
            return
        game.apply(Pass(), player_index=game.decision_player)
    raise AssertionError("stack never emptied")


def recording_selector(wanted, calls):
    """Pick the Forward named like ``wanted``; log each call with the stack depth.

    Declaring runs the effect on a copy of the game, so a selector must find
    its target by what it is (like any agent or player), not by object identity.
    """

    def selector(game, controller, _source, refs):
        calls.append((controller, len(game.state.stack)))
        by_name = {game.resolve_permanent(ref).card.name: ref for ref in refs}
        return by_name.get(wanted.card.name, refs[0] if refs else None)

    return selector


def setup(target_power=3000):
    """Player 0 holds Ifrit; player 1 has a small Forward, a decoy and Golem."""
    game = make_game()
    me, them = game.state.players
    victim = forward("Victim", target_power)
    decoy = forward("Decoy", 9000)
    them.forwards = [victim, decoy]
    me.forwards = [forward("Mine", 9000, element="Fire")]
    me.backups = [backup("Fire", "F")]
    them.backups = [backup("Earth", "E")]
    me.hand = [IFRIT]
    them.hand = [GOLEM]
    return game, me, them, victim, decoy


def test_summon_target_is_declared_on_cast_not_on_resolution():
    game, me, them, victim, decoy = setup()
    calls = []
    game.ability_resolver.target_selector = recording_selector(victim, calls)

    game.apply(pay(game, PlayCard(0)))

    # The target is chosen as the Summon is cast, before anyone passes.
    assert calls == [(0, 0)]
    assert [item.kind for item in game.state.stack] == ["summon"]
    assert game.state.stack[0].targets == (victim,)
    assert victim.damage == 0  # nothing resolved yet
    # The caster has nothing to add, so the defender holds priority and can
    # respond to the target it can already see (11.1.6, 11.3.8).
    assert game.decision_player == 1
    settle(game)
    assert victim.damage == 4000
    assert calls == [(0, 0)]  # resolution did not ask again


def test_defender_buff_resolves_first_and_saves_the_declared_target():
    game, me, them, victim, decoy = setup(target_power=3000)
    calls = []
    game.ability_resolver.target_selector = recording_selector(victim, calls)

    game.apply(pay(game, PlayCard(0)))  # Ifrit -> Victim (3000), 4000 damage
    assert game.decision_player == 1
    # Defender responds with Golem (+2000) on the Forward it saw targeted.
    game.apply(pay(game, PlayCard(0), player_index=1), player_index=1)
    # Nobody has a further response, so the stack now resolves top-down.
    settle(game)
    # Golem resolved first (+2000 -> 5000), then 4000 damage: Victim survives.
    assert victim in them.forwards
    assert victim.damage == 4000
    assert game.power_of(victim) == 5000
    assert decoy.damage == 0
    assert IFRIT in me.break_zone and GOLEM in them.break_zone


def test_declared_target_is_not_rechosen_when_it_leaves_the_field():
    game, me, them, victim, decoy = setup()
    calls = []
    game.ability_resolver.target_selector = recording_selector(victim, calls)

    game.apply(pay(game, PlayCard(0)))
    assert game.state.stack[0].targets == (victim,)
    # In response the declared Forward leaves the field (11.11.2: the Summon
    # now has no valid target, so it is cancelled; it never picks the decoy).
    them.forwards.remove(victim)
    them.break_zone.append(victim.card)
    settle(game)
    assert decoy.damage == 0
    assert calls == [(0, 0)]
    assert IFRIT in me.break_zone


def test_declared_target_follows_the_permanent_when_indexes_shift():
    game, me, them, victim, decoy = setup()
    game.ability_resolver.target_selector = recording_selector(decoy, [])
    game.apply(pay(game, PlayCard(0)))
    assert game.state.stack[0].targets == (decoy,)
    # An earlier Forward leaves, so the decoy's field index changes.
    them.forwards.remove(victim)
    for _ in range(8):
        if not game.state.stack:
            break
        game.apply(Pass(), player_index=game.decision_player)
    assert decoy.damage == 4000


def test_activated_ability_declares_target_when_put_on_the_stack():
    game = make_game()
    me, them = game.state.players
    red_mage = Permanent(CARDS.get("1-003C"), entered_turn=0)  # Cannot Block
    target = forward("Tgt", 5000)
    other = forward("Other", 5000)
    me.forwards = [red_mage]
    me.backups = [backup("Fire", "F1"), backup("Fire", "F2")]
    them.forwards = [target, other]
    them.backups = [backup("Earth", "E")]
    them.hand = [GOLEM]  # the defender holds priority to respond
    calls = []
    game.ability_resolver.target_selector = recording_selector(target, calls)
    action = next(
        a
        for a in game.legal_actions()
        if isinstance(a, ActivateAbility) and a.ability_id.startswith("1-003C")
    )
    game.apply(pay(game, action))
    assert calls == [(0, 0)]
    assert [item.kind for item in game.state.stack] == ["ability"]
    assert game.state.stack[0].targets == (target,)
    settle(game)
    assert calls == [(0, 0)]


def test_triggered_ability_declares_target_when_placed_on_the_stack():
    game = make_game()
    me, them = game.state.players
    victim = forward("Victim", 3000)
    decoy = forward("Decoy", 9000)
    them.forwards = [victim, decoy]
    me.backups = [backup("Fire", f"F{i}") for i in range(4)]
    firion = CARDS.get("1-021H")  # on_enter: choose 1 Forward, deal it 4000
    me.hand = [firion]
    them.backups = [backup("Earth", "E")]
    them.hand = [GOLEM]  # the defender holds priority to respond
    calls = []
    game.ability_resolver.target_selector = recording_selector(victim, calls)
    play = PlayCard(0)
    options = game.payment_options_for_action(play)
    game.apply(replace(play, payment=options[0]))
    trigger = next(item for item in game.state.stack if item.kind == "trigger")
    assert trigger.targets == (victim,)
    assert victim.damage == 0
    settle(game)
    assert victim.damage == 4000 or victim not in them.forwards
    assert [c for c in calls if c[1] > 0] == []  # nothing chosen mid-resolution


def test_select_effects_still_resolve_on_resolution():
    """ "Select" (keep_one_forward_each_player) is decided as the effect resolves."""
    game = make_game()
    me, them = game.state.players
    mine = forward("Mine", 5000, element="Fire")
    spare = forward("Spare", 5000, element="Fire")
    theirs = forward("Theirs", 5000)
    me.forwards, them.forwards = [mine, spare], [theirs]
    depths = []

    def selector(game, _controller, _source, refs):
        depths.append(len(game.state.stack))
        return refs[0]

    game.ability_resolver.target_selector = selector
    cloud = Permanent(CARDS.get("1-158H"), entered_turn=0)
    me.forwards.append(cloud)
    from crystalvision.simulation.engine.abilities import LuaEffectContext

    LuaEffectContext(game, 0, cloud).keep_one_forward_each_player()
    assert depths == [0, 0]
    assert spare not in me.forwards


# ----------------------------------------------------------------------
# Declaring, validity at resolution (11.11.2), and engine plumbing
# ----------------------------------------------------------------------
def test_selectors_are_shown_the_real_game_while_declaring():
    game, me, them, victim, decoy = setup()
    seen = []

    def selector(seen_game, _controller, _source, refs):
        seen.append(seen_game)
        return next(r for r in refs if seen_game.resolve_permanent(r) is victim)

    game.ability_resolver.target_selector = selector
    game.apply(pay(game, PlayCard(0)))
    assert seen == [game]  # the real game and its real permanents
    assert game.state.stack[0].targets == (victim,)


def test_every_selector_hook_is_shared_with_the_copy_not_copied():
    """LLM/UI hooks are bound methods of objects holding locks or clients."""
    game, me, them, victim, decoy = setup()

    class Hooks:
        def __init__(self):
            self.lock = threading.RLock()  # cannot be deep-copied

        def target(self, seen_game, _controller, _source, refs):
            return next(r for r in refs if seen_game.resolve_permanent(r) is victim)

        def unused(self, *_args):
            raise AssertionError("not asked while declaring Ifrit")

    hooks = Hooks()
    game.ability_resolver.target_selector = hooks.target
    game.ability_resolver.multi_target_selector = hooks.unused
    for name in (
        "ex_burst_selector",
        "discard_selector",
        "optional_selector",
        "element_selector",
        "backup_overflow_selector",
        "search_choice_selector",
        "damage_division_selector",
        "mode_selector",
        "job_selector",
        "effect_payment_selector",
        "hand_selector",
        "trigger_order_selector",
    ):
        setattr(game, name, hooks.unused)
    game.apply(pay(game, PlayCard(0)))
    assert game.state.stack[0].targets == (victim,)


def test_cannot_be_chosen_given_in_response_cancels_the_summon():
    from crystalvision.simulation.engine.abilities import (
        CANNOT_BE_CHOSEN,
        NO_EXPIRY,
    )

    game, me, them, victim, decoy = setup()
    game.ability_resolver.target_selector = recording_selector(victim, [])
    game.apply(pay(game, PlayCard(0)))
    assert game.state.stack[0].targets == (victim,)
    # A response makes the declared Forward an invalid target (11.11.2); the
    # Summon is cancelled, it does not pick the decoy instead.
    victim.temporary_keywords[CANNOT_BE_CHOSEN] = NO_EXPIRY
    settle(game)
    assert victim.damage == 0 and decoy.damage == 0
    assert IFRIT in me.break_zone  # a cancelled Summon still goes to the Break Zone
    assert any("cancelled" in line for line in game.state.log)


def test_partly_valid_multiple_targets_still_resolve_for_the_valid_ones():
    """11.11.2.1: one of two chosen targets gone, the other is still hit."""
    game = make_game()
    me, them = game.state.players
    first, second = forward("First", 20000), forward("Second", 20000)
    them.forwards = [first, second]
    bahamut = CARDS.get("1-018L")  # choose up to 2 opposing Forwards, 10000 each
    handler = get_registry().handler("1-018L", "play")
    game._in_apply = True
    declaration = game.declare_targets(handler, 0, bahamut)
    assert list(declaration.targets) == [first, second]
    them.forwards.remove(first)  # one target leaves in response
    from crystalvision.simulation.engine.abilities import run_lua_effect

    run_lua_effect(game, handler, 0, bahamut, declaration=declaration)
    assert second.damage == 10000


def test_when_chosen_triggers_fire_as_the_target_is_declared():
    game = make_game()
    me, them = game.state.players
    kuja = Permanent(CARDS.get("1-037H"), entered_turn=0)  # discards 1 when chosen
    them.forwards = [kuja]
    me.hand = [FILLER, FILLER]
    handler = get_registry().handler("1-004C", "play")
    game._in_apply = True
    declaration = game.declare_targets(handler, 0, IFRIT)
    assert declaration.targets == (kuja,)
    assert len(me.hand) == 1  # Kuja's trigger already resolved, before Ifrit does
    assert kuja.damage == 0


def test_outside_apply_the_effect_still_chooses_as_it_resolves():
    game, me, them, victim, decoy = setup()
    game.ability_resolver.target_selector = recording_selector(victim, [])
    handler = get_registry().handler("1-004C", "play")
    assert game.declare_targets(handler, 0, IFRIT) is None
    game.cast_summon(me, IFRIT, 0)  # direct engine call: resolves at once
    assert victim.damage == 4000


def test_declared_targets_survive_a_game_clone_mid_stack():
    from crystalvision.simulation.engine.clone import clone

    game, me, them, victim, decoy = setup()
    game.ability_resolver.target_selector = recording_selector(victim, [])
    game.apply(pay(game, PlayCard(0)))
    twin = clone(game)
    settle(twin)
    # The copy's Ifrit hit the copy's Victim (3000 power, so it broke) ...
    assert [f.card.name for f in twin.state.players[1].forwards] == ["Decoy"]
    # ... and the original is untouched, with Ifrit still on its stack.
    assert victim in them.forwards and victim.damage == 0
    assert len(game.state.stack) == 1


def test_both_players_can_see_the_declared_target_on_the_stack():
    import pytest

    game, me, them, victim, decoy = setup()
    game.ability_resolver.target_selector = recording_selector(victim, [])
    game.apply(pay(game, PlayCard(0)))
    from crystalvision.simulation.llm.observation import _stack_lines

    lines = _stack_lines(game, 1)  # the defender's view
    assert lines[1].endswith("[opponent] targeting Victim (power 3000, damage 0)")
    ui = pytest.importorskip("crystalvision.simulation.engine.ui")
    assert ui.stack_text(game).endswith("[Player 1] -> Victim")
