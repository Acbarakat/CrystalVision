"""Shared helpers for the Opus IV (4-*) real-engine tests (issue #37).

Same approach as ``opus3_support``: the real rules engine drives the shipped
Lua scripts, and synthetic vanilla cards stand in for "any Forward".
"""

from __future__ import annotations

from dataclasses import replace

from crystalvision.simulation.engine.abilities import has_keyword
from .opus3_support import (  # noqa: F401
    CARDS,
    ActivateAbility,
    Attack,
    Block,
    CardEnteredField,
    CardLeftField,
    Pass,
    Permanent,
    Phase,
    Step,
    ability_action,
    ability_ids,
    activate,
    attack,
    block,
    break_now,
    card,
    choose,
    choose_in_order,
    cp,
    enter,
    hold_priority,
    new_game,
    pass_until,
    pick,
    pick_card,
    pick_many,
    play,
    put,
    settle,
    to_hand,
    vanilla,
)


def fwd(game, tag, player=0, power=9000, cost=3, element="Fire", **kwargs):
    """A vanilla Forward on ``player``'s field."""
    return put(game, vanilla(tag, power, cost, element, **kwargs), player)


def backup(game, tag, player=0, *, element="Fire", dull=False, cost=2, **kwargs):
    made = vanilla(tag, 0, cost, element, card_type="Backup", **kwargs)
    return put(game, made, player, dull=dull)


def monster(game, tag, player=0, *, cost=2, element="Water", **kwargs):
    """A vanilla (scriptless) Monster on ``player``'s field."""
    made = replace(
        card("4-124C"),
        code=f"T-{tag}",
        name=tag,
        cost=cost,
        elements=(element,),
        text="",
        job=kwargs.get("job", ""),
        categories=tuple(kwargs.get("categories", ())),
    )
    return put(game, made, player)


def monster_card(tag, cost=2, element="Water", **kwargs):
    return replace(
        card("4-124C"),
        code=f"T-{tag}",
        name=kwargs.pop("name", tag),
        cost=cost,
        elements=(element,),
        text="",
        **kwargs,
    )


def cast(game, code, player=0, *, resolve=True):
    """Cast a Summon.

    The player with priority pays for it by discarding cards of its Element
    (which adds no Characters to the field); otherwise it is put on the stack
    without payment.
    """
    made = card(code) if isinstance(code, str) else code
    if player != game.decision_player:
        # As during Game.apply: cast triggers wait to go on the stack.
        game._in_apply = True
        try:
            game.cast_summon(game.state.players[player], made, player)
        finally:
            game._in_apply = False
        for _ in range(10):
            game.ability_resolver.resolve_all(game)
            if not (resolve and game.state.stack):
                break
            settle(game)
        game._apply_rule_processes()
        return made
    element = made.elements[0]
    for index in range((made.cost + 1) // 2):
        to_hand(game, vanilla(f"Fuel{index}", element=element), player)
    play(
        game,
        made,
        player,
        payment=lambda options: max(options, key=lambda option: len(option.discards)),
        resolve=resolve,
    )
    return made


def ex_burst(game, code, player=0):
    """Resolve ``code``'s EX Burst as when it enters the Damage Zone."""
    used = game._resolve_ex_burst(player, card(code))
    settle(game)
    return used


def names(permanents):
    return [permanent.card.name for permanent in permanents]


def codes(cards):
    return [made.code for made in cards]


def forwards(game, player):
    return names(game.state.players[player].forwards)


def deck(game, *cards, player=0):
    """Put ``cards`` (codes or Cards) on top of the deck, first on top."""
    made = [card(c) if isinstance(c, str) else c for c in cards]
    game.state.players[player].deck[:0] = made
    return made


def break_zone(game, *cards, player=0):
    made = [card(c) if isinstance(c, str) else c for c in cards]
    game.state.players[player].break_zone.extend(made)
    return made


def damage(game, player, count):
    """Put ``count`` cards in ``player``'s Damage Zone without EX Bursts."""
    zone = game.state.players[player].damage_zone
    zone.extend([vanilla(f"Dmg{len(zone)}{i}") for i in range(count)])


def no(game):
    game.optional_selector = lambda *_args: False


def decline_from(game, player):
    """``player`` answers every optional choice "no" (e.g. will not pay)."""
    game.optional_selector = lambda _game, chooser, _source: chooser != player


def mode(game, index):
    game.mode_selector = lambda *_args: index


def searcher(game, *wanted):
    game.search_choice_selector = pick_card(*wanted)


def has(game, permanent, keyword):
    return has_keyword(permanent, keyword, game.state.turn, game)


def usable(game, source, number=1):
    return ability_action(game, source, number) is not None


def on_field(game, permanent):
    return game._owner_index(permanent) is not None
