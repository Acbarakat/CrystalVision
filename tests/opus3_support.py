"""Shared helpers for the Opus III (3-*) real-engine tests (issue #36).

Every test drives the real rules engine and the shipped Lua card scripts:
cards are put on the field, abilities are activated through
``Game.apply(ActivateAbility(...))`` with a real payment, and triggers are
collected and resolved by the engine. Synthetic vanilla cards (no text, no
script) stand in for "any Forward" / "any Backup".
"""

from __future__ import annotations

from dataclasses import replace

from crystalvision.simulation.engine.abilities import (
    ActivateAbility,
    CardEnteredField,
    CardLeftField,
)
from crystalvision.simulation.engine.actions import Attack, Block, PartyAttack, Pass
from crystalvision.simulation.engine.actions import PlayCard
from crystalvision.simulation.engine.cards import load_card_database
from crystalvision.simulation.engine.rules import Game, GameRules
from crystalvision.simulation.engine.state import Permanent, Phase, Step

CARDS = load_card_database()
_FORWARD_BASE = CARDS.get("1-014C")  # Samurai; text cleared below
_BACKUP_BASE = CARDS.get("1-105C")  # Evoker: vanilla Earth Backup
_SUMMON_BASE = CARDS.get("1-004C")  # Ifrit (Summon); text cleared below
ZONES = {"Forward": "forwards", "Backup": "backups", "Monster": "monsters"}


def card(code):
    return CARDS.get(code)


def vanilla(
    tag,
    power=5000,
    cost=3,
    element="Fire",
    *,
    job="",
    categories=(),
    card_type="Forward",
    name=None,
):
    """A textless card with no script (code ``T-<tag>``)."""
    base = {
        "Forward": _FORWARD_BASE,
        "Backup": _BACKUP_BASE,
        "Summon": _SUMMON_BASE,
    }[card_type]
    return replace(
        base,
        code=f"T-{tag}",
        name=name or tag,
        elements=(element,) if isinstance(element, str) else tuple(element),
        cost=cost,
        power=power if card_type == "Forward" else 0,
        text="",
        job=job,
        categories=tuple(categories),
        ex_burst=False,
    )


def new_game(*, attack_turn=False, hand=0):
    """A started game: player 0's Main Phase 1, empty fields and hands.

    Decks are 30 vanilla Earth Backups. ``attack_turn`` moves to turn 2 so
    the turn player may attack. Optional choices default to "yes".
    """
    filler = vanilla("Deck", card_type="Backup", element="Earth")
    game = Game(
        [[filler] * 30, [filler] * 30], seed=3, rules=GameRules(starting_hand=hand)
    )
    for player in game.state.players:
        player.forwards.clear()
        player.backups.clear()
        player.hand.clear()
    if attack_turn:
        game.state.turn = 2
    game.optional_selector = lambda *_args: True
    return game


def put(game, what, player=0, *, dull=False, entered_turn=0):
    """Put a card (code or Card) onto the field; returns its Permanent."""
    c = card(what) if isinstance(what, str) else what
    permanent = Permanent(c, dull=dull, entered_turn=entered_turn)
    getattr(game.state.players[player], ZONES[c.card_type]).append(permanent)
    return permanent


def cp(game, element, count=1, player=0):
    """Give ``player`` ``count`` active vanilla Backups of ``element``."""
    made = []
    for index in range(count):
        backup = vanilla(
            f"{element}CP{index}{len(game.state.players[player].backups)}",
            card_type="Backup",
            element=element,
        )
        made.append(put(game, backup, player))
    return made


def hold_priority(game, player=1):
    """Give ``player`` a castable response (an Ice Summon and 2 Ice CP) so the
    engine stops for priority instead of auto-resolving the stack."""
    cp(game, "Ice", 2, player)
    to_hand(game, "3-032R", player)


def to_hand(game, what, player=0):
    """Add a card to ``player``'s hand; returns the Card."""
    c = card(what) if isinstance(what, str) else what
    game.state.players[player].hand.append(c)
    return c


def settle(game, limit=40):
    """Both players pass until the stack is empty."""
    for _ in range(limit):
        if not game.state.stack:
            return
        game.apply(Pass(), player_index=game.decision_player)
    raise AssertionError("stack never emptied")


def ability_ids(game, source, player=None):
    """Usable ability ids of ``source`` (a Permanent) right now."""
    player = game.decision_player if player is None else player
    return [
        action.ability_id
        for action in game.legal_actions()
        if isinstance(action, ActivateAbility)
        and game.resolve_permanent(action.source) is source
    ]


def ability_action(game, source, number=1, player=None):
    """The legal ActivateAbility of ``source``'s ``activated<number>``."""
    suffix = "lua-activated" if number == 1 else f"lua-activated{number}"
    for action in game.legal_actions():
        if (
            isinstance(action, ActivateAbility)
            and action.ability_id.endswith(suffix)
            and game.resolve_permanent(action.source) is source
        ):
            return action
    return None


def activate(game, source, number=1, *, payment=0, resolve=True):
    """Activate ``source``'s ability through the real action/payment path."""
    action = ability_action(game, source, number)
    assert action is not None, f"{source.card.code} ability {number} not usable"
    payer = action.source.player
    options = game.payment_options_for_action(action, player_index=payer)
    assert options, f"no payment for {action!r}"
    if callable(payment):
        chosen = payment(options)
    else:
        # Default: pay with Backups, keeping the hand (CP discards would
        # throw away cards the test put there on purpose).
        no_discard = [o for o in options if not o.discards] or options
        chosen = no_discard[payment]
    game.apply(replace(action, payment=chosen), player_index=game.decision_player)
    if resolve:
        settle(game)
    return chosen


def play(game, what, player=0, *, payment=0, resolve=True):
    """Play a card from ``player``'s hand with a real payment."""
    c = to_hand(game, what, player)
    index = len(game.state.players[player].hand) - 1
    action = PlayCard(index)
    options = game.payment_options_for_action(action, player_index=player)
    assert options, f"no payment for {c.code}"
    chosen = payment(options) if callable(payment) else options[payment]
    game.apply(replace(action, payment=chosen), player_index=player)
    if resolve:
        settle(game)
    return c


def enter(game, what, player=0):
    """Put a card onto the field as entering now and resolve its triggers."""
    c = card(what) if isinstance(what, str) else what
    permanent = put(game, c, player, entered_turn=game.state.turn)
    game.ability_resolver.collect(game, CardEnteredField(player, permanent))
    game.ability_resolver.resolve_all(game)
    return permanent


def break_now(game, permanent):
    """Break a field permanent outside any effect (as a rule process)."""
    owner = game._owner_index(permanent)
    game.break_permanent(game.state.players[owner], permanent)
    game.ability_resolver.resolve_all(game)


def pick(*names):
    """Target selector: the first offered card named like ``names`` (in order)."""

    def selector(game, _controller, _source, refs):
        by_name = {}
        for ref in refs:
            by_name.setdefault(game.resolve_permanent(ref).card.name, ref)
        for name in names:
            if name in by_name:
                return by_name[name]
        return refs[0] if refs else None

    return selector


def pick_many(*names):
    """Multi-target selector: exactly the offered cards named ``names``."""

    def selector(game, _controller, _source, refs, low, high):
        chosen = []
        for name in names:
            for ref in refs:
                if ref not in chosen and game.resolve_permanent(ref).card.name == name:
                    chosen.append(ref)
                    break
        return tuple(chosen[:high])

    return selector


def choose_in_order(game, *names):
    """Single-target selector answering each choice with the next name."""
    queue = list(names)

    def selector(game, _controller, _source, refs):
        wanted = queue.pop(0) if queue else None
        for ref in refs:
            if game.resolve_permanent(ref).card.name == wanted:
                return ref
        return refs[0] if refs else None

    game.ability_resolver.target_selector = selector


def choose(game, *names):
    """Install name-based single and multi target selectors."""
    game.ability_resolver.target_selector = pick(*names)
    game.ability_resolver.multi_target_selector = pick_many(*names)


def pick_card(*names):
    """search_choice_selector: the first offered card named like ``names``."""

    def selector(_game, _player, _source, cards, _requirement, required):
        for name in names:
            for offered in cards:
                if offered.name == name or offered.code == name:
                    return offered
        return cards[0] if required and cards else None

    return selector


def pass_until(game, done, limit=60):
    """Whoever holds the decision passes until ``done()`` holds."""
    for _ in range(limit):
        if done() or game.over:
            return
        game.apply(Pass(), player_index=game.decision_player)
    raise AssertionError("the expected game state was never reached")


def attack(game, *indices):
    """Turn player declares an attack (solo or party); priority is passed
    until the defender declares a blocker (or the attack ended)."""
    if len(indices) == 1:
        game.apply(Attack(indices[0]))
    else:
        game.apply(PartyAttack(tuple(indices)))
    pass_until(
        game,
        lambda: game.state.step in (Step.BLOCKER_DECLARATION, Step.ATTACK_DECLARATION)
        and not game.state.stack,
    )


def block(game, index=None):
    """Defender blocks with Forward ``index`` (None: no block); combat then
    finishes and the turn player is back at the Attack Declaration Step."""
    defender = 1 - game.state.turn_player
    game.apply(Block(index) if index is not None else Pass(), player_index=defender)
    pass_until(
        game,
        lambda: game.state.step is Step.ATTACK_DECLARATION and not game.state.stack,
    )


__all__ = [
    "CARDS",
    "ActivateAbility",
    "Attack",
    "Block",
    "CardEnteredField",
    "CardLeftField",
    "Game",
    "GameRules",
    "PartyAttack",
    "Pass",
    "Permanent",
    "Phase",
    "Step",
    "PlayCard",
    "ability_action",
    "ability_ids",
    "activate",
    "attack",
    "block",
    "break_now",
    "card",
    "choose",
    "choose_in_order",
    "cp",
    "enter",
    "hold_priority",
    "new_game",
    "pick",
    "pick_card",
    "pick_many",
    "pass_until",
    "play",
    "put",
    "settle",
    "to_hand",
    "vanilla",
]
