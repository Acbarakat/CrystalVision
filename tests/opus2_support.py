"""Shared helpers for the Opus II (2-*) real-engine tests (issue #35).

Every test drives the real ``Game`` with the Lua registry; nothing here
stubs a card. ``vanilla`` builds text-less Characters (no script, no
printed ability) with the Element/cost/power/Job a test needs.
"""

from __future__ import annotations

from dataclasses import replace

from crystalvision.simulation.engine.abilities import (
    ActivateAbility,
    activated_actions,
    run_lua_effect,
)
from crystalvision.simulation.engine.actions import Pass, PlayCard
from crystalvision.simulation.engine.cards import Card, load_card_database
from crystalvision.simulation.engine.rules import Game, GameRules
from crystalvision.simulation.engine.scripting import get_registry
from crystalvision.simulation.engine.state import Permanent

CARDS = load_card_database()
FILLER = "1-105C"  # vanilla Earth Backup (no EX Burst)


def new_game(seed: int = 2, deck_size: int = 30, filler: str = FILLER) -> Game:
    """Two filler decks, empty hands, player 0 to act in Main Phase 1."""
    get_registry().reload()
    card = CARDS.get(filler)
    game = Game(
        [[card] * deck_size, [card] * deck_size],
        seed=seed,
        rules=GameRules(starting_hand=0),
    )
    game.state.turn_player = 0
    game.optional_selector = lambda *_args: True
    return game


def card(code: str, **changes) -> Card:
    base = CARDS.get(code)
    return replace(base, **changes) if changes else base


def vanilla(
    name: str,
    element: str | tuple[str, ...] = "Fire",
    cost: int = 2,
    power: int = 5000,
    kind: str = "Forward",
    job: str = "Standard Unit",
    categories: tuple[str, ...] = (),
) -> Card:
    """A text-less Character (no script); ``name`` doubles as its code."""
    elements = (element,) if isinstance(element, str) else tuple(element)
    return replace(
        CARDS.get("1-025C"),
        code=f"T-{name}",
        name=name,
        elements=elements,
        cost=cost,
        power=power if kind == "Forward" else 0,
        card_type=kind,
        job=job,
        categories=categories,
        text="",
        ex_burst=False,
        multicard=False,
        sability=False,
    )


def perm(source: str | Card, **kwargs) -> Permanent:
    kwargs.setdefault("entered_turn", 0)
    return Permanent(CARDS.get(source) if isinstance(source, str) else source, **kwargs)


def put(game: Game, player: int, *sources, **kwargs) -> list[Permanent]:
    """Put Characters straight onto ``player``'s field (no entry triggers)."""
    placed = []
    side = game.state.players[player]
    for source in sources:
        permanent = source if isinstance(source, Permanent) else perm(source, **kwargs)
        zone = {
            "Forward": side.forwards,
            "Backup": side.backups,
            "Monster": side.monsters,
        }[permanent.card.card_type]
        zone.append(permanent)
        placed.append(permanent)
    return placed


def cp_backups(game: Game, player: int, element: str, count: int) -> list[Permanent]:
    """Active vanilla Backups that can pay ``count`` CP of ``element``."""
    return put(
        game,
        player,
        *(
            vanilla(f"{element}CP{player}{i}", element, cost=1, kind="Backup")
            for i in range(count)
        ),
    )


def deploy(game: Game, player: int, source: str | Card, **kwargs) -> Permanent:
    """Play a card onto the field by effect (entry triggers resolve)."""
    target = CARDS.get(source) if isinstance(source, str) else source
    return game.deploy_card(game.state.players[player], target, **kwargs)


def activation(
    game: Game,
    code: str,
    suffix: str = "lua-activated",
    controller: int | None = None,
    window: str | None = None,
) -> ActivateAbility | None:
    """The offered activation of ``code`` (``suffix`` picks the ability)."""
    if controller is None and window is None:
        actions = game.legal_actions()
    else:
        actions = activated_actions(game, controller, window)
    return next(
        (
            action
            for action in actions
            if isinstance(action, ActivateAbility)
            and action.ability_id == f"{code}:{suffix}"
        ),
        None,
    )


def with_payment(game: Game, action, player_index: int | None = None, index: int = 0):
    options = game.payment_options_for_action(action, player_index=player_index)
    assert options, f"no payment for {action!r}"
    return replace(action, payment=options[index])


def activate(game: Game, action, player_index: int | None = None, index: int = 0):
    """Pay for and use an activated ability, then resolve the stack."""
    assert action is not None, "ability not offered"
    paid = with_payment(game, action, player_index, index)
    game.apply(paid, player_index=player_index)
    settle(game)


def play(game: Game, hand_index: int, player_index: int | None = None, index: int = 0):
    """Play a hand card through ``apply`` (paying), then resolve the stack."""
    action = with_payment(game, PlayCard(hand_index), player_index, index)
    game.apply(action, player_index=player_index)
    settle(game)


def settle(game: Game, limit: int = 20) -> None:
    """Both players pass until the stack is empty."""
    for _ in range(limit):
        if not game.state.stack:
            return
        game.apply(Pass(), player_index=game.decision_player)
    raise AssertionError("stack never emptied")


def handler(code: str, event: str):
    found = get_registry().handler(code, event)
    assert found is not None, f"{code} has no {event} handler"
    return found


def run(game: Game, code: str, event: str, controller: int, source, ev=None):
    """Run one of ``code``'s handlers directly (its effect, no trigger)."""
    run_lua_effect(game, handler(code, event), controller, source, ev)


def pick_named(*names: str):
    """Target selector picking the first offered Character named in ``names``."""

    def selector(game, _controller, _source, refs):
        for wanted in names:
            for ref in refs:
                if game.resolve_permanent(ref).card.name == wanted:
                    return ref
        return refs[0] if refs else None

    return selector


def pick_cards_named(*names: str):
    """Multi-target selector picking every offered Character named in ``names``."""

    def selector(game, _controller, _source, refs, _low, high):
        chosen = [ref for ref in refs if game.resolve_permanent(ref).card.name in names]
        return tuple(chosen[:high])

    return selector


def log_text(game: Game) -> str:
    return "\n".join(game.state.log)


# ----------------------------------------------------------------------
# Battle flow
# ----------------------------------------------------------------------
def _pass_until(game: Game, done, limit: int = 30) -> None:
    for _ in range(limit):
        if done():
            return
        game.apply(Pass(), player_index=game.decision_player)
    raise AssertionError(f"stuck at {game.state.phase} {game.state.step}")


def attack(game: Game, index: int = 0) -> None:
    """Declare an attack and resolve its triggers up to the block step."""
    from crystalvision.simulation.engine.actions import Attack
    from crystalvision.simulation.engine.state import Step

    game.apply(Attack(index), player_index=game.state.turn_player)
    _pass_until(
        game,
        lambda: game.state.step in (Step.BLOCKER_DECLARATION, Step.ATTACK_DECLARATION)
        and not game.state.stack,
    )


def party_attack(game: Game, *indices: int) -> None:
    from crystalvision.simulation.engine.actions import PartyAttack
    from crystalvision.simulation.engine.state import Step

    game.apply(PartyAttack(tuple(indices)), player_index=game.state.turn_player)
    _pass_until(
        game,
        lambda: game.state.step in (Step.BLOCKER_DECLARATION, Step.ATTACK_DECLARATION)
        and not game.state.stack,
    )


def block(game: Game, index: int | None) -> None:
    """The defender blocks with Forward ``index`` (``None``: no block); the
    battle then resolves, triggers included."""
    from crystalvision.simulation.engine.actions import Block
    from crystalvision.simulation.engine.state import Step

    defender = 1 - game.state.turn_player
    game.apply(Block(index) if index is not None else Pass(), player_index=defender)
    _pass_until(
        game,
        lambda: (
            game.state.step in (Step.ATTACK_DECLARATION, None)
            or game.state.phase != game.state.phase.ATTACK
        )
        and not game.state.stack,
    )


def rule_processes(game: Game) -> None:
    """Run the rule processes (breaks for damage, field limits) now."""
    game._apply_rule_processes()
