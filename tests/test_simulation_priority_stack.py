"""Priority, trigger placement and the stack (issue #16).

Comprehensive Rules v3.3 (2026-08-07), quoted from Game Research:

* 11.8.7: the next time either player would gain priority, rule processes
  and placement repeat until nothing is left. "The turn player places all
  the auto-abilities under their control that have been triggered onto the
  stack in whatever order they like, followed by the non-turn player ..."
  It groups by controller only, whatever event each came from.
* 11.1.4-11.1.7: both players forfeit in a row -> the top object resolves
  (LIFO) and the turn player gains priority; with an empty stack the step
  ends.
* 11.8.4: an auto-ability whose "choose" has no legal target still triggers
  but is removed from the stack at once; nobody can respond to it.
  "Choose up to N" is a legal choice of zero (Game Research reading).
* 11.8.14: a "you may" choice is made when the ability resolves.
* 15.2.3.3: rule processes run between First Strike and normal damage, and
  abilities triggered by First Strike damage are placed only after all
  normal damage is dealt.
* 6.5.2.1 / 11.10.2: all damage first, then EX Bursts in the order dealt;
  an EX Burst never uses the stack and nobody can respond to it.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace

import pytest

from crystalvision.simulation.engine import abilities
from crystalvision.simulation.engine.abilities import (
    AbilityDefinition,
    CardEnteredField,
    CardLeftField,
    PendingAbility,
    TargetDeclaration,
)
from crystalvision.simulation.engine.actions import Attack, Pass, PlayCard
from crystalvision.simulation.engine.cards import load_card_database
from crystalvision.simulation.engine.rules import Game, GameRules
from crystalvision.simulation.engine.scripting import get_registry
from crystalvision.simulation.engine.state import NO_EXPIRY, Permanent, Phase, Step

CARDS = load_card_database()
FILLER = CARDS.get("1-105C")  # Evoker: vanilla Earth Backup
GOLEM = CARDS.get("1-106C")  # Summon: choose 1 Forward, it gains +2000 power
IFRIT = CARDS.get("1-004C")  # EX BURST Summon: choose 1 Forward, 4000 damage
CAIT_SITH = CARDS.get("1-132C")  # ETB: choose 1 Forward opponent controls. Dull it.
TERRA = CARDS.get("1-047R")  # ETB: choose up to 2 dull opponent Forwards, 4000
LEILA = CARDS.get("1-179H")  # When Leila deals damage to your opponent, draw 1
CECIL = CARDS.get("1-108H")  # When you receive damage, choose ... you may 5000
TIDUS = CARDS.get("1-163L")  # +1000 power for each other Forward you control


def card(tag, power=5000, element="Ice", cost=1):
    return replace(
        CARDS.get("1-014C"),
        code=f"T-{tag}",
        name=tag,
        elements=(element,),
        cost=cost,
        power=power,
        text="",
    )


def on_field(card_or_tag, **kwargs):
    if isinstance(card_or_tag, str):
        card_or_tag = card(card_or_tag, **kwargs)
    return Permanent(card_or_tag, entered_turn=0)


def backup(element, tag):
    return Permanent(
        replace(FILLER, code=f"B-{tag}", name=tag, elements=(element,)),
        entered_turn=0,
    )


def make_game():
    get_registry().reload()
    game = Game(
        [[FILLER] * 30, [FILLER] * 30], seed=3, rules=GameRules(starting_hand=0)
    )
    game.optional_selector = lambda *_args: True
    return game


def pay(game, action, player_index=None):
    """Pay with Backups, keeping the hand (a discard would also pay CP)."""
    options = game.payment_options_for_action(action, player_index=player_index)
    options = [option for option in options if not option.discards] or options
    assert options, f"no payment for {action!r}"
    return replace(action, payment=options[0])


def settle(game, limit=20):
    """Both players pass until the stack is empty."""
    for _ in range(limit):
        if not game.state.stack:
            return
        game.apply(Pass(), player_index=game.decision_player)
    raise AssertionError("stack never emptied")


def log_lines(game, suffix):
    return [line.split("] ", 1)[1] for line in game.state.log if line.endswith(suffix)]


def resolved_labels(game):
    """Stack objects in the order they resolved (EX Bursts are not on it)."""
    return [
        line.removesuffix(" resolves")
        for line in log_lines(game, " resolves")
        if not line.endswith("EX Burst resolves")
    ]


def stack_labels(game):
    return [item.label for item in game.state.stack]


@pytest.fixture
def watch(monkeypatch):
    """Register a Python auto-ability on a card code; logs who resolved it."""
    resolved: list[str] = []

    def register(code, event=CardEnteredField, target_forwards=False):
        def effect(_game, _controller, source, _target):
            resolved.append(source.card.name)

        monkeypatch.setitem(
            abilities.TRIGGERED_ABILITIES,
            code,
            AbilityDefinition(
                id=f"{code}:watch",
                card_code=code,
                trigger=event,
                trigger_source_only=False,
                target_forwards=target_forwards,
                effect=effect,
            ),
        )

    register.resolved = resolved
    return register


def cr_example(watch, order=None):
    """CR 11.8.7: turn player T controls A and B, non-turn player N controls C.

    All three trigger when T's Forward enters the field.
    """
    game = make_game()
    me, them = game.state.players
    for tag in ("A", "B", "C"):
        watch(f"T-{tag}")
    me.forwards = [on_field("A"), on_field("B")]
    them.forwards = [on_field("C")]
    me.hand = [card("New", element="Earth")]
    me.backups = [backup("Earth", "E")]
    calls = []

    def selector(_game, controller, triggers):
        names = [item.source.card.name for item in triggers]
        calls.append((controller, names))
        return None if order is None else [names.index(name) for name in order]

    game.trigger_order_selector = selector
    return game, calls


@pytest.mark.parametrize(
    ("order", "expected"),
    [
        (("A", "B"), ["C", "B", "A"]),  # the CR's own example
        (("B", "A"), ["C", "A", "B"]),
        (None, ["C", "B", "A"]),  # no choice: the order they triggered in
    ],
)
def test_cr_11_8_7_turn_player_places_first_in_chosen_order(watch, order, expected):
    game, calls = cr_example(watch, order)

    game.apply(pay(game, PlayCard(0)))  # a Character: never on the stack (11.4.1)

    # Only the turn player has two triggers to order; N's single one is
    # placed without asking.
    assert calls == [(0, ["A", "B"])]
    placed = [label.split()[1] for label in log_lines(game, " is put on the stack")]
    assert placed == [*(order or ("A", "B")), "C"]
    settle(game)
    assert watch.resolved == expected


def test_cr_11_8_7_non_turn_player_response_resolves_first(watch):
    game, _calls = cr_example(watch, ("A", "B"))
    me, them = game.state.players
    them.hand = [GOLEM]
    them.backups = [backup("Earth", "E2")]

    game.apply(pay(game, PlayCard(0)))
    # The turn player has nothing to add and forfeits; the non-turn player
    # now holds priority with A, B, C on the stack (11.1.6).
    assert stack_labels(game) == [
        "T-A A auto-ability",
        "T-B B auto-ability",
        "T-C C auto-ability",
    ]
    assert game.decision_player == 1 and game.priority_player == 1
    assert watch.resolved == []

    # N responds with S (Golem) on top of the stack. Nobody has anything
    # else, so the players forfeit in turn and the stack resolves top first.
    game.apply(pay(game, PlayCard(0), player_index=1), player_index=1)
    settle(game)
    assert resolved_labels(game) == [
        "1-106C Golem (Summon)",
        "T-C C auto-ability",
        "T-B B auto-ability",
        "T-A A auto-ability",
    ]
    assert watch.resolved == ["C", "B", "A"]


def test_each_resolution_gives_the_turn_player_priority(watch):
    game, _calls = cr_example(watch, ("A", "B"))
    me, them = game.state.players
    me.hand.append(GOLEM)
    me.backups.append(backup("Earth", "E3"))
    them.hand = [GOLEM]
    them.backups = [backup("Earth", "E2")]

    game.apply(pay(game, PlayCard(0)))
    # The turn player holds a Summon, so they get priority first (11.1.2).
    assert game.priority_player == 0 and len(game.state.stack) == 3
    game.apply(Pass())  # T forfeits -> N (11.1.6)
    assert game.priority_player == 1
    game.apply(Pass(), player_index=1)  # both forfeited: C resolves (11.1.7)
    assert watch.resolved == ["C"]
    # After a resolution the turn player gains priority (11.1.5) and may add
    # to the stack before anything else resolves.
    assert game.priority_player == 0
    game.apply(pay(game, PlayCard(0)))  # T's Golem on top of A, B
    assert stack_labels(game)[-1] == "1-106C Golem (Summon)"
    assert watch.resolved == ["C"]


def test_triggers_from_several_events_group_by_controller(watch):
    """Two Forwards break in one rule process: T places both, then N both."""
    game = make_game()
    me, them = game.state.players
    watch("T-WT", event=CardLeftField)
    watch("T-WN", event=CardLeftField)
    doomed_mine, doomed_theirs = on_field("DT", power=2000), on_field("DN", power=2000)
    me.forwards = [on_field("WT"), doomed_mine]
    them.forwards = [on_field("WN"), doomed_theirs]
    me.hand = [replace(FILLER, code="B-New", name="New")]
    me.backups = [backup("Earth", "E")]
    calls = []

    def selector(_game, controller, triggers):
        calls.append((controller, [item.source.card.name for item in triggers]))
        return None

    game.trigger_order_selector = selector
    doomed_mine.damage = doomed_theirs.damage = 5000

    # Any action ends with rule processes before priority (11.1.3): both
    # damaged Forwards break together.
    game.apply(pay(game, PlayCard(0)))

    assert doomed_mine not in me.forwards and doomed_theirs not in them.forwards
    # Each break triggered both watchers (event 1: WT, WN; event 2: WT, WN),
    # but placement groups by controller only.
    assert calls == [(0, ["WT", "WT"]), (1, ["WN", "WN"])]
    settle(game)
    assert watch.resolved == ["WN", "WN", "WT", "WT"]


def test_invalid_trigger_order_is_rejected(watch):
    game, _calls = cr_example(watch)
    game.trigger_order_selector = lambda *_args: [0, 0]
    with pytest.raises(ValueError, match="each of the 2"):
        game.apply(pay(game, PlayCard(0)))


def test_auto_ability_with_no_legal_target_is_removed_without_response():
    game = make_game()
    me, them = game.state.players
    me.hand = [CAIT_SITH]  # choose 1 Forward opponent controls: there is none
    me.backups = [backup("Lightning", "L")]
    them.hand = [GOLEM]  # N could respond if the trigger reached the stack
    them.backups = [backup("Earth", "E")]
    them.forwards = []

    game.apply(pay(game, PlayCard(0)))

    assert log_lines(game, "auto-ability has no legal target and is removed") == [
        "1-132C Cait Sith auto-ability has no legal target and is removed"
    ]
    assert game.state.stack == []
    assert not log_lines(game, " is put on the stack")
    # Nothing to respond to: the turn player keeps priority in Main Phase 1.
    assert game.priority_player == 0 and game.state.phase is Phase.MAIN_1


def test_choose_up_to_with_no_legal_target_is_still_placed():
    game = make_game()
    me, them = game.state.players
    me.hand = [TERRA]  # choose UP TO 2 dull Forwards opponent controls
    me.backups = [backup("Ice", f"I{i}") for i in range(4)]
    them.forwards = [on_field("Active", power=9000)]  # active, not a target

    game.apply(pay(game, PlayCard(0)))

    assert "1-047R Terra auto-ability is put on the stack" in log_lines(
        game, " is put on the stack"
    )
    settle(game)
    assert "1-047R Terra auto-ability" in resolved_labels(game)
    assert them.forwards[0].damage == 0


def test_no_legal_target_only_counts_required_choices():
    declaration = TargetDeclaration()
    declaration.record((), unfulfilled=False)  # "up to": chose none, legally
    assert not declaration.no_legal_target
    declaration.record((), unfulfilled=True)
    assert declaration.no_legal_target
    # A choice that ran out of targets after an earlier pick still has one.
    chosen = on_field("Picked")
    declaration = TargetDeclaration()
    declaration.record((chosen,))
    declaration.record((), unfulfilled=True)
    assert not declaration.no_legal_target


def test_python_trigger_with_no_forward_to_target_is_removed(watch):
    game = make_game()
    me, them = game.state.players
    watch("T-Watcher", event=CardEnteredField, target_forwards=True)
    me.backups = [on_field("Watcher"), backup("Earth", "E")]
    me.hand = [replace(FILLER, code="B-New", name="New")]  # a Backup enters

    game.apply(pay(game, PlayCard(0)))

    assert log_lines(game, "is removed") == [
        "T-Watcher Watcher auto-ability has no legal target and is removed"
    ]
    assert watch.resolved == []


def test_trigger_target_that_leaves_is_cancelled_not_rechosen():
    game = make_game()
    me, them = game.state.players
    victim, other = on_field("Victim"), on_field("Other")
    them.forwards = [victim, other]
    them.hand = [GOLEM]  # keeps N's priority window open
    them.backups = [backup("Earth", "E")]
    me.hand = [CAIT_SITH]
    me.backups = [backup("Lightning", "L")]

    game.apply(pay(game, PlayCard(0)))
    assert game.state.stack[-1].targets == (victim,)  # declared when placed
    # In response the declared target leaves the field (11.8.19, 11.11.2).
    them.forwards.remove(victim)
    settle(game)
    assert not other.dull
    assert any("it is cancelled" in line for line in game.state.log)


def test_settle_places_triggers_created_while_placing_before_priority(
    watch, monkeypatch
):
    """11.1.4 / 12.3: placement repeats until no auto-ability is left."""
    game, _calls = cr_example(watch, ("A", "B"))
    me, them = game.state.players
    watch("T-Late", event=CardLeftField)  # a definition only, queued by hand
    late = on_field("Late")
    real_declare = game.declare_targets
    queued = []

    def declare(handler, controller, source, event=None, x_value=0):
        # Placing C makes a new auto-ability trigger (as a "when chosen"
        # ability would): it is placed before anyone gets priority.
        if source.card.name == "C" and not queued:
            queued.append(True)
            game.ability_resolver.stack.append(
                PendingAbility(abilities.TRIGGERED_ABILITIES["T-Late"], 1, late, event)
            )
        return real_declare(handler, controller, source, event, x_value)

    monkeypatch.setattr(game, "declare_targets", declare)
    # The turn player holds a real decision once priority is assigned, so
    # nothing is placed by an automatic pass afterwards.
    me.hand.append(GOLEM)
    me.backups.append(backup("Earth", "E3"))

    game.apply(pay(game, PlayCard(0)))

    assert game.priority_player == 0
    assert game.ability_resolver.stack == []
    assert stack_labels(game) == [
        "T-A A auto-ability",
        "T-B B auto-ability",
        "T-C C auto-ability",
        "T-Late Late auto-ability",
    ]
    settle(game)
    assert watch.resolved == ["Late", "C", "B", "A"]


def test_you_may_is_chosen_on_resolution_and_ex_burst_skips_the_stack():
    """Unblocked attack: EX Burst first, then the damage triggers (APNAP)."""
    game = make_game()
    me, them = game.state.players
    leila = on_field(LEILA)  # T: when Leila deals damage to opponent, draw 1
    cecil = on_field(CECIL)  # N: when you receive damage, choose ...; you may
    me.forwards = [leila]
    them.forwards = [cecil]
    them.deck.insert(0, IFRIT)  # the damage reveals an EX Burst Summon
    hand_before = len(me.hand)

    def target(_game, controller, _source, refs):
        theirs = [ref for ref in refs if ref.player != controller]
        return (theirs or list(refs))[0]

    game.ability_resolver.target_selector = target
    asked = []

    def optional(game_, player, source):
        asked.append((player, source.card.name, resolved_labels(game_)[-1:]))
        return True

    game.optional_selector = optional

    game.apply(Attack(0))
    assert game.state.step is Step.BLOCKER_DECLARATION
    game.apply(Pass(), player_index=1)  # no block
    settle(game)

    log = [line.split("] ", 1)[1] for line in game.state.log]
    burst = log.index("1-004C EX Burst resolves")
    placed = [i for i, line in enumerate(log) if line.endswith("is put on the stack")]
    # The EX Burst resolved inside the damage, before anything was placed,
    # and never went on the stack (11.10.2).
    assert placed and burst < placed[0]
    assert not any("Ifrit" in line and "on the stack" in line for line in log)
    # Then T's trigger is placed first, N's last, so N's resolves first.
    assert log_lines(game, " is put on the stack") == [
        "1-179H Leila auto-ability is put on the stack",
        "1-108H Cecil auto-ability is put on the stack",
    ]
    assert resolved_labels(game) == [
        "1-108H Cecil auto-ability",
        "1-179H Leila auto-ability",
    ]
    # "You may" was asked once, while Cecil's ability resolved (11.8.14).
    assert asked == [(1, "Cecil", ["1-108H Cecil auto-ability"])]
    # Ifrit 4000 + Cecil 5000 broke Leila; her placed trigger still drew.
    assert leila not in me.forwards
    assert len(me.hand) == hand_before + 1


def _first_strike_battle(game, blocker_power=8000):
    """T's party (a 2000 Forward, then Tidus) is blocked by a First Strike Forward."""
    me, them = game.state.players
    small = on_field("Small", power=2000, element="Water")
    tidus = on_field(TIDUS)  # 7000, +1000 while Small is on the field
    blocker = on_field("Striker", power=blocker_power)
    blocker.temporary_keywords["First Strike"] = NO_EXPIRY
    me.forwards = [small, tidus]
    them.forwards = [blocker]
    game.state.phase = Phase.ATTACK
    game.state.attacker = small
    game.state.party = [small, tidus]
    game.state.blocker = blocker
    return small, tidus, blocker


def test_first_strike_breaks_before_normal_damage():
    """15.2.3.3: rule processes run between First Strike and normal damage."""
    game = make_game()
    small, tidus, blocker = _first_strike_battle(game)
    assert game.power_of(tidus) == 8000

    game._resolve_combat()

    # The blocker's First Strike damage broke Small at the checkpoint, so
    # Tidus lost his +1000 before the party dealt normal damage: 7000 < 8000.
    assert small not in game.state.players[0].forwards
    assert blocker.damage == 7000
    assert blocker in game.state.players[1].forwards


def test_first_strike_triggers_wait_for_normal_damage(watch):
    """15.2.3.3: abilities triggered by First Strike damage wait."""
    game = make_game()
    small, tidus, blocker = _first_strike_battle(game, blocker_power=9000)
    seen = []

    def effect(game_, _controller, _source, _target):
        seen.append(blocker.damage)

    abilities.TRIGGERED_ABILITIES["T-Small"] = AbilityDefinition(
        id="T-Small:left",
        card_code="T-Small",
        trigger=CardLeftField,
        effect=effect,
    )
    try:
        game._resolve_combat()  # a direct engine call: no priority
    finally:
        del abilities.TRIGGERED_ABILITIES["T-Small"]
    # Small broke from First Strike damage; its trigger resolved only after
    # Tidus had dealt normal damage.
    assert seen == [7000]


def test_unbreakable_forward_still_deals_normal_damage():
    """A Forward still on the field after First Strike damage deals damage."""
    game = make_game()
    small, tidus, blocker = _first_strike_battle(game)
    small.cannot_break_turn = game.state.turn
    game.state.party = [small]
    game.state.players[0].forwards = [small]

    game._resolve_combat()

    assert small.damage == 8000 and small in game.state.players[0].forwards
    assert blocker.damage == 2000


def test_priority_player_outside_a_window_is_none():
    game = make_game()
    assert game.priority_player == 0
    game.state.step = Step.BLOCKER_DECLARATION
    game.state.phase = Phase.ATTACK
    assert game.priority_player is None


def test_llm_choices_order_triggers_one_pick_at_a_time():
    from crystalvision.simulation.llm.choices import _Choices

    game = make_game()
    me, _them = game.state.players
    sources = [on_field(tag) for tag in ("A", "B", "C")]
    me.forwards = list(sources)
    triggers = tuple(
        PendingAbility(
            AbilityDefinition(id=s.card.code, card_code=s.card.code), 0, s, None
        )
        for s in sources
    )

    class Agent:
        stats = Counter()

        def __init__(self):
            self.headers = []

        def ask_choice(self, _game, _seat, header, options, _source):
            self.headers.append((header, options))
            return len(options) - 1  # always the last listed

    agent = Agent()
    choices = _Choices(game, [agent, None])
    choices.install()

    assert game.trigger_order_selector(game, 0, triggers) == [2, 1, 0]
    assert len(agent.headers) == 2  # the last one needs no question
    assert "resolves last" in agent.headers[0][0]
    assert "T-A A" in agent.headers[0][1][0]
    # A seat without an LLM keeps the previous selector (none: keep order).
    assert game.trigger_order_selector(game, 1, triggers) is None


def test_ui_trigger_order_asks_the_human_one_card_at_a_time():
    from crystalvision.simulation.engine.ui import PygameUI

    sources = [on_field(tag) for tag in ("A", "B", "C")]
    triggers = tuple(
        PendingAbility(
            AbilityDefinition(id=s.card.code, card_code=s.card.code), 0, s, None
        )
        for s in sources
    )
    picks = iter(["B", "C"])

    class Stub:
        def _choose_card(self, choices, _source, _requirement, **options):
            assert "resolves last" in options["instruction"]
            wanted = next(picks)
            return next(card for card in choices if card.name == wanted)

    assert PygameUI._choose_trigger_order(Stub(), triggers) == [1, 2, 0]
