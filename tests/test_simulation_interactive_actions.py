"""Interactive responses at every supported step + grouped action panel."""

from dataclasses import replace

import pytest

from crystalvision.simulation.engine.abilities import (
    ActivateAbility,
    PermanentRef,
    has_keyword,
    resolve_activation,
)
from crystalvision.simulation.engine.actions import (
    Attack,
    Block,
    EndTurn,
    PartyAttack,
    Pass,
    Payment,
    PlayCard,
)
from crystalvision.simulation.engine.agents import RandomAgent
from crystalvision.simulation.engine.cards import load_card_database
from crystalvision.simulation.engine.rules import Game, GameRules, IllegalAction
from crystalvision.simulation.engine.state import Permanent, Phase, Step

CARDS = load_card_database()


def card(code):
    return CARDS.get(code)


def perm(code):
    return Permanent(card(code), entered_turn=0)


def _game():
    filler = card("1-105C")  # Evoker: vanilla Earth Backup
    return Game(
        [[filler] * 30, [filler] * 30], seed=2, rules=GameRules(starting_hand=0)
    )


def _activations(game, code=None, player=None):
    return [
        action
        for action in game.legal_actions()
        if isinstance(action, ActivateAbility)
        and (code is None or action.ability_id.startswith(f"{code}:"))
        and (player is None or action.source.player == player)
    ]


def _pay(game, action, keep=()):
    """First legal payment that does not discard the hand indices in ``keep``."""
    options = [
        option
        for option in game.payment_options_for_action(action)
        if not set(option.discards) & set(keep)
    ]
    assert options, f"no payment for {action!r}"
    return replace(action, payment=options[0])


def _no_duplicates(actions):
    assert len(actions) == len(set(actions))


def _pass_until(game, done, limit=30):
    """Forfeit priority/decisions for whoever decides until ``done(game)``."""
    for _ in range(limit):
        if done(game):
            return
        game.apply(Pass(), player_index=game.decision_player)
    raise AssertionError("condition never reached")


def _target_other_side(game):
    """Each controller's choices land on the opponent's first Forward."""
    game.ability_resolver.target_selector = lambda _g, controller, _s, refs: next(
        (ref for ref in refs if ref.player != controller), refs[0] if refs else None
    )


def _resolved(game, label):
    return [
        i
        for i, line in enumerate(game.state.log)
        if label in line and "resolves" in line
    ]


# ----------------------------------------------------------------------
# Engine: priority, the stack and every verified window (CR v3.0/v3.3)
# ----------------------------------------------------------------------
def test_non_turn_player_gets_priority_at_end_of_main_and_attack_preparation():
    """CR 9.3.1.2 + 11.1.6 and 10.1.1.2: the opponent may respond first."""
    game = _game()
    game.state.players[0].forwards = [perm("1-014C")]  # Samurai, Brave
    game.state.players[1].backups = [perm("1-010C")]  # Black Mage
    game.state.players[1].hand = [card("1-029C")]  # Fire card -> CP

    game.apply(Attack(0))

    # Main Phase 1 is not over yet: the non-turn player holds priority.
    assert game.state.phase is Phase.MAIN_1 and game.decision_player == 1
    actions = game.legal_actions()
    _no_duplicates(actions)
    assert [a.source.player for a in _activations(game, "1-010C")] == [1]
    assert actions[-1] == Pass()
    assert not any(isinstance(a, (Attack, EndTurn, PlayCard)) for a in actions)
    with pytest.raises(IllegalAction, match="wrong player"):
        game.apply(Pass(), player_index=0)

    game.apply(Pass(), player_index=1)
    # Attack Preparation Step: turn player passed via the shortcut.
    assert game.state.phase is Phase.ATTACK and game.state.step is None
    assert game.decision_player == 1
    assert game.state.attacker is None

    game.apply(Pass(), player_index=1)
    assert game.state.step is Step.ATTACK_RESPONSE
    assert game.state.attacker is game.state.players[0].forwards[0]
    assert game.decision_player == 1  # turn player had nothing but Pass


def test_ability_goes_on_stack_and_resolves_after_both_pass():
    """CR 11.6.11 caster regains priority; 11.1.7 resolve after both pass."""
    game = _game()
    samurai = perm("1-014C")
    game.state.players[0].forwards = [samurai]
    game.state.players[1].backups = [perm("1-010C")]
    game.state.players[1].hand = [card("1-004C"), card("1-029C"), card("1-014C")]
    _target_other_side(game)
    game.apply(Attack(0))
    _pass_until(game, lambda g: g.state.step is Step.ATTACK_RESPONSE)

    game.apply(_pay(game, _activations(game, "1-010C")[0], keep=(0,)), player_index=1)

    # Costs are paid, the effect waits; the caster still holds priority
    # because Ifrit is still castable.
    assert len(game.state.stack) == 1 and game.state.stack[0].kind == "ability"
    assert samurai.damage == 0
    assert game.decision_player == 1
    assert any(isinstance(a, PlayCard) for a in game.legal_actions())

    game.apply(Pass(), player_index=1)  # turn player has only Pass -> resolves
    assert samurai.damage == 4000
    assert game.state.stack == []
    # 11.1.5: the turn player gains priority after resolution (auto-passed).
    assert game.state.step is Step.ATTACK_RESPONSE and game.decision_player == 1


def test_summon_response_chain_resolves_last_in_first_out():
    """CR 11.3.8, 11.1.6, 11.1.7: respond to a Summon; top resolves first."""
    game = _game()
    samurai = perm("1-014C")
    me = game.state.players[0]
    me.forwards = [samurai]
    me.backups = [perm("1-120C"), perm("1-105C")]  # Monk + Earth CP
    them = game.state.players[1]
    them.backups = [perm("1-010C")]
    them.hand = [card("1-004C"), card("1-029C"), card("1-014C")]
    game.ability_resolver.target_selector = lambda _g, _c, _s, refs: next(
        ref for ref in refs if ref.player == 0
    )
    game.apply(Attack(0))
    _pass_until(
        game,
        lambda g: g.state.step is Step.ATTACK_RESPONSE and g.decision_player == 1,
    )

    ifrit = next(a for a in game.legal_actions() if isinstance(a, PlayCard))
    game.apply(_pay(game, ifrit), player_index=1)
    assert [item.kind for item in game.state.stack] == ["summon"]
    assert card("1-004C") not in them.hand and card("1-004C") not in them.break_zone
    game.apply(Pass(), player_index=1)

    # The turn player responds to Ifrit with Monk.
    assert game.decision_player == 0
    monk = _activations(game, "1-120C", player=0)
    assert monk
    game.apply(_pay(game, monk[0]), player_index=0)
    assert [item.kind for item in game.state.stack] == ["summon", "ability"]
    # Monk's controller has nothing else; the opponent may still respond.
    assert game.decision_player == 1
    game.apply(Pass(), player_index=1)

    assert _resolved(game, "Monk")[0] < (_resolved(game, "Ifrit") or [10**9])[0]
    assert game.power_of(samurai) == samurai.card.power + 2000
    assert len(game.state.stack) == 1 and game.decision_player == 1
    game.apply(Pass(), player_index=1)
    assert samurai.damage == 4000
    assert card("1-004C") in them.break_zone
    assert game.state.stack == []


def test_main_phase_opponent_summon_returns_priority_to_turn_player():
    """CR 9.3.1.6, 11.1.5: a response in Main Phase hands priority back."""
    game = _game()
    me = game.state.players[0]
    red = perm("1-029C")
    me.forwards = [red]
    game.state.players[1].hand = [card("1-004C"), card("1-029C")]
    _target_other_side(game)

    game.apply(EndTurn())
    assert game.state.phase is Phase.MAIN_1 and game.decision_player == 1
    assert [type(a) for a in game.legal_actions()] == [PlayCard, Pass]
    game.apply(_pay(game, PlayCard(0)), player_index=1)

    assert red.damage == 4000
    assert game.state.phase is Phase.MAIN_1 and game.decision_player == 0
    assert EndTurn() in game.legal_actions()  # shortcut cancelled; decide again
    game.apply(EndTurn())
    assert game.state.turn_player == 1 and game.state.phase is Phase.MAIN_1


def test_turn_player_with_nonempty_stack_cannot_deploy_attack_or_end_turn():
    """CR 9.3.1.5 / 11.4.1: Characters only with an empty stack."""
    game = _game()
    me = game.state.players[0]
    me.forwards = [perm("1-014C")]
    me.backups = [perm("1-153C")]  # Alma: ordinary dull ability
    me.hand = [card("1-004C"), card("1-029C"), card("1-029C"), card("1-029C")]
    game.state.players[1].forwards = [perm("1-113C")]
    _target_other_side(game)

    game.apply(_pay(game, PlayCard(0)))
    assert [item.kind for item in game.state.stack] == ["summon"]
    actions = game.legal_actions()
    _no_duplicates(actions)
    assert game.decision_player == 0
    assert not any(
        isinstance(a, (PlayCard, Attack, PartyAttack, EndTurn)) for a in actions
    )
    assert _activations(game, "1-153C") and actions[-1] == Pass()
    game.apply(Pass())
    assert game.state.stack == [] and EndTurn() in game.legal_actions()


def test_trigger_goes_on_stack_and_can_be_answered_before_it_resolves():
    """CR 11.8.7: auto-abilities wait on the stack; 11.4.1 the cast itself is not interruptible."""
    game = _game()
    me = game.state.players[0]
    me.forwards = [perm("1-029C")]
    me.backups = [perm("1-031C"), perm("1-031C"), perm("1-031C")]  # Ice CP
    me.hand = [card("1-031C")]  # Chemist: ETB dull a Forward
    target = perm("1-014C")
    them = game.state.players[1]
    them.forwards = [target]
    them.hand = [card("1-004C"), card("1-029C")]
    _target_other_side(game)

    game.apply(_pay(game, PlayCard(0)))
    chemist = me.backups[-1]
    assert chemist.card.code == "1-031C" and len(me.backups) == 4  # on field
    assert [item.kind for item in game.state.stack] == ["trigger"]
    assert not target.dull and game.decision_player == 1

    game.apply(_pay(game, PlayCard(0)), player_index=1)  # Ifrit in response
    assert me.forwards[0].damage == 4000  # Ifrit resolved first (top)
    assert target.dull  # then the Chemist trigger
    assert game.state.stack == [] and game.decision_player == 0


def test_no_block_still_gives_block_and_damage_priority_then_declaration():
    """CR 10.1.3.6, 10.1.4.4, 10.1.4.6."""
    game = _game()
    game.state.players[0].forwards = [perm("1-014C")]
    game.state.players[1].hand = [card("1-004C"), card("1-029C")]

    game.apply(Attack(0))
    _pass_until(game, lambda g: g.state.step is Step.BLOCKER_DECLARATION)
    assert game.legal_actions() == [Pass()]
    game.apply(Pass(), player_index=1)  # no block

    assert game.state.step is Step.BLOCK_RESPONSE and game.state.blocker is None
    assert game.decision_player == 1 and game.state.players[1].damage == 0
    game.apply(Pass(), player_index=1)

    assert game.state.players[1].damage == 1
    assert game.state.step is Step.DAMAGE_RESOLUTION and game.decision_player == 1
    assert game.state.attacker is not None  # still attacking until 10.1.4.5
    game.apply(Pass(), player_index=1)

    assert game.state.step is Step.ATTACK_DECLARATION and game.decision_player == 0
    assert game.state.attacker is None
    assert game.legal_actions() == [Pass()]  # Samurai already attacked
    game.apply(Pass())
    assert game.state.phase is Phase.MAIN_2


def test_first_strike_has_no_window_between_damage_steps():
    """CR 15.2.3.3: no Summons/abilities between First Strike and normal damage."""
    game = _game()
    red = perm("1-029C")  # First Strike 5000
    game.state.players[0].forwards = [red]
    blocker = perm("1-014C")  # 6000
    game.state.players[1].forwards = [blocker]
    game.state.players[1].hand = [card("1-004C"), card("1-029C")]
    game.apply(Attack(0))
    _pass_until(game, lambda g: g.state.step is Step.BLOCKER_DECLARATION)
    game.apply(Block(0), player_index=1)
    assert game.state.step is Step.BLOCK_RESPONSE
    game.apply(Pass(), player_index=1)

    # Both damage events happened before anyone regained priority.
    assert blocker.damage == 5000
    assert red not in game.state.players[0].forwards
    assert game.state.step is Step.DAMAGE_RESOLUTION and game.decision_player == 1


def test_ex_burst_resolves_immediately_without_a_response_window():
    """CR 11.10.2: EX Burst cannot be responded to."""
    game = _game()
    samurai = perm("1-014C")
    game.state.players[0].forwards = [samurai]
    them = game.state.players[1]
    them.deck.insert(0, card("1-004C"))  # Ifrit EX Burst on top
    them.hand = [card("1-004C"), card("1-029C")]
    _target_other_side(game)
    game.apply(Attack(0))
    _pass_until(game, lambda g: g.state.step is Step.DAMAGE_RESOLUTION)

    assert samurai.damage == 4000 and game.state.stack == []


def test_declared_attack_is_rechecked_after_an_end_of_main_response():
    """10.1.2.1: a shortcut attack is declared only if still legal."""
    game = _game()
    viking = perm("1-167C")  # 1000 power
    game.state.players[0].forwards = [viking]
    game.state.players[1].backups = [perm("1-010C")]
    game.state.players[1].hand = [card("1-029C")]
    _target_other_side(game)

    game.apply(Attack(0))
    game.apply(_pay(game, _activations(game, "1-010C")[0]), player_index=1)

    assert game.state.players[0].forwards == []
    assert game.state.phase is Phase.MAIN_1 and game.decision_player == 0
    assert game.legal_actions() == [EndTurn()]


def test_attack_ends_when_a_response_removes_the_attacker():
    game = _game()
    game.state.players[0].forwards = [perm("1-167C")]  # Viking 1000
    game.state.players[1].backups = [perm("1-010C")]
    game.state.players[1].hand = [card("1-029C")]
    _target_other_side(game)

    game.apply(Attack(0))
    _pass_until(game, lambda g: g.state.step is Step.ATTACK_RESPONSE)
    game.apply(_pay(game, _activations(game, "1-010C")[0]), player_index=1)

    assert game.state.players[0].forwards == []
    assert game.state.step is Step.ATTACK_DECLARATION
    assert game.state.players[1].damage == 0


def test_attack_phase_preparation_allows_summons_but_not_characters():
    game = _game()
    player = game.state.players[0]
    player.forwards = [perm("1-014C")]
    player.hand = [card("1-004C"), card("1-029C"), card("1-014C")]
    game.state.phase = Phase.ATTACK

    actions = game.legal_actions()
    _no_duplicates(actions)
    plays = [a for a in actions if isinstance(a, PlayCard)]
    assert plays == [PlayCard(0)]
    assert Attack(0) in actions and actions[-1] == Pass()
    assert EndTurn() not in actions

    main = _game()
    main.state.players[0].hand = [card("1-004C"), card("1-029C")]
    main.state.phase = Phase.MAIN_1
    assert {a for a in main.legal_actions() if isinstance(a, PlayCard)} == {
        PlayCard(0),
        PlayCard(1),
    }


def test_blocker_declaration_offers_only_blocks_and_pass():
    game = _game()
    game.state.players[0].forwards = [perm("1-014C")]
    game.state.players[1].forwards = [perm("1-113C")]
    game.state.players[1].hand = [card("1-004C"), card("1-029C")]

    game.apply(Attack(0))
    _pass_until(game, lambda g: g.state.step is Step.BLOCKER_DECLARATION)
    assert game.decision_player == 1
    assert game.legal_actions() == [Block(0), Pass()]


def test_block_response_alternates_and_reopens_after_each_action():
    game = _game()
    game.state.players[0].forwards = [perm("1-112R")]  # Delita
    game.state.players[0].backups = [perm("1-105C")]  # Earth CP
    game.state.players[0].hand = [card("1-113C")]  # same-name Delita
    snow = perm("1-194S")
    game.state.players[1].forwards = [snow]
    game.state.players[1].backups = [perm("1-031C")]  # Ice CP
    game.state.players[1].hand = [card("1-194S")]

    game.apply(Attack(0))
    assert game.state.step is Step.BLOCKER_DECLARATION
    game.apply(Block(0), player_index=1)

    assert game.state.step is Step.BLOCK_RESPONSE
    # 10.1.3.5: Snow's "when Snow blocks" auto-ability is on the stack first.
    assert [item.kind for item in game.state.stack] == ["trigger"]
    assert game.decision_player == 0  # turn player first
    assert _activations(game, "1-112R", player=0)
    game.apply(Pass(), player_index=0)

    assert game.decision_player == 1
    vendetta = _activations(game, "1-194S", player=1)
    assert len(vendetta) == 1
    game.apply(_pay(game, vendetta[0]), player_index=1)
    # Vendetta waits on the stack; the attacker may respond to it.
    assert [item.kind for item in game.state.stack] == ["trigger", "ability"]
    assert game.decision_player == 0
    strike = _activations(game, "1-112R", player=0)
    game.apply(_pay(game, strike[0]), player_index=0)

    # Northswain's Strike (top) resolves first and breaks Snow, then
    # Vendetta resolves on a Snow no longer on the field.
    assert snow not in game.state.players[1].forwards
    assert game.state.stack == []
    assert game.state.step is Step.ATTACK_DECLARATION


def test_turn_only_ability_is_never_offered_to_the_non_turn_player():
    def setup(controller):
        game = _game()  # player 0 is the turn player
        player = game.state.players[controller]
        player.forwards = [perm("1-128R")]  # Gilgamesh Morphing Time
        player.hand = [card("1-147C"), card("1-129C")]  # Lightning CP + Gilgamesh
        return game

    defender = setup(1)
    defender.state.players[0].forwards = [perm("1-014C")]
    defender.apply(Attack(0))
    # Gilgamesh's only ability is "during your turn", so the defender never
    # receives a window and the attack reaches the block declaration.
    assert _activations(defender, "1-128R") == []
    assert defender.state.step is Step.BLOCKER_DECLARATION
    stray = ActivateAbility(
        "1-128R:lua-activated", PermanentRef(1, "forwards", 0), None
    )
    with pytest.raises(ValueError, match="during your turn"):
        resolve_activation(defender, stray)

    own_turn = setup(0)
    own_turn.state.phase = Phase.MAIN_1
    assert len(_activations(own_turn, "1-128R", player=0)) == 1


def test_printed_specials_require_same_name_discard_and_no_dull():
    for code, same_name, cp_card in (
        ("1-144R", "1-145C", "1-147C"),  # Ramza: Shout
        ("1-163L", "1-163L", "1-167C"),  # Tidus: Blitz Ace
        ("1-152L", "1-152L", "1-167C"),  # Ultimecia: Time Compression
    ):
        game = _game()
        game.state.phase = Phase.MAIN_1
        source = perm(code)
        player = game.state.players[0]
        player.forwards = [source]
        player.hand = [card(cp_card), card(cp_card)]
        assert _activations(game, code) == [], code

        player.hand.append(card(same_name))
        action = _pay(game, _activations(game, code)[0])
        assert action.payment.special_discard == 2, code
        game.apply(action)
        assert not source.dull, code
        assert card(same_name) in player.break_zone, code


def test_random_agent_pays_defender_actions_from_defender_resources():
    game = _game()
    game.state.players[0].forwards = [perm("1-014C")]
    game.state.players[0].hand = [card("1-147C")]  # attacker cards must not pay
    game.state.players[1].backups = [perm("1-010C")]
    game.state.players[1].hand = [card("1-029C")]
    game.apply(Attack(0))  # defender holds priority at the end of Main 1

    ability = _activations(game, "1-010C")[0]
    paid = RandomAgent(seed=3).choose_payment(game, ability)
    assert paid.payment.discards == (0,)
    assert game.can_pay_action(paid, paid.payment)
    game.apply(paid, player_index=1)
    assert game.state.players[0].hand == [card("1-147C")]


# ----------------------------------------------------------------------
# UI grouping
# ----------------------------------------------------------------------
@pytest.fixture
def ui_module(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pytest.importorskip("pygame")
    from crystalvision.simulation.engine import ui

    return ui


def _mixed_game():
    game = _game()
    game.state.phase = Phase.MAIN_1
    me = game.state.players[0]
    me.hand = [card("1-004C"), card("1-029C")]
    me.forwards = [perm("1-014C"), perm("1-029C")]
    me.backups = [perm("1-149H")]  # Lulu: ordinary + Special
    game.state.players[1].forwards = [perm("1-113C")]
    return game


def test_group_actions_covers_every_action_once_in_display_order(ui_module):
    game = _mixed_game()
    lulu = PermanentRef(0, "backups", 0)
    actions = [
        EndTurn(),
        ActivateAbility("1-149H:lua-activated2", lulu, None),
        Block(0),
        "custom",
        Attack(1),
        PartyAttack((0, 1)),
        ActivateAbility("1-149H:lua-activated", lulu, None),
        PlayCard(1),
        Pass(),
        PlayCard(0),
    ]

    groups = ui_module.group_actions(game, actions)

    assert [name for name, _rows in groups] == [
        "Play from hand",
        "Activate ability",
        "Use special",
        "Attack",
        "Block",
        "Pass",
        "Other",
    ]
    assert "EX Burst" not in dict(groups)  # empty groups are hidden
    by_name = {name: [index for index, _a in rows] for name, rows in groups}
    assert by_name["Play from hand"] == [7, 9]  # legal order kept
    assert by_name["Activate ability"] == [6]
    assert by_name["Use special"] == [1]
    assert by_name["Attack"] == [4, 5]
    assert by_name["Pass"] == [0, 8]
    indices = [index for _name, rows in groups for index, _a in rows]
    assert sorted(indices) == list(range(len(actions)))
    ordered = ui_module.ordered_actions(game, actions)
    assert sorted(map(repr, ordered)) == sorted(map(repr, actions))
    assert ui_module.ACTION_GROUPS == (
        "Play from hand",
        "Activate ability",
        "Use special",
        "Attack",
        "Block",
        "EX Burst",
        "Pass",
        "Other",
    )


def test_real_legal_actions_are_grouped_without_loss(ui_module):
    game = _mixed_game()
    game.state.players[0].hand.append(card("1-149H"))  # same-name for Thundaga
    game.state.players[0].hand.append(card("1-147C"))  # Lightning CP
    actions = game.legal_actions()
    _no_duplicates(actions)
    groups = dict(ui_module.group_actions(game, actions))

    assert {
        "Play from hand",
        "Activate ability",
        "Use special",
        "Attack",
        "Pass",
    } <= set(groups)
    specials = [a for _i, a in groups["Use special"]]
    ordinary = [a for _i, a in groups["Activate ability"]]
    assert {a.ability_id for a in specials} == {"1-149H:lua-activated2"}
    assert {a.ability_id for a in ordinary} == {"1-149H:lua-activated"}
    assert [a for _i, a in groups["Pass"]] == [EndTurn()]
    assert len(ui_module.ordered_actions(game, actions)) == len(actions)


def test_ability_labels_name_card_ability_cost_and_effect(ui_module):
    game = _mixed_game()
    lulu = PermanentRef(0, "backups", 0)
    special = ui_module.action_label(
        game, ActivateAbility("1-149H:lua-activated2", lulu, None)
    )
    ordinary = ui_module.action_label(
        game, ActivateAbility("1-149H:lua-activated", lulu, None)
    )

    assert special.startswith("Special Thundaga (1-149H Lulu)")
    assert "[Special][Lightning][Dull]" in special
    assert "10000 damage" in special
    assert ordinary.startswith("Activate 1-149H Lulu [Dull], put 1 Backup")
    assert "5000 damage" in ordinary
    assert ui_module.action_label(game, PlayCard(0)).startswith(
        "Play 1-004C Ifrit [Summon]"
    )
    assert ui_module.action_label(game, Pass()) == "Pass"


def test_defender_response_panel_groups_and_titles(ui_module):
    game = _game()
    game.state.players[0].forwards = [perm("1-014C")]
    defender = game.state.players[1]
    defender.forwards = [perm("1-094R")]  # Vincent: Berserk Dance (Special)
    defender.backups = [perm("1-010C")]  # Black Mage (ordinary)
    defender.hand = [card("1-004C"), card("1-029C"), card("PR-002")]
    game.apply(Attack(0))
    _pass_until(game, lambda g: g.state.step is Step.ATTACK_RESPONSE)

    assert game.decision_player == 1
    actions = game.legal_actions()
    groups = dict(ui_module.group_actions(game, actions))
    assert list(groups) == ["Play from hand", "Activate ability", "Use special", "Pass"]
    assert all(a.source.player == 1 for _i, a in groups["Use special"])
    assert ui_module.window_title(game).startswith(
        "Attack response - opponent attacks with 1-014C Samurai"
    )
    assert "other player may still respond" in ui_module.group_header(
        game, "Pass", groups["Pass"]
    )

    game.apply(Pass(), player_index=1)
    assert game.state.step is Step.BLOCKER_DECLARATION
    assert ui_module.window_title(game).startswith("Declare blocker")
    assert ui_module.pass_hint(game) == "do not block"


def test_action_panel_draws_group_headers_and_aligned_rows(ui_module, monkeypatch):
    game = _mixed_game()
    instance = ui_module.PygameUI(
        game, choice_agent=None, ai_delay_ms=0, end_delay_ms=0
    )
    try:
        blits = []
        monkeypatch.setattr(
            instance.renderer.inner,
            "blit_text",
            lambda text, x, y, **_kw: blits.append((str(text), y)),
        )
        actions = ui_module.ordered_actions(game, [EndTurn(), Attack(0), PlayCard(0)])
        assert actions == [PlayCard(0), Attack(0), EndTurn()]
        instance._draw_action_panel(actions)

        headers = instance.group_headers
        assert headers == ["Play from hand (1)", "Attack (1)", "Pass - end turn"]
        assert all(rect is not None for rect in instance.row_rects)
        tops = [rect.y for rect in instance.row_rects]
        assert tops == sorted(tops)
        header_y = {text: y for text, y in blits if text in headers}
        assert header_y["Play from hand (1)"] < tops[0] < header_y["Attack (1)"]
        assert header_y["Attack (1)"] < tops[1] < header_y["Pass - end turn"] < tops[2]

        long_label = "Special " + "Thundaga " * 40
        fitted = instance._fit_text(long_label, 400, 18)
        assert fitted.endswith("...") and len(fitted) < len(long_label)
        assert instance._fit_text("Pass", 400, 18) == "Pass"

        pygame = instance.renderer.pygame
        _quit, choice = instance._process_event(
            pygame.event.Event(
                pygame.MOUSEBUTTONDOWN, button=1, pos=instance.row_rects[1].center
            ),
            actions,
        )
        assert choice == Attack(0)
    finally:
        instance.renderer.pygame.quit()


def test_human_choice_navigates_grouped_order(ui_module, monkeypatch):
    game = _mixed_game()
    instance = ui_module.PygameUI(
        game, choice_agent=None, ai_delay_ms=0, end_delay_ms=0
    )
    try:
        pygame = instance.renderer.pygame
        monkeypatch.setattr(instance, "_draw", lambda *_a, **_k: None)
        events = [
            pygame.event.Event(pygame.KEYDOWN, key=pygame.K_DOWN),
            pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN),
        ]
        monkeypatch.setattr(pygame.event, "wait", lambda: events.pop(0))
        instance.selected = 0
        # Legal order puts EndTurn first, the panel shows Attack first.
        assert instance._choose([EndTurn(), Block(0), Attack(0)]) == Block(0)
    finally:
        instance.renderer.pygame.quit()


def test_ex_burst_dialog_uses_ex_burst_and_pass_groups(ui_module, monkeypatch):
    game = _game()
    instance = ui_module.PygameUI(
        game, choice_agent=None, ai_delay_ms=0, end_delay_ms=0
    )
    try:
        blits = []
        monkeypatch.setattr(
            instance.renderer.inner,
            "blit_text",
            lambda text, x, y, **_kw: blits.append((str(text), y)),
        )
        monkeypatch.setattr(
            instance.renderer.inner, "render_fftcg_markup", lambda *_a, **_k: 20
        )
        rows = instance._draw_ex_burst_dialogue(card("1-004C"), 0)

        assert ui_module.EX_BURST_OPTIONS == (
            ("EX Burst", "Trigger EX Burst"),
            ("Pass", "Choose not to trigger"),
        )
        texts = [text for text, _y in blits]
        order = [
            texts.index("EX Burst"),
            texts.index("Trigger EX Burst"),
            texts.index("Pass"),
            texts.index("Choose not to trigger"),
        ]
        assert order == sorted(order)
        assert len(rows) == 2 and rows[0].y < rows[1].y
    finally:
        instance.renderer.pygame.quit()


def test_payment_label_and_detail_use_decision_player_hand(ui_module):
    game = _game()
    game.state.players[0].forwards = [perm("1-014C")]
    game.state.players[0].hand = [card("1-147C")]
    game.state.players[1].hand = [card("1-004C"), card("1-029C")]
    game.apply(Attack(0))
    # Explicit reveal_all=True (hotseat): seat 1 decides while human_player is 0,
    # so the default no-reveal UI would rightly hide seat 1's hand detail.
    instance = ui_module.PygameUI(
        game, choice_agent=None, ai_delay_ms=0, end_delay_ms=0, reveal_all=True
    )
    try:
        assert game.decision_player == 1
        assert ui_module.action_label(game, PlayCard(0)).startswith("Play 1-004C Ifrit")
        instance.selected = 0
        header, _text = instance._selected_detail([PlayCard(0, Payment())])
        assert header.startswith("1-004C Ifrit")
    finally:
        instance.renderer.pygame.quit()


def test_forward_render_shows_numeric_power_without_power_label(ui_module, monkeypatch):
    game = _game()
    me = game.state.players[0]
    samurai = perm("1-014C")  # printed 6000
    vincent = perm("1-094R")
    vincent.power_bonus = 2000  # temporary "until end of turn" bonus
    vincent.damage = 3000
    ramza = perm("1-144R")  # +1000 per Backup you control (continuous)
    me.forwards = [samurai, vincent, ramza]
    me.backups = [perm("1-149H"), perm("1-105C")]
    instance = ui_module.PygameUI(
        game, choice_agent=None, ai_delay_ms=0, end_delay_ms=0
    )
    try:
        texts = []
        inner = instance.renderer.inner
        original = inner.blit_text
        monkeypatch.setattr(
            inner,
            "blit_text",
            lambda text, *a, **k: texts.append(str(text)) or original(text, *a, **k),
        )
        monkeypatch.setattr(instance, "_draw_log", lambda: None)
        instance._draw()

        assert not any("POWER" in text for text in texts)
        assert f"{card('1-014C').power:,}" in texts  # printed only
        assert f"{card('1-094R').power + 2000:,}" in texts  # printed + bonus
        ramza_power = card("1-144R").power + 2000  # two Backups
        assert game.power_of(ramza) == ramza_power
        assert f"{ramza_power:,}" in texts  # continuous field grant shown
        assert f"{ramza.power:,}" not in texts  # not the stored value
        assert "DMG 3,000" in texts and "CP 1" in texts
        assert vincent.power == card("1-094R").power + 2000  # data intact
    finally:
        instance.renderer.pygame.quit()


def test_titles_and_pass_hints_track_priority_step_and_stack(ui_module):
    game = _game()
    game.state.players[0].forwards = [perm("1-014C")]
    # Two Ifrits + Fire cards keep the responder able to act in every window.
    game.state.players[1].hand = [
        card("1-004C"),
        card("1-029C"),
        card("1-004C"),
        card("1-029C"),
    ]
    _target_other_side(game)

    game.state.players[0].hand = []
    assert ui_module.window_title(game) == "Main Phase 1 - your turn"
    assert ui_module.pass_hint(game) == "end turn"
    game.apply(Attack(0))
    assert ui_module.window_title(game) == (
        "Main Phase 1 - opponent's turn, you have priority"
    )
    assert "other player may still respond" in ui_module.pass_hint(game)
    game.apply(Pass(), player_index=1)
    assert ui_module.window_title(game).startswith("Attack Phase (preparation)")
    game.apply(Pass(), player_index=1)
    assert ui_module.window_title(game).startswith("Attack response - opponent")

    game.apply(_pay(game, PlayCard(0), keep=(2,)), player_index=1)
    # The caster regains priority with a second castable Ifrit (11.3.8).
    assert ui_module.stack_text(game).startswith("Stack (1), top first: 1-004C Ifrit")
    assert "stack resolves" in ui_module.pass_hint(game)
    game.apply(Pass(), player_index=1)
    assert ui_module.stack_text(game) == ""

    _pass_until(game, lambda g: g.state.step is Step.BLOCK_RESPONSE)
    assert ui_module.window_title(game).startswith("Block response - no block declared")
    _pass_until(game, lambda g: g.state.step is Step.DAMAGE_RESOLUTION)
    assert ui_module.window_title(game).startswith(
        "Damage step - after opponent's attack"
    )
    _pass_until(game, lambda g: g.state.step is Step.ATTACK_DECLARATION)
    assert ui_module.window_title(game).startswith("Attack declaration")
    assert ui_module.pass_hint(game) == "declare no attack and end the Attack Phase"


def test_panel_draws_stack_line_above_groups(ui_module, monkeypatch):
    game = _game()
    me = game.state.players[0]
    me.forwards = [perm("1-014C")]
    me.backups = [perm("1-153C")]
    me.hand = [card("1-004C"), card("1-029C")]
    game.state.players[1].forwards = [perm("1-113C")]
    _target_other_side(game)
    game.apply(_pay(game, PlayCard(0)))
    assert game.state.stack  # Alma keeps the caster's priority open

    instance = ui_module.PygameUI(
        game, choice_agent=None, ai_delay_ms=0, end_delay_ms=0
    )
    try:
        blits = []
        monkeypatch.setattr(
            instance.renderer.inner,
            "blit_text",
            lambda text, x, y, **_kw: blits.append((str(text), y)),
        )
        actions = ui_module.ordered_actions(game, game.legal_actions())
        instance._draw_action_panel(actions)
        stack_rows = [(t, y) for t, y in blits if t.startswith("Stack (1)")]
        assert stack_rows
        first_header = instance.group_headers[0]
        header_y = next(y for t, y in blits if t == first_header)
        assert stack_rows[0][1] < header_y
        assert instance.group_headers[-1] == (
            "Pass - pass priority; the top of the stack resolves if both pass"
        )
        texts = [t for t, _y in blits]
        board = []
        monkeypatch.setattr(
            instance.renderer.inner,
            "blit_text",
            lambda text, *a, **k: board.append(str(text)),
        )
        instance.renderer.inner.render_game(game.state, game.power_of)
        assert any("priority: Player 1" in t and "stack 1" in t for t in board)
        assert texts
    finally:
        instance.renderer.pygame.quit()


def test_payment_picker_pays_from_non_turn_responders_resources(ui_module):
    game = _game()
    game.state.players[0].forwards = [perm("1-029C")]
    game.state.players[0].hand = [card("1-014C")]  # turn player's Fire card
    responder = game.state.players[1]
    responder.hand = [card("1-004C"), card("1-029C")]
    responder.backups = [perm("1-003C")]  # Fire Backup (Red Mage)
    game.apply(EndTurn())
    assert game.decision_player == 1

    instance = ui_module.PygameUI(
        game, human_player=1, choice_agent=None, ai_delay_ms=0, end_delay_ms=0
    )
    try:
        pygame = instance.renderer.pygame
        pygame.event.clear()
        for key in (pygame.K_SPACE, pygame.K_RETURN, pygame.K_SPACE, pygame.K_RETURN):
            pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=key))
        payment = instance._payment_picker(PlayCard(0))

        assert payment is not None
        assert payment.backups == (0,) and payment.spent_cp == ("Fire",)
        assert game.can_pay_action(PlayCard(0), payment)
        assert ui_module.action_label(game, PlayCard(0)).startswith("Play 1-004C Ifrit")
        instance.selected = 0
        header, _ = instance._selected_detail([PlayCard(0, payment)])
        assert header.startswith("1-004C Ifrit")
        # Ifrit's target is chosen by the human non-turn player at resolution.
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN))
        game.apply(PlayCard(0, payment), player_index=1)
        assert game.state.players[0].forwards[0].damage == 4000
        assert responder.backups[0].dull
        assert card("1-014C") in game.state.players[0].hand
    finally:
        instance.renderer.pygame.quit()


def test_removed_blocker_keeps_the_attack_blocked_with_no_player_damage():
    """CR v3.3 10.1.3.2-.3, 10.1.4.1-.2; FAQ [6-088L] Estinien."""
    game = _game()
    samurai = perm("1-014C")
    game.state.players[0].forwards = [samurai]
    game.state.players[0].backups = [perm("1-010C")]  # Black Mage
    game.state.players[0].hand = [card("1-029C")]
    blocker = perm("1-167C")  # Viking 1000
    game.state.players[1].forwards = [blocker]
    _target_other_side(game)
    game.apply(Attack(0))
    _pass_until(game, lambda g: g.state.step is Step.BLOCKER_DECLARATION)
    game.apply(Block(0), player_index=1)
    assert game.state.step is Step.BLOCK_RESPONSE and game.decision_player == 0

    game.apply(_pay(game, _activations(game, "1-010C")[0]), player_index=0)

    assert blocker not in game.state.players[1].forwards
    assert game.state.players[1].damage == 0  # no "unblocked" point
    assert samurai.damage == 0  # no battle damage either
    assert game.state.step is Step.ATTACK_DECLARATION


def _snow_blocks(attacker_code, *, block=True, extra_hand=()):
    """Player 0 attacks with ``attacker_code``; Snow (player 1) may block."""
    game = _game()
    attacker = perm(attacker_code)
    game.state.players[0].forwards = [attacker]
    game.state.players[0].backups = [perm("1-209S"), perm("1-121C")]  # Maqui
    snow = perm("1-194S")
    game.state.players[1].forwards = [snow]
    game.state.players[1].backups = [perm("1-031C")]  # Ice CP
    game.state.players[1].hand = [card("1-194S"), *map(card, extra_hand)]
    game.apply(Attack(0))
    _pass_until(game, lambda g: g.state.step is Step.BLOCKER_DECLARATION)
    game.apply(Block(0) if block else Pass(), player_index=1)
    _pass_until(
        game,
        lambda g: g.state.step in (Step.DAMAGE_RESOLUTION, Step.ATTACK_DECLARATION),
    )
    return game, attacker, snow


def test_damage_step_offers_while_blocking_ability_to_the_blockers_controller():
    """Owner decision + CR 10.1.4.4: Vendetta stays usable while Snow blocks."""
    game, attacker, snow = _snow_blocks("1-147C")  # Dragoon 6000 vs Snow 7000
    assert attacker not in game.state.players[0].forwards  # battle damage done
    assert game.state.step is Step.DAMAGE_RESOLUTION
    # The turn player gains priority first (10.1.4.4). Maqui needs an
    # attacking Lightning Forward and Dragoon was broken; Vendetta is not
    # the turn player's to use. Only the unconditional 1-121C ability stays.
    assert game.decision_player == 0
    legal = game.legal_actions()
    _no_duplicates(legal)
    assert legal == [*_activations(game, "1-121C", player=0), Pass()]
    game.apply(Pass(), player_index=0)
    assert game.state.step is Step.DAMAGE_RESOLUTION
    assert game.decision_player == 1
    vendetta = _activations(game, "1-194S", player=1)
    assert len(vendetta) == 1
    assert game.legal_actions() == [*vendetta, Pass()]
    game.apply(_pay(game, vendetta[0]), player_index=1)
    # Paid with the discarded same-name Snow + Ice CP. The caster keeps
    # priority (11.7.11) but has nothing else (no second Snow to discard),
    # so it auto-passes and the turn player may respond to the stack.
    assert game.state.players[1].hand == []
    assert [item.kind for item in game.state.stack] == ["ability"]
    assert game.decision_player == 0
    assert _activations(game, "1-194S") == []
    game.apply(Pass(), player_index=0)
    assert game.state.stack == []
    assert game.power_of(snow) == 9000
    assert has_keyword(snow, "First Strike", game.state.turn, game)
    _pass_until(game, lambda g: g.state.step is Step.ATTACK_DECLARATION)


def test_damage_step_keeps_attacking_abilities_and_block_response_separate():
    """Block Response and Damage Resolution both offer Vendetta, as separate steps."""
    game, attacker, snow = _snow_blocks("1-014C", extra_hand=("1-194S",))
    # Samurai 6000 (Brave) vs Snow 7000: in the damage step Samurai is gone.
    assert game.state.step is Step.DAMAGE_RESOLUTION
    assert attacker not in game.state.players[0].forwards
    game.apply(Pass(), player_index=0)
    assert len(_activations(game, "1-194S", player=1)) == 1

    # A surviving Lightning attacker keeps Maqui available in the damage step.
    game = _game()
    raiden = perm("1-147C")
    raiden.power_bonus = 5000  # 11000: breaks Snow, survives 7000
    game.state.players[0].forwards = [raiden]
    game.state.players[0].backups = [perm("1-209S"), perm("1-121C")]
    game.state.players[1].forwards = [perm("1-194S")]
    game.state.players[1].backups = [perm("1-031C")]
    game.state.players[1].hand = [card("1-194S")]
    game.apply(Attack(0))
    _pass_until(game, lambda g: g.state.step is Step.BLOCKER_DECLARATION)
    game.apply(Block(0), player_index=1)
    assert game.state.step is Step.BLOCK_RESPONSE
    game.apply(Pass(), player_index=0)
    assert len(_activations(game, "1-194S", player=1)) == 1  # block response
    _pass_until(game, lambda g: g.state.step is not Step.BLOCK_RESPONSE)
    assert game.state.step is Step.DAMAGE_RESOLUTION
    assert game.state.players[1].forwards == []  # Snow broken in battle
    assert _activations(game, "1-209S", player=0)  # "while attacking"
    # Snow left the field, so its "while blocking" ability is gone even
    # though the attack still records a declared blocker; player 1 has only
    # Pass, so forfeiting ends the step.
    assert game.state.blocker is not None
    game.apply(Pass(), player_index=0)
    assert game.state.step is Step.ATTACK_DECLARATION


def test_damage_step_hides_while_blocking_ability_when_not_blocking():
    game, _attacker, snow = _snow_blocks("1-147C", block=False)
    assert game.state.players[1].damage == 1
    assert game.state.step is Step.DAMAGE_RESOLUTION
    game.apply(Pass(), player_index=0)
    # No block: Snow is not blocking, so only Pass remains for player 1 and
    # the step ends without offering Vendetta.
    assert game.state.step is Step.ATTACK_DECLARATION
    assert snow.power == 7000


def test_northswain_needs_a_blocker_still_on_the_field_in_damage_step():
    """Delita alone breaks Snow in battle: no Forward is blocking Delita."""
    game = _game()
    game.state.players[0].forwards = [perm("1-112R")]  # Delita 9000
    game.state.players[0].backups = [perm("1-105C")]
    game.state.players[0].hand = [card("1-113C")]
    game.state.players[1].forwards = [perm("1-194S")]
    game.apply(Attack(0))
    _pass_until(game, lambda g: g.state.step is Step.BLOCKER_DECLARATION)
    game.apply(Block(0), player_index=1)
    assert _activations(game, "1-112R", player=0)  # block response: legal
    _pass_until(game, lambda g: g.state.step is not Step.BLOCK_RESPONSE)
    # Snow broke; Delita has nothing to choose, so Northswain's Strike is not
    # offered and the damage step closes without a decision.
    assert game.state.players[1].forwards == []
    assert game.state.step is Step.ATTACK_DECLARATION
    assert _activations(game, "1-112R") == []


def test_party_member_uses_blocked_ability_in_damage_step_against_blocker():
    """Delita in a party (10.1.3.4) may break the surviving blocker."""
    game = _game()
    monk, delita = perm("1-119C"), perm("1-112R")  # Earth 6000 + 9000
    game.state.players[0].forwards = [monk, delita]
    game.state.players[0].backups = [perm("1-105C")]
    game.state.players[0].hand = [card("1-113C")]
    blocker = perm("1-099C")  # Black Belt 8000
    blocker.power_bonus = 8000  # 16000 survives the 15000 party
    game.state.players[1].forwards = [blocker]
    game.state.players[1].backups = [perm("1-105C")]
    game.state.players[1].hand = [card("1-113C")]
    game.apply(PartyAttack((0, 1)))
    _pass_until(game, lambda g: g.state.step is Step.BLOCKER_DECLARATION)
    game.apply(Block(0), player_index=1)
    _pass_until(game, lambda g: g.state.step is not Step.BLOCK_RESPONSE)

    assert game.state.step is Step.DAMAGE_RESOLUTION
    assert monk not in game.state.players[0].forwards  # took the 16000
    assert delita.damage == 0 and blocker.damage == 15000
    strike = _activations(game, "1-112R", player=0)
    assert len(strike) == 1
    assert game.legal_actions() == [*strike, Pass()]
    assert _activations(game, "1-112R", player=1) == []
    game.apply(_pay(game, strike[0]), player_index=0)
    # Neither player holds a response (the blocker's Delita is a Character,
    # uncastable on a non-empty stack, 9.3.1.5), so both forfeit and the
    # Special resolves; the step then ends.
    assert _resolved(game, "Northswain's Strike")
    assert blocker not in game.state.players[1].forwards
    assert game.state.step is Step.ATTACK_DECLARATION
    assert game.state.players[1].damage == 0


def test_damage_step_special_is_grouped_and_paid_by_the_blocking_player(ui_module):
    game, _attacker, _snow = _snow_blocks("1-147C")
    game.apply(Pass(), player_index=0)
    actions = game.legal_actions()
    groups = dict(ui_module.group_actions(game, actions))
    assert [type(a) for _i, a in groups[ui_module.GROUP_SPECIAL]] == [ActivateAbility]
    instance = ui_module.PygameUI(
        game, human_player=1, choice_agent=None, ai_delay_ms=0, end_delay_ms=0
    )
    try:
        assert "damage" in ui_module.window_title(game).lower()
        vendetta = groups[ui_module.GROUP_SPECIAL][0][1]
        options = game.payment_options_for_action(vendetta)
        assert options and all(o.special_discard == 0 for o in options)
        chosen = RandomAgent(seed=1).choose(game, actions)
        assert replace(chosen, payment=None) in actions
    finally:
        instance.renderer.pygame.quit()


# ----------------------------------------------------------------------
# Card detail: full printed text stays visible, action list scrolls
# ----------------------------------------------------------------------
def _crowded_game():
    """Zangan first in hand, plus enough duplicate actions to overflow."""
    game = _game()
    game.state.phase = Phase.MAIN_1
    me = game.state.players[0]
    me.hand = [card("1-188S"), card("1-189S"), card("1-004C")] * 3
    me.backups = [perm("1-149H") for _ in range(4)]
    game.state.players[1].forwards = [perm("1-113C") for _ in range(4)]
    return game


def _crowded_ui(ui_module, screen_height=700):
    game = _crowded_game()
    instance = ui_module.PygameUI(
        game,
        choice_agent=None,
        ai_delay_ms=0,
        end_delay_ms=0,
        screen_height=screen_height,
    )
    actions = ui_module.ordered_actions(game, game.legal_actions())
    # Repeat actions so the list cannot fit; duplicates are display-only.
    return game, instance, actions + actions * 3


def _record_markup(instance, monkeypatch):
    calls = []
    inner = instance.renderer.inner
    real = inner.render_fftcg_markup

    def spy(text, x, y, max_width, **kw):
        calls.append((text, x, y, max_width, inner.screen.get_clip()))
        return real(text, x, y, max_width=max_width, **kw)

    monkeypatch.setattr(inner, "render_fftcg_markup", spy)
    return calls


@pytest.mark.parametrize(
    ("code", "clauses"),
    [
        ("1-188S", ("EX BURST", "you may search for 1", "gains Haste.")),
        ("1-189S", ("Waterkick", "Dull it and deal it 6000 damage.")),
    ],
)
def test_selected_detail_keeps_every_printed_clause(ui_module, code, clauses):
    game = _crowded_game()
    instance = ui_module.PygameUI(
        game, choice_agent=None, ai_delay_ms=0, end_delay_ms=0
    )
    try:
        index = next(
            i for i, c in enumerate(game.state.players[0].hand) if c.code == code
        )
        header, text = instance._selected_detail([PlayCard(index, Payment())])
        printed = card(code).text
        assert text == printed
        for clause in clauses:
            assert clause in text
        assert code in header and card(code).card_type in header
        assert str(card(code).cost) in header
    finally:
        instance.renderer.pygame.quit()


def test_crowded_panel_pins_full_zangan_detail_inside_panel(ui_module, monkeypatch):
    game, instance, actions = _crowded_ui(ui_module)
    try:
        calls = _record_markup(instance, monkeypatch)
        instance.selected = 0
        assert instance._card_for_action(actions[0]).code == "1-188S"
        instance._draw_action_panel(actions)
        screen_h = instance.renderer.inner.screen.get_height()
        body = [c for c in calls if "gains Haste" in c[0]]
        assert body, "second printed clause was never rendered"
        _t, _x, y, _w, clip = body[-1]
        # Detail starts inside the screen and its clip is not empty.
        assert 0 < y < screen_h and clip.height > 0 and clip.bottom <= screen_h
        # Rendered markup is the complete printed text (no raw-markup strip).
        assert body[-1][0] == card("1-188S").text
        # Header carries the cost/element/type; EX Burst badge not duplicated.
        header = next(c[0] for c in calls if c[0].startswith("1-188S"))
        assert "Backup Fire cost 4" in header and "EX Burst" not in header
        # Every visible row rect lies fully above the pinned detail.
        visible = [r for r in instance.row_rects if r is not None]
        assert visible and max(r.bottom for r in visible) <= y
        assert instance.max_scroll > 0
    finally:
        instance.renderer.pygame.quit()


def test_detail_height_grows_with_markup_and_wraps(ui_module):
    game, instance, _actions = _crowded_ui(ui_module)
    try:
        one = instance._measure_markup("short", 800, 16)
        long_text = "word " * 120
        many = instance._measure_markup(long_text, 400, 16)
        broken = instance._measure_markup("a[[br]]b[[br]]c", 800, 16)
        assert many > 3 * one and broken > 2 * one
        # Raw markup must never reach the screen as text.
        assert instance._measure_markup("[[s]]X[[/]][[i]]y[[/]]", 800, 16) == one
    finally:
        instance.renderer.pygame.quit()


def test_keyboard_selection_scrolls_list_and_hides_nothing(ui_module):
    game, instance, actions = _crowded_ui(ui_module)
    pygame = instance.renderer.pygame
    try:
        instance._draw_action_panel(actions)
        assert instance.scroll == 0 and instance.row_rects[0] is not None
        last = len(actions) - 1
        assert instance.row_rects[last] is None  # scrolled out: not clickable
        for _ in range(last):
            instance._process_event(
                pygame.event.Event(pygame.KEYDOWN, key=pygame.K_DOWN), actions
            )
        assert instance.selected == last
        instance._draw_action_panel(actions)
        assert instance.scroll > 0
        assert instance.row_rects[last] is not None
        assert instance.row_rects[0] is None
        # Navigating back brings the first row back.
        for _ in range(last):
            instance._process_event(
                pygame.event.Event(pygame.KEYDOWN, key=pygame.K_UP), actions
            )
        instance._draw_action_panel(actions)
        assert instance.scroll == 0 and instance.row_rects[0] is not None
    finally:
        instance.renderer.pygame.quit()


def test_mouse_wheel_scrolls_without_changing_selection_or_acting(ui_module):
    game, instance, actions = _crowded_ui(ui_module)
    pygame = instance.renderer.pygame
    try:
        instance.selected = 0
        instance._draw_action_panel(actions)
        _quit, choice = instance._process_event(
            pygame.event.Event(pygame.MOUSEWHEEL, x=0, y=-2), actions
        )
        assert choice is None and instance.selected == 0
        instance._draw_action_panel(actions)
        assert instance.scroll > 0
        # Rows hidden above the viewport ignore clicks; visible ones act.
        assert instance.row_rects[0] is None
        visible = next(i for i, r in enumerate(instance.row_rects) if r is not None)
        _quit, choice = instance._process_event(
            pygame.event.Event(
                pygame.MOUSEBUTTONDOWN, button=1, pos=instance.row_rects[visible].center
            ),
            actions,
        )
        assert choice == actions[visible]
        _quit, choice = instance._process_event(
            pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(1, 1)), actions
        )
        assert choice is None
        # Wheel back up past the top clamps at 0.
        instance._process_event(
            pygame.event.Event(pygame.MOUSEWHEEL, x=0, y=99), actions
        )
        instance._draw_action_panel(actions)
        assert instance.scroll == 0
    finally:
        instance.renderer.pygame.quit()


@pytest.mark.parametrize("screen_height", [480, 700, 1200])
def test_small_lists_do_not_scroll_and_all_rows_clickable(ui_module, screen_height):
    game = _mixed_game()
    instance = ui_module.PygameUI(
        game,
        choice_agent=None,
        ai_delay_ms=0,
        end_delay_ms=0,
        screen_height=screen_height,
    )
    try:
        actions = ui_module.ordered_actions(game, game.legal_actions())
        instance._draw_action_panel(actions)
        if instance.max_scroll == 0:
            assert all(rect is not None for rect in instance.row_rects)
        # Whatever the size, the selected row is always on screen and clickable.
        instance.selected = len(actions) - 1
        instance._draw_action_panel(actions)
        assert instance.row_rects[instance.selected] is not None
    finally:
        instance.renderer.pygame.quit()
