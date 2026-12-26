"""Promo (PR) cards PR-001 Sephiroth, PR-002 Vincent and PR-003 Lightning.

Issue #64. Each promo is a Forward whose only printed text is one Special
Ability (``《S》``: discard a same-name card as part of the cost). The tests
run the real engine: payments are validated by the rules, activations are
offered by ``activated_actions`` / ``Game.legal_actions`` and the combat
tests drive attacks through ``Game.apply``.
"""

from dataclasses import replace

import pytest

from crystalvision.simulation.engine.abilities import (
    ActivateAbility,
    PermanentRef,
    activated_actions,
    has_keyword,
    resolve_activation,
)
from crystalvision.simulation.engine.actions import Attack, Block, Pass
from crystalvision.simulation.engine.scripting import get_registry
from crystalvision.simulation.engine.state import Permanent, Step

from .test_simulation_opus1_low import (
    CARDS,
    add_backup,
    add_forward,
    make_backup,
    make_card,
    make_game,
    select_permanent,
)

SEPHIROTH = "PR-001"
VINCENT = "PR-002"
LIGHTNING = "PR-003"
DAJH = "1-017R"  # Sazh you control cannot be chosen by your opponent's abilities
SAZH = "1-013H"  # Backup, cost 3
AURON = "1-002R"  # Your Backups cannot be broken by opponent's abilities
OTHER_SEPHIROTH = "1-186L"  # a different printing with the same Card Name
SAMURAI = "1-014C"


def ability_id(code: str) -> str:
    return f"{code}:lua-activated"


def offered(game, code, controller=None, window=None):
    return [
        action
        for action in activated_actions(game, controller, window)
        if action.ability_id == ability_id(code)
    ]


def hand_with(game, *codes, player=0):
    game.state.players[player].hand = [CARDS.get(code) for code in codes]


def fill_backups(game, element, count, player=0):
    """Fresh fake Backups that each pay one CP of ``element``."""
    for index in range(count):
        game.state.players[player].backups.append(
            make_backup(element, f"T-{element.upper()}-{player}-{index}")
        )


def payment(game, action, *, discards=False):
    """A legal Special-discard payment, paying CP with Backups unless asked."""
    options = [
        option
        for option in game.payment_options_for_action(action)
        if option.special_discard is not None and bool(option.discards) is discards
    ]
    assert options, "no legal payment that discards the Special card"
    return options[0]


def use(game, code, controller=0, window=None, *, discards=False):
    actions = offered(game, code, controller, window)
    assert actions, f"{code} is not offered"
    action = actions[0]
    resolve_activation(
        game, replace(action, payment=payment(game, action, discards=discards))
    )
    return action


def refs_of(game, permanent):
    for index, player in enumerate(game.state.players):
        for zone in ("forwards", "backups", "monsters"):
            for slot, candidate in enumerate(getattr(player, zone)):
                if candidate is permanent:
                    yield PermanentRef(index, zone, slot)


def test_every_pr_code_in_the_dataset_is_covered_here():
    """Re-triage guard: a new PR-* row in fftcg_data.csv must be reviewed."""
    codes = sorted(
        code
        for code, card in CARDS.cards.items()
        if code.startswith("PR-") and card.numbers == (code,)
    )
    assert codes == [SEPHIROTH, VINCENT, LIGHTNING]
    # Promos that exist only as one half of a dual-number pair (#68): the
    # card bears both numbers; its effects belong to the paired card's issue.
    paired = sorted(
        code
        for code, card in CARDS.cards.items()
        if code.startswith("PR-") and card.numbers != (code,)
    )
    assert paired == ["PR-051", "PR-055", "PR-108"]


@pytest.mark.parametrize(
    ("code", "name", "element", "cost", "power", "job"),
    [
        (SEPHIROTH, "Sephiroth", "Dark", 4, 8000, "War Hero"),
        (VINCENT, "Vincent", "Earth", 3, 7000, "Gunslinger"),
        (LIGHTNING, "Lightning", "Lightning", 5, 9000, "Knight"),
    ],
)
def test_printed_card_facts(code, name, element, cost, power, job):
    card = CARDS.get(code)
    assert (card.name, card.card_type, card.cost, card.power) == (
        name,
        "Forward",
        cost,
        power,
    )
    assert card.elements == (element,)
    assert card.job == job


@pytest.mark.parametrize(
    ("code", "cp_cost", "dull_source"),
    [
        (SEPHIROTH, ("any", "any"), True),  # 《S》《2》《Dull》
        (VINCENT, ("Earth", "any"), False),  # 《S》《Earth》《1》
        (LIGHTNING, ("Lightning",), False),  # 《S》《Lightning》
    ],
)
def test_special_ability_cost_shape(code, cp_cost, dull_source):
    ability = get_registry().activated(code)
    assert ability.special_discard
    assert tuple(ability.cp_cost) == cp_cost
    assert ability.dull_source is dull_source
    assert not ability.once_per_turn
    assert not ability.turn_only
    assert ability.window in (None, "")


# ---------------------------------------------------------------------------
# PR-001 Sephiroth - Hell's Gate 《S》《2》《Dull》: Choose 1 Backup. Break it.
# ---------------------------------------------------------------------------


def sephiroth_game(*, backups=2):
    game = make_game()
    sephiroth = add_forward(game, 0, SEPHIROTH)
    fill_backups(game, "Fire", backups)
    hand_with(game, SEPHIROTH)
    return game, sephiroth


def test_sephiroth_breaks_chosen_opponent_backup_and_pays_every_cost():
    game, sephiroth = sephiroth_game()
    victim = add_backup(game, 1, SAZH)
    bystander = add_backup(game, 1, "1-105C")
    select_permanent(game, victim)

    use(game, SEPHIROTH)

    me, opponent = game.state.players
    assert victim not in opponent.backups and victim.card in opponent.break_zone
    assert bystander in opponent.backups
    assert sephiroth.dull  # 《Dull》 paid
    assert all(backup.dull for backup in me.backups)  # 《2》 paid
    assert me.hand == [] and CARDS.get(SEPHIROTH) in me.break_zone  # 《S》 paid
    assert sephiroth in me.forwards  # Sephiroth itself is not affected


def test_sephiroth_may_choose_one_of_its_controllers_own_backups():
    game, _ = sephiroth_game()
    own = game.state.players[0].backups[0]
    add_backup(game, 1, SAZH)
    select_permanent(game, own)

    use(game, SEPHIROTH)

    assert own not in game.state.players[0].backups
    assert len(game.state.players[1].backups) == 1  # opponent's untouched


def test_sephiroth_breaks_a_backup_not_a_forward_or_monster():
    game, _ = sephiroth_game()
    forward = add_forward(game, 1, SAMURAI)
    backup = add_backup(game, 1, SAZH)
    refs = []
    game.ability_resolver.target_selector = lambda _g, _c, _s, r: (
        refs.extend(r) or r[-1]
    )

    use(game, SEPHIROTH)

    assert all(ref.zone == "backups" for ref in refs)
    assert forward in game.state.players[1].forwards
    assert backup not in game.state.players[1].backups


def test_sephiroth_breaks_exactly_one_backup():
    game, _ = sephiroth_game()
    add_backup(game, 1, SAZH)
    add_backup(game, 1, SAZH)
    game.ability_resolver.target_selector = lambda _g, _c, _s, r: r[-1]

    use(game, SEPHIROTH)

    assert len(game.state.players[1].backups) == 1


def test_sephiroth_special_cost_accepts_other_printing_of_same_card_name():
    game, _ = sephiroth_game()
    add_backup(game, 1, SAZH)
    hand_with(game, OTHER_SEPHIROTH)
    assert CARDS.get(OTHER_SEPHIROTH).name == "Sephiroth"

    use(game, SEPHIROTH)

    assert CARDS.get(OTHER_SEPHIROTH) in game.state.players[0].break_zone


def test_sephiroth_unavailable_without_a_same_name_card_in_hand():
    game, _ = sephiroth_game()
    add_backup(game, 1, SAZH)
    hand_with(game)
    assert offered(game, SEPHIROTH) == []
    hand_with(game, VINCENT, SAMURAI)  # different Card Names
    assert offered(game, SEPHIROTH) == []


def test_sephiroth_unavailable_with_less_than_two_cp():
    game, _ = sephiroth_game(backups=1)
    add_backup(game, 1, SAZH)
    assert offered(game, SEPHIROTH) == []


def test_sephiroth_two_cp_cannot_come_from_discarding_the_special_card():
    """The Special discard is its own cost; it is not also two CP."""
    game, _ = sephiroth_game(backups=0)
    add_backup(game, 1, SAZH)
    assert offered(game, SEPHIROTH) == []


def test_sephiroth_dull_cost_needs_an_active_source():
    game, sephiroth = sephiroth_game()
    add_backup(game, 1, SAZH)
    assert offered(game, SEPHIROTH)
    sephiroth.dull = True
    assert offered(game, SEPHIROTH) == []


def test_sephiroth_dull_cost_needs_start_of_turn_control_unless_haste():
    game, sephiroth = sephiroth_game()
    add_backup(game, 1, SAZH)
    sephiroth.entered_turn = game.state.turn  # entered this turn: summoning sick
    assert offered(game, SEPHIROTH) == []
    sephiroth.temporary_keywords["Haste"] = game.state.turn
    assert offered(game, SEPHIROTH)


def test_sephiroth_needs_a_legal_backup_to_be_activated():
    """ "Choose" abilities need a legal target (docs/abilities.md)."""
    game, _ = sephiroth_game(backups=0)
    hand_with(game, SEPHIROTH, SAMURAI)  # Samurai is discarded for the 2 CP
    add_forward(game, 1, SAMURAI)  # a Forward is not a Backup
    assert offered(game, SEPHIROTH) == []
    add_backup(game, 1, SAZH)
    assert offered(game, SEPHIROTH)


def test_sephiroth_own_payer_backups_are_legal_targets_when_opponent_has_none():
    game, _ = sephiroth_game()
    assert offered(game, SEPHIROTH)
    victim = game.state.players[0].backups[0]
    select_permanent(game, victim)
    use(game, SEPHIROTH)
    assert victim not in game.state.players[0].backups


def test_sephiroth_can_be_paid_by_discarding_a_non_dark_card_for_cp():
    game, _ = sephiroth_game(backups=0)
    add_backup(game, 1, SAZH)
    assert offered(game, SEPHIROTH) == []  # nothing but the Special card
    hand_with(game, SEPHIROTH, SAMURAI)

    use(game, SEPHIROTH, discards=True)

    me = game.state.players[0]
    assert {card.code for card in me.break_zone} == {SEPHIROTH, SAMURAI}
    assert game.state.players[1].backups == []


def test_sephiroth_cannot_choose_backup_protected_from_opponent_abilities():
    """Dajh protects the Sazh its controller owns from the opponent's abilities."""
    game, _ = sephiroth_game(backups=0)
    hand_with(game, SEPHIROTH, SAMURAI)  # Samurai discarded for the 2 CP
    add_forward(game, 1, DAJH)
    sazh = add_backup(game, 1, SAZH)
    assert (
        game.filter_target_refs(0, tuple(refs_of(game, sazh)), CARDS.get(SEPHIROTH))
        == ()
    )

    assert offered(game, SEPHIROTH) == []  # no legal Backup to choose

    other = add_backup(game, 1, "1-105C")
    assert offered(game, SEPHIROTH)
    seen = []
    game.ability_resolver.target_selector = lambda g, _c, _s, refs: (
        seen.extend(g.resolve_permanent(ref) for ref in refs) or refs[0]
    )
    use(game, SEPHIROTH, discards=True)
    assert seen == [other]
    assert sazh in game.state.players[1].backups
    assert other not in game.state.players[1].backups


def test_dajh_does_not_stop_its_own_controller_choosing_that_sazh():
    game = make_game()
    sephiroth = add_forward(game, 1, SEPHIROTH)
    add_forward(game, 1, DAJH)
    sazh = add_backup(game, 1, SAZH)
    hand_with(game, SEPHIROTH, SAMURAI, player=1)
    game.state.turn_player = 1  # the owner of Dajh/Sazh takes the turn
    select_permanent(game, sazh)

    use(game, SEPHIROTH, controller=1, discards=True)

    assert sephiroth.dull
    assert sazh not in game.state.players[1].backups


def test_sephiroth_break_is_stopped_by_opponent_backup_break_protection():
    """Auron: still a legal choice, so the cost is paid but nothing breaks."""
    game, sephiroth = sephiroth_game()
    add_forward(game, 1, AURON)
    sazh = add_backup(game, 1, SAZH)
    select_permanent(game, sazh)

    use(game, SEPHIROTH)

    assert sazh in game.state.players[1].backups
    assert sephiroth.dull and game.state.players[0].hand == []
    assert "cannot break" in "\n".join(game.state.log)


def test_auron_does_not_protect_backups_from_their_own_controllers_break():
    game, _ = sephiroth_game()
    auron = add_forward(game, 0, AURON)
    own = game.state.players[0].backups[0]
    select_permanent(game, own)

    use(game, SEPHIROTH)

    assert auron in game.state.players[0].forwards
    assert own not in game.state.players[0].backups


def test_sephiroth_suppressed_abilities_are_not_offered():
    game, sephiroth = sephiroth_game()
    add_backup(game, 1, SAZH)
    sephiroth.abilities_suppressed_turn = game.state.turn
    assert offered(game, SEPHIROTH) == []


def test_sephiroth_can_be_used_more_than_once_per_turn_with_more_resources():
    game, sephiroth = sephiroth_game(backups=4)
    add_backup(game, 1, SAZH)
    add_backup(game, 1, SAZH)
    hand_with(game, SEPHIROTH, SEPHIROTH)
    game.ability_resolver.target_selector = lambda _g, _c, _s, refs: next(
        ref for ref in refs if ref.player == 1
    )

    use(game, SEPHIROTH)
    assert sephiroth.dull
    # The dull cost cannot be paid twice: the source is no longer active.
    assert offered(game, SEPHIROTH) == []
    sephiroth.dull = False
    use(game, SEPHIROTH)

    assert game.state.players[1].backups == []


def test_sephiroth_wrong_special_discard_is_rejected_by_the_payment_rules():
    game, _ = sephiroth_game()
    add_backup(game, 1, SAZH)
    hand_with(game, SAMURAI, SEPHIROTH)
    action = offered(game, SEPHIROTH)[0]
    good = payment(game, action)
    assert good.special_discard == 1
    assert game.can_pay_action(action, good)
    assert not game.can_pay_action(action, replace(good, special_discard=0))
    assert not game.can_pay_action(action, replace(good, special_discard=None))


def response_game(code, *, backup_element):
    """Player 0 attacks; player 1 owns the promo, CP and the Special card."""
    game = make_game()
    attacker = add_forward(game, 0, SAMURAI)
    promo = add_forward(game, 1, code)
    fill_backups(game, backup_element, 2, player=1)
    hand_with(game, code, player=1)
    return game, attacker, promo


def pass_until(game, step, player=None):
    """Pass priority until ``step`` with ``player`` (default: anyone) deciding."""
    for _ in range(12):
        if game.state.step is step and player in (None, game.decision_player):
            return
        game.apply(Pass(), player_index=game.decision_player)
    raise AssertionError(f"never reached {step} for player {player}")


def resolve_stack(game):
    """Both players pass until the stack (the activated ability) resolves."""
    for _ in range(6):
        if not game.state.stack:
            return
        game.apply(Pass(), player_index=game.decision_player)
    raise AssertionError("the stack never resolved")


def respond(game, code, player):
    """Activate ``code`` for ``player`` through the engine's action API."""
    actions = [
        action
        for action in game.legal_actions()
        if isinstance(action, ActivateAbility)
        and action.ability_id == ability_id(code)
        and action.source.player == player
    ]
    assert actions, f"{code} is not a legal response for player {player}"
    action = replace(actions[0], payment=payment(game, actions[0]))
    game.apply(action, player_index=player)
    return action


def test_sephiroth_non_turn_player_has_it_only_in_response_windows():
    game, _attacker, _promo = response_game(SEPHIROTH, backup_element="Fire")
    mine = add_backup(game, 0, SAZH)

    # Main Phase 1 of player 0's turn: player 1 has no priority.
    assert game.decision_player == 0
    assert not [
        action
        for action in game.legal_actions()
        if isinstance(action, ActivateAbility) and action.source.player == 1
    ]

    game.apply(Attack(0))
    pass_until(game, Step.ATTACK_RESPONSE, player=1)
    select_permanent(game, mine)
    respond(game, SEPHIROTH, 1)
    assert game.state.stack  # a response goes on the stack, not resolved yet
    assert mine in game.state.players[0].backups
    resolve_stack(game)

    # The defender's Sephiroth dulls, pays and breaks the attacker's Backup.
    assert mine not in game.state.players[0].backups
    assert game.state.players[1].forwards[0].dull
    assert game.state.players[1].hand == []


def test_sephiroth_response_is_offered_to_the_turn_player_too():
    game = make_game()
    add_forward(game, 0, SAMURAI)
    add_forward(game, 0, SEPHIROTH)
    fill_backups(game, "Fire", 2)
    hand_with(game, SEPHIROTH)
    victim = add_backup(game, 1, SAZH)
    select_permanent(game, victim)

    game.apply(Attack(0))
    pass_until(game, Step.ATTACK_RESPONSE, player=0)
    respond(game, SEPHIROTH, 0)
    resolve_stack(game)

    assert victim not in game.state.players[1].backups


# ---------------------------------------------------------------------------
# PR-002 Vincent - Limit Break 《S》《Earth》《1》: Until the end of the turn,
# Vincent gains +5000 power, First Strike and Brave.
# ---------------------------------------------------------------------------


def vincent_game(*, backups=2, element="Earth"):
    game = make_game()
    vincent = add_forward(game, 0, VINCENT)
    fill_backups(game, element, backups)
    hand_with(game, VINCENT)
    return game, vincent


def test_vincent_gains_power_first_strike_and_brave_until_end_of_turn():
    game, vincent = vincent_game()
    other = add_forward(game, 0, SAMURAI)
    assert not has_keyword(vincent, "First Strike", game.state.turn)
    assert not has_keyword(vincent, "Brave", game.state.turn)
    assert game.power_of(vincent) == 7000

    use(game, VINCENT)

    turn = game.state.turn
    assert game.power_of(vincent) == 12000
    assert has_keyword(vincent, "First Strike", turn)
    assert has_keyword(vincent, "Brave", turn)
    # Only Vincent is affected.
    assert game.power_of(other) == other.card.power
    assert not has_keyword(other, "First Strike", turn)
    # Costs: 《Earth》《1》 and the same-name discard; no 《Dull》 cost.
    assert not vincent.dull
    assert all(backup.dull for backup in game.state.players[0].backups)
    assert game.state.players[0].hand == []
    assert CARDS.get(VINCENT) in game.state.players[0].break_zone


def test_vincent_effects_end_at_end_of_turn_and_do_not_persist():
    game, vincent = vincent_game()
    use(game, VINCENT)
    turn = game.state.turn
    assert game.power_of(vincent) == 12000

    game._end_turn()

    assert game.power_of(vincent) == 7000
    assert not has_keyword(vincent, "First Strike", turn)
    assert not has_keyword(vincent, "Brave", turn)
    assert not has_keyword(vincent, "First Strike", game.state.turn)
    assert not has_keyword(vincent, "Brave", game.state.turn)


def test_vincent_power_bonus_stacks_with_a_second_use():
    game, vincent = vincent_game(backups=4)
    hand_with(game, VINCENT, VINCENT)

    use(game, VINCENT)
    use(game, VINCENT)

    assert game.power_of(vincent) == 17000


def test_vincent_has_no_dull_cost_so_works_when_dull_or_just_entered():
    game, vincent = vincent_game()
    vincent.dull = True
    vincent.entered_turn = game.state.turn  # summoning sick and dull
    assert offered(game, VINCENT)

    use(game, VINCENT)

    assert vincent.dull  # stays dull: the ability does not activate it
    assert game.power_of(vincent) == 12000


def test_vincent_cost_needs_an_earth_cp_not_just_any_two():
    game, _ = vincent_game(backups=2, element="Fire")
    assert offered(game, VINCENT) == []
    fill_backups(game, "Earth", 1)  # Earth + any Fire is exactly the cost
    assert offered(game, VINCENT)


def test_vincent_needs_two_cp_and_a_same_name_card():
    game, _ = vincent_game(backups=1)
    assert offered(game, VINCENT) == []  # one CP is not enough
    fill_backups(game, "Earth", 1)
    assert offered(game, VINCENT)
    hand_with(game, SAMURAI)
    assert offered(game, VINCENT) == []  # no Card Name Vincent in hand
    hand_with(game, "1-094R")  # a different Vincent card is also Card Name Vincent
    assert CARDS.get("1-094R").name == "Vincent"
    assert offered(game, VINCENT)


def test_vincent_special_discard_can_be_paid_by_any_vincent_printing():
    game, _ = vincent_game()
    hand_with(game, "1-094R")

    use(game, VINCENT)

    assert CARDS.get("1-094R") in game.state.players[0].break_zone


def test_vincent_wrong_special_discard_is_rejected():
    game, _ = vincent_game()
    hand_with(game, SAMURAI, VINCENT)
    action = offered(game, VINCENT)[0]
    good = payment(game, action)
    assert good.special_discard == 1
    assert not game.can_pay_action(action, replace(good, special_discard=0))
    with pytest.raises(ValueError, match="cannot be paid"):
        game.apply(replace(action, payment=replace(good, special_discard=0)))
    assert game.state.players[0].hand == [CARDS.get(SAMURAI), CARDS.get(VINCENT)]


def test_vincent_with_brave_attacks_without_dulling():
    game, vincent = vincent_game()
    use(game, VINCENT)

    game.apply(Attack(0))

    assert not vincent.dull  # Brave: attacking does not dull


def test_vincent_without_the_ability_dulls_when_attacking():
    game, vincent = vincent_game()
    game.apply(Attack(0))
    assert vincent.dull


def test_vincent_first_strike_and_power_beat_a_larger_blocker_unharmed():
    """Blocking with Vincent after Limit Break: strikes first with 12000."""
    game, attacker, vincent = response_game(VINCENT, backup_element="Earth")
    attacker.replace_card(make_card("T-ATK", power=11000, cost=3))
    game.apply(Attack(0))
    pass_until(game, Step.BLOCKER_DECLARATION)
    game.apply(Block(0), player_index=1)
    pass_until(game, Step.BLOCK_RESPONSE, player=1)

    respond(game, VINCENT, 1)
    pass_until_over(game)

    # 12000 First Strike damage breaks the 11000 attacker before it strikes.
    assert attacker not in game.state.players[0].forwards
    assert vincent.damage == 0
    assert vincent in game.state.players[1].forwards


def test_vincent_without_limit_break_is_broken_by_the_same_attacker():
    game, attacker, vincent = response_game(VINCENT, backup_element="Earth")
    attacker.replace_card(make_card("T-ATK", power=11000, cost=3))
    game.apply(Attack(0))
    pass_until(game, Step.BLOCKER_DECLARATION)
    game.apply(Block(0), player_index=1)
    pass_until_over(game)

    assert vincent not in game.state.players[1].forwards


def pass_until_over(game):
    for _ in range(12):
        if game.state.step is None or game.state.phase.value != "attack":
            return
        game.apply(Pass(), player_index=game.decision_player)
    raise AssertionError("combat never ended")


# ---------------------------------------------------------------------------
# PR-003 Lightning - Legion of One 《S》《Lightning》: Activate Lightning.
# Lightning gains First Strike until the end of the turn.
# ---------------------------------------------------------------------------


def lightning_game(*, backups=1, element="Lightning"):
    game = make_game()
    lightning = add_forward(game, 0, LIGHTNING, dull=True)
    fill_backups(game, element, backups)
    hand_with(game, LIGHTNING)
    return game, lightning


def test_lightning_activates_itself_and_gains_first_strike_until_end_of_turn():
    game, lightning = lightning_game()
    other = add_forward(game, 0, SAMURAI, dull=True)
    assert not has_keyword(lightning, "First Strike", game.state.turn)

    use(game, LIGHTNING)

    assert not lightning.dull
    assert has_keyword(lightning, "First Strike", game.state.turn)
    # Only Lightning is activated / affected.
    assert other.dull
    assert not has_keyword(other, "First Strike", game.state.turn)
    assert game.power_of(lightning) == 9000  # no power bonus printed
    assert all(backup.dull for backup in game.state.players[0].backups)
    assert CARDS.get(LIGHTNING) in game.state.players[0].break_zone


def test_lightning_first_strike_ends_at_end_of_turn_but_activation_stays():
    game, lightning = lightning_game()
    use(game, LIGHTNING)
    turn = game.state.turn

    game._end_turn()

    assert not has_keyword(lightning, "First Strike", turn)
    assert not has_keyword(lightning, "First Strike", game.state.turn)


def test_lightning_already_active_still_gains_first_strike():
    game, lightning = lightning_game()
    lightning.dull = False

    use(game, LIGHTNING)

    assert not lightning.dull
    assert has_keyword(lightning, "First Strike", game.state.turn)


def test_lightning_has_no_dull_cost_so_works_just_entered():
    game, lightning = lightning_game()
    lightning.entered_turn = game.state.turn
    assert offered(game, LIGHTNING)
    use(game, LIGHTNING)
    assert not lightning.dull


def test_lightning_cost_needs_lightning_cp_and_a_same_name_card():
    game, _ = lightning_game(element="Fire")
    assert offered(game, LIGHTNING) == []  # any CP other than Lightning
    fill_backups(game, "Lightning", 1)
    assert offered(game, LIGHTNING)
    hand_with(game, SAMURAI)
    assert offered(game, LIGHTNING) == []
    other_lightning = next(
        card
        for card in CARDS
        if card.name == "Lightning" and card.code not in (LIGHTNING,)
    )
    hand_with(game, other_lightning.code)  # any printing of the Card Name
    assert offered(game, LIGHTNING)


def test_lightning_costs_exactly_one_cp():
    game, _ = lightning_game(backups=1)
    action = offered(game, LIGHTNING)[0]
    good = payment(game, action)
    assert good.spent_cp == ("Lightning",)
    over = replace(good, spent_cp=("Lightning", "Lightning"))
    assert not game.can_pay_action(action, over)


def test_lightning_wrong_special_discard_is_rejected():
    game, _ = lightning_game()
    hand_with(game, SAMURAI, LIGHTNING)
    action = offered(game, LIGHTNING)[0]
    good = payment(game, action)
    assert good.special_discard == 1
    assert not game.can_pay_action(action, replace(good, special_discard=0))


def test_lightning_reactivates_after_attacking_and_strikes_first_when_blocked():
    """Attack dulls Lightning; Legion of One readies it with First Strike."""
    game = make_game()
    lightning = add_forward(game, 0, LIGHTNING)
    fill_backups(game, "Lightning", 1)
    hand_with(game, LIGHTNING)
    blocker = Permanent(make_card("T-BLOCK", power=9000, cost=3), entered_turn=0)
    game.state.players[1].forwards.append(blocker)

    game.apply(Attack(0))
    assert lightning.dull
    pass_until(game, Step.BLOCKER_DECLARATION)
    game.apply(Block(0), player_index=1)
    pass_until(game, Step.BLOCK_RESPONSE, player=0)
    respond(game, LIGHTNING, 0)
    assert not lightning.dull
    pass_until_over(game)

    assert blocker not in game.state.players[1].forwards
    assert lightning in game.state.players[0].forwards
    assert lightning.damage == 0


def test_lightning_without_the_ability_trades_with_an_equal_attacker():
    game, attacker, lightning = response_game(LIGHTNING, backup_element="Lightning")
    attacker.replace_card(make_card("T-ATK", power=9000, cost=3))
    game.apply(Attack(0))
    pass_until(game, Step.BLOCKER_DECLARATION)
    game.apply(Block(0), player_index=1)
    pass_until_over(game)

    assert attacker not in game.state.players[0].forwards
    assert lightning not in game.state.players[1].forwards


def test_lightning_response_for_the_non_turn_player_blocks_with_first_strike():
    game, attacker, lightning = response_game(LIGHTNING, backup_element="Lightning")
    attacker.replace_card(make_card("T-ATK", power=9000, cost=3))
    game.apply(Attack(0))
    pass_until(game, Step.BLOCKER_DECLARATION)
    game.apply(Block(0), player_index=1)
    pass_until(game, Step.BLOCK_RESPONSE, player=1)
    respond(game, LIGHTNING, 1)
    pass_until_over(game)

    assert attacker not in game.state.players[0].forwards
    assert lightning.damage == 0 and lightning in game.state.players[1].forwards


# ---------------------------------------------------------------------------
# Shared primitive added for PR-001: ctx:has_target(spec)
# ---------------------------------------------------------------------------


def test_has_target_reports_legal_targets_for_a_printed_filter():
    from crystalvision.simulation.engine.abilities import LuaEffectContext

    game = make_game()
    source = add_forward(game, 0, SEPHIROTH)
    ctx = LuaEffectContext(game, 0, source, None)
    backups = {"kind": "backup"}
    assert not ctx.has_target(backups)
    assert not ctx.has_target({"kind": "backup", "scope": "opponent"})

    add_backup(game, 0, SAZH)
    assert ctx.has_target(backups)
    assert ctx.has_target({"kind": "backup", "scope": "mine"})
    assert not ctx.has_target({"kind": "backup", "scope": "opponent"})
    assert not ctx.has_target({"kind": "forward", "scope": "opponent"})


def test_has_target_honours_cannot_be_chosen_protection():
    from crystalvision.simulation.engine.abilities import LuaEffectContext

    game = make_game()
    source = add_forward(game, 0, SEPHIROTH)
    add_forward(game, 1, DAJH)
    add_backup(game, 1, SAZH)
    ctx = LuaEffectContext(game, 0, source, None)
    assert not ctx.has_target({"kind": "backup", "scope": "opponent"})
    # The protection is opponent-only: Dajh's controller may choose it.
    assert LuaEffectContext(game, 1, source, None).has_target({"kind": "backup"})
