"""Opus I cards completed as pure per-card Lua scripts.

Covers Y'shtola (1-084H), Mystic (1-096C), Black Belt (1-100C), Josef (1-056H),
Chemist (1-032C), Squall DFF (1-042R), Laguna (1-058L) and Hades (1-052R). Each
test drives the real engine (legal actions, payments, triggers, block windows)
rather than calling the Lua handlers directly. Printed clauses that need a new
engine primitive are documented in the coverage notes rather than approximated.
"""

from dataclasses import replace

from crystalvision.simulation.engine.abilities import (
    CardDamagedOpponent,
    CardEnteredField,
    ActivateAbility,
    activated_actions,
    has_keyword,
    resolve_activation,
    run_lua_effect,
)
from crystalvision.simulation.engine.actions import Attack, Block, Pass
from crystalvision.simulation.engine.cards import Card, load_card_database
from crystalvision.simulation.engine.rules import Game, GameRules
from crystalvision.simulation.engine.scripting import get_registry
from crystalvision.simulation.engine.state import Permanent, Phase, Step

CARDS = load_card_database("fftcg_data.csv")


def make_card(
    code: str,
    *,
    name: str | None = None,
    card_type: str = "Forward",
    element: str = "Fire",
    cost: int = 1,
    power: int = 1000,
) -> Card:
    return Card(
        code=code,
        name=name or code,
        elements=(element,),
        cost=cost,
        power=power,
        card_type=card_type,
    )


def make_game() -> Game:
    filler = CARDS.get("1-105C")
    game = Game(
        [[filler] * 20, [filler] * 20],
        seed=7,
        rules=GameRules(starting_hand=0),
    )
    for player in game.state.players:
        player.hand.clear()
        player.forwards.clear()
        player.backups.clear()
        player.monsters.clear()
    game.state.turn_player = 0
    game.state.phase = Phase.MAIN_1
    game.state.turn = 1
    return game


def add_forward(
    game: Game, player_index: int, code: str = "1-014C", *, dull: bool = False
) -> Permanent:
    permanent = Permanent(CARDS.get(code), dull=dull, entered_turn=0)
    game.state.players[player_index].forwards.append(permanent)
    return permanent


def add_backup(
    game: Game, player_index: int, code: str = "1-105C", *, dull: bool = False
) -> Permanent:
    permanent = Permanent(CARDS.get(code), dull=dull, entered_turn=0)
    game.state.players[player_index].backups.append(permanent)
    return permanent


def make_backup(element: str, code: str) -> Permanent:
    return Permanent(
        make_card(
            code,
            name=f"{element} Backup",
            card_type="Backup",
            element=element,
            cost=0,
            power=0,
        ),
        entered_turn=0,
    )


def select_permanent(game: Game, permanent: Permanent) -> None:
    def selector(current, _controller, _source, refs):
        for ref in refs:
            if current.resolve_permanent(ref) is permanent:
                return ref
        return None

    game.ability_resolver.target_selector = selector


def controller_of(game: Game, source: Permanent) -> int:
    for index, player in enumerate(game.state.players):
        if any(
            permanent is source
            for zone in (player.forwards, player.backups, player.monsters)
            for permanent in zone
        ):
            return index
    raise AssertionError(f"{source.card.code} is not on the field")


def lua_actions(game: Game, source: Permanent, suffix: str, window=None):
    controller = controller_of(game, source)
    return [
        action
        for action in activated_actions(game, controller, window=window)
        if isinstance(action, ActivateAbility)
        and action.ability_id.endswith(suffix)
        and game.resolve_permanent(action.source) is source
    ]


def activate(
    game: Game,
    source: Permanent,
    suffix: str = ":lua-activated",
    *,
    special_discard: bool = False,
    window=None,
):
    actions = lua_actions(game, source, suffix, window=window)
    assert actions, f"no {suffix} activation for {source.card.code}"
    action = actions[0]
    options = game.payment_options_for_action(action)
    assert options
    payment = (
        next(option for option in options if option.special_discard is not None)
        if special_discard
        else options[0]
    )
    resolve_activation(game, replace(action, payment=payment))


def enter_character(game: Game, code: str, controller: int = 0) -> Permanent:
    card = CARDS.get(code)
    permanent = Permanent(card, entered_turn=game.state.turn)
    zone = {"Forward": "forwards", "Backup": "backups", "Monster": "monsters"}[
        card.card_type
    ]
    getattr(game.state.players[controller], zone).append(permanent)
    game.ability_resolver.collect(game, CardEnteredField(controller, permanent))
    game.ability_resolver.resolve_all(game)
    return permanent


def play_summon(game: Game, code: str, controller: int = 0) -> None:
    handler = get_registry().handler(code, "play")
    assert handler is not None
    run_lua_effect(game, handler, controller, CARDS.get(code))


def block_window_activations(game: Game, code: str):
    return [
        action
        for action in game.legal_actions()
        if isinstance(action, ActivateAbility) and action.ability_id.startswith(code)
    ]


def start_blocked_attack(game: Game) -> None:
    """Player 0 attacks with forward 0; player 1 blocks with forward 0."""
    game.apply(Attack(0))
    assert game.state.step is Step.BLOCKER_DECLARATION
    game.apply(Block(0))
    assert game.state.step is Step.BLOCK_RESPONSE


# ---------------------------------------------------------------------------
# Y'shtola (1-084H): 《Wind》 1000 damage; 《Dull》 2000 damage.
# ---------------------------------------------------------------------------


def test_yshtola_wind_ability_deals_1000_to_chosen_forward_for_wind_cp():
    game = make_game()
    yshtola = add_forward(game, 0, "1-084H")
    wind = make_backup("Wind", "T-WIND-1")
    game.state.players[0].backups.append(wind)
    target = add_forward(game, 1, "1-014C")
    select_permanent(game, target)

    activate(game, yshtola)

    assert target.damage == 1000
    assert not yshtola.dull
    assert wind.dull


def test_yshtola_wind_ability_needs_a_wind_cp_source():
    game = make_game()
    yshtola = add_forward(game, 0, "1-084H")
    add_forward(game, 1, "1-014C")

    assert lua_actions(game, yshtola, ":lua-activated") == []


def test_yshtola_dull_ability_deals_2000_and_dulls_her_without_cp():
    game = make_game()
    yshtola = add_forward(game, 0, "1-084H")
    target = add_forward(game, 1, "1-014C")
    select_permanent(game, target)

    activate(game, yshtola, ":lua-activated2")

    assert target.damage == 2000
    assert yshtola.dull


def test_yshtola_dull_ability_unavailable_when_she_is_dull_but_wind_ability_remains():
    game = make_game()
    yshtola = add_forward(game, 0, "1-084H", dull=True)
    game.state.players[0].backups.append(make_backup("Wind", "T-WIND-1"))
    add_forward(game, 1, "1-014C")

    assert lua_actions(game, yshtola, ":lua-activated2") == []
    assert lua_actions(game, yshtola, ":lua-activated") != []


def test_yshtola_can_target_any_forward_including_herself_but_not_backups():
    game = make_game()
    yshtola = add_forward(game, 0, "1-084H")
    own = add_forward(game, 0, "1-014C")
    opponent = add_forward(game, 1, "1-014C")
    opposing_backup = add_backup(game, 1, "1-105C")
    offered = []

    def record(_game, _controller, _source, refs):
        offered.append(refs)
        return refs[0]

    game.ability_resolver.target_selector = record
    activate(game, yshtola, ":lua-activated2")

    refs = offered[0]
    resolved = [game.resolve_permanent(ref) for ref in refs]
    assert own in resolved
    assert opponent in resolved
    assert yshtola in resolved
    assert opposing_backup not in resolved
    # The selector takes the first candidate, which is now Y'shtola herself.
    assert yshtola.damage == 2000
    assert own.damage + opponent.damage == 0


def test_yshtola_with_no_other_forward_is_a_no_op():
    game = make_game()
    yshtola = add_forward(game, 0, "1-084H")
    game.state.players[0].backups.append(make_backup("Wind", "T-WIND-1"))
    game.ability_resolver.target_selector = lambda *_args: None

    activate(game, yshtola)

    assert yshtola.damage == 0
    assert all(
        forward.damage == 0
        for player in game.state.players
        for forward in player.forwards
    )


# ---------------------------------------------------------------------------
# Mystic (1-096C): put 1 Backup into the Break Zone -> +3000 power until EOT.
# ---------------------------------------------------------------------------


def test_mystic_sacrifices_a_backup_for_plus_3000_power_until_end_of_turn():
    game = make_game()
    mystic = add_forward(game, 0, "1-096C")
    sacrificed = add_backup(game, 0, "1-105C")
    bystander = add_forward(game, 0, "1-014C")
    opposing = add_forward(game, 1, "1-014C")
    base = game.power_of(mystic)

    activate(game, mystic)

    assert sacrificed not in game.state.players[0].backups
    assert sacrificed.card in game.state.players[0].break_zone
    assert mystic.power_bonus == 3000
    assert game.power_of(mystic) == base + 3000
    assert bystander.power_bonus == 0
    assert opposing.power_bonus == 0
    assert not mystic.dull


def test_mystic_can_be_used_again_and_bonuses_stack_within_a_turn():
    game = make_game()
    mystic = add_forward(game, 0, "1-096C")
    add_backup(game, 0, "1-105C")
    add_backup(game, 0, "1-105C")

    activate(game, mystic)
    activate(game, mystic)

    assert mystic.power_bonus == 6000
    assert len(game.state.players[0].backups) == 0


def test_mystic_needs_a_backup_to_put_into_the_break_zone():
    game = make_game()
    mystic = add_forward(game, 0, "1-096C")

    assert lua_actions(game, mystic, ":lua-activated") == []
    assert mystic.power_bonus == 0


def test_mystic_bonus_expires_at_end_of_turn():
    game = make_game()
    mystic = add_forward(game, 0, "1-096C")
    add_backup(game, 0, "1-105C")
    base = game.power_of(mystic)

    activate(game, mystic)
    assert game.power_of(mystic) == base + 3000

    game._end_turn()
    assert game.power_of(mystic) == base


# ---------------------------------------------------------------------------
# Black Belt (1-100C): block response only; 《Earth》《Dull》: blocker +1000.
# ---------------------------------------------------------------------------


def test_black_belt_block_response_gives_blocking_forward_plus_1000():
    game = make_game()
    attacker = add_forward(game, 0, "1-014C")
    blocker = add_forward(game, 1, "1-014C")
    black_belt = add_backup(game, 1, "1-100C")
    game.state.players[1].backups.append(make_backup("Earth", "T-EARTH-1"))
    start_blocked_attack(game)
    assert game.state.block_response_player == 1
    assert game.state.attacker is attacker

    ability = block_window_activations(game, "1-100C")
    assert len(ability) == 1
    payment = game.payment_options_for_action(ability[0], game.decision_player)[0]
    game.apply(replace(ability[0], payment=payment))

    assert blocker.power_bonus == 1000
    assert black_belt.dull


def test_black_belt_is_not_offered_outside_the_block_response():
    game = make_game()
    add_forward(game, 0, "1-014C")
    black_belt = add_backup(game, 1, "1-100C")
    game.state.players[1].backups.append(make_backup("Earth", "T-EARTH-1"))

    assert lua_actions(game, black_belt, ":lua-activated") == []


def test_black_belt_needs_a_blocking_forward_and_an_undull_source():
    game = make_game()
    attacker = add_forward(game, 0, "1-014C")
    black_belt = add_backup(game, 1, "1-100C", dull=True)
    game.state.players[1].backups.append(make_backup("Earth", "T-EARTH-1"))
    game.state.attacker = attacker
    game.state.blocker = None
    game.state.step = Step.BLOCK_RESPONSE
    game.state.block_response_player = 1

    assert (
        lua_actions(game, black_belt, ":lua-activated", window="block_response") == []
    )

    black_belt.dull = False
    assert (
        lua_actions(game, black_belt, ":lua-activated", window="block_response") == []
    )


def test_black_belt_controller_may_use_it_on_an_opposing_blocker():
    game = make_game()
    black_belt = add_backup(game, 0, "1-100C")
    game.state.players[0].backups.append(make_backup("Earth", "T-EARTH-1"))
    attacker = add_forward(game, 0, "1-014C")
    blocker = add_forward(game, 1, "1-014C")
    game.state.attacker = attacker
    game.state.blocker = blocker
    game.state.step = Step.BLOCK_RESPONSE
    game.state.block_response_player = 0

    activate(game, black_belt, window="block_response")

    assert blocker.power_bonus == 1000
    assert attacker.power_bonus == 0


# ---------------------------------------------------------------------------
# Josef (1-056H): Brave; block response, put Josef in Break Zone, blocker
# cannot be broken this turn.
# ---------------------------------------------------------------------------


def test_josef_has_brave_from_its_script():
    game = make_game()
    josef = add_forward(game, 0, "1-056H")

    assert has_keyword(josef, "Brave", game.state.turn, game)


def test_josef_block_response_prevents_blocker_from_breaking_and_leaves_play():
    game = make_game()
    josef = add_forward(game, 0, "1-056H")
    blocker = add_forward(game, 1, "1-014C")
    start_blocked_attack(game)
    assert game.state.block_response_player == 0

    activate(game, josef, window="block_response")

    assert josef not in game.state.players[0].forwards
    assert josef.card in game.state.players[0].break_zone
    assert blocker.cannot_break_turn == game.state.turn


def test_josef_block_response_is_unavailable_without_a_blocker():
    game = make_game()
    josef = add_forward(game, 0, "1-056H")
    game.state.attacker = josef
    game.state.blocker = None
    game.state.step = Step.BLOCK_RESPONSE
    game.state.block_response_player = 0

    assert lua_actions(game, josef, ":lua-activated", window="block_response") == []


def test_josef_block_response_is_unavailable_when_josef_is_dull():
    game = make_game()
    josef = add_forward(game, 0, "1-056H", dull=True)
    blocker = add_forward(game, 1, "1-014C")
    game.state.attacker = josef
    game.state.blocker = blocker
    game.state.step = Step.BLOCK_RESPONSE
    game.state.block_response_player = 0

    assert lua_actions(game, josef, ":lua-activated", window="block_response") == []
    assert blocker.cannot_break_turn is None


def test_josef_block_ability_is_not_offered_in_main_phase():
    game = make_game()
    josef = add_forward(game, 0, "1-056H")
    add_forward(game, 1, "1-014C")

    assert lua_actions(game, josef, ":lua-activated") == []


# ---------------------------------------------------------------------------
# Chemist (1-032C): entry; choose 1 Forward, it cannot be broken this turn.
# ---------------------------------------------------------------------------


def test_chemist_entry_prevents_a_chosen_opponent_forward_from_breaking():
    game = make_game()
    target = add_forward(game, 1, "1-014C")
    add_forward(game, 0, "1-014C")
    select_permanent(game, target)

    enter_character(game, "1-032C", controller=0)

    assert target.cannot_break_turn == game.state.turn
    assert target in game.state.players[1].forwards


def test_chemist_entry_can_choose_its_own_forward():
    game = make_game()
    own = add_forward(game, 0, "1-014C")
    opponent = add_forward(game, 1, "1-014C")
    select_permanent(game, own)

    enter_character(game, "1-032C", controller=0)

    assert own.cannot_break_turn == game.state.turn
    assert opponent.cannot_break_turn is None


def test_chemist_entry_without_any_forward_is_a_no_op():
    game = make_game()
    game.ability_resolver.target_selector = lambda *_args: None

    chemist = enter_character(game, "1-032C", controller=0)

    assert chemist in game.state.players[0].backups
    assert game.state.players[0].damage == 0


def test_chemist_cannot_break_effect_expires_at_end_of_turn():
    game = make_game()
    target = add_forward(game, 1, "1-014C")
    select_permanent(game, target)
    enter_character(game, "1-032C", controller=0)

    game._end_turn()

    assert target.cannot_break_turn != game.state.turn


# ---------------------------------------------------------------------------
# Squall DFF (1-042R): +3000 with Laguna; ETB discards.
# ---------------------------------------------------------------------------


def test_squall_without_laguna_has_base_power_and_each_player_discards_one():
    game = make_game()
    own_hand = [
        make_card("OWN-A", card_type="Backup"),
        make_card("OWN-B", card_type="Backup"),
    ]
    opp_hand = [
        make_card("OPP-A", card_type="Backup"),
        make_card("OPP-B", card_type="Backup"),
    ]
    game.state.players[0].hand = list(own_hand)
    game.state.players[1].hand = list(opp_hand)

    squall = enter_character(game, "1-042R", controller=0)

    assert game.power_of(squall) == CARDS.get("1-042R").power
    assert len(game.state.players[0].hand) == 1
    assert len(game.state.players[1].hand) == 1


def test_squall_with_laguna_gains_3000_and_opponent_discards_one_more():
    game = make_game()
    add_forward(game, 0, "1-058L")
    game.state.players[0].hand = [make_card("OWN-A", card_type="Backup")]
    game.state.players[1].hand = [
        make_card("OPP-A", card_type="Backup"),
        make_card("OPP-B", card_type="Backup"),
        make_card("OPP-C", card_type="Backup"),
    ]

    squall = enter_character(game, "1-042R", controller=0)

    assert game.power_of(squall) == CARDS.get("1-042R").power + 3000
    assert game.state.players[0].hand == []
    assert len(game.state.players[1].hand) == 1


def test_squall_power_bonus_needs_laguna_under_its_own_controller():
    game = make_game()
    add_forward(game, 1, "1-058L")
    game.state.players[1].hand = []
    game.state.players[0].hand = []

    squall = enter_character(game, "1-042R", controller=0)

    assert game.power_of(squall) == CARDS.get("1-042R").power


def test_squall_entry_with_empty_hands_is_a_no_op():
    game = make_game()

    squall = enter_character(game, "1-042R", controller=0)

    assert squall in game.state.players[0].forwards
    assert game.state.players[0].hand == []
    assert game.state.players[1].hand == []


# ---------------------------------------------------------------------------
# Laguna (1-058L): damage trigger (may deal 7000 to a dull Forward) and
# Desperado 《S》《Ice》《Ice》 (dull Forward takes 9000).
# ---------------------------------------------------------------------------


def _damage_laguna(game: Game, laguna: Permanent) -> None:
    game.ability_resolver.collect(game, CardDamagedOpponent(0, laguna))
    game.ability_resolver.resolve_all(game)


def test_laguna_damage_trigger_may_deal_7000_to_chosen_dull_forward():
    game = make_game()
    laguna = add_forward(game, 0, "1-058L")
    dull_target = add_forward(game, 1, "1-014C", dull=True)
    active_target = add_forward(game, 1, "1-014C")
    game.optional_selector = lambda *_args: True
    select_permanent(game, dull_target)

    _damage_laguna(game, laguna)

    assert dull_target.damage == 7000
    assert active_target.damage == 0


def test_laguna_damage_trigger_declined_deals_no_damage():
    game = make_game()
    laguna = add_forward(game, 0, "1-058L")
    dull_target = add_forward(game, 1, "1-014C", dull=True)
    game.optional_selector = lambda *_args: False
    select_permanent(game, dull_target)

    _damage_laguna(game, laguna)

    assert dull_target.damage == 0


def test_laguna_damage_trigger_needs_a_dull_forward():
    game = make_game()
    laguna = add_forward(game, 0, "1-058L")
    active_target = add_forward(game, 1, "1-014C")
    asked = []
    game.optional_selector = lambda *_args: asked.append(True) or True

    _damage_laguna(game, laguna)

    assert active_target.damage == 0
    assert asked == []


def test_laguna_desperado_special_ability_deals_9000_to_dull_forward():
    game = make_game()
    laguna = add_forward(game, 0, "1-058L")
    game.state.players[0].backups.extend(
        [make_backup("Ice", "T-ICE-1"), make_backup("Ice", "T-ICE-2")]
    )
    game.state.players[0].hand = [CARDS.get("1-058L")]  # same-name discard
    target = add_forward(game, 1, "1-014C", dull=True)
    select_permanent(game, target)

    activate(game, laguna, special_discard=True)

    assert target.damage == 9000
    assert not laguna.dull
    assert CARDS.get("1-058L") in game.state.players[0].break_zone


def test_laguna_desperado_needs_same_name_discard_and_dull_target():
    game = make_game()
    laguna = add_forward(game, 0, "1-058L")
    game.state.players[0].backups.extend(
        [make_backup("Ice", "T-ICE-1"), make_backup("Ice", "T-ICE-2")]
    )
    game.state.players[0].hand = []
    add_forward(game, 1, "1-014C", dull=True)

    assert lua_actions(game, laguna, ":lua-activated") == []


def test_laguna_desperado_does_not_target_an_active_forward():
    game = make_game()
    laguna = add_forward(game, 0, "1-058L")
    game.state.players[0].backups.extend(
        [make_backup("Ice", "T-ICE-1"), make_backup("Ice", "T-ICE-2")]
    )
    game.state.players[0].hand = [CARDS.get("1-058L")]
    active = add_forward(game, 1, "1-014C")
    game.ability_resolver.target_selector = lambda *_args: None

    activate(game, laguna, special_discard=True)

    assert active.damage == 0


# ---------------------------------------------------------------------------
# Hades (1-052R): Summon. Dull opposing Forward, return opposing Backup to
# its owner's hand, opponent discards 1.
# ---------------------------------------------------------------------------


def test_hades_dulls_opposing_forward_returns_opposing_backup_and_discards():
    game = make_game()
    forward = add_forward(game, 1, "1-014C")
    backup = add_backup(game, 1, "1-105C")
    game.state.players[1].hand = [make_card("OPP-A", card_type="Backup")]
    own_backup = add_backup(game, 0, "1-105C")

    play_summon(game, "1-052R", controller=0)

    assert forward.dull
    assert backup not in game.state.players[1].backups
    assert game.state.players[1].hand == [backup.card]
    assert [card.code for card in game.state.players[1].break_zone] == ["OPP-A"]
    assert own_backup in game.state.players[0].backups
    assert game.state.players[0].hand == []


def test_hades_without_opposing_backup_still_dulls_and_discards():
    game = make_game()
    forward = add_forward(game, 1, "1-014C")
    game.state.players[1].hand = [make_card("OPP-A", card_type="Backup")]

    play_summon(game, "1-052R", controller=0)

    assert forward.dull
    assert game.state.players[1].hand == []
    assert len(game.state.players[1].break_zone) == 1


def test_hades_never_returns_own_backup_to_hand():
    game = make_game()
    add_forward(game, 1, "1-014C")
    own_backup = add_backup(game, 0, "1-105C")
    game.state.players[1].hand = []

    play_summon(game, "1-052R", controller=0)

    assert own_backup in game.state.players[0].backups
    assert own_backup.card not in game.state.players[0].hand


def test_hades_with_no_opposing_cards_is_a_no_op():
    game = make_game()
    game.state.players[1].hand = []

    play_summon(game, "1-052R", controller=0)

    assert game.state.players[1].break_zone == []
    assert game.state.players[1].hand == []


def test_hades_is_a_summon_script_with_no_activated_or_entry_handler():
    script = get_registry().get("1-052R")
    assert script is not None
    assert script.activated is None
    assert "play" in script.handlers
    assert "enter_field" not in script.handlers


# ---------------------------------------------------------------------------
# Damage Resolution priority (CR 10.1.4.4): "Choose 1 blocking Forward"
# actions stay usable while a blocking Forward is still on the field; they
# never reach back into battle damage already dealt at 10.1.4.2.
# ---------------------------------------------------------------------------


def pass_to_damage_resolution_priority(game: Game, player: int) -> None:
    for _ in range(20):
        if game.state.step is Step.DAMAGE_RESOLUTION and game.decision_player == player:
            return
        game.apply(Pass(), player_index=game.decision_player)
    raise AssertionError("Damage Resolution priority never reached")


def test_black_belt_damage_resolution_targets_surviving_blocker_only_forward():
    game = make_game()
    attacker = add_forward(game, 0, "1-014C")
    blocker = Permanent(make_card("T-BIG", power=9000), entered_turn=0)
    game.state.players[1].forwards.append(blocker)
    black_belt = add_backup(game, 1, "1-100C")
    game.state.players[1].backups.append(make_backup("Earth", "T-EARTH-1"))
    start_blocked_attack(game)

    pass_to_damage_resolution_priority(game, 1)
    damage_before = blocker.damage
    assert attacker not in game.state.players[0].forwards  # battle damage done
    actions = lua_actions(game, black_belt, ":lua-activated", window="damage_response")
    assert len(actions) == 1
    activate(game, black_belt, window="damage_response")

    assert blocker.power_bonus == 1000
    assert blocker.damage == damage_before  # +1000 does not rewrite 10.1.4.2


def test_black_belt_damage_resolution_unavailable_after_blocker_broke():
    game = make_game()
    add_forward(game, 0, "1-014C")
    add_forward(game, 1, "1-014C")  # equal power: both break in battle
    black_belt = add_backup(game, 1, "1-100C")
    game.state.players[1].backups.append(make_backup("Earth", "T-EARTH-1"))
    start_blocked_attack(game)

    assert lua_actions(game, black_belt, ":lua-activated", window="block_response")
    game.apply(Pass(), player_index=1)  # decline in Block Response

    # Both blockers broke at 10.1.4.2, so at 10.1.4.4 nobody had a usable
    # action: the engine skipped Damage Resolution priority and the attack
    # ended without ever offering Black Belt.
    assert game.state.players[1].forwards == []
    assert game.state.step is Step.ATTACK_DECLARATION
    assert not black_belt.dull


def test_josef_damage_resolution_protects_any_surviving_blocker():
    """Josef needs no relation to the battle: any blocking Forward is legal."""
    game = make_game()
    attacker = add_forward(game, 0, "1-014C")
    josef = add_forward(game, 0, "1-056H")  # not attacking, stays home
    blocker = Permanent(make_card("T-BIG", power=9000), entered_turn=0)
    game.state.players[1].forwards.append(blocker)
    start_blocked_attack(game)

    pass_to_damage_resolution_priority(game, 0)
    assert attacker not in game.state.players[0].forwards
    activate(game, josef, window="damage_response")

    assert josef.card in game.state.players[0].break_zone
    assert blocker.cannot_break_turn == game.state.turn
