"""Opus I low-complexity card coverage.

These tests exercise the reserved Opus I cards that are fully expressible with
the existing Lua/engine API, plus regression coverage for vanilla, keyword-only
and engine-handled (printed block restriction) cards. Cards that need new
engine primitives are reported as blocked rather than approximated here.
"""

from dataclasses import replace

import pytest

from crystalvision.simulation.engine.abilities import (
    CardEnteredField,
    activated_actions,
    has_keyword,
    resolve_activation,
    run_lua_effect,
)
from crystalvision.simulation.engine.actions import Attack, Block, PartyAttack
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


def make_game(**kwargs) -> Game:
    filler = CARDS.get("1-014C")
    game = Game(
        [[filler] * 20, [filler] * 20],
        seed=7,
        rules=GameRules(starting_hand=0),
        **kwargs,
    )
    for player in game.state.players:
        player.hand.clear()
    return game


def add_forward(
    game: Game, player_index: int = 0, code: str = "1-014C", *, dull: bool = False
) -> Permanent:
    permanent = Permanent(CARDS.get(code), dull=dull, entered_turn=0)
    game.state.players[player_index].forwards.append(permanent)
    return permanent


def add_backup(
    game: Game, player_index: int = 0, code: str = "1-014C", *, dull: bool = False
) -> Permanent:
    permanent = Permanent(CARDS.get(code), dull=dull, entered_turn=0)
    game.state.players[player_index].backups.append(permanent)
    return permanent


def make_backup(element: str = "Fire", code: str | None = None) -> Permanent:
    return Permanent(
        make_card(
            code or f"T-{element.upper()}-BACKUP",
            name=f"{element} Backup",
            card_type="Backup",
            element=element,
            cost=0,
            power=0,
        ),
        entered_turn=0,
    )


def enter_character(game: Game, code: str, controller: int = 0) -> Permanent:
    card = CARDS.get(code)
    permanent = Permanent(card, entered_turn=game.state.turn)
    zone = {
        "Forward": "forwards",
        "Backup": "backups",
        "Monster": "monsters",
    }[card.card_type]
    getattr(game.state.players[controller], zone).append(permanent)
    game.ability_resolver.collect(game, CardEnteredField(controller, permanent))
    game.ability_resolver.resolve_all(game)
    return permanent


def play_summon(game: Game, code: str, controller: int = 0) -> None:
    card = CARDS.get(code)
    handler = get_registry().handler(code, "play")
    assert handler is not None
    run_lua_effect(game, handler, controller, card)


def select_permanent(game: Game, permanent: Permanent) -> None:
    def selector(current, _controller, _source, refs):
        for ref in refs:
            if current.resolve_permanent(ref) is permanent:
                return ref
        return None

    game.ability_resolver.target_selector = selector


def activate_lua(game: Game, source: Permanent, *, special_discard: bool = False):
    actions = [
        action
        for action in activated_actions(game)
        if action.ability_id.endswith(":lua-activated")
        and game.resolve_permanent(action.source) is source
    ]
    assert actions, f"no Lua activation for {source.card.code}"
    action = actions[0]
    options = game.payment_options_for_action(action)
    assert options
    payment = (
        next(option for option in options if option.special_discard is not None)
        if special_discard
        else options[0]
    )
    resolve_activation(game, replace(action, payment=payment))


# ---------------------------------------------------------------------------
# Activated abilities
# ---------------------------------------------------------------------------


def test_red_mage_prevents_selected_forward_from_blocking():
    game = make_game()
    active = game.state.players[0]
    red_mage = add_backup(game, 0, "1-003C")
    active.backups.extend(
        [make_backup("Fire", "T-FIRE-1"), make_backup("Fire", "T-FIRE-2")]
    )
    attacker = add_forward(game, 0, "1-021H")
    blocker = add_forward(game, 1, "1-014C")
    other = add_forward(game, 1, "1-014C")

    select_permanent(game, blocker)
    activate_lua(game, red_mage)

    assert blocker.temporary_keywords["Cannot Block"] == game.state.turn
    assert red_mage.dull

    game.state.attacker = attacker
    game.state.phase = Phase.ATTACK
    game.state.step = Step.BLOCKER_DECLARATION
    legal = game.legal_actions()
    assert Block(1) in legal
    assert Block(0) not in legal
    assert not other.dull
    assert "Cannot Block" not in other.temporary_keywords


def test_ranger_damages_only_a_forward_cost_three_or_less():
    game = make_game()
    active = game.state.players[0]
    ranger = add_backup(game, 0, "1-008C")
    active.backups.extend(
        [make_backup("Fire", "T-FIRE-1"), make_backup("Fire", "T-FIRE-2")]
    )
    cheap = add_forward(game, 1, "1-026C")  # cost 1
    expensive = add_forward(game, 1, "1-021H")  # cost 4

    select_permanent(game, cheap)
    activate_lua(game, ranger)

    assert cheap.damage == 2000
    assert expensive.damage == 0


def test_ranger_has_no_effect_when_only_expensive_forwards_exist():
    game = make_game()
    active = game.state.players[0]
    ranger = add_backup(game, 0, "1-008C")
    active.backups.extend(
        [make_backup("Fire", "T-FIRE-1"), make_backup("Fire", "T-FIRE-2")]
    )
    expensive = add_forward(game, 1, "1-021H")
    game.ability_resolver.target_selector = lambda *_args: None

    activate_lua(game, ranger)

    assert expensive.damage == 0


def test_black_mage_damages_and_moves_itself_to_break_zone():
    game = make_game()
    active = game.state.players[0]
    black_mage = add_backup(game, 0, "1-010C")
    active.backups.append(make_backup("Fire", "T-FIRE-1"))
    target = add_forward(game, 1, "1-014C")

    select_permanent(game, target)
    activate_lua(game, black_mage)

    assert target.damage == 4000
    assert [backup.card.code for backup in active.backups] == ["T-FIRE-1"]
    assert black_mage.card in active.break_zone


def test_orran_special_ability_dulls_all_opponent_forwards():
    game = make_game()
    active, opponent = game.state.players
    orran = add_backup(game, 0, "1-034R")
    active.backups.extend(
        [
            make_backup("Ice", "T-ICE-1"),
            make_backup("Ice", "T-ICE-2"),
            make_backup("Ice", "T-ICE-3"),
        ]
    )
    active.hand = [CARDS.get("1-034R")]
    first = add_forward(game, 1, "1-014C")
    second = add_forward(game, 1, "1-021H")

    activate_lua(game, orran, special_discard=True)

    assert orran.dull
    assert CARDS.get("1-034R") in active.break_zone
    assert first.dull and second.dull
    assert all(forward.dull for forward in opponent.forwards)


def test_orran_special_ability_needs_a_same_name_discard():
    game = make_game()
    active = game.state.players[0]
    add_backup(game, 0, "1-034R")
    active.backups.extend(
        [
            make_backup("Ice", "T-ICE-1"),
            make_backup("Ice", "T-ICE-2"),
            make_backup("Ice", "T-ICE-3"),
        ]
    )
    add_forward(game, 1, "1-014C")

    assert not [
        action
        for action in activated_actions(game)
        if action.ability_id == "1-034R:lua-activated"
    ]


def test_bard_activated_ability_dulls_a_forward():
    game = make_game()
    active = game.state.players[0]
    bard = add_forward(game, 0, "1-035C")
    active.backups.extend(
        [make_backup("Ice", "T-ICE-1"), make_backup("Ice", "T-ICE-2")]
    )
    target = add_forward(game, 1, "1-014C")

    select_permanent(game, target)
    activate_lua(game, bard)

    assert target.dull
    assert bard.dull


def test_dark_knight_damages_all_opponent_forwards_only():
    game = make_game()
    active = game.state.players[0]
    knight = add_forward(game, 0, "1-054C")
    active.backups.extend(
        [make_backup("Ice", "T-ICE-1"), make_backup("Ice", "T-ICE-2")]
    )
    own = add_forward(game, 0, "1-014C")
    first = add_forward(game, 1, "1-014C")
    second = add_forward(game, 1, "1-021H")

    activate_lua(game, knight)

    assert first.damage == 1000
    assert second.damage == 1000
    assert own.damage == 0
    assert not knight.dull


def test_dancer_damages_all_opponent_forwards_for_dull_only():
    game = make_game()
    dancer = add_backup(game, 0, "1-066C")
    first = add_forward(game, 1, "1-014C")
    second = add_forward(game, 1, "1-021H")

    activate_lua(game, dancer)

    assert dancer.dull
    assert first.damage == 1000
    assert second.damage == 1000


def test_vincent_special_ability_deals_damage_for_special_discard():
    game = make_game()
    active = game.state.players[0]
    vincent = add_forward(game, 0, "1-094R")
    active.hand = [CARDS.get("1-094R")]
    target = add_forward(game, 1, "1-014C")

    select_permanent(game, target)
    activate_lua(game, vincent, special_discard=True)

    assert vincent.dull
    assert target.damage == 6000
    assert CARDS.get("1-094R") in active.break_zone


def test_vincent_special_ability_unavailable_without_same_name_discard():
    game = make_game()
    add_forward(game, 0, "1-094R")
    add_forward(game, 1, "1-014C")

    assert not [
        action
        for action in activated_actions(game)
        if action.ability_id == "1-094R:lua-activated"
    ]
    assert game.state.players[0].hand == []


# ---------------------------------------------------------------------------
# Enter-the-field effects
# ---------------------------------------------------------------------------


def test_firion_enters_and_deals_4000_damage():
    game = make_game()
    target = add_forward(game, 1, "1-014C")
    select_permanent(game, target)

    firion = enter_character(game, "1-021H")

    assert target.damage == 4000
    assert firion in game.state.players[0].forwards


def test_chemist_enters_and_dulls_selected_forward():
    game = make_game()
    target = add_forward(game, 1, "1-014C")
    select_permanent(game, target)

    chemist = enter_character(game, "1-031C")

    assert target.dull
    assert chemist in game.state.players[0].backups


def test_gippal_enters_and_buffs_all_own_forwards_until_end_of_turn():
    game = make_game()
    own = add_forward(game, 0, "1-014C")
    opponent = add_forward(game, 1, "1-014C")

    gippal = enter_character(game, "1-101R")

    assert own.power_bonus == 4000
    assert gippal.power_bonus == 4000
    assert opponent.power_bonus == 0

    game._end_turn()
    assert own.power_bonus == 0
    assert gippal.power_bonus == 0


def test_gippal_ex_burst_buffs_own_forwards():
    game = make_game()
    own = add_forward(game, 0, "1-014C")

    assert game._resolve_ex_burst(0, CARDS.get("1-101R"))

    assert own.power_bonus == 4000


def test_nora_searches_hope_on_entry_and_on_ex_burst():
    game = make_game()
    hope = CARDS.get("1-082R")
    game.state.players[0].deck = [hope]

    enter_character(game, "1-079R")

    assert game.state.players[0].hand == [hope]

    ex_game = make_game()
    ex_game.state.players[0].deck = [hope]
    assert ex_game._resolve_ex_burst(0, CARDS.get("1-079R"))
    assert ex_game.state.players[0].hand == [hope]


def test_amodar_searches_lightning_or_snow_on_entry_and_ex_burst():
    snow = CARDS.get("1-043H")
    game = make_game()
    game.state.players[0].deck = [snow]

    enter_character(game, "1-091R")

    assert game.state.players[0].hand == [snow]

    lightning = next(card for card in CARDS if card.name == "Lightning")
    priority_game = make_game()
    priority_game.state.players[0].deck = [snow, lightning]

    def choose_lightning(_game, _player, _source, choices, _requirement, _required):
        return next(card for card in choices if card.name == "Lightning")

    priority_game.search_choice_selector = choose_lightning
    enter_character(priority_game, "1-091R")
    assert priority_game.state.players[0].hand == [lightning]

    ex_game = make_game()
    ex_game.state.players[0].deck = [snow]
    assert ex_game._resolve_ex_burst(0, CARDS.get("1-091R"))
    assert ex_game.state.players[0].hand == [snow]


# ---------------------------------------------------------------------------
# Summon effects
# ---------------------------------------------------------------------------


def test_brynhildr_summon_deals_7000_and_ex_burst_reuses_play_effect():
    game = make_game()
    target = add_forward(game, 1, "1-014C")
    select_permanent(game, target)

    play_summon(game, "1-023R")
    game._apply_rule_processes()

    assert target.damage == 7000
    assert target not in game.state.players[1].forwards
    assert target.card in game.state.players[1].break_zone

    ex_game = make_game()
    ex_target = add_forward(ex_game, 1, "1-014C")
    select_permanent(ex_game, ex_target)
    assert ex_game._resolve_ex_burst(0, CARDS.get("1-023R"))
    assert ex_target.damage == 7000


def test_valefor_returns_all_forwards_to_their_owners_hands():
    game = make_game()
    own = add_forward(game, 0, "1-014C")
    opponent = add_forward(game, 1, "1-021H")

    play_summon(game, "1-062L")

    assert game.state.players[0].forwards == []
    assert game.state.players[1].forwards == []
    assert own.card in game.state.players[0].hand
    assert opponent.card in game.state.players[1].hand


# ---------------------------------------------------------------------------
# Keyword-only and vanilla cards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "code,card_type,cost,power,element",
    [
        ("1-011C", "Backup", 1, 0, "Fire"),
        ("1-025C", "Forward", 2, 5000, "Fire"),
        ("1-026C", "Forward", 1, 3000, "Fire"),
        ("1-040C", "Backup", 1, 0, "Ice"),
        ("1-050C", "Forward", 3, 7000, "Ice"),
        ("1-068C", "Backup", 1, 0, "Wind"),
        ("1-099C", "Forward", 4, 8000, "Earth"),
    ],
)
def test_vanilla_opus1_cards_need_no_script_and_keep_printed_stats(
    code, card_type, cost, power, element
):
    card = CARDS.get(code)

    assert card.text == ""
    assert card.card_type == card_type
    assert card.cost == cost
    assert card.power == power
    assert card.elements == (element,)
    assert get_registry().get(code) is None

    permanent = Permanent(card)
    assert permanent.power == power
    assert permanent.is_forward is (card_type == "Forward")


def test_tifa_has_haste_from_printed_text_and_can_attack_on_entry_turn():
    game = make_game()
    tifa = Permanent(CARDS.get("1-016C"), entered_turn=game.state.turn)
    game.state.players[0].forwards.append(tifa)

    assert get_registry().get("1-016C") is None
    assert has_keyword(tifa, "Haste", game.state.turn)

    game.apply(Attack(0))

    assert tifa.dull
    assert game.state.attacker is tifa


def test_red_xiii_first_strike_deals_damage_before_blocker():
    game = make_game()
    red = add_forward(game, 0, "1-029C")
    blocker = Permanent(make_card("T-BLOCKER", power=4000, cost=2), entered_turn=0)
    game.state.players[1].forwards.append(blocker)

    assert get_registry().get("1-029C") is None
    assert has_keyword(red, "First Strike", game.state.turn)

    game.apply(Attack(0))
    game.apply(Block(0), player_index=1)

    assert blocker not in game.state.players[1].forwards
    assert blocker.card in game.state.players[1].break_zone
    assert red.damage == 0


def test_archer_first_strike_deals_damage_before_blocker():
    game = make_game()
    archer = add_forward(game, 0, "1-087C")
    blocker = Permanent(make_card("T-BLOCKER", power=2000, cost=1), entered_turn=0)
    game.state.players[1].forwards.append(blocker)

    assert get_registry().get("1-087C") is None
    assert has_keyword(archer, "First Strike", game.state.turn)

    game.apply(Attack(0))
    game.apply(Block(0), player_index=1)

    assert blocker not in game.state.players[1].forwards
    assert archer.damage == 0


# ---------------------------------------------------------------------------
# Engine-handled printed block restrictions
# ---------------------------------------------------------------------------


def test_lann_printed_power_block_restrictions_are_enforced_by_the_engine():
    game = make_game()
    lann = Permanent(CARDS.get("1-027H"), entered_turn=0)
    weaker = Permanent(make_card("T-WEAK", power=5000), entered_turn=0)
    stronger = Permanent(make_card("T-STRONG", power=8000), entered_turn=0)

    assert get_registry().get("1-027H") is None
    # Lann cannot be blocked by a Forward with greater power.
    assert game._is_block_legal(lann, weaker)
    assert not game._is_block_legal(lann, stronger)
    # Lann cannot block a Forward with greater power.
    assert game._is_block_legal(weaker, lann)
    assert not game._is_block_legal(stronger, lann)


def test_yuffie_printed_cost_block_restriction_is_enforced_by_the_engine():
    game = make_game()
    yuffie = Permanent(CARDS.get("1-086C"), entered_turn=0)
    cheap = Permanent(make_card("T-CHEAP", cost=2, power=2000), entered_turn=0)
    expensive = Permanent(make_card("T-EXPENSIVE", cost=3, power=2000), entered_turn=0)

    assert get_registry().get("1-086C") is None
    assert game._is_block_legal(yuffie, cheap)
    assert not game._is_block_legal(yuffie, expensive)


def test_red_mage_cannot_block_restriction_expires_at_end_of_turn():
    game = make_game()
    active = game.state.players[0]
    red_mage = add_backup(game, 0, "1-003C")
    active.backups.extend(
        [make_backup("Fire", "T-FIRE-1"), make_backup("Fire", "T-FIRE-2")]
    )
    target = add_forward(game, 1, "1-014C")
    select_permanent(game, target)

    activate_lua(game, red_mage)
    assert target.temporary_keywords["Cannot Block"] == game.state.turn

    game._end_turn()
    assert "Cannot Block" not in target.temporary_keywords


# ---------------------------------------------------------------------------
# Payment / targeting sanity
# ---------------------------------------------------------------------------


def test_non_targeting_activated_abilities_do_not_require_a_forward():
    game = make_game()
    active = game.state.players[0]
    dancer = add_backup(game, 0, "1-066C")
    active.backups.extend([make_backup("Ice", "T-ICE-1")])

    actions = [
        action
        for action in activated_actions(game)
        if action.ability_id == "1-066C:lua-activated"
    ]

    assert actions
    assert actions[0].target is None
    assert dancer is game.resolve_permanent(actions[0].source)
    assert game.state.players[1].forwards == []


def test_activated_ability_cost_uses_generic_cp():
    game = make_game()
    active = game.state.players[0]
    add_backup(game, 0, "1-008C")
    active.backups.extend(
        [
            make_backup("Fire", "T-FIRE-1"),
            make_backup("Ice", "T-ICE-1"),
        ]
    )
    add_forward(game, 1, "1-026C")

    action = next(
        action
        for action in activated_actions(game)
        if action.ability_id == "1-008C:lua-activated"
    )
    payments = game.payment_options_for_action(action)

    assert payments
    generic = next(
        payment
        for payment in payments
        if set(payment.backup_elements) == {"Fire", "Ice"}
    )
    assert generic is not None


# ---------------------------------------------------------------------------
# 1-049C Time Mage: "Choose 1 Forward. It cannot attack this turn."
# ---------------------------------------------------------------------------


def _time_mage_game():
    game = make_game()
    mage = add_backup(game, 0, "1-049C")
    game.state.players[0].backups.extend(
        [make_backup("Ice", "T-ICE-1"), make_backup("Ice", "T-ICE-2")]
    )
    return game, mage


def test_time_mage_cost_and_printed_clause():
    registry = get_registry()
    script = registry.get("1-049C")
    assert script is not None
    ability = script.activated
    assert list(ability.cp_cost) == ["Ice"]
    assert ability.dull_source


def test_time_mage_blocks_own_and_opponent_forward_attacks_only_this_turn():
    game, mage = _time_mage_game()
    mine = add_forward(game, 0, "1-014C")
    other = add_forward(game, 0, "1-014C")
    select_permanent(game, mine)
    activate_lua(game, mage)

    assert mage.dull
    assert mine.temporary_keywords["Cannot Attack"] == game.state.turn
    assert "Cannot Attack" not in other.temporary_keywords
    assert not game._can_attack(mine)
    assert game._can_attack(other)
    game.state.phase = Phase.ATTACK
    attacks = game._attack_actions()
    assert Attack(0) not in attacks and Attack(1) in attacks

    # Opponent Forward is restricted for this turn, but is not attacking now.
    game._end_turn()
    assert "Cannot Attack" not in mine.temporary_keywords


def test_time_mage_overrides_haste_brave_and_attack_limit_and_parties():
    game, mage = _time_mage_game()
    forward = add_forward(game, 0, "1-021H")
    other = add_forward(game, 0, "1-014C")
    forward.attack_limit = 3
    forward.temporary_keywords["Haste"] = game.state.turn
    forward.temporary_keywords["Brave"] = game.state.turn
    forward.entered_turn = game.state.turn
    select_permanent(game, forward)
    activate_lua(game, mage)

    assert not game._can_attack(forward)
    assert not any(
        0 in action.forward_indices for action in game._party_attack_actions()
    )
    with pytest.raises(Exception):
        game.step(PartyAttack((0, 1)))
    assert game._can_attack(other)


def test_time_mage_after_attack_prevents_future_attacks_only():
    game, mage = _time_mage_game()
    forward = add_forward(game, 0, "1-021H")
    forward.attack_limit = 2
    forward.attacked_turn = game.state.turn
    forward.attacks_this_turn = 1
    select_permanent(game, forward)
    activate_lua(game, mage)
    assert forward.attacks_this_turn == 1
    assert not game._can_attack(forward)


def test_time_mage_no_target_is_noop_and_restriction_not_persistent():
    game, mage = _time_mage_game()
    activate_lua(game, mage)  # no Forwards anywhere
    assert mage.dull

    game2, mage2 = _time_mage_game()
    target = add_forward(game2, 0, "1-014C")
    select_permanent(game2, target)
    activate_lua(game2, mage2)
    game2._end_turn()
    game2._end_turn()
    target.dull = False
    target.entered_turn = 0
    assert game2._can_attack(target)
    assert "Cannot Attack" not in target.temporary_keywords


def test_time_mage_target_can_still_block():
    game, mage = _time_mage_game()
    attacker = add_forward(game, 0, "1-021H")
    blocker = add_forward(game, 1, "1-014C")
    select_permanent(game, blocker)
    activate_lua(game, mage)
    assert game._is_block_legal(attacker, blocker)
