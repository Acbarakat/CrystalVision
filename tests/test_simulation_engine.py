"""Core rules tests for the basic FFTCG engine."""

import pytest
from dataclasses import replace

from crystalvision.simulation.decks import load_deck
from crystalvision.simulation.engine.actions import (
    Attack,
    Block,
    DiscardToHandLimit,
    EndTurn,
    Pass,
    PartyAttack,
    Payment,
    PlayCard,
)
from crystalvision.simulation.engine.agents import HumanAgent, RandomAgent
from crystalvision.simulation.engine.cards import Card, deck_cards, load_card_database
from crystalvision.simulation.engine.rules import Game, GameRules, IllegalAction
from crystalvision.simulation.engine.state import Permanent, Phase, Step


def make_card(
    code: str,
    card_type: str = "Forward",
    element: str = "Fire",
    cost: int = 1,
    power: int = 1000,
    text: str = "",
    multicard: bool = False,
) -> Card:
    return Card(
        code=code,
        name=code,
        elements=(element,),
        cost=cost,
        power=power,
        card_type=card_type,
        text=text,
        multicard=multicard,
    )


def make_deck(prefix: str, size: int = 50) -> list[Card]:
    return [make_card(f"{prefix}-{index:03}") for index in range(size)]


def make_game(seed: int = 1) -> Game:
    return Game([make_deck("A"), make_deck("B")], seed=seed)


def test_card_database_loads_committed_csv():
    from crystalvision.simulation.engine.cards import DEFAULT_CSV

    database = load_card_database(DEFAULT_CSV)

    assert len(database) > 1000
    auron = database.get("1-001H")
    assert auron.name == "Auron"
    assert auron.card_type == "Forward"
    assert auron.cost == 6
    assert auron.elements == ("Fire",)
    assert auron.power == 9000
    assert auron.job == "Guardian"
    assert auron.categories == ("X",)
    assert auron.rarity == "H"
    assert auron.set_name
    assert auron.ex_burst is False
    assert auron.multicard is False
    assert auron.generic is False
    assert auron.is_multielement is False
    assert auron.is_light_or_dark is False


def test_card_anatomy_multielement():
    from crystalvision.simulation.engine.cards import DEFAULT_CSV

    database = load_card_database(DEFAULT_CSV)
    multi = next(card for card in database if card.is_multielement and card.cost)

    assert len(multi.elements) > 1
    assert all(
        element
        in {"Fire", "Ice", "Wind", "Earth", "Lightning", "Water", "Light", "Dark"}
        for element in multi.elements
    )


def test_card_anatomy_flags():
    from crystalvision.simulation.engine.cards import DEFAULT_CSV

    database = load_card_database(DEFAULT_CSV)
    generic = next(card for card in database if card.generic)
    special = next(card for card in database if card.sability)
    light = next(card for card in database if card.is_light_or_dark)

    assert generic.multicard is True
    assert special.sability is True
    assert "《S》" in special.text
    assert light.elements[0] in ("Light", "Dark")


def test_deck_cards_resolve_from_example_deck():
    deck = load_deck("2016_FFVII")
    cards = deck_cards(deck["code"].tolist())

    assert len(cards) == 50
    assert all(card.code == code for card, code in zip(cards, deck["code"]))


def test_setup_draws_opening_hands_and_first_player_draws_one():
    game = make_game()

    assert [len(player.hand) for player in game.state.players] == [6, 5]
    assert [len(player.deck) for player in game.state.players] == [44, 45]
    assert game.state.phase is Phase.MAIN_1


def test_offer_mulligans_asks_the_first_player_first_and_only_before_start():
    game = Game(
        [make_deck("A"), make_deck("B")], seed=1, auto_start=False, first_player=1
    )
    asked = []

    class Agent:
        def __init__(self, answer):
            self.answer = answer

        def choose_mulligan(self, game, player_index):
            asked.append(player_index)
            return self.answer

    hand = [card.code for card in game.state.players[1].hand]
    took = game.offer_mulligans([object(), Agent(True)])  # no hook: keeps
    assert took == [False, True]
    assert asked == [1]
    assert [card.code for card in game.state.players[1].deck[-5:]] == hand
    with pytest.raises(IllegalAction):  # one mulligan per player
        game.offer_mulligans(Agent(True))
    asked.clear()
    keeper = Game([make_deck("A"), make_deck("B")], seed=1, auto_start=False)
    assert keeper.offer_mulligans(Agent(False)) == [False, False]
    assert asked == [0, 1]  # one agent can decide for both seats


def test_human_agent_mulligan_prompt(monkeypatch, capsys):
    game = Game([make_deck("A"), make_deck("B")], seed=1, auto_start=False)
    answers = iter(["maybe", "M", "k"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(answers))
    assert HumanAgent().choose_mulligan(game, 0) is True  # asks again after "maybe"
    assert HumanAgent().choose_mulligan(game, 1) is False
    out = capsys.readouterr().out
    assert "Opening hand of" in out and "Answer k (keep) or m (mulligan)." in out


def test_mulligan_before_start():
    game = Game([make_deck("A"), make_deck("B")], seed=1, auto_start=False)

    game.mulligan(0)
    assert len(game.state.players[0].hand) == 5
    assert len(game.state.players[0].deck) == 45
    with pytest.raises(IllegalAction):
        game.mulligan(0)

    game.start()
    assert game.state.phase is Phase.MAIN_1


def test_second_player_draws_two():
    game = make_game()

    game.apply(EndTurn())
    # The first player drew 1 (6 cards) and must discard down to 5 (9.5.1.2).
    game.apply(game.legal_actions()[0])

    assert len(game.state.players[1].hand) == 7


def test_play_forward_dulls_matching_backup():
    game = make_game()
    player = game.active_player()
    forward = make_card("FWD", cost=1, element="Fire")
    player.hand = [forward]
    player.backups = [
        Permanent(make_card("BK-FIRE", card_type="Backup", element="Fire")),
        Permanent(make_card("BK-ICE", card_type="Backup", element="Ice")),
    ]

    payment = game.payment_options(0)[0]
    assert payment.backups == (0,)
    assert payment.backup_elements == ("Fire",)
    assert payment.spent_cp == ("Fire",)

    game.apply(PlayCard(0, payment))

    assert player.hand == []
    assert [played.card.code for played in player.forwards] == ["FWD"]
    assert player.backups[0].dull is True
    assert player.backups[1].dull is False


def test_backup_enters_dull():
    game = make_game()
    player = game.active_player()
    player.hand = [make_card("BK", card_type="Backup", cost=0)]
    player.backups = []

    game.apply(PlayCard(0, Payment()))

    assert len(player.backups) == 1
    assert player.backups[0].dull is True


def test_discard_gives_two_cp():
    game = make_game()
    player = game.active_player()
    card = make_card("FIRE2", cost=2, element="Fire")
    spare = make_card("SPARE", element="Fire")
    player.hand = [card, spare]
    player.backups = []

    payment = game.payment_options(0)[0]
    assert payment.discards == (1,)
    assert payment.discard_elements == ("Fire",)
    assert payment.spent_cp == ("Fire", "Fire")

    game.apply(PlayCard(0, payment))

    assert [played.card.code for played in player.forwards] == ["FIRE2"]
    assert player.hand == []


def test_element_requirement_rejects_wrong_backup():
    game = make_game()
    player = game.active_player()
    fire_card = make_card("FIRE", cost=3, element="Fire")
    player.hand = [fire_card, make_card("SPARE", element="Fire")]
    player.backups = [Permanent(make_card("BK-ICE", card_type="Backup", element="Ice"))]

    wrong = Payment(backups=(0,), backup_elements=("Ice",), spent_cp=("Ice",))
    valid = Payment(
        backups=(0,),
        discards=(1,),
        backup_elements=("Ice",),
        discard_elements=("Fire",),
        spent_cp=("Fire", "Fire", "Ice"),
    )
    assert game.can_pay(fire_card, wrong) is False
    assert game.can_pay(fire_card, valid) is True


def test_unblocked_attack_deals_damage():
    game = make_game()
    player = game.active_player()
    opponent = game.opponent()
    forward = Permanent(make_card("ATK", power=5000), entered_turn=0)
    player.forwards = [forward]

    game.apply(Attack(0))
    game.apply(Pass())

    assert opponent.damage == 1
    assert forward.dull is True


def test_weaker_blocker_breaks():
    game = make_game()
    player = game.active_player()
    opponent = game.opponent()
    attacker = Permanent(make_card("ATK", power=5000), entered_turn=0)
    blocker = Permanent(make_card("BLK", power=1000))
    player.forwards = [attacker]
    opponent.forwards = [blocker]

    game.apply(Attack(0))
    game.apply(Block(0))

    assert opponent.forwards == []
    assert [card.code for card in opponent.break_zone] == ["BLK"]
    assert player.forwards == [attacker]


def test_blocked_attack_logs_blocker_attacker_and_damage_sources():
    game = make_game()
    player = game.active_player()
    opponent = game.opponent()
    attacker = Permanent(make_card("ATK", power=3000), entered_turn=0)
    blocker = Permanent(make_card("BLK", power=4000))
    player.forwards = [attacker]
    opponent.forwards = [blocker]

    game.apply(Attack(0))
    game.apply(Block(0))

    log = "\n".join(game.state.log)
    assert "BLK BLK (Forward) blocks ATK ATK (Forward)" in log
    assert (
        "BLK BLK (Forward) takes 3000 damage from ATK ATK (Forward) "
        "[3000 requested; 3000 applied]" in log
    )
    assert (
        "ATK ATK (Forward) takes 4000 damage from BLK BLK (Forward) "
        "[4000 requested; 4000 applied]" in log
    )


def test_party_attack_requires_same_element_by_default():
    game = make_game()
    first = Permanent(make_card("A", element="Fire", power=1000), entered_turn=0)
    second = Permanent(make_card("B", element="Ice", power=2000), entered_turn=0)
    game.active_player().forwards = [first, second]
    party = PartyAttack((0, 1))
    phase_before = game.state.phase
    log_before = list(game.state.log)

    assert party not in game.legal_actions()
    with pytest.raises(IllegalAction, match="same Element"):
        game.apply(party)

    assert game.state.phase == phase_before
    assert game.state.log == log_before
    assert game.state.attacker is None
    assert game.state.party == []


def test_party_attack_any_element_printed_exception_permits_mixed_elements():
    game = make_game()
    first = Permanent(
        make_card(
            "A",
            element="Fire",
            power=1000,
            text="A can form a party with Forwards of any Element.",
        ),
        entered_turn=0,
    )
    second = Permanent(make_card("B", element="Ice", power=2000), entered_turn=0)
    game.active_player().forwards = [first, second]
    party = PartyAttack((0, 1))

    assert party in game.legal_actions()
    game.apply(party)


def test_party_attack_script_flag_permits_mixed_elements(monkeypatch):
    game = make_game()
    first = Permanent(make_card("A", element="Fire"), entered_turn=0)
    second = Permanent(make_card("B", element="Ice"), entered_turn=0)
    game.active_player().forwards = [first, second]
    monkeypatch.setattr(
        game,
        "_script_flag",
        lambda _member, flag: flag == "party_any_element",
    )

    assert game._party_element_requirement_met([first, second])


def test_party_attack_printed_restricted_any_element_exceptions_match_subset():
    cards = load_card_database()
    game = make_game()
    setzer = Permanent(cards.get("20-030R"), entered_turn=0)  # Category VI
    category_vi = Permanent(
        replace(cards.get("1-014C"), elements=("Fire",), categories=("VI",)),
        entered_turn=0,
    )
    game.active_player().forwards = [setzer, category_vi]

    assert setzer.card.elements != category_vi.card.elements
    assert game._party_element_requirement_met([setzer, category_vi])
    assert not game._party_element_requirement_met(
        [
            setzer,
            Permanent(
                replace(category_vi.card, categories=()),
                entered_turn=0,
            ),
        ]
    )


def test_party_attack_printed_job_any_element_exception_requires_matching_job():
    game = make_game()
    source = Permanent(
        make_card(
            "SOURCE",
            text=(
                "The [[i]]Job Warrior of Light[[/]] Forwards you control "
                "can form a party with [[i]]Job Warrior of Light[[/]] "
                "Forwards of any Element."
            ),
        ),
        entered_turn=0,
    )
    warrior_fire = Permanent(
        replace(make_card("A", element="Fire"), job="Warrior of Light"),
        entered_turn=0,
    )
    warrior_ice = Permanent(
        replace(make_card("B", element="Ice"), job="Warrior of Light"),
        entered_turn=0,
    )
    game.active_player().forwards = [source, warrior_fire, warrior_ice]

    assert game._party_element_requirement_met([warrior_fire, warrior_ice])
    assert not game._party_element_requirement_met(
        [
            warrior_fire,
            Permanent(
                replace(make_card("C", element="Wind"), job="Knight"),
                entered_turn=0,
            ),
        ]
    )


def test_party_attack_conditional_any_element_wording_is_not_unconditional():
    game = make_game()
    first = Permanent(
        make_card(
            "A",
            element="Fire",
            power=1000,
            text=(
                "When A enters the field, the Forwards you control can form "
                "a party with Forwards of any Element this turn."
            ),
        ),
        entered_turn=0,
    )
    second = Permanent(make_card("B", element="Ice", power=2000), entered_turn=0)
    game.active_player().forwards = [first, second]

    assert PartyAttack((0, 1)) not in game.legal_actions()


def test_party_attack_damage_log_lists_all_sources_and_contributions():
    game = make_game()
    first = Permanent(make_card("A", power=1000), entered_turn=0)
    second = Permanent(make_card("B", power=2000), entered_turn=0)
    blocker = Permanent(make_card("BLK", power=1000))
    game.active_player().forwards = [first, second]
    game.opponent().forwards = [blocker]

    game.apply(PartyAttack((0, 1)))
    game.apply(Block(0))

    log = "\n".join(game.state.log)
    assert (
        "BLK BLK (Forward) blocks party attack by A A (Forward), B B (Forward)" in log
    )
    assert (
        "BLK BLK (Forward) takes 3000 damage from party attack by "
        "A A (Forward) (1000 power), B B (Forward) (2000 power) "
        "[3000 requested; 3000 applied]" in log
    )


def test_prevented_forward_damage_logs_requested_and_applied():
    game = make_game()
    player = game.active_player()
    opponent = game.opponent()
    attacker = Permanent(make_card("ATK", power=3000), entered_turn=0)
    blocker = Permanent(make_card("BLK", power=4000))
    blocker.next_damage_zero_turn = game.state.turn
    player.forwards = [attacker]
    opponent.forwards = [blocker]

    game.apply(Attack(0))
    game.apply(Block(0))

    assert (
        "BLK BLK (Forward) takes 0 damage from ATK ATK (Forward) "
        "[3000 requested; 0 applied]" in "\n".join(game.state.log)
    )


def test_printed_effect_damage_logs_source_ability_target_and_amount():
    from crystalvision.simulation.engine.abilities import LuaEffectContext

    game = make_game()
    source = Permanent(
        make_card(
            "SRC",
            text="[[s]]Printed Ability[[/]] 《S》: Deal it 1500 damage.",
        ),
        entered_turn=0,
    )
    first_target = Permanent(make_card("TGT1", power=5000))
    second_target = Permanent(make_card("TGT2", power=5000))
    game.state.turn_player = 0
    game.state.players[0].forwards = [source]
    game.state.players[1].forwards = [first_target, second_target]
    context = LuaEffectContext(game, 0, source)

    context.deal_damage_opponent_forwards(1500)

    log = "\n".join(game.state.log)
    for target in ("TGT1", "TGT2"):
        assert (
            f"SRC SRC - Printed Ability: deals damage to "
            f"{target} {target} (Forward) [1500 requested; 1500 applied]" in log
        )


def test_block_decision_belongs_to_defender_and_obeys_block_limits():
    game = make_game()
    attacker = Permanent(
        make_card(
            "LIMITED-ATTACKER",
            power=5000,
            text="This Forward cannot be blocked by a Forward of cost 4 or more.",
        ),
        entered_turn=0,
    )
    expensive = Permanent(
        make_card("EXPENSIVE-BLOCKER", cost=4, power=6000), entered_turn=0
    )
    eligible = Permanent(
        make_card("ELIGIBLE-BLOCKER", cost=3, power=4000), entered_turn=0
    )
    game.active_player().forwards = [attacker]
    game.opponent().forwards = [expensive, eligible]
    game.state.attacker = attacker
    game.state.phase = Phase.ATTACK
    game.state.step = Step.BLOCKER_DECLARATION

    assert game.decision_player == 1
    assert game.legal_actions() == [Block(1), Pass()]
    with pytest.raises(IllegalAction, match="wrong player"):
        game.apply(Block(1), player_index=0)
    assert game.state.attacker is attacker
    assert game.state.blocker is None

    game.apply(Block(1), player_index=1)
    assert game.state.attacker is None
    assert game.state.blocker is None


def test_invalid_block_declaration_leaves_combat_state_unchanged():
    game = make_game()
    attacker = Permanent(make_card("ATTACKER", power=5000), entered_turn=0)
    blocker = Permanent(make_card("BLOCKER", power=5000), dull=True, entered_turn=0)
    game.active_player().forwards = [attacker]
    game.opponent().forwards = [blocker]
    game.state.attacker = attacker
    game.state.phase = Phase.ATTACK
    game.state.step = Step.BLOCKER_DECLARATION

    with pytest.raises(IllegalAction):
        game.apply(Block(0), player_index=1)

    assert game.state.attacker is attacker
    assert game.state.blocker is None
    assert blocker.dull


@pytest.mark.parametrize("restriction", ["Cannot Block", "Cannot Be Blocked"])
def test_temporary_block_restrictions_are_enforced(restriction):
    game = make_game()
    attacker = Permanent(make_card("ATTACKER", power=5000), entered_turn=0)
    blocker = Permanent(make_card("BLOCKER", power=5000), entered_turn=0)
    game.active_player().forwards = [attacker]
    game.opponent().forwards = [blocker]
    game.state.attacker = attacker
    game.state.phase = Phase.ATTACK
    game.state.step = Step.BLOCKER_DECLARATION
    (blocker if restriction == "Cannot Block" else attacker).temporary_keywords[
        restriction
    ] = game.state.turn

    assert game.legal_actions() == [Pass()]


def test_first_strike_survives_equal_power_block():
    game = make_game()
    player = game.active_player()
    opponent = game.opponent()
    attacker = Permanent(
        make_card("ATK", power=3000, text="First Strike"), entered_turn=0
    )
    blocker = Permanent(make_card("BLK", power=3000))
    player.forwards = [attacker]
    opponent.forwards = [blocker]

    game.apply(Attack(0))
    game.apply(Block(0))

    assert opponent.forwards == []
    assert player.forwards == [attacker]


def test_party_first_strike_requires_every_attacker():
    def party_with_second_strike(second_text: str) -> str:
        game = make_game()
        first = Permanent(
            make_card("A", power=1000, text="First Strike"), entered_turn=0
        )
        second = Permanent(make_card("B", power=2000, text=second_text), entered_turn=0)
        blocker = Permanent(make_card("BLK", power=1000))
        game.active_player().forwards = [first, second]
        game.opponent().forwards = [blocker]

        game.apply(PartyAttack((0, 1)))
        game.apply(Block(0))
        return "\n".join(game.state.log)

    counter_damage = (
        "A A (Forward) takes 1000 damage from BLK BLK (Forward) "
        "[1000 requested; 1000 applied]"
    )
    assert counter_damage in party_with_second_strike("")  # normal damage order
    full_strike_log = party_with_second_strike("First Strike")
    assert counter_damage not in full_strike_log  # blocker breaks first


def test_brave_does_not_dull_but_still_attacks_once():
    game = make_game()
    player = game.active_player()
    forward = Permanent(make_card("BRAVE", text="Brave"), entered_turn=0)
    player.forwards = [forward]

    game.apply(Attack(0))
    game.apply(Pass())

    assert forward.dull is False
    assert Attack(0) not in game.legal_actions()


def test_seven_damage_wins():
    game = make_game()
    player = game.active_player()
    opponent = game.opponent()
    player.forwards = [Permanent(make_card("ATK", power=5000), entered_turn=0)]
    opponent.damage_zone = [make_card(f"D{index}") for index in range(6)]

    game.apply(Attack(0))
    game.apply(Pass())

    assert opponent.damage == 7
    assert game.state.winner == 0


def _end_turn_with_hand(count: int, seed: int = 1):
    game = make_game(seed)
    player = game.active_player()
    player.hand = [make_card(f"H{index}") for index in range(count)]
    game.apply(EndTurn())
    return game, player


def test_end_phase_discard_is_the_turn_players_choice_and_clears_damage():
    game = make_game()
    player = game.active_player()
    forward = Permanent(make_card("SURVIVOR", power=5000), damage=1000)
    player.forwards = [forward]
    player.hand = [make_card(f"H{index}") for index in range(7)]

    game.apply(EndTurn())

    # 9.5.1.2: paused in the End Phase; nothing discarded yet, turn not over.
    assert game.state.turn == 1 and game.state.phase is Phase.END
    assert len(player.hand) == 7 and forward.damage == 1000
    actions = game.legal_actions()
    assert game.decision_player == 0
    assert len(actions) == 21  # C(7, 2)
    assert all(isinstance(a, DiscardToHandLimit) for a in actions)
    assert {len(a.hand_indices) for a in actions} == {2}

    game.apply(DiscardToHandLimit((1, 4)), player_index=0)

    assert [c.code for c in player.hand] == ["H0", "H2", "H3", "H5", "H6"]
    assert sorted(c.code for c in player.break_zone) == ["H1", "H4"]
    assert forward.damage == 0
    assert game.state.turn == 2 and not game.state.hand_discard_pending


@pytest.mark.parametrize("count", [0, 3, 5])
def test_no_discard_choice_at_or_under_the_hand_limit(count):
    game, player = _end_turn_with_hand(count)
    assert game.state.turn == 2
    assert len(player.hand) == count
    assert not player.break_zone
    assert not any(isinstance(a, DiscardToHandLimit) for a in game.legal_actions())


def test_discard_choice_rejects_wrong_sizes_and_other_player():
    game, player = _end_turn_with_hand(7)
    for bad in [(), (0,), (0, 1, 2), (0, 0), (0, 9)]:
        with pytest.raises(IllegalAction):
            game.apply(DiscardToHandLimit(bad))
    with pytest.raises(IllegalAction):
        game.apply(DiscardToHandLimit((0, 1)), player_index=1)
    with pytest.raises(IllegalAction):
        game.apply(EndTurn())
    assert len(player.hand) == 7 and game.state.turn == 1
    game.apply(DiscardToHandLimit((5, 6)))
    # Cleanup ran once: no re-offer, next turn belongs to the opponent.
    assert game.state.turn == 2 and game.state.turn_player == 1
    assert not any(isinstance(a, DiscardToHandLimit) for a in game.legal_actions())


def test_discard_choice_respects_the_configured_hand_limit():
    game = Game([make_deck("A"), make_deck("B")], seed=1, rules=GameRules(hand_limit=3))
    game.active_player().hand = [make_card(f"H{index}") for index in range(5)]
    game.apply(EndTurn())
    assert {len(a.hand_indices) for a in game.legal_actions()} == {2}


def test_random_agent_discards_seeded_valid_subset_and_game_continues():
    results = []
    for _ in range(2):
        game, player = _end_turn_with_hand(8)
        agent = RandomAgent(seed=7)
        game.apply(agent.choose(game, game.legal_actions()))
        results.append(sorted(c.code for c in player.break_zone))
        assert len(player.hand) == 5 and len(results[-1]) == 3
        assert game.state.turn == 2
    assert results[0] == results[1]


def test_random_self_play_with_oversized_hands_terminates():
    game = make_game(3)
    for player in game.state.players:
        player.hand = [make_card(f"X{index}") for index in range(9)]
    game.play_out(RandomAgent(seed=3), max_steps=400)
    assert game.state.turn > 1
    assert all(len(p.hand) <= 12 for p in game.state.players)


def test_backup_limit_breaks_extra():
    game = make_game()
    player = game.active_player()
    player.backups = [
        Permanent(make_card(f"BK{index}", card_type="Backup")) for index in range(5)
    ]

    # Normal printed Backup play at capacity isn't legal; an effect placing an
    # extra Backup reaches CR 12.4.8 reduction instead.
    game.deploy_card(player, make_card("BK-NEW", card_type="Backup", cost=0))

    assert len(player.backups) == 5
    assert len(player.break_zone) == 1


def test_name_limit_breaks_duplicates():
    game = make_game()
    player = game.active_player()
    duplicate = make_card("SAME", power=1000)
    player.forwards = [Permanent(duplicate), Permanent(duplicate)]
    player.hand = [make_card("TRIGGER", card_type="Backup", cost=0)]

    game.apply(PlayCard(0, Payment()))

    assert player.forwards == []
    assert len(player.break_zone) >= 2


def test_duplicate_non_generic_name_not_legal():
    """A non-generic name already on your field can't be deployed again."""
    game = make_game()
    player = game.active_player()
    existing = make_card("AURON", multicard=False)
    player.forwards = [Permanent(existing)]
    player.hand = [
        Card(
            code="AURON-REPRINT",
            name="AURON",
            elements=("Fire",),
            cost=0,
            power=1000,
            card_type="Forward",
            multicard=False,
        )
    ]

    assert not any(isinstance(action, PlayCard) for action in game.legal_actions()), (
        "duplicate non-generic name should not be a legal play"
    )


def test_duplicate_non_generic_name_not_legal_same_code():
    game = make_game()
    player = game.active_player()
    player.forwards = [Permanent(make_card("SAME"))]
    player.hand = [make_card("SAME", cost=0)]

    assert not any(isinstance(action, PlayCard) for action in game.legal_actions())


def test_bahamut_forward_does_not_block_bahamut_summon():
    """Only same-name CHARACTERS count; a Summon can be played anyway."""
    game = make_game()
    player = game.active_player()
    player.forwards = [Permanent(make_card("12-014R", power=8000))]
    # same name "Bahamut", different type (Summon); make a real name match
    player.forwards[0] = Permanent(
        Card("12-014R", "Bahamut", ("Fire",), 4, 8000, "Forward")
    )
    player.hand = [Card("1-018L", "Bahamut", ("Fire",), 0, 0, "Summon")]

    assert any(isinstance(action, PlayCard) for action in game.legal_actions())


def test_duplicate_character_name_still_blocked():
    game = make_game()
    player = game.active_player()
    player.forwards = [Permanent(Card("A", "X", ("Fire",), 1, 1000, "Forward"))]
    player.hand = [Card("B", "X", ("Fire",), 0, 1000, "Forward")]

    assert not any(isinstance(action, PlayCard) for action in game.legal_actions())


def test_generic_icon_is_exempt_from_name_limit():
    game = make_game()
    player = game.active_player()
    player.forwards = [
        Permanent(make_card("SAME")),
        Permanent(make_card("SAME", multicard=True)),
        Permanent(make_card("SAME", multicard=True)),
    ]
    player.hand = [make_card("TRIGGER", card_type="Backup", cost=0)]

    game.apply(PlayCard(0, Payment()))

    # A non-generic card may coexist with generic same-name cards (7.7.3.1).
    assert len(player.forwards) == 3
    assert sum(1 for permanent in player.forwards if not permanent.card.generic) == 1


def test_non_generic_duplicates_all_break():
    game = make_game()
    player = game.active_player()
    player.forwards = [
        Permanent(make_card("SAME")),
        Permanent(make_card("SAME")),
        Permanent(make_card("SAME", multicard=True)),
    ]
    player.hand = [make_card("TRIGGER", card_type="Backup", cost=0)]

    game.apply(PlayCard(0, Payment()))

    assert [permanent.card.code for permanent in player.forwards] == ["SAME"]
    assert player.forwards[0].card.generic is True


def test_deck_out_loses_on_draw():
    game = make_game()
    opponent = game.opponent()
    opponent.deck.clear()

    game.apply(EndTurn())
    game.apply(game.legal_actions()[0])  # hand-limit discard (9.5.1.2)

    assert game.state.winner == 0


def test_zero_power_permanent_breaks_as_rule_process():
    game = make_game()
    player = game.active_player()
    player.forwards = [Permanent(make_card("ZERO", power=0))]
    player.hand = [make_card("TRIGGER", card_type="Backup", cost=0)]

    game.apply(PlayCard(0, Payment()))

    assert player.forwards == []
    assert "ZERO" in [card.code for card in player.break_zone]


def test_simultaneous_seven_damage_is_draw():
    game = make_game()
    for player in game.state.players:
        player.damage_zone = [make_card(f"{player.name}-{index}") for index in range(7)]

    game.apply(EndTurn())

    assert game.state.draw is True


def test_human_agent_chooses_by_index(monkeypatch):
    agent = HumanAgent()
    game = make_game()
    actions = [Pass(), EndTurn()]
    monkeypatch.setattr("builtins.input", lambda prompt: "1")

    assert agent.choose(game, actions) == actions[1]


def test_pygame_renderer_human_mode(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pytest.importorskip("pygame")
    from crystalvision.simulation.engine.render import PygameRenderer

    game = make_game()
    renderer = PygameRenderer(game, render_mode="human", screen_height=400)
    try:
        assert renderer.render() is None
        assert renderer.handle_events() is True
    finally:
        renderer.close()


def test_pygame_renderer_rgb_array(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pytest.importorskip("pygame")
    import pygame

    from crystalvision.simulation.engine.render import PygameRenderer

    game = make_game()
    renderer = PygameRenderer(game, render_mode="rgb_array", screen_height=400)
    try:
        # rgb_array must not create a display.
        assert pygame.display.get_surface() is None

        frame = renderer.render()
        # screen_width = 400/20 + 3.5 * 400/2 = 720
        assert frame.shape == (400, 720, 3)
        # Channel order is RGB: the corner is the green table color.
        assert tuple(frame[0, 0]) == (7, 99, 36)
    finally:
        renderer.close()


def test_engine_render_import_does_not_import_pygame():
    import subprocess
    import sys

    code = (
        "import sys; import crystalvision.simulation.engine.render; "
        "assert 'pygame' not in sys.modules, "
        "sorted(m for m in sys.modules if 'pygame' in m); print('ok')"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )

    assert result.returncode == 0, result.stderr


def test_renderer_placeholder_for_missing_card(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pytest.importorskip("pygame")
    from crystalvision.simulation.render import FFTCGRender

    renderer = FFTCGRender(400, render_mode="rgb_array")

    source = renderer.get_card_source("ZZ-NOPE")
    assert source.get_size() == (179, 250)

    scaled = renderer.get_card_image("ZZ-NOPE")
    assert scaled.get_height() == renderer.tile_size
    # Repeated calls return equal-sized copies, not a growing cached surface.
    assert renderer.get_card_image("ZZ-NOPE").get_size() == scaled.get_size()


def test_pettingzoo_env_plays(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pytest.importorskip("pettingzoo")
    from crystalvision.simulation.envs.pettingzoo import env

    decks = [
        deck_cards(load_deck("2016_FFVII")["code"].tolist()),
        deck_cards(load_deck("2016_FFX")["code"].tolist()),
    ]
    aec = env(decks, render_mode="rgb_array", seed=11, rules=GameRules(max_turns=50))
    aec.reset(seed=11)

    steps = 0
    for agent in aec.agent_iter(max_iter=2000):
        _, _, termination, truncation, _ = aec.last()
        if termination or truncation:
            aec.step(None)
            continue
        obs = aec.observe(agent)
        mask = obs["action_mask"]
        legal = [index for index, allowed in enumerate(mask) if allowed]
        assert legal, "agent should have legal actions"
        frame = aec.render()
        assert frame.shape == (1200, 2160, 3)
        aec.step(legal[0])
        steps += 1
    aec.close()

    assert steps > 0
    assert aec.game.over


def test_cli_random_game(capsys):
    from crystalvision.simulate import main

    exit_code = main(["2016_FFVII", "2016_FFX", "--seed", "3"])
    output = capsys.readouterr().out

    assert exit_code == 0
    assert "wins" in output or "Draw" in output


def test_cli_showdown_starts_one_damage_from_defeat():
    from crystalvision.simulate import _start_showdown, build_parser

    args = build_parser().parse_args(["2016_FFVII", "2016_FFX", "--showdown"])
    assert args.showdown is True

    game = Game([make_deck("A"), make_deck("B")], seed=3, auto_start=False)
    _start_showdown(game)

    assert [player.damage for player in game.state.players] == [6, 6]
    assert all(player.damage_zone for player in game.state.players)
    assert game.state.turn == 1


def test_random_game_terminates():
    decks = [
        deck_cards(load_deck("2016_FFVII")["code"].tolist()),
        deck_cards(load_deck("2016_FFX")["code"].tolist()),
    ]
    game = Game(decks, seed=7, rules=GameRules(max_turns=100))

    winner = game.play_out(RandomAgent(seed=7))

    assert game.over
    assert winner in (0, 1) or game.state.draw


def _block_step_game(defender_damage, blockers):
    """Defender holds the block decision against one attacking Forward."""
    game = make_game()
    attacker = Permanent(make_card("ATK", power=5000), entered_turn=0)
    game.active_player().forwards = [attacker]
    game.opponent().forwards = blockers
    game.opponent().damage_zone = [make_card("DMG")] * defender_damage
    game.state.attacker = attacker
    game.state.phase = Phase.ATTACK
    game.state.step = Step.BLOCKER_DECLARATION
    return game


def _attack_and_resolve(game, agent):
    """Attack as the turn player; ``agent`` makes the defender's choices."""
    turn = game.state.turn
    game.apply(Attack(0))
    chosen = []
    while not game.over and game.state.turn == turn:
        actions = game.legal_actions()
        if game.decision_player == game.state.turn_player:
            # Keep attacking so the defender's response windows are reached.
            action = Attack(0) if Attack(0) in actions else Pass()
            if action not in actions:
                action = actions[-1]
        else:
            action = agent.choose(game, actions)
            chosen.append(action)
        game.apply(action)
    return chosen


def test_random_agent_blocks_when_next_hit_is_lethal():
    for seed in range(100):
        blocker = Permanent(make_card("BLK", power=1000), entered_turn=0)
        game = _block_step_game(6, [blocker])
        assert Pass() in game.legal_actions()
        assert RandomAgent(seed).choose(game, game.legal_actions()) == Block(0)


def test_random_agent_survives_lethal_attack_with_ready_forward():
    for seed in range(100):
        game = make_game()
        game.active_player().forwards = [
            Permanent(make_card("ATK", power=5000), entered_turn=0)
        ]
        game.opponent().forwards = [
            Permanent(make_card("BLK", power=1000), entered_turn=0)
        ]
        defender = game.opponent()
        defender.damage_zone = [make_card("DMG")] * 6
        chosen = _attack_and_resolve(game, RandomAgent(seed))
        assert not game.over and defender.damage == 6
        assert Block(0) in chosen


def test_random_agent_converts_monster_to_block_when_next_hit_is_lethal():
    cards = load_card_database()
    for seed in range(100):
        game = make_game()
        game.active_player().forwards = [
            Permanent(make_card("ATK", power=5000), entered_turn=0)
        ]
        defender = game.opponent()
        defender.monsters = [Permanent(cards.get("4-124C"))]
        defender.backups = [Permanent(cards.get("1-153C"))]
        defender.damage_zone = [make_card("DMG")] * 6
        chosen = _attack_and_resolve(game, RandomAgent(seed))
        assert not game.over and defender.damage == 6
        assert any(isinstance(action, Block) for action in chosen)


def test_random_agent_may_still_take_lethal_hit_without_a_blocker():
    game = _block_step_game(6, [])
    assert game.legal_actions() == [Pass()]
    assert RandomAgent(0).choose(game, game.legal_actions()) == Pass()
    game.apply(Pass())
    game.apply(Pass()) if not game.over else None
    assert game.over and game.state.winner == 0


def test_random_agent_block_choice_stays_random_when_not_lethal():
    choices = set()
    for seed in range(40):
        blocker = Permanent(make_card("BLK", power=1000), entered_turn=0)
        game = _block_step_game(5, [blocker])
        choices.add(RandomAgent(seed).choose(game, game.legal_actions()))
    assert choices == {Block(0), Pass()}
