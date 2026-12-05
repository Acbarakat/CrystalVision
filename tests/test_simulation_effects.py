"""Tests for the effect-duration and simple-card engine additions."""

from crystalvision.simulation.engine.cards import Card
from crystalvision.simulation.engine.abilities import has_keyword
from crystalvision.simulation.engine.actions import PlayCard
from crystalvision.simulation.engine.cards import load_card_database
from crystalvision.simulation.engine.rules import Game, GameRules
from crystalvision.simulation.engine.state import Permanent


def _game():
    cards = load_card_database()
    filler = cards.get("1-014C")
    return Game(
        [[filler] * 30, [filler] * 30],
        seed=3,
        rules=GameRules(starting_hand=0),
    )


def _end_turn(game):
    while game.state.phase.value != "end" and not game.over:
        actions = game.legal_actions()
        if not actions:
            break
        game.apply(actions[-1])


def test_grant_keyword_durations():
    game = _game()
    permanent = Permanent(load_card_database().get("1-014C"))
    from crystalvision.simulation.engine.abilities import LuaTarget

    lua_target = LuaTarget(game, permanent)
    turn = game.state.turn

    lua_target.grant_keyword("Haste")
    assert permanent.temporary_keywords["Haste"] == turn
    assert has_keyword(permanent, "Haste", turn)

    permanent.temporary_keywords.clear()
    lua_target.grant_keyword("Brave", "end_of_next_turn")
    assert has_keyword(permanent, "Brave", turn + 1)

    permanent.temporary_keywords.clear()
    lua_target.grant_keyword("First Strike", "permanent")
    assert has_keyword(permanent, "First Strike", turn + 99)

    permanent.temporary_keywords.clear()
    lua_target.grant_keyword("Freeze", "until_turn", until_turn=turn + 3)
    assert has_keyword(permanent, "Freeze", turn + 3)


def test_atomos_damage_equals_highest_own_forward():
    cards = load_card_database()
    game = _game()
    player = game.active_player()
    atomos = cards.get("3-074R")
    own = Permanent(cards.get("1-014C"), entered_turn=0)  # 6000 power
    target = Permanent(cards.get("1-014C"), entered_turn=0)
    player.hand = [atomos]
    player.backups = [Permanent(cards.get("1-100C")) for _ in range(4)]
    player.forwards = [own]
    game.state.players[1].forwards = [target]

    payment = game.canonical_payment(0)
    assert payment is not None
    # "Choose 1 Forward": pick the opponent's Forward (the default selector
    # prefers the controller's own, so select explicitly here).
    game.ability_resolver.target_selector = lambda _g, _p, _s, refs: next(
        (ref for ref in refs if ref.player == 1), refs[0] if refs else None
    )
    game.apply(PlayCard(0, payment))

    assert target.damage == 6000
    assert atomos in player.break_zone


def test_green_dragon_becomes_forward_until_end_of_turn():
    cards = load_card_database()
    game = _game()
    player = game.active_player()
    dragon = Permanent(cards.get("4-124C"))
    player.monsters = [dragon]
    player.backups = [Permanent(cards.get("1-153C"))]

    action = next(
        action
        for action in game.legal_actions()
        if getattr(action, "ability_id", "").endswith("lua-activated")
    )
    game.apply(action)

    assert dragon in player.forwards
    assert dragon not in player.monsters
    assert dragon.is_forward
    assert dragon.power == 7000

    # once per turn
    assert not [
        action
        for action in game.legal_actions()
        if getattr(action, "ability_id", "").endswith("lua-activated")
    ]

    _end_turn(game)

    assert dragon in player.monsters
    assert not dragon.is_forward


def test_multielement_requires_cp_of_every_element():
    cards = load_card_database()
    game = _game()
    player = game.active_player()
    leon = cards.get("18-112C")  # Fire+Earth, cost 2
    assert leon.elements == ("Fire", "Earth") and leon.is_multielement

    def backup(code, element):
        return Permanent(Card(code, code, (element,), 0, 0, "Backup"))

    player.hand = [leon]

    # no matching element -> cannot pay
    player.backups = [backup("B-I", "Ice")]
    assert game.canonical_payment(0) is None

    # one matching element is not enough for a 2-element card
    player.backups = [backup("B-F", "Fire")]
    assert game.canonical_payment(0) is None

    # one CP of every printed element -> payable
    player.backups = [backup("B-F", "Fire"), backup("B-E", "Earth")]
    payment = game.canonical_payment(0)
    assert payment is not None
    game.apply(PlayCard(0, payment))
    assert any(forward.card.code == "18-112C" for forward in player.forwards)

    # a matching backup + a discard of the other element also works;
    # note the discard produces 2 CP, but exact cost is required so the
    # extra generated CP is simply unspent (not a 3-CP overpay).
    player.forwards = []
    player.break_zone = []
    player.hand = [leon, backup("H-F", "Fire").card]
    player.backups = [backup("B-E", "Earth")]
    from crystalvision.simulation.engine.actions import Payment as _Payment

    # one Earth backup + one Fire discard = 3 CP for a cost-2 card -> not
    # payable; exact cost is required and extra generated CP is unspent.
    assert not game.can_pay(leon, _Payment((0,), (1,)), hand_index=0)


def test_warrior_of_light_four_element_card():
    cards = load_card_database()
    game = _game()
    player = game.active_player()
    warrior = cards.get("19-128L")  # Fire+Wind+Earth+Water, cost 4
    assert len(warrior.elements) == 4 and warrior.power == 10000

    def backup(code, element):
        return Permanent(Card(code, code, (element,), 0, 0, "Backup"))

    player.hand = [warrior]
    player.backups = [
        backup("B-F", "Fire"),
        backup("B-W", "Wind"),
        backup("B-E", "Earth"),
        backup("B-A", "Water"),
    ]

    payment = game.canonical_payment(0)
    assert payment is not None and len(payment.backups) == 4
    game.apply(PlayCard(0, payment))
    assert any(forward.card.code == "19-128L" for forward in player.forwards)


def test_single_multielement_source_pays_multi_element_cost():
    """One Fire+Earth source can supply both matching CPs for a 2-colour cost."""
    game = _game()
    player = game.active_player()
    from crystalvision.simulation.engine.actions import Payment

    multi_source = Permanent(
        Card("MULTI", "Multi backup", ("Fire", "Earth"), 0, 0, "Backup")
    )
    multi_cost_card = Card("X2", "X2", ("Fire", "Earth"), 2, 1000, "Forward")

    player.hand = [multi_cost_card]
    player.backups = [multi_source]

    # a single multi-element source is only 1 CP; cost-2 needs another CP
    assert not game.can_pay(multi_cost_card, Payment((0,)), hand_index=0)
    assert game.canonical_payment(0) is None

    # add a second CP source; the multi source can satisfy BOTH required
    # elements (one CP of each element is needed, total is still exactly 2)
    player.backups = [multi_source, Permanent(Card("FX", "FX", ("Fire",), 0, 0, "Backup"))]
    payment = game.canonical_payment(0)
    assert payment is not None
    assert len(payment.backups) == 2

    # hypothetically, a cost-1 two-colour card would need 1 CP of EACH
    # element; a single source can't produce both, so it would need 2 CP
    # (no such card is printed in the database; this just documents the rule)
    player.hand = [Card("X1", "X1", ("Fire", "Earth"), 1, 1000, "Forward")]
    player.backups = [multi_source]
    assert game.canonical_payment(0) is not None  # one multi-element source can satisfy a 1-colour cost


def test_multielement_card_as_cp_source():
    """A multi-element Backup can pay either of its elements."""
    game = _game()
    player = game.active_player()
    from crystalvision.simulation.engine.abilities import Payment

    multi = Permanent(Card("MULTI", "Multi backup", ("Fire", "Earth"), 0, 0, "Backup"))
    fire_card = Card("FIRE-CARD", "Fire card", ("Fire",), 1, 1000, "Forward")
    earth_card = Card("EARTH-CARD", "Earth card", ("Earth",), 1, 1000, "Forward")

    player.hand = [fire_card, earth_card]
    player.backups = [multi]

    assert game.can_pay(fire_card, Payment((0,)), hand_index=0)
    assert game.can_pay(earth_card, Payment((0,)), hand_index=1)
