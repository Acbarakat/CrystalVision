from crystalvision.simulation.engine import CARDS, Game
from crystalvision.simulation.engine.cards import make_card


def make_game():
    return Game(
        [[make_card("1-001C") for _ in range(50)], [make_card("1-001C") for _ in range(50)]],
        starting_hand=0,
        auto_start=False,
    )


def add_forward(game, seat, code="1-001C"):
    card = CARDS.get(code)
    game.state.players[seat].field.append(card)
    return card


def test_bahamut_fury_ex_burst_deals_damage():
    game = make_game()
    game.start()
    target = add_forward(game, 1, "1-001C")  # opponent forward

    # no hand cards to discard -> should deal 5000
    game._resolve_ex_burst(0, CARDS.get("1-190S"))

    assert target.damage == 5000
