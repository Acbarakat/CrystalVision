"""End Phase hand-limit discard (CR 9.5.1.2) and player-chosen discards.

The turn player chooses which cards to discard down to the hand limit, and
discarded cards go to the Break Zone (CR 15.1.1.4.1); the pygame UI asks the
human seat, both for the hand limit and for effect discards.
"""

import pytest

from crystalvision.simulation.engine.abilities import LuaEffectContext
from crystalvision.simulation.engine.actions import EndTurn
from crystalvision.simulation.engine.agents import RandomAgent

from .test_simulation_ui import make_card, make_game


def over_limit_game(count: int = 8):
    game = make_game()
    player = game.active_player()
    player.hand = [make_card(f"H{index}") for index in range(count)]
    player.break_zone = []
    return game, player


def test_turn_player_chooses_hand_limit_discards():
    game, player = over_limit_game(8)
    other = game.state.players[1]
    other_break = list(other.break_zone)
    calls = []

    def choose(game_, seat, hand):
        calls.append((seat, game_.discard_context, len(hand)))
        # Discard H5, H1 and H6, by identity, wherever they sit.
        wanted = ("H5", "H1", "H6")[len(calls) - 1]
        return next(i for i, card in enumerate(hand) if card.code == wanted)

    game.discard_selector = choose
    game.apply(EndTurn())

    assert calls == [(0, "hand_limit", 8), (0, "hand_limit", 7), (0, "hand_limit", 6)]
    assert [card.code for card in player.hand] == ["H0", "H2", "H3", "H4", "H7"]
    assert [card.code for card in player.break_zone] == ["H5", "H1", "H6"]
    assert other.break_zone == other_break  # only the turn player discards
    assert game.discard_context is None
    log = game.state.log
    for code in ("H5", "H1", "H6"):
        assert any(f"discards {code} Card {code} (hand limit)" in e for e in log)


def test_default_discard_keeps_headless_behaviour_but_uses_break_zone():
    game, player = over_limit_game(7)
    game.apply(EndTurn())
    # Same cards as before the fix (the last ones), now in the Break Zone
    # instead of vanishing.
    assert [card.code for card in player.hand] == ["H0", "H1", "H2", "H3", "H4"]
    assert [card.code for card in player.break_zone] == ["H6", "H5"]


def test_at_or_under_the_limit_asks_nothing():
    game, player = over_limit_game(5)
    game.discard_selector = lambda *_: pytest.fail("no discard expected")
    game.apply(EndTurn())
    assert len(player.hand) == 5 and player.break_zone == []


def test_out_of_range_choice_is_rejected():
    game, _player = over_limit_game(6)
    game.discard_selector = lambda *_: 99
    with pytest.raises(ValueError):
        game.apply(EndTurn())
    assert game.discard_context is None


def test_discard_context_for_optional_and_mandatory_effects():
    game, player = over_limit_game(3)
    seen = []

    def record(game_, seat, hand):
        seen.append(game_.discard_context)
        return None

    game.discard_selector = record
    ctx = LuaEffectContext(game, 0, None)
    assert ctx.discard_card() is False  # optional: None declines
    assert game.discard_from_hand(0, 1) == 1  # mandatory: None = default
    assert seen == ["optional", None]
    assert game.discard_context is None


# ----------------------------------------------------------------------
# Pygame UI
# ----------------------------------------------------------------------
@pytest.fixture
def pg(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    yield pytest.importorskip("pygame")


def make_ui(game, **kwargs):
    from crystalvision.simulation.engine.ui import PygameUI

    return PygameUI(game, ai_delay_ms=0, end_delay_ms=0, **kwargs)


def press(pg, *keys):
    for key in keys:
        pg.event.post(pg.event.Event(pg.KEYDOWN, key=key))


def test_ui_routes_human_hand_limit_to_the_picker(pg, monkeypatch):
    game, player = over_limit_game(7)
    ui = make_ui(game, choice_agent=None)
    asked = []

    def choose(hand, optional=False):
        asked.append((len(hand), optional, game.discard_context))
        return 0

    monkeypatch.setattr(ui, "_choose_discard", choose)
    game.apply(EndTurn())
    assert asked == [(7, False, "hand_limit"), (6, False, "hand_limit")]
    assert [card.code for card in player.break_zone] == ["H0", "H1"]
    ui.renderer.pygame.quit()


def test_ui_leaves_ai_and_choice_agent_discards_alone(pg, monkeypatch):
    game, _player = over_limit_game(7)
    ui = make_ui(game, choice_agent=RandomAgent(seed=1))
    monkeypatch.setattr(ui, "_choose_discard", lambda *_a, **_k: pytest.fail("asked"))
    game.apply(EndTurn())  # automated human seat: engine default

    game, _player = over_limit_game(7)
    ui = make_ui(game, human_player=1, choice_agent=None)
    monkeypatch.setattr(ui, "_choose_discard", lambda *_a, **_k: pytest.fail("asked"))
    game.apply(EndTurn())  # seat 0 is the AI here
    ui.renderer.pygame.quit()


def test_discard_picker_keyboard_and_panel(pg, monkeypatch):
    game, player = over_limit_game(7)
    ui = make_ui(game, choice_agent=None)
    texts = []
    original = ui.renderer.inner.blit_text
    monkeypatch.setattr(
        ui.renderer.inner,
        "blit_text",
        lambda text, *a, **k: texts.append(str(text)) or original(text, *a, **k),
    )
    game.discard_context = "hand_limit"
    press(pg, pg.K_DOWN, pg.K_DOWN, pg.K_RETURN)
    assert ui._choose_discard(tuple(player.hand)) == 2
    assert "Hand limit: discard 2 more card(s)" in texts
    assert any(text.startswith("H2 Card H2") for text in texts)
    assert ui.overlay_rects  # board cards under the panel are not hoverable

    # Optional cost: the extra row declines; wrapping upward reaches it.
    game.discard_context = "optional"
    press(pg, pg.K_UP, pg.K_RETURN)
    assert ui._choose_discard(tuple(player.hand), optional=True) is None
    assert "Choose not to discard" in texts
    press(pg, pg.K_RETURN)
    assert ui._choose_discard(tuple(player.hand), optional=True) == 0
    ui.renderer.pygame.quit()
