from dataclasses import replace

import pytest

from crystalvision.simulation.engine.cards import Card
from crystalvision.simulation.engine.rules import Game, GameRules
from crystalvision.simulation.engine.ui import PygameUI


def make_card(code="EX", *, ex_burst=True, text="[[ex]]EX BURST[[/]] Choose 1."):
    return Card(
        code=code,
        name=code,
        elements=("Fire",),
        cost=1,
        power=1000,
        card_type="Forward",
        text=text,
        ex_burst=ex_burst,
    )


def make_game():
    filler = make_card("FILLER", ex_burst=False, text="")
    return Game(
        [[filler] * 20, [filler] * 20],
        rules=GameRules(starting_hand=0),
        auto_start=False,
    )


def make_ui(monkeypatch, *, choice_agent=None, human_player=0):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pygame = pytest.importorskip("pygame")
    ui = PygameUI(
        make_game(),
        human_player=human_player,
        choice_agent=choice_agent,
        ai_delay_ms=0,
        end_delay_ms=0,
    )
    monkeypatch.setattr(ui, "_draw", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(ui.renderer.pygame.display, "flip", lambda: None)
    return ui, pygame


def test_ex_burst_keyboard_and_mouse_trigger_and_choose_not_to_trigger(monkeypatch):
    ui, pygame = make_ui(monkeypatch)
    try:
        card = make_card()
        rects = [
            pygame.Rect(0, 0, 100, 20),
            pygame.Rect(0, 30, 100, 20),
        ]
        monkeypatch.setattr(ui, "_draw_ex_burst_dialogue", lambda *_args: rects)

        def keyboard_events(keys):
            events = [pygame.event.Event(pygame.KEYDOWN, key=key) for key in keys]
            monkeypatch.setattr(ui.renderer.pygame.event, "wait", lambda: events.pop(0))

        keyboard_events([pygame.K_RETURN])
        assert ui._choose_ex_burst(card, 0) is True

        keyboard_events([pygame.K_DOWN, pygame.K_RETURN])
        assert ui._choose_ex_burst(card, 0) is False

        keyboard_events([pygame.K_ESCAPE])
        assert ui._choose_ex_burst(card, 0) is False

        monkeypatch.setattr(
            ui.renderer.pygame.event,
            "wait",
            lambda: pygame.event.Event(
                pygame.MOUSEBUTTONDOWN, button=1, pos=rects[1].center
            ),
        )
        assert ui._choose_ex_burst(card, 0) is False

        monkeypatch.setattr(
            ui.renderer.pygame.event,
            "wait",
            lambda: pygame.event.Event(
                pygame.MOUSEBUTTONDOWN, button=1, pos=rects[0].center
            ),
        )
        assert ui._choose_ex_burst(card, 0) is True
    finally:
        ui.renderer.pygame.quit()


def test_ex_burst_dialogue_renders_printed_card_and_both_options(monkeypatch):
    ui, _pygame = make_ui(monkeypatch)
    try:
        card = replace(make_card(), name="Celestial Stasis")
        rendered_markup = []
        rendered_text = []

        def render_markup(text, *_args, **_kwargs):
            rendered_markup.append(str(text))
            return 22

        monkeypatch.setattr(ui.renderer.inner, "render_fftcg_markup", render_markup)
        monkeypatch.setattr(
            ui.renderer.inner,
            "blit_text",
            lambda text, *_args, **_kwargs: rendered_text.append(str(text)),
        )

        rects = ui._draw_ex_burst_dialogue(card, 1, selected=1)
        joined_text = "\n".join(rendered_text)
        joined_markup = "\n".join(rendered_markup)

        assert "《EX-BURST》EX Burst" in rendered_markup
        assert "[[ex]]EX BURST[[/]] Choose 1." in rendered_markup
        assert joined_markup
        assert "Celestial Stasis" in joined_text
        assert card.code in joined_text
        assert "cost 1" in joined_text
        assert "Trigger EX Burst" in joined_text
        assert "Choose not to trigger" in joined_text
        assert len(rects) == 2
    finally:
        ui.renderer.pygame.quit()


def test_ex_burst_selector_human_opponent_and_automated_routing(monkeypatch):
    original_calls = []

    def original(game, player_index, card):
        original_calls.append((player_index, card.code))
        return True

    human_calls = []
    game = make_game()
    game.ex_burst_selector = original
    ui = PygameUI(
        game, human_player=0, choice_agent=None, ai_delay_ms=0, end_delay_ms=0
    )
    try:
        card = make_card("HUMAN")
        monkeypatch.setattr(
            ui,
            "_choose_ex_burst",
            lambda card_arg, player_index: (
                human_calls.append((player_index, card_arg.code)) or False
            ),
        )
        assert game.ex_burst_selector(game, 0, card) is False
        assert human_calls == [(0, "HUMAN")]
        assert original_calls == []

        assert game.ex_burst_selector(game, 1, make_card("OPPONENT")) is True
        assert original_calls == [(1, "OPPONENT")]
    finally:
        ui.renderer.pygame.quit()

    automated_game = make_game()
    automated_game.ex_burst_selector = original
    automated = PygameUI(
        automated_game,
        human_player=0,
        choice_agent=object(),
        ai_delay_ms=0,
        end_delay_ms=0,
    )
    try:
        assert (
            automated_game.ex_burst_selector(automated_game, 0, make_card("AUTO"))
            is True
        )
        assert original_calls[-1] == (0, "AUTO")
    finally:
        automated.renderer.pygame.quit()
