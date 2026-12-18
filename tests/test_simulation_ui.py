"""Tests for the interactive pygame UI of the FFTCG engine."""

import threading
from dataclasses import replace

import pytest

from crystalvision.simulation.decks import load_deck
from crystalvision.simulation.engine.abilities import ActivateAbility, PermanentRef
from crystalvision.simulation.engine.actions import (
    Attack,
    Block,
    EndTurn,
    Pass,
    Payment,
    PlayCard,
)
from crystalvision.simulation.engine.agents import RandomAgent
from crystalvision.simulation.engine.cards import Card, deck_cards, load_card_database
from crystalvision.simulation.engine.rules import Game, GameRules, IllegalAction
from crystalvision.simulation.engine.state import Permanent


def make_card(
    code: str,
    card_type: str = "Forward",
    element: str = "Fire",
    cost: int = 1,
    power: int = 1000,
) -> Card:
    return Card(
        code=code,
        name=f"Card {code}",
        elements=(element,),
        cost=cost,
        power=power,
        card_type=card_type,
    )


def make_deck(prefix: str, size: int = 50) -> list[Card]:
    return [make_card(f"{prefix}-{index:03}") for index in range(size)]


def make_game(seed: int = 1) -> Game:
    return Game([make_deck("A"), make_deck("B")], seed=seed)


@pytest.fixture
def ui(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pytest.importorskip("pygame")
    from crystalvision.simulation.engine.ui import PygameUI

    game = make_game()
    player = game.active_player()
    player.hand = [make_card("HAND", cost=0)]
    player.backups = [Permanent(make_card("BK", card_type="Backup"))]
    player.forwards = [Permanent(make_card("FWD", power=3000), entered_turn=0)]

    instance = PygameUI(
        game,
        choice_agent=RandomAgent(seed=1),
        ai_delay_ms=0,
        end_delay_ms=0,
    )
    yield instance
    instance.renderer.pygame.quit()


def test_action_labels(ui):
    from crystalvision.simulation.engine.ui import action_label

    game = ui.game
    opponent = game.opponent()
    opponent.forwards = [Permanent(make_card("BLK", power=1000))]

    assert action_label(game, PlayCard(0, Payment())).startswith("Play HAND")
    assert action_label(game, Attack(0)).startswith("Attack with FWD")
    assert action_label(game, Block(0)).startswith("Block with BLK")
    assert action_label(game, Pass()) == "Pass"
    assert action_label(game, EndTurn()) == "End turn"


def test_selected_detail_shows_card(ui):
    game = ui.game
    game.active_player().hand = [make_card("DETAIL", cost=2)]
    actions = [PlayCard(0, Payment()), EndTurn()]

    ui.selected = 0
    header, text = ui._selected_detail(actions)
    assert "DETAIL" in header
    assert "Forward" in header
    assert text == "(no effect text)"

    ui.selected = 1
    assert ui._selected_detail(actions) is None


def test_action_label_activated_ability(ui):
    from crystalvision.simulation.engine.abilities import ActivateAbility, PermanentRef
    from crystalvision.simulation.engine.ui import action_label

    game = ui.game
    game.active_player().backups = [Permanent(make_card("ACTBK", card_type="Backup"))]
    action = ActivateAbility("ACT:test", PermanentRef(0, "backups", 0), None)

    assert action_label(game, action).startswith("Activate ACTBK")


def test_event_navigation_and_choice(ui):
    pygame = ui.renderer.pygame
    actions = [Pass(), EndTurn()]

    _, choice = ui._process_event(
        pygame.event.Event(pygame.KEYDOWN, key=pygame.K_DOWN), actions
    )
    assert (ui.selected, choice) == (1, None)

    _, choice = ui._process_event(
        pygame.event.Event(pygame.KEYDOWN, key=pygame.K_UP), actions
    )
    assert (ui.selected, choice) == (0, None)

    quit_game, choice = ui._process_event(
        pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN), actions
    )
    assert (quit_game, choice) == (False, actions[0])

    quit_game, choice = ui._process_event(
        pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE), actions
    )
    assert (quit_game, choice) == (True, None)


def test_payment_picker_collects_sources_then_spent_cp(ui):
    pygame = ui.renderer.pygame
    player = ui.game.active_player()
    player.hand = [make_card("PAY", cost=1, element="Fire")]
    player.backups = [
        Permanent(make_card("FIRE-BK", card_type="Backup", element="Fire"))
    ]

    pygame.event.clear()
    for key in (pygame.K_SPACE, pygame.K_RETURN, pygame.K_SPACE, pygame.K_RETURN):
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=key))

    payment = ui._payment_picker(PlayCard(0))

    assert payment is not None
    assert payment.backups == (0,)
    assert payment.backup_elements == ("Fire",)
    assert payment.spent_cp == ("Fire",)
    assert ui.game.can_pay_action(PlayCard(0), payment)


def test_payment_picker_can_generate_extra_then_spend_exact_cost(ui):
    pygame = ui.renderer.pygame
    player = ui.game.active_player()
    player.hand = [
        make_card("PAY", cost=1, element="Fire"),
        make_card("EXTRA", element="Ice"),
    ]
    player.backups = [
        Permanent(make_card("FIRE-BK", card_type="Backup", element="Fire"))
    ]

    pygame.event.clear()
    keys = (
        pygame.K_SPACE,  # select the Backup
        pygame.K_DOWN,
        pygame.K_SPACE,  # discard the Ice card too
        pygame.K_RETURN,
        pygame.K_SPACE,  # spend only the Fire CP
        pygame.K_RETURN,
    )
    for key in keys:
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=key))

    payment = ui._payment_picker(PlayCard(0))

    assert payment is not None
    assert payment.backups == (0,)
    assert payment.discards == (1,)
    assert payment.spent_cp == ("Fire",)
    assert len(ui.game._cp_from_payment(player, payment)) == 3
    assert ui.game.can_pay_action(PlayCard(0), payment)


def test_payment_picker_pays_four_fire_cp_from_fire_and_earth_discards(ui):
    pygame = ui.renderer.pygame
    player = ui.game.active_player()
    player.damage_zone.extend(make_card(f"DAMAGE-{index}") for index in range(6))
    ui.game.rules = GameRules(ex_burst_on_lethal_damage=False)
    player.hand = [
        make_card("FIRE-4", cost=4, element="Fire"),
        make_card("FIRE-DISCARD", element="Fire"),
        make_card("EARTH-DISCARD", element="Earth"),
    ]
    player.backups = []

    pygame.event.clear()
    keys = (
        pygame.K_SPACE,  # choose the Fire discard
        pygame.K_DOWN,
        pygame.K_SPACE,  # choose the Earth discard
        pygame.K_RETURN,
        pygame.K_SPACE,  # spend Fire CP
        pygame.K_DOWN,
        pygame.K_SPACE,  # spend second Fire CP
        pygame.K_DOWN,
        pygame.K_SPACE,  # spend Earth CP
        pygame.K_DOWN,
        pygame.K_SPACE,  # spend second Earth CP
        pygame.K_RETURN,
    )
    for key in keys:
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=key))

    payment = ui._payment_picker(PlayCard(0))

    assert payment is not None
    assert payment.discards == (1, 2)
    assert payment.discard_elements == ("Fire", "Earth")
    assert payment.spent_cp == ("Fire", "Fire", "Earth", "Earth")
    assert ui.game.can_pay_action(PlayCard(0), payment)
    ui.game.apply(PlayCard(0, payment))
    assert "FIRE-4" in [forward.card.code for forward in player.forwards]
    assert player.damage == 6


def test_mouse_click_selects_row(ui):
    pygame = ui.renderer.pygame
    actions = [Pass(), EndTurn()]
    ui.row_rects = [pygame.Rect(0, 0, 100, 20), pygame.Rect(0, 30, 100, 20)]

    _, choice = ui._process_event(
        pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(10, 35)),
        actions,
    )

    assert choice == actions[1]


def test_ui_plays_a_full_game(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pytest.importorskip("pygame")
    from crystalvision.simulation.engine.ui import PygameUI

    decks = [
        deck_cards(load_deck("2016_FFVII")["code"].tolist()),
        deck_cards(load_deck("2016_FFX")["code"].tolist()),
    ]
    game = Game(decks, seed=3, rules=GameRules(max_turns=20))
    ui = PygameUI(
        game,
        choice_agent=RandomAgent(seed=3),
        ai_delay_ms=0,
        end_delay_ms=0,
        max_steps=3000,
    )

    winner = ui.play()

    assert game.over
    assert winner in (None, 0, 1)


def test_start_with_mulligan_keep(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pytest.importorskip("pygame")
    from crystalvision.simulation.engine.ui import PygameUI

    game = Game([make_deck("A"), make_deck("B")], seed=1, auto_start=False)
    ui = PygameUI(game, choice_agent=None, ai_delay_ms=0, end_delay_ms=0)
    try:
        ui._choose_mulligan = lambda player_index: False  # keep
        ui.start_with_mulligan()
        assert game._started is True
        assert len(game.state.players[0].hand) >= 5
        assert len(game.state.players[0].deck) <= 45
    finally:
        ui.renderer.pygame.quit()


def test_start_with_mulligan_mulligan(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pytest.importorskip("pygame")
    from crystalvision.simulation.engine.ui import PygameUI

    game = Game([make_deck("A"), make_deck("B")], seed=1, auto_start=False)
    ui = PygameUI(game, choice_agent=None, ai_delay_ms=0, end_delay_ms=0)
    try:
        ui._choose_mulligan = lambda player_index: player_index == 0
        ui.start_with_mulligan()
        assert game._started is True
        # 5 after mulligan + 1 first-turn draw in start(); total handled by
        # opening hand size, mulligan flag and first-player draw rule
        assert game._mulligans[0] is True
        assert len(game.state.players[0].hand) == 5 + (
            1 if game.state.turn_player == 0 else 0
        )
        assert game._mulligans == [True, False]
    finally:
        ui.renderer.pygame.quit()


@pytest.mark.parametrize("first_player,human_player", [(0, 0), (1, 0)])
def test_mulligan_decisions_follow_first_player_and_only_start_after_both(
    monkeypatch, first_player, human_player
):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pytest.importorskip("pygame")
    from crystalvision.simulation.engine.ui import PygameUI

    game = Game(
        [make_deck("A"), make_deck("B")],
        seed=8,
        first_player=first_player,
        auto_start=False,
    )
    decisions = []

    class Decisions:
        def choose_mulligan(self, observed_game, player_index):
            assert observed_game is game
            assert not observed_game._started
            decisions.append(player_index)
            return player_index == 1

    ui = PygameUI(game, human_player=human_player, choice_agent=Decisions())
    ui.ai = Decisions()
    try:
        ui.start_with_mulligan()
        assert decisions == [first_player, 1 - first_player]
        assert game._started
        assert game._mulligans == [False, True]
        assert len(game.state.players[1].hand) == 5 + (1 if first_player == 1 else 0)
    finally:
        ui.renderer.pygame.quit()


def test_mulligan_puts_full_hand_on_bottom_in_stable_order():
    game = Game([make_deck("A", 12), make_deck("B", 12)], seed=1, auto_start=False)
    player = game.state.players[0]
    opening = list(player.hand)
    old_deck_size = len(player.deck)

    game.mulligan(0)

    assert len(player.hand) == 5
    assert len(player.deck) == old_deck_size
    assert player.deck[-5:] == opening
    with pytest.raises(IllegalAction, match="Already mulliganed"):
        game.mulligan(0)


def test_start_with_mulligan_requires_not_started(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pytest.importorskip("pygame")
    from crystalvision.simulation.engine.ui import PygameUI

    game = make_game()  # auto_start=True
    ui = PygameUI(game, choice_agent=None, ai_delay_ms=0, end_delay_ms=0)
    try:
        with pytest.raises(RuntimeError):
            ui.start_with_mulligan()
    finally:
        ui.renderer.pygame.quit()


def test_permanent_target_panel_renders_and_keyboard_selects(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pygame = pytest.importorskip("pygame")
    from crystalvision.simulation.engine.ui import PygameUI

    game = make_game()
    ui = PygameUI(game, choice_agent=None, ai_delay_ms=0, end_delay_ms=0)
    try:
        player = game.active_player()
        source = Permanent(make_card("SRC", card_type="Backup"), entered_turn=0)
        source.card = replace(source.card, name="Source Card")
        player.backups = [source]
        player.forwards = [
            Permanent(make_card(f"F{index}"), entered_turn=0) for index in range(3)
        ]
        references = tuple(PermanentRef(0, "forwards", index) for index in range(3))
        source_label = f"{source.card.code} Source Card chooses a target"

        rendered = []
        monkeypatch.setattr(
            ui.renderer.inner,
            "blit_text",
            lambda text, *_args, **_kwargs: rendered.append(str(text)),
        )
        ui._draw_permanent_choice_panel(references, 0, source)
        joined_rendered = "\n".join(rendered)
        assert source_label in joined_rendered
        assert "F1 Card F1" in joined_rendered

        events = [
            pygame.event.Event(pygame.KEYDOWN, key=pygame.K_DOWN),
            pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN),
        ]
        monkeypatch.setattr(ui, "_draw", lambda *_args, **_kwargs: None)
        monkeypatch.setattr(
            ui, "_draw_permanent_choice_panel", lambda *_args, **_kwargs: []
        )
        monkeypatch.setattr(ui.renderer.pygame.display, "flip", lambda: None)
        monkeypatch.setattr(ui.renderer.pygame.event, "wait", lambda: events.pop(0))
        assert ui._choose_permanent(references, source) == references[1]
    finally:
        ui.renderer.pygame.quit()


def test_permanent_target_selector_human_routing_and_automated_fallback(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pytest.importorskip("pygame")
    from crystalvision.simulation.engine.ui import PygameUI

    game = make_game()
    ui = PygameUI(game, choice_agent=None, ai_delay_ms=0, end_delay_ms=0)
    try:
        source = Permanent(make_card("SRC"), entered_turn=0)
        references = (PermanentRef(0, "forwards", 0), PermanentRef(1, "forwards", 0))
        monkeypatch.setattr(
            ui, "_choose_permanent", lambda _refs, _source: references[1]
        )
        assert (
            game.ability_resolver.target_selector(game, 0, source, references)
            == references[1]
        )
        assert (
            game.ability_resolver.target_selector(game, 1, source, references)
            == references[0]
        )
    finally:
        ui.renderer.pygame.quit()

    automated_game = make_game()
    automated = PygameUI(
        automated_game, choice_agent=RandomAgent(seed=1), ai_delay_ms=0, end_delay_ms=0
    )
    try:
        source = Permanent(make_card("SRC"), entered_turn=0)
        references = (PermanentRef(0, "forwards", 0), PermanentRef(1, "forwards", 0))

        def fail_overlay(_refs, _source):
            raise AssertionError(
                "automated controllers must not open human target overlay"
            )

        monkeypatch.setattr(automated, "_choose_permanent", fail_overlay)
        assert (
            automated_game.ability_resolver.target_selector(
                automated_game, 0, source, references
            )
            == references[0]
        )
    finally:
        automated.renderer.pygame.quit()


def test_sacrifice_backup_payment_picker_returns_backup_cost(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pygame = pytest.importorskip("pygame")
    from crystalvision.simulation.engine.ui import PygameUI

    game = make_game()
    player = game.active_player()
    player.hand = []
    player.forwards = []
    source = Permanent(load_card_database().get("1-149H"), entered_turn=0)
    player.backups = [source]
    ui = PygameUI(game, choice_agent=None, ai_delay_ms=0, end_delay_ms=0)
    try:
        action = ActivateAbility(
            "1-149H:lua-activated", PermanentRef(0, "backups", 0), None, None
        )
        events = [
            pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE),
            pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN),
            pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN),
        ]
        monkeypatch.setattr(ui, "_draw", lambda *_args, **_kwargs: None)
        monkeypatch.setattr(ui.renderer.pygame.display, "flip", lambda: None)
        monkeypatch.setattr(ui.renderer.pygame.event, "wait", lambda: events.pop(0))
        monkeypatch.setattr(
            ui.renderer.inner, "blit_text", lambda *_args, **_kwargs: None
        )

        payment = ui._payment_picker(action)
        assert payment is not None
        assert payment.sacrifice_backup == 0
        assert game.can_pay_action(action, payment, player_index=0) is True
    finally:
        ui.renderer.pygame.quit()


def test_interactive_action_description_uses_full_fftcg_markup(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pytest.importorskip("pygame")
    from crystalvision.simulation.engine.ui import PygameUI

    ui = PygameUI(make_game(), choice_agent=None, ai_delay_ms=0, end_delay_ms=0)
    try:
        printed = "《火》《1》《ダル》" * 30 + "[[br]]printed tail"
        rendered_markup = []
        plain_text = []
        monkeypatch.setattr(ui.renderer.inner, "render_game", lambda *_args: None)
        monkeypatch.setattr(ui, "_draw_log", lambda: None)
        monkeypatch.setattr(
            ui.renderer.inner,
            "blit_text",
            lambda text, *_args, **_kwargs: plain_text.append(str(text)),
        )
        monkeypatch.setattr(
            ui.renderer.inner,
            "render_fftcg_markup",
            lambda text, x, y, max_width, size, color: rendered_markup.append(
                (text, x, y, max_width, size, color)
            ),
        )
        monkeypatch.setattr(
            ui, "_selected_detail", lambda _actions: ("header", printed)
        )

        ui._draw_action_panel([Pass()])

        assert len(rendered_markup) == 2
        assert rendered_markup[0][0] == "header"
        rendered_text, _x, _y, max_width, _size, _color = rendered_markup[1]
        assert rendered_text == printed
        assert len(rendered_text) > 110
        assert rendered_text.endswith("printed tail")
        assert max_width > 0
        assert all("《火》《1》" not in text for text in plain_text[1:])
    finally:
        ui.renderer.pygame.quit()


def test_interactive_action_description_marks_ex_burst_and_limit_break(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pytest.importorskip("pygame")
    from crystalvision.simulation.engine.ui import PygameUI

    card = replace(
        make_card("EXLB"),
        name="EX Limit Break",
        ex_burst=True,
        limit_break=True,
        text="Printed ability",
    )
    game = make_game()
    game.active_player().hand = [card]
    ui = PygameUI(game, choice_agent=None, ai_delay_ms=0, end_delay_ms=0)
    try:
        rendered_markup = []
        monkeypatch.setattr(ui.renderer.inner, "render_game", lambda *_args: None)
        monkeypatch.setattr(ui, "_draw_log", lambda: None)
        monkeypatch.setattr(
            ui.renderer.inner,
            "render_fftcg_markup",
            lambda text, x, y, max_width, size, color: (
                rendered_markup.append(text) or 22
            ),
        )

        ui._draw_action_panel([PlayCard(0)])

        header = rendered_markup[0]
        assert "《EX-BURST》EX Burst" in header
        assert "《LB》Limit Break" in header
        assert rendered_markup[1] == "Printed ability"
    finally:
        ui.renderer.pygame.quit()


def test_card_choice_panel_keyboard_fail_and_render(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pygame = pytest.importorskip("pygame")
    from crystalvision.simulation.engine.ui import PygameUI

    game = make_game()
    ui = PygameUI(game, choice_agent=None, ai_delay_ms=0, end_delay_ms=0)
    try:
        choices = (
            replace(make_card("MATCH1", card_type="Backup"), name="Matching One"),
            replace(make_card("MATCH2", card_type="Backup"), name="Matching Two"),
        )
        source = Permanent(
            replace(make_card("SRC", card_type="Backup"), name="Source"),
            entered_turn=0,
        )
        rendered = []
        monkeypatch.setattr(
            ui.renderer.inner,
            "blit_text",
            lambda text, *_args, **_kwargs: rendered.append(str(text)),
        )
        ui._draw_card_choice_panel(choices, 0, source, "Card Name (Matching)", True)
        joined = "\n".join(rendered)
        assert "SRC Source - search" in joined
        assert "Matching One" in joined
        assert "Matching Two" in joined
        assert "MATCH1" in joined
        assert "Card Name (Matching)" in joined
        assert "Choose not to find" in joined

        events = [
            pygame.event.Event(pygame.KEYDOWN, key=pygame.K_DOWN),
            pygame.event.Event(pygame.KEYDOWN, key=pygame.K_DOWN),
            pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN),
        ]
        monkeypatch.setattr(ui, "_draw", lambda *_args, **_kwargs: None)
        monkeypatch.setattr(ui, "_draw_card_choice_panel", lambda *_args, **_kwargs: [])
        monkeypatch.setattr(ui.renderer.pygame.display, "flip", lambda: None)
        monkeypatch.setattr(ui.renderer.pygame.event, "wait", lambda: events.pop(0))
        assert (
            ui._choose_card(choices, source, "Card Name (Matching)", allow_fail=True)
            is None
        )

        events.extend(
            [
                pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN),
            ]
        )
        # After fail-to-find returned, a fresh call can choose a proper match.
        assert (
            ui._choose_card(choices, source, "Card Name (Matching)", allow_fail=True)
            == choices[0]
        )
    finally:
        ui.renderer.pygame.quit()


def test_optional_discard_human_prompt_and_decline(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pytest.importorskip("pygame")
    from crystalvision.simulation.engine.ui import PygameUI

    game = make_game()
    ui = PygameUI(game, choice_agent=None, ai_delay_ms=0, end_delay_ms=0)
    try:
        hand = (make_card("H0"), make_card("H1"))
        asked = []

        def fake_choose(choices, source, requirement, allow_fail=True, **options):
            asked.append((tuple(choices), requirement, allow_fail, options))
            return answers.pop(0)

        monkeypatch.setattr(ui, "_choose_card", fake_choose)
        game.discard_optional = True
        answers = [hand[1]]
        assert game.discard_selector(game, ui.human_player, hand) == 1
        answers = [None]
        assert game.discard_selector(game, ui.human_player, hand) is None
        assert asked[0][2] is True
        assert asked[0][3]["fail_label"] == "Do not discard"

        # The opponent seat and mandatory discards never open the dialogue.
        asked.clear()
        assert game.discard_selector(game, 1 - ui.human_player, hand) is None
        game.discard_optional = False
        assert game.discard_selector(game, ui.human_player, hand) is None
        assert not asked
    finally:
        ui.renderer.pygame.quit()


def test_bahamut_fury_ex_burst_human_flow_hits_the_forward_picked(monkeypatch):
    """Own Forwards are listed first: Enter-mashing damages your own Forward."""
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pygame = pytest.importorskip("pygame")
    from crystalvision.simulation.engine.cards import load_card_database
    from crystalvision.simulation.engine.ui import PygameUI

    cards = load_card_database()
    filler, fury = cards.get("1-014C"), cards.get("1-190S")

    def run(keys):
        game = Game(
            [[filler] * 30, [filler] * 30],
            rules=GameRules(starting_hand=0),
            auto_start=False,
        )
        ui = PygameUI(game, human_player=0, choice_agent=None, ai_delay_ms=0)
        try:
            mine, theirs = Permanent(filler), Permanent(filler)
            game.state.players[0].forwards.append(mine)
            game.state.players[1].forwards.append(theirs)
            game.state.players[0].hand = [filler]
            game.state.players[0].deck = [fury] + [filler] * 29
            events = [pygame.event.Event(pygame.KEYDOWN, key=key) for key in keys]
            rendered = []
            monkeypatch.setattr(ui.renderer.pygame.event, "wait", lambda: events.pop(0))
            monkeypatch.setattr(ui.renderer.pygame.display, "flip", lambda: None)
            monkeypatch.setattr(
                ui.renderer.inner,
                "blit_text",
                lambda text, *_a, **_k: rendered.append(str(text)),
            )
            game._damage_player(0)
            assert not events
            return mine.damage, theirs.damage, "\n".join(rendered)
        finally:
            ui.renderer.pygame.quit()

    enter, down = pygame.K_RETURN, pygame.K_DOWN
    # Yes, first target (own Forward), discard the card: your own Forward takes 7000.
    mine, theirs, _ = run([enter, enter, enter])
    assert (mine, theirs) == (7000, 0)
    # Yes, pick the opponent's Forward, decline the discard: they take 5000.
    mine, theirs, text = run([enter, down, enter, down, enter])
    assert (mine, theirs) == (0, 5000)
    assert " - yours" in text and " - opponent's" in text


def test_backup_overflow_human_routing_and_opponent_fallback(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pytest.importorskip("pygame")
    from crystalvision.simulation.engine.ui import PygameUI

    game = make_game()
    ui = PygameUI(game, choice_agent=None, ai_delay_ms=0, end_delay_ms=0)
    try:
        choices = tuple(
            Permanent(make_card(f"BK{index}", card_type="Backup")) for index in range(2)
        )
        seen = []

        def choose_human(offered):
            seen.append(offered)
            return offered[1]

        monkeypatch.setattr(ui, "_choose_backup_overflow", choose_human)
        assert game.backup_overflow_selector(game, 0, choices) is choices[1]
        assert seen == [choices]
        assert game.backup_overflow_selector(game, 1, choices) is choices[0]
    finally:
        ui.renderer.pygame.quit()


def test_backup_overflow_does_not_override_choice_agent(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pytest.importorskip("pygame")
    from crystalvision.simulation.engine.ui import PygameUI

    game = make_game()
    ui = PygameUI(game, choice_agent=RandomAgent(seed=1), ai_delay_ms=0, end_delay_ms=0)
    try:
        choices = tuple(
            Permanent(make_card(f"BK{index}", card_type="Backup")) for index in range(2)
        )

        def fail_human_overlay(_choices):
            raise AssertionError("automated controllers must not open human overlay")

        monkeypatch.setattr(ui, "_choose_backup_overflow", fail_human_overlay)
        assert game.backup_overflow_selector(game, 0, choices) is choices[0]
    finally:
        ui.renderer.pygame.quit()


def test_backup_overflow_keyboard_selects_correct_backup(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pygame = pytest.importorskip("pygame")
    from crystalvision.simulation.engine.ui import PygameUI

    game = make_game()
    ui = PygameUI(game, choice_agent=None, ai_delay_ms=0, end_delay_ms=0)
    try:
        choices = tuple(
            Permanent(make_card(f"BK{index}", card_type="Backup")) for index in range(3)
        )
        events = [
            pygame.event.Event(pygame.KEYDOWN, key=pygame.K_DOWN),
            pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN),
        ]
        monkeypatch.setattr(ui, "_draw", lambda *_args, **_kwargs: None)
        monkeypatch.setattr(
            ui, "_draw_backup_overflow_panel", lambda *_args, **_kwargs: []
        )
        monkeypatch.setattr(ui.renderer.pygame.display, "flip", lambda: None)
        monkeypatch.setattr(ui.renderer.pygame.event, "wait", lambda: events.pop(0))

        assert ui._choose_backup_overflow(choices) is choices[1]
    finally:
        ui.renderer.pygame.quit()


def test_permanent_chooser_done_row_ends_up_to_choice(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pygame = pytest.importorskip("pygame")
    from crystalvision.simulation.engine.ui import PygameUI

    game = make_game()
    ui = PygameUI(game, choice_agent=None, ai_delay_ms=0, end_delay_ms=0)
    try:
        references = (PermanentRef(0, "backups", 0), PermanentRef(0, "backups", 1))
        events = [
            pygame.event.Event(pygame.KEYDOWN, key=pygame.K_UP),
            pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN),
        ]
        monkeypatch.setattr(ui, "_draw", lambda *_a, **_k: None)
        monkeypatch.setattr(ui, "_draw_permanent_choice_panel", lambda *_a: [])
        monkeypatch.setattr(pygame.display, "flip", lambda: None)
        monkeypatch.setattr(pygame.event, "wait", lambda: events.pop(0))
        assert ui._choose_permanent(references, None, allow_none=True) is None
        events[:] = [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN)]
        assert ui._choose_permanent(references, None, allow_none=True) == references[0]
        # Without allow_none there is no Done row; Escape picks the first target.
        events[:] = [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE)]
        assert ui._choose_permanent(references, None) == references[0]

        rendered = []
        monkeypatch.undo()
        monkeypatch.setattr(
            ui.renderer.inner,
            "blit_text",
            lambda text, *_a, **_k: rendered.append(str(text)),
        )
        game.active_player().backups = [
            Permanent(make_card("B0", card_type="Backup")),
            Permanent(make_card("B1", card_type="Backup")),
        ]
        source = Permanent(make_card("SRC"), entered_turn=0)
        ui._draw_permanent_choice_panel(
            references, 0, source, None, "Done - choose no more"
        )
        assert "Done - choose no more" in rendered
    finally:
        ui.renderer.pygame.quit()


def test_hand_limit_discard_picker_allows_changing_selection_before_confirm(
    monkeypatch,
):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pygame = pytest.importorskip("pygame")
    from crystalvision.simulation.engine.actions import DiscardToHandLimit, EndTurn
    from crystalvision.simulation.engine.ui import PygameUI, action_label, window_title

    game = make_game()
    player = game.active_player()
    player.hand = [make_card(f"H{index}") for index in range(7)]
    game.apply(EndTurn())
    actions = game.legal_actions()
    assert game.decision_player == 0 and len(actions) == 21
    assert window_title(game) == "End Phase - discard down to your hand limit"
    assert (
        action_label(game, DiscardToHandLimit((0, 6)))
        == "Discard H0 Card H0, H6 Card H6"
    )

    ui = PygameUI(game, choice_agent=None, ai_delay_ms=0, end_delay_ms=0)
    try:

        def key(code):
            return pygame.event.Event(pygame.KEYDOWN, key=code)

        down, enter, confirm = pygame.K_DOWN, pygame.K_RETURN, pygame.K_d
        events = [
            key(enter),  # mark H0
            key(confirm),  # only 1 of 2 marked: must not confirm
            key(down),
            key(enter),  # mark H1
            key(enter),  # (still on H1) unmark H1
            key(down),
            key(enter),  # mark H2 -> {0, 2}
            key(enter),  # unmark H2
            key(down),
            key(down),
            key(down),
            key(down),
            key(enter),  # mark H6 -> {0, 6}
            key(down),
            key(enter),  # Confirm row with exactly {0, 6} marked
        ]
        monkeypatch.setattr(ui, "_draw", lambda *_a, **_k: None)
        monkeypatch.setattr(ui, "_draw_hand_discard_panel", lambda *_a, **_k: [])
        monkeypatch.setattr(ui.renderer.pygame.display, "flip", lambda: None)
        monkeypatch.setattr(ui.renderer.pygame.event, "wait", lambda: events.pop(0))
        choice = ui._choose(actions)
        assert choice == DiscardToHandLimit((0, 6))
        assert choice in actions
        assert len(events) == 0
    finally:
        ui.renderer.pygame.quit()


def test_hand_limit_discard_offered_to_turn_player_only_in_full_ui(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pytest.importorskip("pygame")
    from crystalvision.simulation.engine.actions import DiscardToHandLimit, EndTurn
    from crystalvision.simulation.engine.ui import PygameUI

    game = make_game()
    game.active_player().hand = [make_card(f"H{index}") for index in range(7)]
    seen: list[tuple[int, int]] = []

    class Recorder:
        def choose(self, g, actions):
            if all(isinstance(a, DiscardToHandLimit) for a in actions):
                seen.append((g.decision_player, len(actions)))
            return actions[0] if not isinstance(actions[0], EndTurn) else actions[-1]

    ui = PygameUI(game, choice_agent=Recorder(), ai_delay_ms=0, end_delay_ms=0)
    try:
        game.apply(EndTurn())
        choice = ui._choose(game.legal_actions())
        seen.append((game.decision_player, 21))
        game.apply(choice, player_index=game.decision_player)
        assert game.state.turn == 2 and len(game.state.players[0].hand) == 5
        assert all(seat == 0 for seat, _ in seen)
        assert not any(isinstance(a, DiscardToHandLimit) for a in game.legal_actions())
    finally:
        ui.renderer.pygame.quit()


class SlowAgent:
    """An AI seat that blocks like an LLM call until the test releases it."""

    def __init__(self, release, fail=None):
        self.release = release
        self.fail = fail
        self.threads = []
        self.stats = {}

    def choose(self, game, actions):
        self.threads.append(threading.current_thread())
        self.release.wait(5)
        if self.fail is not None:
            raise self.fail
        return actions[-1]

    def choose_mulligan(self, game, player_index):
        self.threads.append(threading.current_thread())
        self.release.wait(5)
        return True

    def ask_choice(self, game, seat, header, options, source=""):
        self.threads.append(threading.current_thread())
        self.release.wait(5)
        return 1


def slow_ui(monkeypatch, agent, auto_start=True):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pytest.importorskip("pygame")
    from crystalvision.simulation.engine.ui import PygameUI

    game = Game([make_deck("A"), make_deck("B")], seed=1, auto_start=auto_start)
    ui = PygameUI(game, ai_delay_ms=0, end_delay_ms=0, ai_agent=agent)
    frames = []
    original = ui._draw

    def counting_draw(*args, **kwargs):
        frames.append(ui.thinking)
        original(*args, **kwargs)
        if len([f for f in frames if f]) == 3:
            agent.release.set()  # the "model" answers after a few frames

    ui._draw = counting_draw
    return ui, game, frames


def test_ai_decision_runs_off_the_ui_thread_while_rendering(monkeypatch):
    agent = SlowAgent(threading.Event())
    ui, game, frames = slow_ui(monkeypatch, agent)
    try:
        actions = game.legal_actions()
        choice = ui._think(agent.choose, game, actions)

        assert choice == actions[-1]
        assert agent.threads and agent.threads[0] is not threading.main_thread()
        # The window kept drawing, with the thinking banner, during the call.
        assert sum(1 for label in frames if label) >= 3
        assert ui.thinking is None and ui.thinking_seat is None
    finally:
        ui.renderer.pygame.quit()


def test_ai_decision_error_reraises_on_the_ui_thread(monkeypatch):
    agent = SlowAgent(threading.Event(), fail=RuntimeError("model down"))
    ui, game, _ = slow_ui(monkeypatch, agent)
    try:
        with pytest.raises(RuntimeError, match="model down"):
            ui._think(agent.choose, game, game.legal_actions())
        assert ui.thinking is None and ui.thinking_seat is None
    finally:
        ui.renderer.pygame.quit()


def test_closing_the_window_while_the_ai_thinks_stops_play(monkeypatch):
    from crystalvision.simulation.engine.ui import WindowClosed

    agent = SlowAgent(threading.Event())
    ui, game, _ = slow_ui(monkeypatch, agent)
    try:
        ui.renderer.handle_events = lambda: False
        with pytest.raises(WindowClosed):
            ui._think(agent.choose, game, game.legal_actions())
        assert ui.thinking is None and ui.thinking_seat is None
        agent.release.set()
        assert ui.play() is None  # closed: no further decision, no action applied
        assert len(agent.threads) == 1
    finally:
        ui.renderer.pygame.quit()


def test_play_applies_the_ai_choice_on_the_ui_thread(monkeypatch):
    agent = SlowAgent(threading.Event())
    ui, game, _ = slow_ui(monkeypatch, agent)
    applied = []
    real_apply = game.apply

    def apply(action, player_index=None):
        applied.append((threading.current_thread(), player_index))
        return real_apply(action, player_index=player_index)

    game.apply = apply
    ui.max_steps = 1
    try:
        game.state.turn_player = 1  # the AI seat acts first
        game.state.priority_player = 1
        ui.play()
        assert applied and applied[0][0] is threading.main_thread()
        assert len(agent.threads) == 1
    finally:
        ui.renderer.pygame.quit()


def test_ai_mulligan_and_mid_effect_choices_are_offloaded(monkeypatch):
    agent = SlowAgent(threading.Event())
    ui, game, _ = slow_ui(monkeypatch, agent, auto_start=False)
    try:
        assert ui._choose_mulligan(1) is True
        assert agent.threads[0] is not threading.main_thread()
        agent.release.clear()
        agent.threads.clear()
        # The hook installed on the agent hands the model call to the worker.
        assert agent.ask_choice(game, 1, "Pick", ["a", "b"]) == 1
        assert agent.threads[0] is not threading.main_thread()
    finally:
        ui.renderer.pygame.quit()


def test_default_random_ai_is_not_offloaded(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pytest.importorskip("pygame")
    from crystalvision.simulation.engine.ui import PygameUI

    ui = PygameUI(make_game(), choice_agent=RandomAgent(seed=1))
    try:
        assert ui._think(threading.current_thread) is threading.main_thread()
    finally:
        ui.renderer.pygame.quit()


@pytest.mark.parametrize("human_player, top_half", [(0, True), (1, False)])
def test_thinking_badge_is_centred_in_the_ai_seats_half(
    monkeypatch, human_player, top_half
):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pytest.importorskip("pygame")
    from crystalvision.simulation.engine.ui import PygameUI

    ui = PygameUI(
        make_game(),
        human_player=human_player,
        ai_delay_ms=0,
        ai_agent=SlowAgent(threading.Event()),
    )
    try:
        ui._draw()
        assert ui.overlay_rects == []  # idle: no badge
        ui.thinking, ui.thinking_seat = "Opponent is thinking", 1 - human_player
        ui._draw()
        (rect,) = ui.overlay_rects
        screen = ui.renderer.inner.screen
        width, height = screen.get_size()
        assert rect.centerx == width // 2
        # Seat 0 plays on the bottom half, seat 1 on the top half.
        assert (rect.centery < height // 2) == top_half
        assert rect.centery == (height // 4 if top_half else height * 3 // 4)
        assert screen.get_at(rect.center) != (7, 99, 36, 255)  # badge, not felt
    finally:
        ui.renderer.pygame.quit()


def test_phase_statuses_mark_current_done_and_upcoming():
    from crystalvision.simulation.engine.state import Phase
    from crystalvision.simulation.engine.ui import phase_statuses

    game = make_game()
    for phase in Phase:
        game.state.phase = phase
        rows = phase_statuses(game)
        assert [label for _, label, _ in rows] == [
            "Active",
            "Draw",
            "Main 1",
            "Attack",
            "Main 2",
            "End",
        ]
        statuses = [status for _, _, status in rows]
        assert statuses.count("current") == 1
        current = statuses.index("current")
        assert rows[current][0] is phase
        assert set(statuses[:current]) <= {"done"}
        assert set(statuses[current + 1 :]) <= {"upcoming"}


def test_phase_tracker_draws_a_lit_chip_for_the_current_phase(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pytest.importorskip("pygame")
    from crystalvision.simulation.engine.state import Phase, Step
    from crystalvision.simulation.engine.ui import STEP_LABELS, PygameUI

    assert set(STEP_LABELS) == set(Step)
    ui = PygameUI(make_game(), choice_agent=RandomAgent(seed=1))
    try:
        game = ui.game
        screen = ui.renderer.inner.screen
        width, height = screen.get_size()
        # chip_w 96 + gap 6, six chips right-aligned with a 16px margin
        left = width - 16 - 6 * 102 + 6
        y = height // 2

        def chip_pixel(index: int):
            return screen.get_at((left + index * 102 + 90, y - 12))[:3]

        game.state.phase = Phase.MAIN_1
        game.state.turn_player = ui.human_player
        ui._draw()
        main_1, attack = chip_pixel(2), chip_pixel(3)
        assert main_1 != attack  # the current chip is lit, upcoming ones are not
        assert main_1[0] > 60 and main_1[0] > attack[0]  # gold-tinted fill

        # Opponent's turn: same chip, red accent rather than gold.
        game.state.turn_player = 1 - ui.human_player
        ui._draw()
        assert chip_pixel(2)[1] < main_1[1]
    finally:
        ui.renderer.pygame.quit()
