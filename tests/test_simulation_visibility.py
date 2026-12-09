"""Reveal-all vs rules-accurate no-reveal rendering (issue #19).

FFTCG Comprehensive Rules ver.3.3: hidden Zones are the Main Deck (7.9.2)
and Hands (7.11.2, owner sees own; 7.6.1); public Zones are the Field
(7.7.2), Damage Zone (7.8.3), Break Zone (7.10.2), Stack (7.12.2) and
Removed from Play (7.13.2) except face-down cards (7.6.2, 7.13.3).
"""

from dataclasses import dataclass, replace

import numpy as np
import pytest

from crystalvision.simulation.engine.cards import Card
from crystalvision.simulation.engine.state import Permanent

from .test_simulation_hover_preview import board_game
from .test_simulation_ui import make_card, make_game

SCREEN_HEIGHT = 1200


@dataclass(frozen=True)
class FaceDownCard(Card):
    face_down: bool = True


@pytest.fixture
def pg(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    yield pytest.importorskip("pygame")


def make_renderer(game, **kwargs):
    from crystalvision.simulation.engine.render import PygameRenderer

    return PygameRenderer(
        game, render_mode="rgb_array", screen_height=SCREEN_HEIGHT, **kwargs
    )


def frame(renderer, hover_pos=None):
    return renderer.render(hover_pos=hover_pos).copy()


def secret(card, tag="X"):
    """Same zone slot, different hidden information everywhere."""
    return replace(
        card,
        code=f"SECRET-{tag}",
        name=f"Secret {tag}",
        text=f"Hidden text {tag}",
        elements=("Water",),
        cost=7,
        power=9000,
        card_type="Summon",
        job="Spy",
    )


def hidden_cards(game, viewer):
    """Cards ``viewer`` must never see: other hands + every Main Deck."""
    cards = []
    for index, player in enumerate(game.state.players):
        if index != viewer:
            cards.extend(player.hand)
        cards.extend(player.deck)
    return cards


def swap_hidden(game, viewer, tag="X"):
    for index, player in enumerate(game.state.players):
        if index != viewer:
            player.hand = [
                secret(card, f"{tag}H{n}") for n, card in enumerate(player.hand)
            ]
        player.deck = [secret(card, f"{tag}D{n}") for n, card in enumerate(player.deck)]


class TextSpyFont:
    def __init__(self, font, seen):
        self._font = font
        self._seen = seen

    def render(self, text, *args, **kwargs):
        self._seen.append(str(text))
        return self._font.render(text, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._font, name)


def install_spies(inner, monkeypatch):
    """Record every code, card and string reaching image/text functions."""
    codes, cards, texts = [], [], []

    def wrap_code(name):
        original = getattr(inner, name)

        def spy(code, *args, **kwargs):
            codes.append(code)
            return original(code, *args, **kwargs)

        monkeypatch.setattr(inner, name, spy)

    for name in (
        "get_scaled_card_image",
        "get_card_image",
        "get_card_source",
        "get_full_card_source",
        "get_placeholder_image",
        "blit_card",
        "blit_card_rect",
    ):
        wrap_code(name)

    original_icons = inner.render_card_cost_icons

    def icons(card, *args, **kwargs):
        cards.append(card)
        return original_icons(card, *args, **kwargs)

    monkeypatch.setattr(inner, "render_card_cost_icons", icons)
    original_font = inner.get_font
    monkeypatch.setattr(
        inner, "get_font", lambda *a: TextSpyFont(original_font(*a), texts)
    )
    return codes, cards, texts


def assert_no_leak(hidden, codes, cards, texts):
    for card in hidden:
        assert card.code not in codes, card.code
        assert not any(c is card for c in cards), card.code
        for text in texts:
            assert card.code not in text, (card.code, text)
            assert card.name not in text, (card.name, text)


# ----------------------------------------------------------------------
# Shared policy (crystalvision.simulation.render.card_visible)
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    "zone, owner, viewer, expected",
    [
        ("hand", 0, 0, True),  # CR 7.11.2 own hand
        ("hand", 1, 0, False),  # CR 7.11.2 opponent hand
        ("deck", 0, 0, False),  # CR 7.9.2 even the owner
        ("deck", 1, 0, False),
        ("forwards", 1, 0, True),  # CR 7.7.2
        ("backups", 1, 0, True),
        ("monsters", 1, 0, True),
        ("damage_zone", 1, 0, True),  # CR 7.8.3
        ("break_zone", 1, 0, True),  # CR 7.10.2
        ("stack", 1, 0, True),  # CR 7.12.2
        ("removed_from_game", 1, 0, True),  # CR 7.13.2
        ("lb_deck", 0, 0, False),  # not modelled: fails closed
    ],
)
def test_card_visible_matrix(pg, zone, owner, viewer, expected):
    from crystalvision.simulation.render import card_visible

    assert card_visible(owner, zone, reveal_all=False, viewer=viewer) is expected
    assert card_visible(owner, zone, reveal_all=True, viewer=viewer) is True


@pytest.mark.parametrize(
    "zone",
    ["forwards", "damage_zone", "break_zone", "stack", "removed_from_game"],
)
def test_face_down_cards_in_public_zones_are_hidden(pg, zone):
    from crystalvision.simulation.render import card_visible

    card = FaceDownCard("FD-1", "Face Down", ("Fire",), 1, 1000, "Forward")
    assert not card_visible(1, zone, reveal_all=False, viewer=1, card=card)
    assert not card_visible(0, zone, reveal_all=False, viewer=1, card=card)
    face_up = make_card("FU-1")
    assert card_visible(1, zone, reveal_all=False, viewer=0, card=face_up)


@pytest.mark.parametrize("viewer", [None, -1, 2, True, "0", 0.0])
def test_invalid_viewer_is_rejected(pg, viewer):
    from crystalvision.simulation.render import FFTCGRender, validate_viewer

    with pytest.raises(ValueError):
        validate_viewer(viewer)
    with pytest.raises(ValueError):
        FFTCGRender(400, "rgb_array", reveal_all=False, viewer=viewer)
    game = make_game()
    with pytest.raises(ValueError):
        make_renderer(game, reveal_all=False, viewer=viewer)
    renderer = make_renderer(game)
    if viewer is not None:  # render_game(viewer=None) keeps the current seat
        with pytest.raises(ValueError):
            renderer.inner.render_game(game.state, reveal_all=False, viewer=viewer)
    # Attributes set directly are also checked at render time.
    renderer.inner.reveal_all, renderer.inner.viewer = False, viewer
    with pytest.raises(ValueError):
        renderer.render()
    renderer.close()


def test_defaults_are_no_reveal_for_seat_0(pg, monkeypatch):
    """Owner decision on PR #73: no-reveal is the default everywhere."""
    from crystalvision.simulation.render import FFTCGRender

    inner = FFTCGRender(400, "rgb_array")
    assert inner.reveal_all is False and inner.viewer == 0
    game = board_game()
    renderer = make_renderer(game)  # no visibility arguments at all
    assert renderer.inner.reveal_all is False and renderer.inner.viewer == 0
    codes, cards, texts = install_spies(renderer.inner, monkeypatch)
    renderer.render()
    assert_no_leak(hidden_cards(game, 0), codes, cards, texts)
    for card in game.state.players[0].hand:  # own hand still drawn
        assert card.code in codes
    renderer.close()

    # Pixel equality on the default call; explicit reveal_all=True differs.
    other = board_game()
    swap_hidden(other, 0)
    assert np.array_equal(
        frame(make_renderer(board_game())), frame(make_renderer(other))
    )
    assert not np.array_equal(
        frame(make_renderer(board_game(), reveal_all=True)),
        frame(make_renderer(other, reveal_all=True)),
    )


def test_render_game_viewer_keyword_switches_seat(pg):
    game = board_game()
    renderer = make_renderer(game)
    inner = renderer.inner
    inner.render_game(game.state, viewer=1)
    recorded = {card.code for _rect, card in inner.card_hit_rects}
    assert inner.viewer == 1 and inner.reveal_all is False
    assert "BH-0" in recorded and "AH-0" not in recorded
    inner.render_game(game.state, reveal_all=True)
    assert inner.viewer == 1 and inner.reveal_all is True
    renderer.close()


# ----------------------------------------------------------------------
# Explicit reveal_all=True + pixel equality
# ----------------------------------------------------------------------
@pytest.mark.parametrize("viewer", [0, 1])
def test_hidden_cards_cannot_change_no_reveal_pixels(pg, viewer):
    game_a, game_b = board_game(), board_game()
    swap_hidden(game_b, viewer)
    assert [c.code for c in game_a.state.players[1 - viewer].hand] != [
        c.code for c in game_b.state.players[1 - viewer].hand
    ]
    hidden = make_renderer(game_a, reveal_all=False, viewer=viewer)
    other = make_renderer(game_b, reveal_all=False, viewer=viewer)
    assert np.array_equal(frame(hidden), frame(other))

    # Reveal-all shows exactly the difference no-reveal masks.
    hidden.inner.set_visibility(True)
    other.inner.set_visibility(True)
    assert not np.array_equal(frame(hidden), frame(other))
    hidden.close()


def test_reveal_all_renders_both_hands_and_deck_top_as_before(pg, monkeypatch):
    game = board_game()
    renderer = make_renderer(game, reveal_all=True)
    codes, cards, _texts = install_spies(renderer.inner, monkeypatch)
    renderer.render()
    for player in game.state.players:
        for card in player.hand:
            assert card.code in codes
            assert any(c is card for c in cards)
        assert player.deck[0].code in codes  # historical deck-top drawing
    renderer.close()


@pytest.mark.parametrize("viewer", [0, 1])
def test_spy_hidden_codes_never_reach_image_or_text(pg, monkeypatch, viewer):
    game = board_game()
    renderer = make_renderer(game, reveal_all=False, viewer=viewer)
    inner = renderer.inner
    codes, cards, texts = install_spies(inner, monkeypatch)
    renderer.render()
    assert_no_leak(hidden_cards(game, viewer), codes, cards, texts)

    # Positive controls: an implementation hiding everything must fail.
    me, them = game.state.players[viewer], game.state.players[1 - viewer]
    for card in me.hand:
        assert card.code in codes and any(c is card for c in cards)
    for player in (me, them):
        for zone in ("forwards", "backups", "monsters"):
            for permanent in getattr(player, zone):
                assert permanent.card.code in codes
        assert player.damage_zone[0].code in codes
        assert player.break_zone[-1].code in codes
    # Public counts stay visible.
    assert f"Deck ({len(them.deck)})" in texts
    assert f"Break ({len(them.break_zone)})" in texts
    renderer.close()


@pytest.mark.parametrize("viewer", [0, 1])
def test_public_and_own_cards_change_no_reveal_pixels(pg, viewer):
    """Changing visible information must change the frame (positive control)."""
    base = make_renderer(board_game(), reveal_all=False, viewer=viewer)
    reference = frame(base)
    edits = {
        "own hand": lambda p: setattr(
            p[viewer], "hand", [secret(c, "O") for c in p[viewer].hand]
        ),
        "opponent forward": lambda p: setattr(
            p[1 - viewer].forwards[0], "card", secret(p[1 - viewer].forwards[0].card)
        ),
        "opponent damage zone": lambda p: setattr(
            p[1 - viewer], "damage_zone", [secret(p[1 - viewer].damage_zone[0])]
        ),
        "opponent break zone": lambda p: p[1 - viewer].break_zone.append(
            secret(p[1 - viewer].break_zone[0], "B")
        ),
        "opponent dull state": lambda p: setattr(
            p[1 - viewer].backups[0], "dull", True
        ),
    }
    for label, edit in edits.items():
        game = board_game()
        edit(game.state.players)
        changed = make_renderer(game, reveal_all=False, viewer=viewer)
        assert not np.array_equal(reference, frame(changed)), label
    base.close()


def test_hidden_card_counts_render_as_card_backs(pg):
    """Opponent hand size stays countable; the backs carry no identity."""
    game = board_game()
    renderer = make_renderer(game, reveal_all=False, viewer=0)
    inner = renderer.inner
    back = inner.get_card_back(84)
    fewer = board_game()
    fewer.state.players[1].hand.pop()
    assert not np.array_equal(
        frame(renderer), frame(make_renderer(fewer, reveal_all=False, viewer=0))
    )

    # The opponent hand slot shows exactly the card back.
    renderer.render()
    x, y = 20 + 36, inner._row_y(1, 42, 84)
    region = inner.screen.subsurface((x, y, 36, 84))
    expected = back.subsurface((0, 0, 36, 84))
    assert np.array_equal(pg.surfarray.array3d(region), pg.surfarray.array3d(expected))
    renderer.close()


def test_card_back_depends_only_on_height(pg):
    import inspect

    from crystalvision.simulation.render import FFTCGRender

    params = list(inspect.signature(FFTCGRender.get_card_back).parameters)
    assert params == ["self", "height"]
    inner = FFTCGRender(400, "rgb_array")
    back = inner.get_card_back(54)
    assert back.get_height() == 54
    assert back.get_width() == inner.get_scaled_card_image("ANY", 54).get_width()


def test_unicode_and_placeholder_hidden_cards(pg, monkeypatch):
    game_a, game_b = board_game(), board_game()
    opponent = game_b.state.players[1]
    opponent.hand = [
        replace(
            card, code=f"秘密-{n}", name="ティファ Tifa 《火》", text="[[ex]]EX BURST"
        )
        for n, card in enumerate(opponent.hand)
    ]
    a = make_renderer(game_a, reveal_all=False, viewer=0)
    b = make_renderer(game_b, reveal_all=False, viewer=0)
    codes, cards, texts = install_spies(b.inner, monkeypatch)
    assert np.array_equal(frame(a), frame(b))
    assert_no_leak(opponent.hand, codes, cards, texts)
    # Reveal-all still draws the unicode placeholder without crashing.
    b.inner.set_visibility(True)
    assert not np.array_equal(frame(a), frame(b))
    a.close()


def test_empty_hidden_and_public_zones(pg):
    game = make_game()
    for player in game.state.players:
        player.hand, player.deck = [], []
        player.damage_zone, player.break_zone = [], []
        player.forwards, player.backups, player.monsters = [], [], []
    for viewer in (0, 1):
        renderer = make_renderer(game, reveal_all=False, viewer=viewer)
        assert frame(renderer).shape == (SCREEN_HEIGHT, renderer.inner.screen_width, 3)
        assert renderer.inner.card_hit_rects == []
    renderer.close()


# ----------------------------------------------------------------------
# Face-down public-zone cards (CR 7.6.2, 7.13.3)
# ----------------------------------------------------------------------
def test_face_down_public_cards_carry_no_information(pg, monkeypatch):
    game = board_game()
    face_down = FaceDownCard(
        "FACEDOWN-1", "Face Down Name", ("Ice",), 5, 7000, "Forward", text="Secret"
    )
    opponent = game.state.players[1]
    opponent.damage_zone.append(face_down)
    opponent.break_zone.append(face_down)
    opponent.forwards.append(Permanent(face_down))
    renderer = make_renderer(game, reveal_all=False, viewer=0)
    codes, cards, texts = install_spies(renderer.inner, monkeypatch)
    renderer.render()
    assert_no_leak([face_down], codes, cards, texts)
    assert all(card is not face_down for _r, card in renderer.inner.card_hit_rects)
    # Neighbouring face-up public cards are still drawn.
    assert opponent.damage_zone[0].code in codes
    assert opponent.forwards[0].card.code in codes
    renderer.close()


def test_removed_from_play_effect_source_visibility(pg):
    from types import SimpleNamespace

    game = board_game()
    renderer = make_renderer(game, reveal_all=False, viewer=0)
    renderer.render()
    inner = renderer.inner
    face_up = make_card("RFG-UP")
    face_down = FaceDownCard("RFG-DOWN", "Down", ("Fire",), 1, 1000, "Forward")
    game.state.players[1].removed_from_game = [face_up, face_down]
    assert inner.effect_source_visible(
        SimpleNamespace(source_card=face_up, source_name=face_up.name)
    )
    assert not inner.effect_source_visible(
        SimpleNamespace(source_card=face_down, source_name=face_down.name)
    )
    renderer.close()


# ----------------------------------------------------------------------
# Hover (no hit rects for hidden cards)
# ----------------------------------------------------------------------
@pytest.mark.parametrize("viewer", [0, 1])
def test_hover_records_only_visible_cards(pg, viewer):
    game = board_game()
    renderer = make_renderer(game, reveal_all=False, viewer=viewer)
    renderer.render()
    recorded = {card.code for _rect, card in renderer.inner.card_hit_rects}
    hidden = {card.code for card in hidden_cards(game, viewer)}
    assert not recorded & hidden
    me, them = game.state.players[viewer], game.state.players[1 - viewer]
    assert {card.code for card in me.hand} <= recorded
    assert {p.card.code for p in them.forwards} <= recorded
    # Hovering an opponent hand card shows nothing.
    y = renderer.inner._row_y(1 - viewer, 42, 84) + 40
    assert renderer.inner.card_at((60, y)) is None
    renderer.close()


# ----------------------------------------------------------------------
# Game log filtering
# ----------------------------------------------------------------------
def test_log_hides_whether_hidden_zones_held_matching_cards(pg):
    from crystalvision.simulation.render import visible_log_entries

    pairs = [
        (
            "[turn 3] Cid (1-001H) - Search: searches; chooses not to find",
            "[turn 3] Cid (1-001H) - Search: searches; finds no matching card",
        ),
        (
            "[turn 3] Cid (1-001H) - Search: chooses not to find",
            "[turn 3] Cid (1-001H) - Search: finds no matching card",
        ),
        (
            "[turn 3] Cid (1-001H) - Play: player_1 chooses not to play",
            "[turn 3] Cid (1-001H) - Play: no legal card to play from hand",
        ),
    ]
    for one, two in pairs:
        assert visible_log_entries([one], reveal_all=False) == visible_log_entries(
            [two], reveal_all=False
        )
        assert visible_log_entries([one, two], reveal_all=True) == [one, two]
    public = "[turn 3] Cid (1-001H) - Search: searches; chooses 1-002C Tifa"
    assert visible_log_entries([public], reveal_all=False) == [public]


# ----------------------------------------------------------------------
# PygameUI (viewer = human_player)
# ----------------------------------------------------------------------
def make_ui(game, human_player, **kwargs):
    from crystalvision.simulation.engine.agents import RandomAgent
    from crystalvision.simulation.engine.ui import PygameUI

    return PygameUI(
        game,
        human_player=human_player,
        choice_agent=RandomAgent(seed=1),
        ai_delay_ms=0,
        end_delay_ms=0,
        **kwargs,
    )


@pytest.mark.parametrize("human", [0, 1])
def test_ui_defaults_to_no_reveal_for_the_human_seat(pg, monkeypatch, human):
    game = board_game()
    game.state.turn_player = human
    ui = make_ui(game, human)  # no reveal_all argument
    inner = ui.renderer.inner
    assert ui.reveal_all is False and inner.reveal_all is False
    assert inner.viewer == human
    codes, cards, texts = install_spies(inner, monkeypatch)
    ui._draw(game.legal_actions())
    assert_no_leak(hidden_cards(game, human), codes, cards, texts)
    ui.renderer.pygame.quit()

    # Explicit reveal_all=True (hotseat) draws both hands.
    ui = make_ui(board_game(), human, reveal_all=True)
    codes, _cards, _texts = install_spies(ui.renderer.inner, monkeypatch)
    ui._draw()
    for player in ui.game.state.players:
        assert {card.code for card in player.hand} <= set(codes)
    ui.renderer.pygame.quit()


@pytest.mark.parametrize("human", [0, 1])
def test_ui_no_reveal_draws_for_the_human_seat(pg, monkeypatch, human):
    game = board_game()
    game.state.turn_player = human
    ui = make_ui(game, human, reveal_all=False)
    inner = ui.renderer.inner
    assert inner.viewer == human and inner.reveal_all is False
    game.state.log.append("[turn 1] Cid - Search: searches; finds no matching card")
    codes, cards, texts = install_spies(inner, monkeypatch)
    actions = game.legal_actions()
    ui._draw(actions)
    assert_no_leak(hidden_cards(game, human), codes, cards, texts)
    assert any("searches; finds no card" in text for text in texts)
    assert not any("matching" in text for text in texts)
    for card in game.state.players[human].hand:
        assert card.code in codes
    ui.renderer.pygame.quit()


def test_ui_never_shows_opponent_actions_or_details(pg, monkeypatch):
    from crystalvision.simulation.engine.actions import PlayCard

    game = board_game()
    game.state.turn_player = 1  # the opponent decides
    ui = make_ui(game, 0, reveal_all=False)
    opponent_hand = game.state.players[1].hand
    actions = [PlayCard(0)]
    assert ui._selected_detail(actions) is None
    codes, cards, texts = install_spies(ui.renderer.inner, monkeypatch)
    ui._draw(actions)
    assert_no_leak(opponent_hand, codes, cards, texts)

    # Reveal-all keeps the historical (unsafe) panel.
    ui.reveal_all = True
    assert opponent_hand[0].code in ui._selected_detail(actions)[0]
    ui.renderer.pygame.quit()


# ----------------------------------------------------------------------
# PettingZoo + CLI wiring
# ----------------------------------------------------------------------
def test_pettingzoo_no_reveal_wiring(pg):
    pytest.importorskip("pettingzoo")
    from crystalvision.simulation.envs.pettingzoo import env

    from .test_simulation_ui import make_deck

    decks = [make_deck("A"), make_deck("B")]
    for bad in ("player_9", -1, 2, True, 1.0):
        with pytest.raises(ValueError):
            env(decks, render_mode="rgb_array", viewer=bad)

    # Default: no-reveal for the seat of the agent selected to act.
    default = env(decks, render_mode="rgb_array", seed=3)
    default.reset(seed=3)
    seat = default.possible_agents.index(default.agent_selection)
    default.render()
    assert default.renderer.inner.reveal_all is False
    assert default.renderer.inner.viewer == seat
    observation = default.observe(default.agent_selection)
    default.step(int(np.flatnonzero(observation["action_mask"])[0]))
    seat = default.possible_agents.index(default.agent_selection)
    default.render()
    assert default.renderer.inner.viewer == seat
    default.close()

    frames = []
    for tag in "XY":
        aec = env(decks, render_mode="rgb_array", seed=3)
        aec.reset(seed=3)
        seat = aec.possible_agents.index(aec.agent_selection)
        swap_hidden(aec.game, seat, tag)
        frames.append(aec.render().copy())
        aec.close()
    assert np.array_equal(*frames)

    explicit = env(decks, render_mode="rgb_array", seed=3, reveal_all=True)
    explicit.reset(seed=3)
    explicit.render()
    assert explicit.renderer.inner.reveal_all is True
    explicit.close()

    frames = []
    for tag in "XY":
        aec = env(
            decks, render_mode="rgb_array", seed=3, reveal_all=False, viewer="player_1"
        )
        aec.reset(seed=3)
        swap_hidden(aec.game, 1, tag)
        frames.append(aec.render().copy())
        assert aec.renderer.inner.viewer == 1
        assert aec.renderer.inner.reveal_all is False
        aec.close()
    assert np.array_equal(*frames)


def test_cli_visibility_flags(pg, monkeypatch):
    import crystalvision.simulation.engine.render as engine_render
    import crystalvision.simulation.engine.ui as engine_ui
    from crystalvision.simulate import build_parser, main

    args = build_parser().parse_args(["A", "B", "--pygame"])
    assert args.reveal == "forget" and args.viewer is None
    for mode in ("forget", "persist", "all"):
        assert build_parser().parse_args(["A", "B", f"--reveal={mode}"]).reveal == mode
    for bad in (
        ["--no-reveal"],  # removed: no-reveal is the default
        ["--reveal-all"],  # removed: replaced by --reveal=all
        ["--reveal=everything"],  # not a mode
        ["--pygame", "--human", "--viewer", "2"],  # --human is player 1
        ["--pygame", "--human", "--reveal=persist", "--viewer", "2"],
        ["--pygame", "--viewer", "3"],
    ):
        with pytest.raises(SystemExit):
            main(["2016_FFVII", "2016_FFX", *bad])

    uis = []

    class FakeUI:
        def __init__(self, game, **kwargs):
            uis.append(kwargs)

        def start_with_mulligan(self):
            pass

        def play(self):
            pass

    monkeypatch.setattr(engine_ui, "PygameUI", FakeUI)
    decks = ["2016_FFVII", "2016_FFX", "--pygame", "--human"]
    main(decks)
    main([*decks, "--reveal=persist"])
    main([*decks, "--reveal=all"])
    main([*decks, "--reveal=all", "--viewer", "2"])  # ignored under all
    assert [ui["reveal_mode"] for ui in uis] == ["forget", "persist", "all", "all"]
    assert all(ui["human_player"] == 0 for ui in uis)

    seen = []

    class FakeRenderer:
        def __init__(self, game, **kwargs):
            seen.append(kwargs)

        def handle_events(self):
            return False

        def render(self):
            return None

        def tick(self):
            pass

        def close(self):
            pass

    monkeypatch.setattr(engine_render, "PygameRenderer", FakeRenderer)
    main(["2016_FFVII", "2016_FFX", "--pygame"])
    main(["2016_FFVII", "2016_FFX", "--pygame", "--viewer", "2"])
    main(["2016_FFVII", "2016_FFX", "--pygame", "--reveal=persist", "--viewer", "2"])
    main(["2016_FFVII", "2016_FFX", "--pygame", "--reveal=all"])
    assert [(r["reveal_mode"], r["viewer"]) for r in seen] == [
        ("forget", 0),
        ("forget", 1),
        ("persist", 1),
        ("all", 0),
    ]


# ----------------------------------------------------------------------
# Per-seat AI visibility toggle (PettingZoo rendering only)
# ----------------------------------------------------------------------
def _env(reveal_all, viewer=None):
    pytest.importorskip("pettingzoo")
    from crystalvision.simulation.envs.pettingzoo import env

    from .test_simulation_ui import make_deck

    aec = env(
        [make_deck("A"), make_deck("B")],
        render_mode="rgb_array",
        seed=3,
        reveal_all=reveal_all,
        viewer=viewer,
    )
    aec.reset(seed=3)
    return aec


def _frames_differ_on_hidden(reveal_all, viewer):
    """Whether changing ``viewer``'s hidden cards changes its rendered frame."""
    frames = []
    for tag in "XY":
        aec = _env(reveal_all, viewer)
        swap_hidden(aec.game, viewer, tag)
        frames.append(aec.render().copy())
        aec.close()
    return not np.array_equal(*frames)


@pytest.mark.parametrize(
    "reveal_all",
    [{0}, (0,), ["player_0"], {"player_0": True, "player_1": False}, {0: True}],
)
def test_per_seat_reveal_is_asymmetric(pg, monkeypatch, reveal_all):
    # Seat 0 toggled on sees the opponent hand + decks ...
    assert _frames_differ_on_hidden(reveal_all, 0)
    # ... while seat 1 keeps the rules view.
    assert not _frames_differ_on_hidden(reveal_all, 1)

    aec = _env(reveal_all, 1)
    aec.render()
    inner = aec.renderer.inner
    assert inner.reveal_all is False and inner.viewer == 1
    codes, cards, texts = install_spies(inner, monkeypatch)
    aec.render()
    assert_no_leak(hidden_cards(aec.game, 1), codes, cards, texts)
    aec.close()

    aec = _env(reveal_all, 0)
    aec.render()
    inner = aec.renderer.inner
    assert inner.reveal_all is True and inner.viewer == 0
    codes, _cards, _texts = install_spies(inner, monkeypatch)
    aec.render()
    assert {c.code for c in aec.game.state.players[1].hand} <= set(codes)
    aec.close()


def test_per_seat_reveal_other_way_round(pg):
    for spec in ({1}, {"player_1": True}):
        assert _frames_differ_on_hidden(spec, 1)
        assert not _frames_differ_on_hidden(spec, 0)


def test_per_seat_reveal_follows_the_acting_agent(pg):
    """Without a fixed viewer each frame uses the acting seat's toggle."""
    aec = _env({0, 1})  # both seats on via a set
    aec.render()
    assert aec.renderer.inner.reveal_all is True
    aec.close()
    aec = _env(set())
    seat = aec.possible_agents.index(aec.agent_selection)
    aec.close()
    for spec, expected in (({seat}, True), ({1 - seat}, False)):
        aec = _env(spec)
        aec.render()
        assert aec.renderer.inner.viewer == seat
        assert aec.renderer.inner.reveal_all is expected
        aec.close()


def test_plain_bool_reveal_all_unchanged(pg):
    from crystalvision.simulation.envs.pettingzoo import reveal_seats

    assert reveal_seats(True) == {0, 1} and reveal_seats(False) == frozenset()
    for viewer in (0, 1):
        assert _frames_differ_on_hidden(True, viewer)
        assert not _frames_differ_on_hidden(False, viewer)
    default = _env(False)
    assert default.reveal_seats == frozenset()
    default.close()


@pytest.mark.parametrize(
    "bad",
    [
        {2},
        {-1},
        {"player_9"},
        {True},
        {0.0},
        {"player_0": 1},  # values must be bool
        {0: True, "player_0": False},  # conflicting entries for one seat
        "player_0",  # bare string is ambiguous
        None,
        3,
    ],
)
def test_invalid_per_seat_reveal_rejected(pg, bad):
    pytest.importorskip("pettingzoo")
    from crystalvision.simulation.envs.pettingzoo import env

    from .test_simulation_ui import make_deck

    with pytest.raises(ValueError):
        env([make_deck("A"), make_deck("B")], reveal_all=bad)


def test_per_seat_toggle_leaves_observations_unchanged(pg):
    hidden, full = _env(False), _env({0, 1})
    for agent in hidden.possible_agents:
        a, b = hidden.observe(agent), full.observe(agent)
        assert np.array_equal(a["observation"], b["observation"])
        assert np.array_equal(a["action_mask"], b["action_mask"])
    hidden.close()
    full.close()


def _asset_back(pg, width, height):
    from crystalvision.simulation.render import FFTCGRender

    path = FFTCGRender.card_back_path.fget(None)
    source = pg.image.load(path)
    return FFTCGRender._scale_card_back(source, width, height)


def test_card_back_uses_bundled_asset(pg):
    from crystalvision.simulation.render import FFTCGRender

    inner = FFTCGRender(400, "rgb_array")
    back = inner.get_card_back(84)
    assert back.get_size() == (int(84 * 142 / 197), 84)
    assert np.array_equal(
        pg.surfarray.array3d(back),
        pg.surfarray.array3d(_asset_back(pg, *back.get_size())),
    )
    generated = FFTCGRender._generated_card_back(*back.get_size())
    assert not np.array_equal(
        pg.surfarray.array3d(back), pg.surfarray.array3d(generated)
    )
    # Identity-free loader and cache: size is the only key.
    assert list(inspect_params(FFTCGRender.get_card_back_source)) == ["self"]
    assert inner.get_card_back(84) is back
    assert inner.get_card_back(54) is not back
    assert inner.get_card_back_source() is inner.get_card_back_source()


def inspect_params(fn):
    import inspect

    return inspect.signature(fn).parameters


def test_card_back_aspect_crop_does_not_distort(pg):
    from crystalvision.simulation.render import FFTCGRender

    source = pg.Surface((100, 100))
    source.fill((10, 10, 10))
    source.fill((200, 0, 0), (0, 0, 10, 100))  # outer strips get cropped away
    source.fill((200, 0, 0), (90, 0, 10, 100))
    out = FFTCGRender._scale_card_back(source, 20, 40)
    assert out.get_size() == (20, 40)
    assert out.get_at((0, 20)).r < 20  # no red strip leaked in


def test_card_back_falls_back_when_asset_missing(pg, monkeypatch):
    from crystalvision.simulation.render import FFTCGRender

    monkeypatch.setattr(
        FFTCGRender, "card_back_path", property(lambda self: "/nonexistent/x.jpg")
    )
    inner = FFTCGRender(400, "rgb_array")
    assert inner.get_card_back_source() is None
    back = inner.get_card_back(84)
    assert back.get_size() == (int(84 * 142 / 197), 84)
    generated = FFTCGRender._generated_card_back(*back.get_size())
    assert np.array_equal(pg.surfarray.array3d(back), pg.surfarray.array3d(generated))
    game = board_game()
    renderer = make_renderer(game, reveal_all=False, viewer=0)
    monkeypatch.setattr(
        type(renderer.inner), "card_back_path", property(lambda self: "/nope.jpg")
    )
    assert frame(renderer).size > 0
    renderer.close()


def test_hidden_identities_render_identical_frames_with_asset_back(pg):
    game_a, game_b = board_game(), board_game()
    opp = game_b.state.players[1]
    opp.hand = [secret(c, "B") for c in opp.hand]
    a = make_renderer(game_a, reveal_all=False, viewer=0)
    b = make_renderer(game_b, reveal_all=False, viewer=0)
    assert np.array_equal(frame(a), frame(b))
    a.close()
    b.close()
