"""Reveal modes forget / persist / all (issue #19, PR #73 owner decision).

Persist: a seat that legally saw hidden Hand cards (``Game.reveal_cards``:
look at a hand, a searched card revealed under CR 15.1.1.8.1) keeps seeing
those card instances while they stay in that Hand. Knowledge lapses per
card when it leaves (CR 7.4), never transfers to another seat, never
unmasks the Main Deck (CR 7.9.2), and face-down cards stay hidden.
"""

import copy
import pickle
from dataclasses import dataclass

import numpy as np
import pytest

from crystalvision.simulation.engine.abilities import LuaEffectContext
from crystalvision.simulation.engine.cards import Card
from crystalvision.simulation.engine.rules import Game
from crystalvision.simulation.engine.state import HiddenZone, PlayerState

from .test_simulation_hover_preview import board_game
from .test_simulation_ui import make_card, make_deck
from .test_simulation_visibility import (
    assert_no_leak,
    frame,
    install_spies,
    make_renderer,
    secret,
)


@dataclass(frozen=True)
class FaceDownCard(Card):
    face_down: bool = True


@pytest.fixture
def pg(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    yield pytest.importorskip("pygame")


def drawn_codes(game, viewer, mode, monkeypatch):
    """Codes that reach the image/text functions for ``viewer`` in ``mode``."""
    renderer = make_renderer(game, reveal_mode=mode, viewer=viewer)
    codes, cards, texts = install_spies(renderer.inner, monkeypatch)
    renderer.render()
    renderer.close()
    return set(codes), cards, texts


def hit_codes(game, viewer, mode):
    renderer = make_renderer(game, reveal_mode=mode, viewer=viewer)
    renderer.render()
    codes = {card.code for _rect, card in renderer.inner.card_hit_rects}
    renderer.close()
    return codes


# ----------------------------------------------------------------------
# Engine knowledge store
# ----------------------------------------------------------------------
def test_hidden_zone_lapses_on_every_removal_and_keeps_survivors():
    a, b, c, d = (make_card(code) for code in "ABCD")
    zone = HiddenZone([a, b, c])
    zone.reveal_to(0, [a, b, c])
    assert zone.known_to(0) == {id(a), id(b), id(c)}
    assert zone.known_to(1) == frozenset()  # never another seat's

    zone.append(d)  # a new card is unknown, survivors stay known
    zone.sort(key=lambda card: card.code, reverse=True)  # reorder keeps them
    assert zone.known_to(0) == {id(a), id(b), id(c)}

    zone.pop(zone.index(a))
    zone.remove(b)
    assert zone.known_to(0) == {id(c)}
    del zone[zone.index(c)]
    assert zone.known_to(0) == frozenset()

    # A card that comes back is a new card (CR 7.4).
    zone.append(a)
    assert zone.known_to(0) == frozenset()
    zone.reveal_to(0, [a, d])
    zone[zone.index(a)] = b
    assert zone.known_to(0) == {id(d)}
    zone.clear()
    assert zone.known_to(0) == frozenset()

    # Revealing a card that is not in the zone records nothing.
    zone.reveal_to(0, [c])
    assert zone.known_to(0) == frozenset()


def test_hidden_zone_copy_pickle_and_reassignment():
    a = make_card("A")
    player = PlayerState(name="p", hand=[a])
    assert isinstance(player.hand, HiddenZone) and isinstance(player.deck, HiddenZone)
    player.reveal("hand", [1])
    assert player.hand.known_to(1) == {id(a)}
    clone = pickle.loads(pickle.dumps(player.hand))
    assert isinstance(clone, HiddenZone) and len(clone) == 1
    assert isinstance(copy.copy(player.hand), HiddenZone)
    player.hand = [a]  # a replaced zone starts with no knowledge
    assert isinstance(player.hand, HiddenZone)
    assert player.hand.known_to(1) == frozenset()


def test_shared_database_cards_become_distinct_instances():
    shared = make_card("SAME")
    game = Game([[shared] * 50, make_deck("B")], seed=1)
    cards = game.state.players[0].deck + game.state.players[0].hand
    assert len({id(card) for card in cards}) == 50
    assert all(card == shared for card in cards)  # same definition


def test_reveal_cards_rejects_public_zones():
    game = board_game()
    with pytest.raises(ValueError):
        game.reveal_cards(1, "break_zone", (0,))


# ----------------------------------------------------------------------
# (a) Look at the opponent's hand, then a discard
# ----------------------------------------------------------------------
def test_look_at_hand_then_discard(pg, monkeypatch):
    game = board_game()
    opponent = game.state.players[1]
    ctx = LuaEffectContext(game, 0, None)
    assert ctx.look_at_hand("opponent") == 3
    assert game.state.log[-1].endswith("Player 1 looks at Player 2's hand")
    assert not any("BH-" in entry for entry in game.state.log)  # cards unlogged
    game.discard_from_hand(1, 1)  # opponent discards BH-0 (first card)
    discarded = opponent.break_zone[-1]
    survivors = list(opponent.hand)
    assert discarded.code == "BH-0" and len(survivors) == 2

    for viewer in (0, 1):  # the discard is public to everyone
        for mode in ("forget", "persist"):
            assert discarded.code in drawn_codes(game, viewer, mode, monkeypatch)[0]

    persist, cards, _texts = drawn_codes(game, 0, "persist", monkeypatch)
    assert {card.code for card in survivors} <= persist
    assert all(any(c is card for c in cards) for card in survivors)
    forget, cards, texts = drawn_codes(game, 0, "forget", monkeypatch)
    assert_no_leak(survivors, list(forget), cards, texts)

    # The other seat gained nothing: seat 0's hand stays masked to seat 1.
    assert opponent.hand.known_to(1) == frozenset()
    mine = game.state.players[0].hand
    assert mine.known_to(1) == frozenset()
    for mode in ("forget", "persist"):
        codes, cards, texts = drawn_codes(game, 1, mode, monkeypatch)
        assert_no_leak(list(mine), list(codes), cards, texts)

    # Hover follows the same rule: known cards inspectable only in persist.
    assert {card.code for card in survivors} <= hit_codes(game, 0, "persist")
    assert not {card.code for card in survivors} & hit_codes(game, 0, "forget")


# ----------------------------------------------------------------------
# (b) Lapse paths
# ----------------------------------------------------------------------
def known_codes(game, owner, viewer):
    hand = game.state.players[owner].hand
    return {card.code for card in hand if id(card) in hand.known_to(viewer)}


def test_knowledge_lapses_when_a_card_leaves_the_hand(pg, monkeypatch):
    game = board_game()
    opponent = game.state.players[1]
    game.look_at_hand(0, 1)
    assert known_codes(game, 1, 0) == {"BH-0", "BH-1", "BH-2"}

    # Draw: the new card is unknown, survivors stay known.
    game.draw_cards(1, 1)
    new = opponent.hand[-1]
    assert known_codes(game, 1, 0) == {"BH-0", "BH-1", "BH-2"}
    codes, cards, texts = drawn_codes(game, 0, "persist", monkeypatch)
    assert_no_leak([new], list(codes), cards, texts)

    # Played to the field (public), then returned to hand: unknown.
    card = opponent.hand[0]
    opponent.hand.pop(0)
    opponent.break_zone.append(card)
    assert known_codes(game, 1, 0) == {"BH-1", "BH-2"}
    opponent.hand.append(opponent.break_zone.pop())
    assert "BH-0" not in known_codes(game, 1, 0)

    # Hand -> deck -> drawn again: unknown, even as the same instance.
    card = next(c for c in opponent.hand if c.code == "BH-1")
    opponent.hand.remove(card)
    opponent.deck.insert(0, card)
    game.draw_cards(1, 1)
    assert opponent.hand[-1] is card
    assert known_codes(game, 1, 0) == {"BH-2"}
    codes, cards, texts = drawn_codes(game, 0, "persist", monkeypatch)
    assert "BH-2" in codes
    assert_no_leak(
        [c for c in opponent.hand if c.code != "BH-2"], list(codes), cards, texts
    )

    # Mulligan-style clear (hand put on the deck) forgets everything.
    opponent.deck.extend(opponent.hand)
    opponent.hand.clear()
    assert known_codes(game, 1, 0) == set()


def test_copies_are_instances_not_names(pg, monkeypatch):
    """A drawn copy with the same code as a known card stays hidden."""
    game = board_game()
    opponent = game.state.players[1]
    twin_a, twin_b = make_card("TWIN"), make_card("TWIN")
    opponent.hand = [twin_a]
    opponent.deck.insert(0, twin_b)
    game.look_at_hand(0, 1)
    game.draw_cards(1, 1)
    renderer = make_renderer(game, reveal_mode="persist", viewer=0)
    renderer.render()
    recorded = [card for _rect, card in renderer.inner.card_hit_rects]
    assert any(card is twin_a for card in recorded)
    assert not any(card is twin_b for card in recorded)
    renderer.close()


# ----------------------------------------------------------------------
# (c) Search reveal (CR 15.1.1.8.1)
# ----------------------------------------------------------------------
def test_searched_card_is_revealed_but_the_deck_stays_hidden(pg, monkeypatch):
    game = board_game()
    me = game.state.players[0]
    target = make_card("FOUND")
    me.deck.insert(5, target)
    ctx = LuaEffectContext(game, 0, None)
    assert ctx.search_card_name(target.name)
    assert any(card is target for card in me.hand)

    # Searching reveals the found card (CR 15.1.1.8.1): the opponent knows
    # it in persist, never in forget.
    assert me.hand.known_to(1) == {id(target)}
    assert "FOUND" in drawn_codes(game, 1, "persist", monkeypatch)[0]
    codes, cards, texts = drawn_codes(game, 1, "forget", monkeypatch)
    assert_no_leak([target], list(codes), cards, texts)
    # The rest of the hand stays masked to the opponent in persist.
    others = [card for card in me.hand if card is not target]
    codes, cards, texts = drawn_codes(game, 1, "persist", monkeypatch)
    assert_no_leak(others, list(codes), cards, texts)
    # The Main Deck is hidden from both seats in persist (CR 7.9.2).
    for viewer in (0, 1):
        codes, cards, texts = drawn_codes(game, viewer, "persist", monkeypatch)
        assert_no_leak(list(me.deck), list(codes), cards, texts)


def test_main_deck_never_shown_even_if_known(pg, monkeypatch):
    game = board_game()
    deck = game.state.players[1].deck
    game.reveal_cards(1, "deck", (0,), deck[:3])
    assert len(deck.known_to(0)) == 3
    codes, cards, texts = drawn_codes(game, 0, "persist", monkeypatch)
    assert_no_leak(list(deck), list(codes), cards, texts)


# ----------------------------------------------------------------------
# (d) Face-down overrides persist
# ----------------------------------------------------------------------
def test_face_down_overrides_persist(pg, monkeypatch):
    from crystalvision.simulation.render import card_visible

    game = board_game()
    face_down = FaceDownCard("FD-H", "Face Down", ("Ice",), 2, 2000, "Forward")
    game.state.players[1].hand.append(face_down)
    game.look_at_hand(0, 1)
    known = game.state.players[1].hand.known_to(0)
    assert id(face_down) in known
    assert not card_visible(
        1, "hand", viewer=0, card=face_down, reveal_mode="persist", known=known
    )
    codes, cards, texts = drawn_codes(game, 0, "persist", monkeypatch)
    assert_no_leak([face_down], list(codes), cards, texts)
    assert "BH-0" in codes  # face-up known cards still shown


# ----------------------------------------------------------------------
# (e) Pixel equality + spies in persist
# ----------------------------------------------------------------------
def test_persist_unknown_cards_cannot_change_pixels(pg):
    game_a, game_b = board_game(), board_game()
    for game in (game_a, game_b):
        game.look_at_hand(0, 1)
        game.draw_cards(1, 1)  # one unknown card on top of the known three
    hand_b = game_b.state.players[1].hand
    hand_b[-1] = secret(hand_b[-1])  # differs only in the unknown card
    deck_b = game_b.state.players[1].deck
    deck_b[0] = secret(deck_b[0], "D")
    frames = [
        frame(make_renderer(game, reveal_mode="persist", viewer=0))
        for game in (game_a, game_b)
    ]
    assert np.array_equal(*frames)
    # Known cards do show: persist differs from forget for the same state.
    assert not np.array_equal(
        frames[0], frame(make_renderer(game_a, reveal_mode="forget", viewer=0))
    )
    # And mode "all" shows the unknown difference.
    assert not np.array_equal(
        frame(make_renderer(game_a, reveal_mode="all")),
        frame(make_renderer(game_b, reveal_mode="all")),
    )


def test_one_seats_knowledge_never_leaks_to_the_other(pg, monkeypatch):
    game = board_game()
    game.look_at_hand(0, 1)  # seat 0 knows seat 1's hand
    game.look_at_hand(1, 0)  # seat 1 knows seat 0's hand
    game.draw_cards(0, 1)
    unknown_to_1 = game.state.players[0].hand[-1]
    codes, cards, texts = drawn_codes(game, 1, "persist", monkeypatch)
    assert_no_leak([unknown_to_1], list(codes), cards, texts)
    assert {"AH-0", "AH-1", "AH-2"} <= codes  # what seat 1 saw


# ----------------------------------------------------------------------
# Mode plumbing: defaults, mapping, validation
# ----------------------------------------------------------------------
def test_resolve_reveal_mode(pg):
    from crystalvision.simulation.render import REVEAL_MODES, resolve_reveal_mode

    assert REVEAL_MODES == ("forget", "persist", "all")
    assert resolve_reveal_mode() == "forget"
    assert resolve_reveal_mode(True) == "all"
    assert resolve_reveal_mode(False) == "forget"
    assert resolve_reveal_mode(reveal_mode="persist") == "persist"
    assert resolve_reveal_mode(False, "persist") == "persist"
    assert resolve_reveal_mode(True, "all") == "all"
    for bad in (
        dict(reveal_all=True, reveal_mode="forget"),
        dict(reveal_all=False, reveal_mode="all"),
        dict(reveal_mode="everything"),
        dict(reveal_mode=True),
        dict(reveal_all="all"),
    ):
        with pytest.raises(ValueError):
            resolve_reveal_mode(**bad)


def test_defaults_are_forget_everywhere(pg):
    from crystalvision.simulation.engine.agents import RandomAgent
    from crystalvision.simulation.engine.ui import PygameUI
    from crystalvision.simulation.render import FFTCGRender

    assert FFTCGRender(400, "rgb_array").reveal_mode == "forget"
    renderer = make_renderer(board_game())
    assert renderer.inner.reveal_mode == "forget"
    renderer.close()
    ui = PygameUI(board_game(), choice_agent=RandomAgent(seed=1))
    assert ui.reveal_mode == "forget" and ui.renderer.inner.reveal_mode == "forget"
    ui.renderer.pygame.quit()
    ui = PygameUI(board_game(), human_player=1, reveal_mode="persist")
    assert ui.renderer.inner.reveal_mode == "persist"
    assert ui.renderer.inner.viewer == 1
    ui.renderer.pygame.quit()


def test_ui_persist_draws_known_cards_for_the_human(pg, monkeypatch):
    from crystalvision.simulation.engine.agents import RandomAgent
    from crystalvision.simulation.engine.ui import PygameUI

    game = board_game()
    game.look_at_hand(0, 1)
    for mode, expected in (("persist", True), ("forget", False)):
        ui = PygameUI(game, choice_agent=RandomAgent(seed=1), reveal_mode=mode)
        codes, _cards, _texts = install_spies(ui.renderer.inner, monkeypatch)
        ui._draw()
        assert ("BH-0" in codes) is expected
        ui.renderer.pygame.quit()


def test_render_game_mode_keywords(pg):
    game = board_game()
    renderer = make_renderer(game)
    inner = renderer.inner
    inner.render_game(game.state, reveal_mode="persist", viewer=1)
    assert (inner.reveal_mode, inner.viewer) == ("persist", 1)
    inner.render_game(game.state, viewer=0)  # keeps persist
    assert (inner.reveal_mode, inner.viewer) == ("persist", 0)
    inner.reveal_all = True
    assert inner.reveal_mode == "all"
    inner.reveal_all = False
    assert inner.reveal_mode == "forget"
    with pytest.raises(ValueError):
        inner.render_game(game.state, reveal_all=True, reveal_mode="persist")
    with pytest.raises(ValueError):
        inner.render_game(game.state, reveal_mode="persist", viewer=5)
    renderer.close()


def _env(reveal_all, viewer=None):
    pytest.importorskip("pettingzoo")
    from crystalvision.simulation.envs.pettingzoo import env

    aec = env(
        [make_deck("A"), make_deck("B")],
        render_mode="rgb_array",
        seed=3,
        reveal_all=reveal_all,
        viewer=viewer,
    )
    aec.reset(seed=3)
    return aec


def _env_frame(spec, viewer, looks=()):
    aec = _env(spec, viewer)
    for seer, owner in looks:
        aec.game.look_at_hand(seer, owner)
    image = aec.render().copy()
    mode = aec.renderer.inner.reveal_mode
    aec.close()
    return image, mode


def test_pettingzoo_mode_constants_match_the_shared_policy(pg):
    pytest.importorskip("pettingzoo")
    from crystalvision.simulation.envs import pettingzoo
    from crystalvision.simulation import render

    assert pettingzoo.REVEAL_MODES == render.REVEAL_MODES
    assert pettingzoo.DEFAULT_REVEAL_MODE == render.DEFAULT_REVEAL_MODE


@pytest.mark.parametrize("seer", [0, 1])
def test_pettingzoo_per_seat_modes_are_asymmetric(pg, seer):
    """The persist seat keeps its knowledge; the forget seat never has it."""
    other = 1 - seer
    for spec in (
        {seer: "persist", other: "forget"},
        {f"player_{seer}": "persist"},
    ):
        looked, mode = _env_frame(spec, seer, looks=[(seer, other)])
        plain, _ = _env_frame(spec, seer)
        assert mode == "persist"
        assert not np.array_equal(looked, plain)  # known cards drawn
        # The forget seat, after the same look, still sees nothing new.
        spec_forget = {seer: "forget", other: "persist"}
        looked, mode = _env_frame(spec_forget, seer, looks=[(seer, other)])
        plain, _ = _env_frame(spec_forget, seer)
        assert mode == "forget"
        assert np.array_equal(looked, plain)


def test_pettingzoo_mode_forms(pg):
    pytest.importorskip("pettingzoo")
    from crystalvision.simulation.envs.pettingzoo import reveal_modes, reveal_seats

    assert reveal_modes(False) == {0: "forget", 1: "forget"}
    assert reveal_modes(True) == {0: "all", 1: "all"}
    assert reveal_modes({1}) == {0: "forget", 1: "all"}
    assert reveal_modes(("player_0",)) == {0: "all", 1: "forget"}
    assert reveal_modes({"player_0": True, 1: "persist"}) == {0: "all", 1: "persist"}
    assert reveal_modes({0: "persist", "player_0": "persist"})[0] == "persist"
    assert reveal_seats({0: "persist", 1: "all"}) == {1}
    aec = _env(False)
    assert aec.reveal_modes == {0: "forget", 1: "forget"}  # default
    aec.close()


@pytest.mark.parametrize(
    "bad",
    [
        {0: "everything"},
        {0: None},
        {0: 1},
        {0: "persist", "player_0": "all"},
        {2: "persist"},
        {"player_9": "forget"},
        "persist",
        None,
    ],
)
def test_pettingzoo_invalid_mode_specs(pg, bad):
    pytest.importorskip("pettingzoo")
    from crystalvision.simulation.envs.pettingzoo import env

    with pytest.raises(ValueError):
        env([make_deck("A"), make_deck("B")], reveal_all=bad)


def test_persist_leaves_observations_unchanged(pg):
    forget, persist = _env(False), _env({0: "persist", 1: "persist"})
    for aec in (forget, persist):
        aec.game.look_at_hand(0, 1)
    for agent in forget.possible_agents:
        a, b = forget.observe(agent), persist.observe(agent)
        assert np.array_equal(a["observation"], b["observation"])
        assert np.array_equal(a["action_mask"], b["action_mask"])
    forget.close()
    persist.close()
