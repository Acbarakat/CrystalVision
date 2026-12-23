"""Tests for the visual-effects director (``engine.fx``) and its renderer hooks.

Everything is visual only: the director reads a ``Game`` and never changes
it. Logic tests inject a clock and need no display; drawing tests use the
off-screen ``rgb_array`` renderer or the dummy SDL video driver.
"""

import numpy as np
import pytest

from crystalvision.simulation.engine import fx as fxmod
from crystalvision.simulation.engine.abilities import TargetDeclaration
from crystalvision.simulation.engine.actions import Attack, Pass, PlayCard
from crystalvision.simulation.engine.fx import FxDirector
from crystalvision.simulation.engine.rules import StackObject
from crystalvision.simulation.engine.state import Permanent, Phase, Step

from .test_simulation_ui import make_card, make_game

SCREEN_HEIGHT = 700


@pytest.fixture
def pg(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    return pytest.importorskip("pygame")


class Clock:
    def __init__(self):
        self.t = 1000

    def __call__(self):
        return self.t

    def advance(self, ms):
        self.t += ms


def board():
    game = make_game()
    for index, player in enumerate(game.state.players):
        tag = "AB"[index]
        player.hand = [make_card(f"{tag}H-{n}") for n in range(3)]
        player.backups = [
            Permanent(make_card(f"{tag}BK-{n}", card_type="Backup")) for n in range(2)
        ]
        player.forwards = [
            Permanent(make_card(f"{tag}FW-{n}", power=5000)) for n in range(2)
        ]
    return game


@pytest.fixture
def director():
    game = board()
    clock = Clock()
    fx = FxDirector(game, clock, strict=True)
    fx.observe(game)  # baseline
    return game, fx, clock


def kinds(fx):
    return sorted(fx.kinds())


# ----------------------------------------------------------------------
# Diffing game state into effects
# ----------------------------------------------------------------------
def test_baseline_observation_spawns_nothing(director):
    _game, fx, _clock = director
    assert fx.effects == []
    assert fx.frame_interval() == 0


def test_enter_spawns_sparkle_and_slides_in_from_the_hand_side(director):
    game, fx, clock = director
    entering = Permanent(make_card("NEW"))
    game.state.players[0].forwards.append(entering)
    fx.observe(game)
    assert "enter" in fx.kinds()
    dx, dy = fx.offset_for(id(entering))
    assert dy > 0  # seat 0's hand is below the field
    clock.advance(fxmod.ENTER_MS + 1)
    assert fx.offset_for(id(entering)) == (0, 0)
    opp = Permanent(make_card("OPP"))
    game.state.players[1].forwards.append(opp)
    fx.observe(game)
    assert fx.offset_for(id(opp))[1] < 0  # seat 1's hand is above


def test_damage_spawns_hit_shake_and_number_pop(director):
    game, fx, clock = director
    target = game.state.players[1].forwards[0]
    target.damage = 2000
    fx.observe(game)
    assert {"hit", "shake", "pop"} <= set(fx.kinds())
    pop = next(effect for effect in fx.effects if effect.kind == "pop")
    assert pop.data["text"] == "-2,000"
    # The shake is a brief horizontal wobble that settles.
    offsets = []
    for _ in range(6):
        clock.advance(40)
        offsets.append(fx.offset_for(id(target)))
    assert any(dx for dx, _dy in offsets)
    clock.advance(fxmod.SHAKE_MS)
    assert fx.offset_for(id(target)) == (0, 0)


def test_power_change_pops_signed_number(director):
    game, fx, _clock = director
    forward = game.state.players[0].forwards[0]
    forward.power_bonus = 2000
    fx.observe(game)
    pop = next(effect for effect in fx.effects if effect.kind == "pop")
    assert pop.data["text"] == "+2,000"
    assert pop.data["color"] == fxmod.BUFF
    forward.power_bonus = -1000
    fx.observe(game)
    texts = [e.data["text"] for e in fx.effects if e.kind == "pop"]
    assert "-3,000" in texts


def test_broken_forward_shatters_to_break_zone_else_fades(director):
    game, fx, _clock = director
    player = game.state.players[1]
    broken = player.forwards.pop(0)
    player.break_zone.append(broken.card)
    bounced = player.forwards.pop(0)  # left the field without breaking
    fx.observe(game)
    ghosts = {e.data["code"]: e.data for e in fx.effects if e.kind == "ghost"}
    assert ghosts[broken.card.code]["broke"] is True
    assert ghosts[bounced.card.code]["broke"] is False


def test_summon_card_slides_from_stack_to_break_zone(director):
    game, fx, _clock = director
    summon = make_card("SUMMON", card_type="Summon")
    game.state.stack.append(StackObject("summon", 0, "Summon", lambda: None, summon))
    fx.observe(game)
    assert "cast" in fx.kinds()
    game.state.stack.clear()
    game.state.players[0].break_zone.append(summon)
    fx.observe(game)
    assert "burst" in fx.kinds()
    slide = next(effect for effect in fx.effects if effect.kind == "slide")
    assert slide.data["from"] == fx.stack_anchor


def test_stack_targets_get_highlight_and_arrow_then_resolve_burst(director):
    game, fx, _clock = director
    source = game.state.players[0].forwards[0]
    target = game.state.players[1].forwards[0]
    declaration = TargetDeclaration()
    declaration.record((target,))
    item = StackObject(
        "ability",
        0,
        "Ability",
        lambda: None,
        source=source,
        declaration=declaration,
    )
    game.state.stack.append(item)
    fx.observe(game)
    assert {"cast", "target"} <= set(fx.kinds())
    assert fx.effects[-1].key == id(target)
    game.state.stack.clear()
    fx.observe(game)
    bursts = [e for e in fx.effects if e.kind == "burst"]
    assert len(bursts) == 2  # at the stack, and on the target


def test_phase_and_turn_banners(director):
    game, fx, clock = director
    game.state.phase = Phase.ATTACK
    fx.observe(game)
    banner = next(e for e in fx.effects if e.kind == "banner")
    assert banner.data["title"] == "ATTACK PHASE"
    assert not banner.data["new_turn"]
    game.state.turn += 1
    game.state.turn_player = 1
    game.state.phase = Phase.MAIN_1
    fx.observe(game)
    banner = fx._banner
    assert banner.data["new_turn"] and banner.data["title"] == "TURN 2"
    assert banner.seat == 1
    clock.advance(fxmod.BANNER_MS + 1)
    fx.observe(game)
    assert fx._banner is None


def test_attack_lunges_toward_target_and_returns(director, pg):
    game, fx, clock = director
    attacker = game.state.players[0].forwards[0]
    blocker = game.state.players[1].forwards[0]
    fx.rects = {
        id(attacker): pg.Rect(100, 500, 60, 90),
        id(blocker): pg.Rect(100, 200, 60, 90),
    }
    game.state.phase = Phase.ATTACK
    game.state.attacker = attacker
    game.state.step = Step.ATTACK_DECLARATION
    fx.observe(game)
    clock.advance(fxmod.LUNGE_OUT)
    dx, dy = fx.offset_for(id(attacker))
    assert dy < -10  # seat 0 attacks upward; holds while the attack is live
    clock.advance(1000)
    assert fx.offset_for(id(attacker)) == (dx, dy)

    game.state.blocker = blocker
    game.state.step = Step.BLOCKER_DECLARATION
    fx.observe(game)
    assert "clash" in fx.kinds()
    clock.advance(fxmod.LUNGE_OUT)
    assert fx.offset_for(id(blocker))[1] > 10  # blocker steps toward the attacker

    game.state.attacker = game.state.blocker = None
    fx.observe(game)
    clock.advance(fxmod.LUNGE_BACK + 1)
    fx.observe(game)
    assert fx.offset_for(id(attacker)) == (0, 0)
    assert fx.offset_for(id(blocker)) == (0, 0)


def test_attack_finished_between_frames_still_plays_a_quick_strike(director):
    game, fx, clock = director
    attacker = game.state.players[0].forwards[0]
    attacker.attacks_this_turn = 1
    fx.observe(game)
    assert "lunge" in fx.kinds()
    clock.advance(fxmod.LUNGE_OUT)
    assert fx.offset_for(id(attacker)) != (0, 0)
    clock.advance(fxmod.LUNGE_OUT + fxmod.LUNGE_BACK + 10)
    assert fx.offset_for(id(attacker)) == (0, 0)


def test_dulled_backup_emits_cp_crystals(director):
    game, fx, _clock = director
    game.state.players[0].backups[0].dull = True
    fx.observe(game)
    assert "cp" in fx.kinds()
    # Untapping is not a CP gain.
    game.state.players[0].backups[0].dull = False
    before = len(fx.effects)
    fx.observe(game)
    assert len(fx.effects) == before


def test_player_damage_pops_at_damage_zone(director):
    game, fx, _clock = director
    player = game.state.players[1]
    player.damage_zone.append(make_card("DMG"))
    fx.observe(game)
    pop = next(e for e in fx.effects if e.kind == "pop")
    assert pop.data["text"] == "-1 HP" and pop.seat == 1


def test_ex_burst_stamp_and_frame_requests(director):
    game, fx, clock = director
    fx.ex_burst(make_card("EX"), 0)
    assert "stamp" in fx.kinds()
    assert fx.frame_interval() == fxmod.ACTIVE_INTERVAL_MS
    clock.advance(fxmod.STAMP_MS + 1)
    fx.observe(game)
    assert fx.kinds() == []
    assert fx.frame_interval() == 0


def test_ambient_cues_request_slow_frames_only_while_present(director):
    game, fx, _clock = director
    forward = game.state.players[0].forwards[0]
    forward.temporary_keywords["Haste"] = game.state.turn
    fx.observe(game)
    assert fx.perms[id(forward)].keywords == ("Haste",)
    assert fx.frame_interval() == fxmod.AMBIENT_INTERVAL_MS
    forward.temporary_keywords.clear()
    fx.observe(game)
    assert fx.frame_interval() == 0


def test_cue_classification(director):
    game, fx, _clock = director
    up, down, frozen = game.state.players[0].forwards[0], None, None
    up.power_bonus = 1000
    down = game.state.players[1].forwards[0]
    down.power_bonus = -1000
    frozen = game.state.players[1].forwards[1]
    frozen.frozen = True
    fx.observe(game)
    assert fx.perms[id(up)].buff and not fx.perms[id(up)].debuff
    assert fx.perms[id(down)].debuff and not fx.perms[id(down)].buff
    assert fx.perms[id(frozen)].frozen


def test_observation_never_mutates_the_game(director):
    game, fx, _clock = director
    before = (
        repr(game.state.players[0].forwards),
        len(game.state.log),
        game.state.phase,
        [p.damage for p in game.state.players[0].forwards],
    )
    game.state.players[0].forwards[0].power_bonus = 1000
    fx.observe(game)
    fx.paint_hand_card  # noqa: B018 - attribute exists
    after = (
        repr(game.state.players[0].forwards),
        len(game.state.log),
        game.state.phase,
        [p.damage for p in game.state.players[0].forwards],
    )
    assert before == after


def test_visual_errors_disable_effects_instead_of_breaking_play():
    game = board()
    fx = FxDirector(game, Clock())

    def boom(_game):
        raise RuntimeError("visual failure")

    fx._snapshot = boom
    fx.observe(game)  # must not raise
    assert fx.enabled is False and fx.errors == 1
    assert fx.offset_for(1) == (0, 0)
    assert fx.frame_interval() == 0


def test_effect_list_is_bounded(director):
    game, fx, _clock = director
    for _ in range(fxmod.MAX_EFFECTS * 2):
        fx.ex_burst(make_card("EX"), 0)
    assert len(fx.effects) <= fxmod.MAX_EFFECTS


# ----------------------------------------------------------------------
# Drawing (off-screen)
# ----------------------------------------------------------------------
def make_renderer(pg, animations, game=None):
    from crystalvision.simulation.engine.render import PygameRenderer

    renderer = PygameRenderer(
        game or board(),
        render_mode="rgb_array",
        screen_height=SCREEN_HEIGHT,
        reveal_all=True,
        animations=animations,
    )
    if animations:
        renderer.fx._clock = Clock()
        renderer.fx.strict = True
        renderer.fx.human_seat = 0
    return renderer


def region(frame, rect, pad=0):
    return frame[
        rect.y - pad : rect.bottom + pad,
        rect.x - pad : rect.right + pad,
    ]


def test_rgb_array_has_no_effects_by_default_and_frames_match(pg):
    plain = make_renderer(pg, None)
    off = make_renderer(pg, False)
    try:
        assert plain.fx is None and plain.inner.fx is None
        assert np.array_equal(plain.render(), off.render())
    finally:
        plain.close()


def test_human_mode_enables_animations_unless_disabled(pg, monkeypatch):
    from crystalvision.simulation.engine.render import PygameRenderer

    game = board()
    renderer = PygameRenderer(game, render_mode="human", screen_height=SCREEN_HEIGHT)
    assert renderer.fx is not None
    renderer.close()
    monkeypatch.setenv("CRYSTALVISION_ANIMATIONS", "0")
    renderer = PygameRenderer(game, render_mode="human", screen_height=SCREEN_HEIGHT)
    assert renderer.fx is None
    renderer.close()


def test_buff_aura_and_keyword_badge_change_the_card_pixels(pg):
    game = board()
    renderer = make_renderer(pg, True, game)
    plain = make_renderer(pg, False, board())
    try:
        renderer.render()
        forward = game.state.players[0].forwards[0]
        rect = renderer.inner.permanent_rects[id(forward)]
        base = region(plain.render(), rect, pad=8).copy()
        forward.power_bonus = 2000
        forward.temporary_keywords["Haste"] = game.state.turn
        renderer.render()
        renderer.fx._clock.advance(fxmod.POP_MS + 10)
        frame = renderer.render()
        assert not np.array_equal(region(frame, rect, pad=8), base)
        # The glow reaches outside the card's own rectangle.
        outside = region(frame, rect, pad=8).copy()
        outside[8:-8, 8:-8] = 0
        reference = base.copy()
        reference[8:-8, 8:-8] = 0
        assert not np.array_equal(outside, reference)
    finally:
        renderer.close()


def test_lunging_card_is_drawn_moved_but_hit_tested_at_rest(pg):
    game = board()
    renderer = make_renderer(pg, True, game)
    try:
        renderer.render()
        attacker = game.state.players[0].forwards[0]
        rest = renderer.inner.permanent_rects[id(attacker)].copy()
        hit_before = [rect.copy() for rect, _c in renderer.inner.card_hit_rects]
        game.state.phase = Phase.ATTACK
        game.state.attacker = attacker
        renderer.render()
        renderer.fx._clock.advance(fxmod.LUNGE_OUT)
        renderer.render()
        assert renderer.inner.permanent_rects[id(attacker)] == rest
        dx, dy = renderer.fx.offset_for(id(attacker))
        assert (dx, dy) != (0, 0)
        # One hit rect per card still, at the resting position.
        hit_after = [rect for rect, _c in renderer.inner.card_hit_rects]
        assert len(hit_after) == len(hit_before)
        assert rest in hit_after
        assert renderer.inner.card_at(rest.center) is attacker.card
    finally:
        renderer.close()


def test_hover_lift_enlarges_card_without_moving_its_hit_rect(pg):
    game = board()
    renderer = make_renderer(pg, True, game)
    try:
        renderer.render()
        forward = game.state.players[0].forwards[0]
        rest = renderer.inner.permanent_rects[id(forward)].copy()
        calm = renderer.render().copy()
        # First hovered frame resolves the card from the previous hit rects.
        lifted = renderer.render(hover_pos=rest.center).copy()
        assert renderer.inner.card_at(rest.center) is forward.card
        assert not np.array_equal(calm, lifted)
        # The lifted card reaches above its resting rectangle.
        above = lifted[rest.y - 6 : rest.y, rest.x + 4 : rest.right - 4]
        calm_above = calm[rest.y - 6 : rest.y, rest.x + 4 : rest.right - 4]
        assert not np.array_equal(above, calm_above)
        assert renderer.inner.permanent_rects[id(forward)] == rest
        assert rest in [r for r, _c in renderer.inner.card_hit_rects]
    finally:
        renderer.close()


def test_hover_lift_also_applies_to_hand_cards(pg):
    game = board()
    renderer = make_renderer(pg, True, game)
    try:
        renderer.render()
        rect, card = next(
            (r, c) for r, c in renderer.inner.card_hit_rects if c.code == "AH-1"
        )
        renderer.render(hover_pos=rect.center)
        lifted = renderer.render(hover_pos=rect.center)
        calm = make_renderer(pg, False, game).render()
        assert not np.array_equal(
            region(lifted, rect, pad=10), region(calm, rect, pad=10)
        )
        assert renderer.inner.card_at(rect.center) is card
    finally:
        renderer.close()


def test_every_effect_kind_paints_without_error(pg):
    """Run each effect through the painters (strict) and check pixels change."""
    game = board()
    renderer = make_renderer(pg, True, game)
    fx = renderer.fx
    clock = fx._clock
    try:
        renderer.render()
        attacker = game.state.players[0].forwards[0]
        blocker = game.state.players[1].forwards[0]
        gone = game.state.players[1].forwards[1]
        game.state.players[1].forwards.remove(gone)
        game.state.players[1].break_zone.append(gone.card)
        summon = make_card("SUMMON", card_type="Summon")
        declaration = TargetDeclaration()
        declaration.record((blocker,))
        game.state.stack.append(
            StackObject(
                "summon",
                0,
                "Summon",
                lambda: None,
                summon,
                source=attacker,
                declaration=declaration,
            )
        )
        game.state.phase = Phase.ATTACK
        game.state.attacker = attacker
        game.state.blocker = blocker
        blocker.damage = 2000
        attacker.power_bonus = 1000
        game.state.players[0].backups[0].dull = True
        game.state.players[1].damage_zone.append(make_card("D"))
        game.state.players[0].forwards.append(Permanent(make_card("NEW")))
        fx.ex_burst(make_card("EX"), 0)
        seen = set()
        reference = renderer.render().copy()
        for _ in range(40):
            seen.update(fx.kinds())
            frame = renderer.render()
            clock.advance(40)
            assert frame.shape == reference.shape
        assert {
            "enter",
            "ghost",
            "cast",
            "target",
            "clash",
            "cp",
            "pop",
            "banner",
            "stamp",
            "lunge",
            "hit",
        } <= seen
        assert fx.errors == 0
        # Once everything expires the board is back to its resting look
        # (the stack chip / arrow / side glow persist by design).
        game.state.stack.clear()
        game.state.attacker = game.state.blocker = None
        fx.observe(game)
        clock.advance(5000)
        fx.observe(game)
        assert fx.active() is False
    finally:
        renderer.close()


def test_banner_and_stamp_draw_over_the_board(pg):
    game = board()
    renderer = make_renderer(pg, True, game)
    try:
        calm = renderer.render().copy()
        game.state.phase = Phase.END
        renderer.render()
        renderer.fx._clock.advance(300)
        banner = renderer.render().copy()
        band = banner[int(SCREEN_HEIGHT * 0.3) : int(SCREEN_HEIGHT * 0.5)]
        assert not np.array_equal(
            band, calm[int(SCREEN_HEIGHT * 0.3) : int(SCREEN_HEIGHT * 0.5)]
        )
        renderer.fx._clock.advance(fxmod.BANNER_MS)
        renderer.fx.ex_burst(make_card("EX"), 0)
        renderer.fx._clock.advance(200)
        stamped = renderer.render()
        assert not np.array_equal(stamped, calm)
    finally:
        renderer.close()


# ----------------------------------------------------------------------
# Window integration (dummy video driver)
# ----------------------------------------------------------------------
@pytest.fixture
def ui(pg):
    from crystalvision.simulation.engine.agents import RandomAgent
    from crystalvision.simulation.engine.ui import PygameUI

    game = board()
    instance = PygameUI(
        game,
        choice_agent=RandomAgent(seed=1),
        ai_delay_ms=0,
        end_delay_ms=0,
        screen_height=SCREEN_HEIGHT,
    )
    instance.fx._clock = Clock()
    instance.fx.strict = True
    yield instance
    pg.quit()


def test_ui_has_director_and_marks_selected_and_usable_cards(ui):
    game = ui.game
    ui.fx.observe(game)
    assert ui.fx is ui.renderer.fx and ui.fx.human_seat == 0
    actions = [PlayCard(1), Attack(0), Pass()]
    ui.selected = 0
    ui._update_fx_focus(actions)
    assert ui.fx.selected_hand == (0, 1)
    assert ui.fx.usable_hand == {(0, 1)}
    assert id(game.state.players[0].forwards[0]) in ui.fx.usable_perms
    ui.selected = 1
    ui._update_fx_focus(actions)
    assert ui.fx.selected_perm == id(game.state.players[0].forwards[0])
    assert ui.fx.selected_hand is None
    ui._update_fx_focus(None)
    assert ui.fx.selected_perm is None and not ui.fx.usable_hand


def test_ui_draw_runs_effects_and_drives_the_frame_timer(ui, pg, monkeypatch):
    timers = []
    monkeypatch.setattr(
        pg.time, "set_timer", lambda event, ms: timers.append((event, ms))
    )
    ui._draw([Pass()])
    assert ui.fx.frame_interval() == 0 and timers == []
    ui.game.state.players[1].forwards[0].damage = 1000
    ui._draw([Pass()])
    assert timers[-1] == (pg.USEREVENT + 1, fxmod.ACTIVE_INTERVAL_MS)
    ui.fx._clock.advance(5000)
    ui._draw([Pass()])
    assert timers[-1] == (pg.USEREVENT + 1, 0)
    # A tick event is ignored by the action loop (no choice, no quit).
    quit_game, choice = ui._process_event(pg.event.Event(pg.USEREVENT + 1), [Pass()])
    assert (quit_game, choice) == (False, None)


def test_ui_wait_keeps_redrawing_while_effects_run(ui, monkeypatch):
    ui.fx.ex_burst(make_card("EX"), 0)
    draws = []
    monkeypatch.setattr(ui, "_draw", lambda *_a, **_k: draws.append(1))
    ticks = iter([40, 40, 40])

    class FakeClock:
        def tick(self, _fps):
            return next(ticks)

    monkeypatch.setattr(ui.renderer, "clock", FakeClock())
    assert ui._wait(100) is True
    assert len(draws) == 3


def test_triggered_ex_burst_stamps_the_board(ui):
    card = make_card("EX")
    assert ui.game.ex_burst_selector(ui.game, 0, card) is True
    assert "stamp" in ui.fx.kinds()


def test_declined_ex_burst_leaves_no_stamp(ui):
    ui.fx.reset()
    # The init-time wrapper delegates to the configured selector, so a
    # declining original selector must not stamp.
    from crystalvision.simulation.engine.ui import PygameUI

    game = board()
    game.ex_burst_selector = lambda *_args: False
    other = PygameUI(
        game,
        choice_agent=ui.choice_agent,
        ai_delay_ms=0,
        end_delay_ms=0,
        screen_height=SCREEN_HEIGHT,
    )
    assert game.ex_burst_selector(game, 0, make_card("EX")) is False
    assert other.fx.kinds() == []


def test_ex_burst_dialogue_draws_the_animated_stamp(ui, pg):
    card = make_card("EX")
    ui._ex_burst_t0 = pg.time.get_ticks() - 400
    rows = ui._draw_ex_burst_dialogue(card, 0, 0)
    assert len(rows) == 2


def test_real_decks_play_through_the_window_without_effect_errors(pg):
    from crystalvision.simulation.decks import load_deck
    from crystalvision.simulation.engine.agents import RandomAgent
    from crystalvision.simulation.engine.cards import deck_cards
    from crystalvision.simulation.engine.rules import Game
    from crystalvision.simulation.engine.ui import PygameUI

    game = Game(
        [
            deck_cards(load_deck("2016_FFVII")["code"].tolist()),
            deck_cards(load_deck("2016_FFX")["code"].tolist()),
        ],
        seed=5,
    )
    window = PygameUI(
        game,
        choice_agent=RandomAgent(seed=1),
        ai_delay_ms=0,
        end_delay_ms=0,
        screen_height=500,
        max_steps=800,
    )
    clock = Clock()
    window.fx._clock = clock
    window.fx.strict = True
    draw = window._draw

    def timed_draw(*args, **kwargs):
        clock.advance(60)
        draw(*args, **kwargs)

    window._draw = timed_draw
    try:
        window.play()
        assert window.fx.errors == 0 and window.fx.enabled
    finally:
        pg.quit()
