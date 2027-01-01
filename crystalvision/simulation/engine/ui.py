"""Interactive pygame play loop for the basic FFTCG engine.

The board is drawn by :class:`~crystalvision.simulation.engine.render.PygameRenderer`;
this module adds an action panel the human can drive with the keyboard or the
mouse. When it is the opponent's turn a random agent answers after a short
delay.
"""

from __future__ import annotations

import functools
import math
import os
import re
import textwrap
import threading
from dataclasses import replace
from typing import Sequence

from .abilities import (
    ActivateAbility,
    ChoiceError,
    PermanentRef,
    _card_name_matches,
    describe_activation,
    find_granted_ability,
    sequential_target_selection,
    target_budget,
)
from .actions import (
    Action,
    Attack,
    Block,
    DiscardToHandLimit,
    EndTurn,
    PartyAttack,
    Pass,
    Payment,
    PlayCard,
)
from .agents import RandomAgent
from .logview import LogPanel
from .metrics import PHASE_ORDER, STEP_LABELS
from .render import PygameRenderer
from .rules import Game
from .state import Phase, Step

ROW_HEIGHT = 28
LOG_SCROLL_STEP = 40  # log pixels per mouse-wheel notch
PHASE_CHIP_WIDTH = 96
PHASE_CHIP_GAP = 6
GROUP_HEADER_HEIGHT = 22
PANEL_WIDTH = 900
PANEL_MARGIN = 40
DETAIL_IMAGE_HEIGHT = 170
DETAIL_IMAGE_GAP = 12
DETAIL_MIN_TEXT_WIDTH = 160
# Payment picker side column: the highlighted source card's image and text.
PAYMENT_SIDE_WIDTH = 270
PAYMENT_SIDE_GAP = 12
PAYMENT_MIN_ROW_WIDTH = 360
PAYMENT_MIN_SIDE_HEIGHT = 100

GROUP_PLAY = "Play from hand"
GROUP_ACTIVATE = "Activate ability"
GROUP_SPECIAL = "Use special"
GROUP_ATTACK = "Attack"
GROUP_BLOCK = "Block"
GROUP_EX_BURST = "EX Burst"
GROUP_PASS = "Pass"
GROUP_OTHER = "Other"
ACTION_GROUPS = (
    GROUP_PLAY,
    GROUP_ACTIVATE,
    GROUP_SPECIAL,
    GROUP_ATTACK,
    GROUP_BLOCK,
    GROUP_EX_BURST,
    GROUP_PASS,
    GROUP_OTHER,
)
"""Display order of interactive action groups; empty groups are hidden."""

EX_BURST_OPTIONS = (
    (GROUP_EX_BURST, "Trigger EX Burst"),
    (GROUP_PASS, "Choose not to trigger"),
)
"""EX Burst is offered mid-damage (not as a priority action), in its own dialog."""


def _activation_info(game: Game, action: ActivateAbility):
    try:
        source = game.resolve_permanent(action.source)
    except (ValueError, AttributeError, IndexError):
        return None, describe_activation(action.ability_id, None)
    granted = find_granted_ability(game, source, action.ability_id)
    if granted is not None:
        # A gained ability prints on the card it was copied from; a free
        # use shows no cost.
        info = describe_activation(granted.ability_id, granted.card)
        if granted.free:
            info = replace(info, cost="(no cost)")
        return source.card, info
    return source.card, describe_activation(action.ability_id, source.card)


def action_group(game: Game, action: Action) -> str:
    """Interactive panel section for ``action`` (see :data:`ACTION_GROUPS`)."""
    match action:
        case PlayCard():
            return GROUP_PLAY
        case ActivateAbility():
            _card, info = _activation_info(game, action)
            return GROUP_SPECIAL if info.special else GROUP_ACTIVATE
        case Attack() | PartyAttack():
            return GROUP_ATTACK
        case Block():
            return GROUP_BLOCK
        case Pass() | EndTurn():
            return GROUP_PASS
    return GROUP_OTHER


def group_actions(
    game: Game, actions: Sequence[Action]
) -> list[tuple[str, list[tuple[int, Action]]]]:
    """Non-empty groups in display order, each with ``(index, action)`` pairs.

    Indices refer to ``actions``; legal order is kept within each group and no
    action is dropped or duplicated.
    """
    buckets: dict[str, list[tuple[int, Action]]] = {name: [] for name in ACTION_GROUPS}
    for index, action in enumerate(actions):
        buckets[action_group(game, action)].append((index, action))
    return [(name, buckets[name]) for name in ACTION_GROUPS if buckets[name]]


def ordered_actions(game: Game, actions: Sequence[Action]) -> list[Action]:
    """``actions`` reordered by group, as the panel shows them."""
    return [
        action for _name, rows in group_actions(game, actions) for _i, action in rows
    ]


def _attacker_text(game: Game) -> str:
    state = game.state
    members = state.party or ([state.attacker] if state.attacker is not None else [])
    if not members:
        return "an attack"
    return ", ".join(f"{member.card.code} {member.card.name}" for member in members)


def window_title(game: Game) -> str:
    """Panel title naming the phase/step, priority and the decider's role."""
    state = game.state
    decider = game.decision_player
    attacking = decider == state.turn_player
    if state.step is Step.ATTACK_RESPONSE:
        if attacking:
            return f"Attack response - you attack with {_attacker_text(game)}"
        return f"Attack response - opponent attacks with {_attacker_text(game)}"
    if state.step is Step.BLOCKER_DECLARATION:
        return f"Declare blocker - opponent attacks with {_attacker_text(game)}"
    if state.step is Step.BLOCK_RESPONSE:
        blocker = state.blocker
        if blocker is None:
            return "Block response - no block declared" + (
                "" if attacking else " (you did not block)"
            )
        blocked = f"{blocker.card.code} {blocker.card.name}"
        if attacking:
            return f"Block response - your attack is blocked by {blocked}"
        return f"Block response - you block with {blocked}"
    if state.step is Step.DAMAGE_RESOLUTION:
        side = "your attack" if attacking else "opponent's attack"
        return f"Damage step - after {side} by {_attacker_text(game)}"
    if state.step is Step.ATTACK_DECLARATION:
        return "Attack declaration - declare another attack or end the Attack Phase"
    if state.hand_discard_pending:
        return "End Phase - discard down to your hand limit"
    names = {
        Phase.ATTACK: "Attack Phase (preparation)",
        Phase.MAIN_1: "Main Phase 1",
        Phase.MAIN_2: "Main Phase 2",
    }
    if state.phase in names:
        owner = "your turn" if attacking else "opponent's turn, you have priority"
        return f"{names[state.phase]} - {owner}"
    return "Your decision"


def stack_text(game: Game) -> str:
    """One line describing the stack, top first ("" when empty)."""
    stack = game.state.stack
    if not stack:
        return ""
    names = [game.state.players[item.controller].name for item in stack]
    entries = [
        f"{item.label} [{name}]"
        + (
            " -> " + ", ".join(target.card.name for target in item.targets)
            if item.targets
            else ""
        )
        for item, name in zip(stack, names)
    ]
    return f"Stack ({len(stack)}), top first: " + " / ".join(reversed(entries))


def pass_hint(game: Game) -> str:
    """What Pass does in the current step."""
    state = game.state
    if state.step is Step.BLOCKER_DECLARATION:
        return "do not block"
    if state.step is Step.ATTACK_DECLARATION:
        return "declare no attack and end the Attack Phase"
    if state.stack:
        return "pass priority; the top of the stack resolves if both pass"
    if game.decision_player != state.turn_player or state.step is not None:
        return "no response; the other player may still respond"
    if state.phase is Phase.ATTACK:
        return "no attack; end the Attack Phase"
    return "end turn"


def group_header(game: Game, name: str, rows: Sequence) -> str:
    """Section header text, e.g. ``Use special (2)``."""
    if name == GROUP_PASS:
        return f"{name} - {pass_hint(game)}"
    return f"{name} ({len(rows)})"


def action_label(game: Game, action: Action) -> str:
    """Short human-readable label for an action."""
    player = game.active_player()
    match action:
        case PlayCard():
            card = game.state.players[game.decision_player].hand[action.hand_index]
            paid = []
            if action.payment is not None and action.payment.backups:
                paid.append(f"dull {len(action.payment.backups)} backup(s)")
            if action.payment is not None and action.payment.discards:
                paid.append(f"discard {len(action.payment.discards)}")
            suffix = f" ({', '.join(paid)})" if paid else ""
            kind = f" [{card.card_type}]" if card.card_type else ""
            return f"Play {card.code} {card.name}{kind}{suffix}"
        case Attack():
            card = player.forwards[action.forward_index].card
            return f"Attack with {card.code} {card.name}"
        case PartyAttack():
            codes = ", ".join(
                player.forwards[index].card.code for index in action.forward_indices
            )
            return f"Party attack with {codes}"
        case Block():
            card = game.opponent().forwards[action.forward_index].card
            return f"Block with {card.code} {card.name}"
        case Pass():
            return "Pass"
        case EndTurn():
            return "End turn"
        case DiscardToHandLimit():
            hand = game.state.players[game.state.turn_player].hand
            return "Discard " + ", ".join(
                f"{hand[index].code} {hand[index].name}"
                for index in action.hand_indices
            )
        case ActivateAbility():
            card, info = _activation_info(game, action)
            if card is None:
                return f"Activate {action.ability_id}"
            source = f"{card.code} {card.name}"
            if info.special:
                label = f"Special {info.name or 'ability'} ({source})"
            else:
                label = f"Activate {source}"
            if info.cost:
                label += f" {info.cost}"
            if action.target is not None:
                try:
                    target = game.resolve_permanent(action.target)
                except (ValueError, AttributeError, IndexError):
                    pass
                else:
                    side = (
                        "yours"
                        if action.target.player == action.source.player
                        else "opponent's"
                    )
                    label += f" -> {target.card.code} {target.card.name} ({side})"
            if info.effect:
                label += f": {info.effect}"
            return label
    return repr(action)


def phase_statuses(game: Game) -> list[tuple[Phase, str, str]]:
    """``(phase, label, status)`` per phase; status is done/current/upcoming."""
    phases = [phase for phase, _ in PHASE_ORDER]
    current = phases.index(game.state.phase) if game.state.phase in phases else -1
    return [
        (
            phase,
            label,
            "current" if i == current else "done" if i < current else "upcoming",
        )
        for i, (phase, label) in enumerate(PHASE_ORDER)
    ]


def _draw_phase_icon(pygame, surface, phase: Phase, rect, color) -> None:
    """A small pictogram for ``phase``, drawn with primitives inside ``rect``."""
    cx, cy = rect.center
    r = rect.width // 2 - 2
    draw = pygame.draw
    if phase in (Phase.ACTIVE, Phase.DRAW):
        # A card; Active untaps it (up arrow), Draw pulls one (down arrow).
        card = pygame.Rect(0, 0, r, r * 3 // 2 + 2)
        card.center = (cx - r // 3, cy)
        draw.rect(surface, color, card, width=2, border_radius=2)
        up = phase is Phase.ACTIVE
        ax = cx + r // 2 + 1
        top, bottom = (cy - r + 1, cy + r - 1) if up else (cy + r - 1, cy - r + 1)
        draw.line(surface, color, (ax, top), (ax, bottom), 2)
        tip = top if up else bottom
        sign = 1 if up else -1
        draw.polygon(
            surface,
            color,
            [(ax, tip), (ax - 4, tip + 5 * sign), (ax + 4, tip + 5 * sign)],
        )
    elif phase in (Phase.MAIN_1, Phase.MAIN_2):
        # Play area: a diamond (a played card) with the phase number inside.
        draw.polygon(
            surface,
            color,
            [(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)],
            width=2,
        )
        draw.circle(surface, color, (cx, cy), 2 + (phase is Phase.MAIN_2) * 2)
    elif phase is Phase.ATTACK:
        # Crossed swords: two blades with a guard each.
        for sign in (1, -1):
            draw.line(
                surface, color, (cx - r * sign, cy + r), (cx + r * sign, cy - r), 3
            )
            gx, gy = cx - sign * r * 2 // 3, cy + r * 2 // 3
            draw.line(
                surface, color, (gx - 4 * sign, gy - 4), (gx + 4 * sign, gy + 4), 2
            )
    else:  # END: a crescent moon
        draw.circle(surface, color, (cx, cy), r)
        draw.circle(surface, (10, 35, 28), (cx + r // 2 + 1, cy - r // 3), r - 1)


class WindowClosed(ChoiceError):
    """The window was closed while an agent decision was in flight."""


class HumanChoiceError(ChoiceError):
    """One of the human's choice panels failed; the game cannot go on."""


class PygameUI:
    """Play a game in a pygame window, one human seat and one agent seat."""

    def __init__(
        self,
        game: Game,
        human_player: int = 0,
        screen_height: int = 1200,
        fps: int = 30,
        ai_delay_ms: int = 400,
        max_steps: int = 5000,
        choice_agent=None,
        end_delay_ms: int = 1500,
        hover_preview: bool = True,
        preview_height: int | None = None,
        reveal_all: bool | None = None,
        reveal_mode: str | None = None,
        ai_agent=None,
        animations: bool | None = None,
    ) -> None:
        from ..render import resolve_reveal_mode

        self.game = game
        self.human_player = human_player
        # Issue #19: the board, log and panels are drawn for the human seat
        # (the viewer is always ``human_player``) in ``reveal_mode``
        # "forget" (default) or "persist". "all" (``reveal_all=True``) is
        # the explicit debug/hotseat opt-in that shows both hands.
        self.reveal_mode = resolve_reveal_mode(reveal_all, reveal_mode)
        self.fps = fps
        self.ai_delay_ms = ai_delay_ms
        self.max_steps = max_steps
        self.end_delay_ms = end_delay_ms
        # When set, human decisions come from this agent instead of input
        # (used by the headless tests and demos).
        self.choice_agent = choice_agent
        # Agent for the non-human seat: random unless one is supplied (e.g. an
        # ``LLMAgent``); it must pay its own costs like ``RandomAgent.choose``.
        self.ai = ai_agent if ai_agent is not None else RandomAgent()
        # A supplied agent (an LLM) may take seconds per decision: it runs on a
        # worker thread (``_think``) while this thread keeps the window alive.
        self._offload_ai = ai_agent is not None
        self._ui_thread = threading.current_thread()
        # Label drawn while an agent decision is in flight (None when idle).
        self.thinking: str | None = None
        self.thinking_seat: int | None = None  # whose decision is in flight
        self._closed = False
        self.renderer = PygameRenderer(
            game,
            render_mode="human",
            screen_height=screen_height,
            hover_preview=hover_preview,
            preview_height=preview_height,
            reveal_mode=self.reveal_mode,
            viewer=human_player,
            animations=animations,
        )
        # The phase tracker sits at the right of the centre bar; keep the
        # board's header text out from under it.
        self.renderer.inner.header_reserve = len(PHASE_ORDER) * (
            PHASE_CHIP_WIDTH + PHASE_CHIP_GAP
        )
        # Visual-effects director (None when animations are off); it only
        # reads the game and never changes a decision or the rules.
        self.fx = self.renderer.fx
        if self.fx is not None:
            self.fx.human_seat = human_player
        self._fx_timer_ms = 0
        # Docked, scrollable action log (visual only; reads filtered entries).
        self.log_panel = LogPanel()
        self._ex_burst_t0: int | None = None
        # Hover inspection (issue #20): read-only, never touches selection.
        self.hover_card = None
        # Rect of the selected-action detail image from the latest panel
        # draw (None when the detail shows no card image).
        self.last_detail_image_rect = None
        # Rect of the payment picker's source-card image from its latest
        # draw (None when the highlighted row shows no card image).
        self.last_payment_image_rect = None
        # Screen areas drawn over the board this frame (action panel,
        # dialogues); cards underneath them are not hoverable.
        self.overlay_rects: list = []
        self._mulligan_dialogue_args: tuple | None = None
        self.selected = 0
        self.scroll = 0
        self.max_scroll = 0
        self._follow_selection = True
        self.row_rects: list = []
        self.group_headers: list[str] = []

        # CR 7.7.4/12.4.8: on Backup overflow, the controller chooses which
        # extra Backup(s) enter the Break Zone. Preserve any caller selector;
        # replace only this UI's human-seat routing, not opponent selection.
        original_backup_overflow_selector = game.backup_overflow_selector

        def select_backup_overflow(game, player_index, choices):
            if player_index == self.human_player and self.choice_agent is None:
                return self._choose_backup_overflow(choices)
            return original_backup_overflow_selector(game, player_index, choices)

        game.backup_overflow_selector = select_backup_overflow

        original_target_selector = game.ability_resolver.target_selector

        def select_target(game, controller, source, refs):
            if controller == self.human_player and self.choice_agent is None:
                if game.ability_resolver.target_declinable:
                    return self._human_choice(
                        source, self._choose_permanent, refs, source, allow_none=True
                    )
                return self._human_choice(source, self._choose_permanent, refs, source)
            return original_target_selector(game, controller, source, refs)

        game.ability_resolver.target_selector = select_target

        original_multi_target_selector = game.ability_resolver.multi_target_selector

        def select_targets(game, controller, source, refs, min_count, max_count):
            if controller == self.human_player and self.choice_agent is None:
                return self._human_choice(
                    source,
                    self._choose_permanents,
                    refs,
                    source,
                    min_count,
                    max_count,
                )
            chooser = original_multi_target_selector or sequential_target_selection
            return chooser(game, controller, source, refs, min_count, max_count)

        game.ability_resolver.multi_target_selector = select_targets

        original_search_choice_selector = game.search_choice_selector

        def select_search_card(
            game, controller, source, choices, requirement, required
        ):
            if controller == self.human_player and self.choice_agent is None:
                return self._human_choice(
                    source,
                    self._choose_card,
                    choices,
                    source,
                    requirement,
                    allow_fail=not required,
                )
            if original_search_choice_selector is not None:
                return original_search_choice_selector(
                    game, controller, source, choices, requirement, required
                )
            return choices[0] if choices else None

        game.search_choice_selector = select_search_card

        original_discard_selector = game.discard_selector

        def select_discard(game, player_index, hand):
            # Only "you may discard" effects prompt; mandatory discards keep
            # the previous selector so existing flows are unchanged.
            if (
                game.discard_optional
                and player_index == self.human_player
                and self.choice_agent is None
                and hand
            ):
                picked = self._choose_card(
                    hand,
                    game.discard_source,
                    "discard",
                    allow_fail=True,
                    action="optional discard",
                    instruction="You may discard 1 card from your hand.",
                    fail_label="Do not discard",
                )
                return None if picked is None else tuple(hand).index(picked)
            return original_discard_selector(game, player_index, hand)

        game.discard_selector = select_discard

        original_ex_burst_selector = game.ex_burst_selector

        def select_ex_burst(game, player_index, card):
            if player_index == self.human_player and self.choice_agent is None:
                triggered = self._choose_ex_burst(card, player_index)
            else:
                triggered = original_ex_burst_selector(game, player_index, card)
            if triggered and self.fx is not None:
                self.fx.ex_burst(card, player_index)
            return triggered

        game.ex_burst_selector = select_ex_burst

        # CR 11.8.7: the human places their own pending auto-abilities in the
        # order they choose; other seats keep the caller's selector.
        original_trigger_order_selector = game.trigger_order_selector

        def select_trigger_order(game, controller, triggers):
            if controller == self.human_player and self.choice_agent is None:
                return self._choose_trigger_order(triggers)
            if original_trigger_order_selector is not None:
                return original_trigger_order_selector(game, controller, triggers)
            return None

        game.trigger_order_selector = select_trigger_order

        # LLM agents take over the in-resolution choices (targets, searches,
        # discards, ...) for their own seat, on top of the hooks set above.
        for agent, seat in ((choice_agent, human_player), (ai_agent, 1 - human_player)):
            if hasattr(agent, "attach"):
                agent.attach(game, seat)
        if self._offload_ai and hasattr(ai_agent, "ask_choice"):
            # Mid-resolution choices run inside ``game.apply`` on this thread;
            # the model call itself goes to the worker like every other one.
            ask_choice = ai_agent.ask_choice

            @functools.wraps(ask_choice)
            def ask_in_background(*args, **kwargs):
                return self._think(ask_choice, *args, **kwargs)

            ai_agent.ask_choice = ask_in_background

    def _human_choice(self, source, panel, *args, **kwargs):
        """The human's answer from ``panel``, for the effect of ``source``.

        A failure raises :class:`HumanChoiceError`: anything else would be
        swallowed while targets are declared and the human asked again.
        """
        try:
            return panel(*args, **kwargs)
        except ChoiceError:
            raise
        except Exception as err:
            card = getattr(source, "card", source)
            name = " ".join(
                str(part)
                for part in (getattr(card, "code", None), getattr(card, "name", None))
                if part
            )
            raise HumanChoiceError(
                f"Your choice for {name or 'an effect'} failed: "
                f"{type(err).__name__}: {err}"
            ) from err

    def _think(self, fn, *args, **kwargs):
        """Call ``fn`` (an AI decision) off the UI thread; return its result.

        The window keeps drawing and draining input while it runs, so it never
        freezes; input is discarded (nothing is queued, so no duplicate action
        can follow) and closing the window raises ``WindowClosed``. ``fn`` must
        only read the game: every mutation stays on this thread. Exceptions
        (e.g. ``LLMChoiceError``) re-raise here.
        """
        if (
            not self._offload_ai
            or self.thinking is not None  # already on the worker's behalf
            or threading.current_thread() is not self._ui_thread
        ):
            return fn(*args, **kwargs)
        outcome: dict = {}

        def work() -> None:
            try:
                outcome["value"] = fn(*args, **kwargs)
            except BaseException as err:  # noqa: BLE001 - re-raised below
                outcome["error"] = err

        worker = threading.Thread(target=work, name="ui-ai-decision", daemon=True)
        self.thinking = "Opponent is thinking"
        self.thinking_seat = 1 - self.human_player
        try:
            worker.start()
            while worker.is_alive():
                if not self.renderer.handle_events():
                    self._closed = True
                    raise WindowClosed
                self._draw()
                worker.join(1 / self.fps)
        finally:
            self.thinking = self.thinking_seat = None
        if "error" in outcome:
            raise outcome["error"]
        return outcome["value"]

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------
    def _draw(self, actions: Sequence[Action] | None = None) -> None:
        fx = self.fx
        lift_pos = None
        if fx is not None:
            # Lift the hovered card unless a panel covered it last frame.
            pos = self.hover_pos
            if pos is not None and not self._covered(pos):
                lift_pos = pos
            fx.observe(self.game)
            self._update_fx_focus(actions)
        self.overlay_rects = []
        self.renderer.inner.render_game(
            self.game.state,
            self.game.power_of,
            applied_effects=self.game.applied_effects,
            lift_pos=lift_pos,
        )
        self._draw_log()
        self._draw_phase_tracker()
        if fx is not None:
            fx.paint_overlay(self.renderer.inner)
        if actions is not None and self._may_show_actions():
            self._draw_action_panel(actions)

        if self.game.over:
            self._draw_game_over()

        self._draw_hover_preview()
        self._draw_thinking()
        self._sync_fx_timer()
        self.renderer.pygame.display.flip()

    # ------------------------------------------------------------------
    # Visual effects (animation frames and focus highlights)
    # ------------------------------------------------------------------
    def _sync_fx_timer(self) -> None:
        """Wake the blocking ``event.wait`` while effects need frames.

        A repeating pygame timer posts a tick event only while something
        animates (fast) or pulses (slow); it is switched off when idle, so a
        still board costs nothing.
        """
        interval = self.fx.frame_interval() if self.fx is not None else 0
        if interval != self._fx_timer_ms:
            pygame = self.renderer.pygame
            pygame.time.set_timer(pygame.USEREVENT + 1, interval)
            self._fx_timer_ms = interval

    def _update_fx_focus(self, actions: Sequence[Action] | None) -> None:
        """Tell the director which cards the legal actions can use."""
        fx = self.fx
        if actions is None or not actions or not self._may_show_actions():
            fx.set_focus()
            return
        seat = self.game.decision_player
        usable_perms, usable_hand = [], []
        for action in actions:
            if isinstance(action, PlayCard):
                usable_hand.append((seat, action.hand_index))
            else:
                permanent = self._permanent_for_action(action)
                if permanent is not None:
                    usable_perms.append(permanent)
        selected_perm = selected_hand = None
        if 0 <= self.selected < len(actions):
            chosen = actions[self.selected]
            if isinstance(chosen, PlayCard):
                selected_hand = (seat, chosen.hand_index)
            else:
                selected_perm = self._permanent_for_action(chosen)
        fx.set_focus(selected_perm, usable_perms, selected_hand, usable_hand)

    def _draw_phase_tracker(self) -> None:
        """Turn-phase strip on the centre bar: icon chips, current one lit.

        Gold when it is the human's turn, red on the opponent's; finished
        phases dim, upcoming ones are muted. While an attack is in progress
        the Attack chip shows the step (declaration, block, damage, ...).
        """
        game = self.game
        if not game.started:
            return
        pygame = self.renderer.pygame
        inner = self.renderer.inner
        screen = inner.screen
        width, height = screen.get_size()
        mine = game.state.turn_player == self.human_player
        accent = (255, 214, 102) if mine else (255, 120, 100)
        font = inner.get_font(os.path.join("font", "Minecraft.ttf"), 14)
        chip_w, chip_h, gap = PHASE_CHIP_WIDTH, 34, PHASE_CHIP_GAP
        statuses = phase_statuses(game)
        x = width - 16 - len(statuses) * (chip_w + gap) + gap
        y = height // 2 - chip_h // 2
        pulse = (math.sin(pygame.time.get_ticks() / 300) + 1) / 2
        for phase, label, status in statuses:
            chip = pygame.Rect(x, y, chip_w, chip_h)
            if status == "current":
                fill = tuple(int(c * (0.30 + 0.12 * pulse)) for c in accent)
                color, border = accent, accent
            elif status == "done":
                fill, color, border = (24, 52, 44), (120, 150, 130), (50, 84, 70)
            else:
                fill, color, border = (14, 40, 32), (90, 110, 100), (34, 62, 52)
            pygame.draw.rect(screen, fill, chip, border_radius=8)
            pygame.draw.rect(
                screen,
                border,
                chip,
                width=2 if status == "current" else 1,
                border_radius=8,
            )
            icon = pygame.Rect(0, 0, 22, 22)
            icon.center = (chip.x + 18, chip.centery)
            _draw_phase_icon(pygame, screen, phase, icon, color)
            if phase is Phase.ATTACK and status == "current" and game.state.step:
                label = STEP_LABELS.get(game.state.step, label)
            text = font.render(label, True, color)
            screen.blit(text, (chip.x + 34, chip.centery - text.get_height() // 2))
            x += chip_w + gap

    def _draw_thinking(self) -> None:
        """Pulsing badge centred in the thinking seat's half of the board."""
        if self.thinking is None:
            return
        pygame = self.renderer.pygame
        inner = self.renderer.inner
        screen = inner.screen
        width, height = screen.get_size()
        now = pygame.time.get_ticks()

        font = inner.get_font(os.path.join("font", "Minecraft.ttf"), 24)
        label = font.render(self.thinking, True, (255, 236, 170))
        dot, gap = 7, 22
        badge_w = label.get_width() + 3 * gap + 56
        badge_h = 60
        # The seat whose decision is pending owns the top or bottom half
        # (seat 0 draws at the bottom, see ``_row_y``); sit at the half's centre.
        center_y = height * 3 // 4 if self.thinking_seat == 0 else height // 4
        rect = pygame.Rect(0, 0, badge_w, badge_h)
        rect.center = (width // 2, center_y)

        badge = pygame.Surface(rect.size, pygame.SRCALPHA)
        pulse = (math.sin(now / 350) + 1) / 2  # 0..1, breathes the border
        pygame.draw.rect(badge, (18, 24, 44, 215), badge.get_rect(), border_radius=18)
        border = (255, int(170 + 60 * pulse), int(60 + 60 * pulse), 255)
        pygame.draw.rect(badge, border, badge.get_rect(), width=3, border_radius=18)
        for index in range(3):  # three dots bounce in turn
            phase = (now / 450 - index / 3) % 1
            lift = int(8 * abs(math.sin(phase * math.pi)))
            x = 28 + index * gap
            pygame.draw.circle(badge, (255, 214, 102), (x, badge_h // 2 - lift), dot)
        badge.blit(label, (28 + 3 * gap, (badge_h - label.get_height()) // 2))
        screen.blit(badge, rect.topleft)
        self.overlay_rects.append(rect)  # cards beneath are not hoverable

    # ------------------------------------------------------------------
    # Hover inspection (issue #20)
    # ------------------------------------------------------------------
    @property
    def hover_pos(self):
        return self.renderer.hover_pos

    @property
    def hover_card_code(self) -> str | None:
        return getattr(self.hover_card, "code", None)

    def _hovered_card_at(self, pos):
        """Card under ``pos`` from the latest render's hit rects, if any."""
        if pos is None or not self.renderer.inner.hover_preview:
            return None
        if self._covered(pos):
            return None
        return self.renderer.inner.card_at(pos)

    def _update_hover(self, pos) -> bool:
        """Track the pointer; return whether the preview needs a redraw.

        Purely visual: never changes ``selected`` or produces a choice.
        """
        old_pos, old_card = self.renderer.hover_pos, self.hover_card
        self.renderer.hover_pos = None if pos is None else tuple(pos)
        self.hover_card = self._hovered_card_at(self.renderer.hover_pos)
        self.renderer.hover_card = self.hover_card
        return self.hover_card is not old_card or (
            self.hover_card is not None and self.renderer.hover_pos != old_pos
        )

    def _clear_hover(self) -> None:
        self.renderer.clear_hover()
        self.hover_card = None

    def _draw_hover_preview(self) -> None:
        """Draw the hover preview last, against this frame's hit rects."""
        self.hover_card = self._hovered_card_at(self.hover_pos)
        self.renderer.hover_card = self.hover_card
        if self.hover_card is None:
            self.renderer.inner.last_preview_rect = None
            return
        self.renderer.inner.render_hover_preview(self.hover_card, self.hover_pos)

    def _draw_action_panel(self, actions: Sequence[Action]) -> None:
        pygame = self.renderer.pygame
        screen = self.renderer.inner.screen
        width, height = screen.get_size()
        self.last_detail_image_rect = None

        groups = group_actions(self.game, actions)
        list_height = len(actions) * ROW_HEIGHT + len(groups) * GROUP_HEADER_HEIGHT
        panel_width = min(PANEL_WIDTH, width - 2 * PANEL_MARGIN)
        detail_markup = self._detail_markup(actions)
        # The selected card's image sits beside its printed text and applied
        # effects in the pinned detail section. Reserved only when the text
        # column stays readable; the card is gated exactly like the detail
        # text (see _detail_card_for_image).
        detail_card = self._detail_card_for_image(actions) if detail_markup else None
        detail_image = None
        detail_text_width = panel_width - 32
        if detail_card is not None:
            candidate = self.renderer.inner.get_inspection_card_image(
                detail_card.code, DETAIL_IMAGE_HEIGHT
            )
            if (
                candidate.get_width() + DETAIL_IMAGE_GAP + DETAIL_MIN_TEXT_WIDTH
                <= detail_text_width
            ):
                detail_image = candidate
                detail_text_width -= candidate.get_width() + DETAIL_IMAGE_GAP
        detail_needed = (
            self._measure_markup(detail_markup[0], detail_text_width, 18)
            + self._measure_markup(detail_markup[1], detail_text_width, 16)
            + 18
            if detail_markup
            else 0
        )
        if detail_image is not None:
            detail_needed = max(detail_needed, DETAIL_IMAGE_HEIGHT + 8)
        panel_height = min(
            height - 2 * PANEL_MARGIN,
            list_height + 60 + detail_needed + (20 if self.game.state.stack else 0),
        )
        # The card detail is pinned to the bottom of the panel (at most half of
        # it); the action list scrolls inside whatever space is left.
        detail_height = min(detail_needed, panel_height // 2)
        x = (width - panel_width) // 2
        y = (height - panel_height) // 2

        panel = pygame.Surface((panel_width, panel_height), pygame.SRCALPHA)
        panel.fill((0, 0, 0, 215))
        screen.blit(panel, (x, y))
        self.overlay_rects.append(pygame.Rect(x, y, panel_width, panel_height))

        title = self._fit_text(
            f"{window_title(self.game)} - arrows + Enter, or click an action",
            panel_width - 32,
            22,
        )
        self.renderer.inner.blit_text(title, x + 16, y + 10, size=22)
        stack_line = stack_text(self.game)
        if stack_line:
            self.renderer.inner.blit_text(
                self._fit_text(stack_line, panel_width - 32, 16),
                x + 16,
                y + 38,
                size=16,
                color=(150, 210, 255),
            )

        # One rect per action, indexed like ``actions``; rows are laid out by
        # group so keyboard order matches when ``actions`` is group-ordered.
        # Rows scrolled out of the viewport have no rect (never clickable).
        self.row_rects = [None] * len(actions)
        self.group_headers = []
        list_top = y + (64 if stack_line else 44)
        list_bottom = y + panel_height - detail_height - 6
        viewport = pygame.Rect(x, list_top, panel_width, max(0, list_bottom - list_top))
        entries: list[tuple[str, object, int, int]] = []  # kind, data, top, height
        offset = 0
        for name, rows in groups:
            header = group_header(self.game, name, rows)
            self.group_headers.append(header)
            entries.append(("header", header, offset, GROUP_HEADER_HEIGHT))
            offset += GROUP_HEADER_HEIGHT
            for index, action in rows:
                entries.append(("row", (index, action), offset, ROW_HEIGHT))
                offset += ROW_HEIGHT
        max_scroll = max(0, offset - viewport.h)
        if self._follow_selection:
            for kind, data, top, h in entries:
                if kind == "row" and data[0] == self.selected:
                    if top - GROUP_HEADER_HEIGHT < self.scroll:
                        self.scroll = max(0, top - GROUP_HEADER_HEIGHT)
                    if top + h > self.scroll + viewport.h:
                        self.scroll = top + h - viewport.h
        self.scroll = max(0, min(self.scroll, max_scroll))
        self.max_scroll = max_scroll

        previous_clip = screen.get_clip()
        screen.set_clip(viewport)
        for kind, data, top, h in entries:
            row_y = list_top + top - self.scroll
            if row_y + h <= viewport.y or row_y >= viewport.bottom:
                continue
            if kind == "header":
                self.renderer.inner.blit_text(
                    data, x + 14, row_y + 3, size=16, color=(230, 190, 80)
                )
                continue
            index, action = data
            row = pygame.Rect(x + 18, row_y, panel_width - 28, ROW_HEIGHT)
            if row.top >= viewport.top and row.bottom <= viewport.bottom:
                self.row_rects[index] = row
            if index == self.selected:
                pygame.draw.rect(screen, (70, 110, 150), row, border_radius=4)
            label = self._fit_text(action_label(self.game, action), row.w - 16, 18)
            self.renderer.inner.blit_text(label, row.x + 8, row.y + 5, size=18)
        screen.set_clip(previous_clip)
        arrow_x = x + panel_width - 24
        if self.scroll > 0:
            self.renderer.inner.blit_text(
                "^", arrow_x, list_top, size=16, color=(230, 190, 80)
            )
        if self.scroll < max_scroll:
            self.renderer.inner.blit_text(
                "v", arrow_x, list_bottom - 16, size=16, color=(230, 190, 80)
            )

        if detail_markup:
            header_markup, text = detail_markup
            detail_y = y + panel_height - detail_height - 2
            pygame.draw.line(
                screen,
                (120, 100, 50),
                (x + 12, detail_y - 2),
                (x + panel_width - 12, detail_y - 2),
            )
            screen.set_clip(
                pygame.Rect(x, detail_y, panel_width, detail_height + 2).clip(
                    previous_clip
                )
            )
            text_x = x + 16
            if detail_image is not None:
                image_h = min(DETAIL_IMAGE_HEIGHT, max(1, detail_height - 8))
                image = (
                    detail_image
                    if image_h == DETAIL_IMAGE_HEIGHT
                    else self.renderer.inner.get_inspection_card_image(
                        detail_card.code, image_h
                    )
                )
                image_rect = pygame.Rect(
                    x + 16, detail_y + 4, image.get_width(), image.get_height()
                )
                screen.blit(image, image_rect.topleft)
                pygame.draw.rect(screen, (245, 220, 150), image_rect, 1)
                self.last_detail_image_rect = image_rect
                text_x += detail_image.get_width() + DETAIL_IMAGE_GAP
            header_height = (
                self.renderer.inner.render_fftcg_markup(
                    header_markup,
                    text_x,
                    detail_y,
                    max_width=detail_text_width,
                    size=18,
                    color=(230, 190, 80),
                )
                or 22
            )
            self.renderer.inner.render_fftcg_markup(
                text,
                text_x,
                detail_y + max(22, header_height + 4),
                max_width=detail_text_width,
                size=16,
                color=(210, 210, 215),
            )
            screen.set_clip(previous_clip)

    def _detail_markup(self, actions: Sequence[Action]) -> tuple[str, str] | None:
        """``(header, body)`` markup for the selected action's source card."""
        detail = self._selected_detail(actions)
        if not detail:
            return None
        header, text = detail
        card = self._card_for_action(actions[self.selected])
        badges: list[str] = []
        # The printed text already carries its own EX Burst marker.
        if getattr(card, "ex_burst", False) and not re.search(
            r"ex burst|\[\[ex\]\]|《EX-BURST》", text, re.I
        ):
            badges.append("《EX-BURST》EX Burst")
        if getattr(card, "limit_break", False) and "《LB》" not in text:
            badges.append("《LB》Limit Break")
        return header + ("[[br]]" + " ".join(badges) if badges else ""), text

    def _measure_markup(self, text: str, max_width: int, size: int) -> int:
        """Height ``render_fftcg_markup`` would use, drawn off-screen."""
        inner = self.renderer.inner
        real = inner.screen
        inner.screen = self.renderer.pygame.Surface((max_width + 64, 4000))
        try:
            # Class-level call: measuring is not a draw call on the instance.
            return type(inner).render_fftcg_markup(
                inner, text, 0, 0, max_width=max_width, size=size
            )
        finally:
            inner.screen = real

    def _fit_text(self, text: str, max_width: int, size: int) -> str:
        """Trim ``text`` with an ellipsis so it fits ``max_width`` pixels."""
        try:
            font = self.renderer.inner.get_font(
                os.path.join("font", "Minecraft.ttf"), size
            )
        except Exception:  # pragma: no cover - font backend unavailable
            return text
        if font.size(text)[0] <= max_width:
            return text
        while text and font.size(text + "...")[0] > max_width:
            text = text[:-1]
        return text.rstrip() + "..."

    def _detail_card_for_image(self, actions: Sequence[Action]):
        """Card whose image may be drawn beside the selected-action detail.

        Gated exactly like the detail text itself: only while the deciding
        seat is the viewer (or reveal-all, the explicit debug opt-in), and
        never for a face-down card. Returns None (no image at all, not even
        a placeholder lookup) for any other case.
        """
        if not 0 <= self.selected < len(actions) or not self._may_show_actions():
            return None
        try:
            card = self._card_for_action(actions[self.selected])
        except (ValueError, AttributeError, IndexError):
            return None
        if card is None or getattr(card, "face_down", False):
            return None
        return card

    def _card_for_action(self, action: Action):
        player = self.game.active_player()
        match action:
            case PlayCard():
                return self.game.state.players[self.game.decision_player].hand[
                    action.hand_index
                ]
            case Attack():
                return player.forwards[action.forward_index].card
            case Block():
                return self.game.opponent().forwards[action.forward_index].card
            case ActivateAbility():
                try:
                    return self.game.resolve_permanent(action.source).card
                except (ValueError, AttributeError, IndexError):
                    return None
        return None

    def _selected_detail(self, actions: Sequence[Action]) -> tuple[str, str] | None:
        if not 0 <= self.selected < len(actions) or not self._may_show_actions():
            return None
        card = self._card_for_action(actions[self.selected])
        if card is None:
            return None
        element = card.element or "Colorless"
        header = (
            f"{card.code} {card.name} - {card.card_type} {element} "
            f"cost {card.cost} power {card.power}"
        )
        action = actions[self.selected]
        if isinstance(action, ActivateAbility):
            _card, info = _activation_info(self.game, action)
            kind = f"Special {info.name or ''}".strip() if info.special else "Ability"
            header = f"{kind}: {info.cost} - {header}"
        body = card.text or "(no effect text)"
        effects = self._effects_markup(self._permanent_for_action(action))
        return header, body + effects

    def _effects_markup(self, permanent) -> str:
        """ "Effects applied" lines for the detail panel (issue #69).

        Shares the hover preview's text builder; the board font lacks the
        em dash / middle dot, so they are drawn as ASCII separators here.
        """
        summary, rows = self.renderer.inner.effect_lines_for(permanent)
        if not rows:
            return ""
        lines = [
            line.replace(" — ", " - ").replace(" · ", " | ")
            for line in (*summary, *rows)
        ]
        return "[[br]][[br]]Effects applied:[[br]]" + "[[br]]".join(lines)

    def _permanent_for_action(self, action: Action):
        """The field permanent an action refers to, if any."""
        player = self.game.active_player()
        try:
            match action:
                case Attack():
                    return player.forwards[action.forward_index]
                case Block():
                    return self.game.opponent().forwards[action.forward_index]
                case ActivateAbility():
                    return self.game.resolve_permanent(action.source)
        except (ValueError, AttributeError, IndexError):
            return None
        return None

    @property
    def reveal_all(self) -> bool:
        """Whether the mode is "all" (setting True/False picks "all"/"forget")."""
        return self.reveal_mode == "all"

    @reveal_all.setter
    def reveal_all(self, value: bool) -> None:
        self.reveal_mode = "all" if value else "forget"

    def _may_show_actions(self) -> bool:
        """Legal actions (and their card details) belong to the deciding
        seat: under no-reveal they are drawn only for the human viewer."""
        return self.reveal_all or self.game.decision_player == self.human_player

    def visible_log(self) -> list[str]:
        """Game-log entries this UI may draw (filtered under no-reveal)."""
        from ..render import visible_log_entries

        return visible_log_entries(self.game.state.log, reveal_mode=self.reveal_mode)

    def _draw_log(self) -> None:
        """Draw the docked log panel (icons, thumbnails, highlight, recap)."""
        inner = self.renderer.inner
        state = self.game.state
        animating = self.fx is not None and self.fx.active()
        self.log_panel.draw(
            self.renderer.pygame,
            inner,
            self.visible_log(),
            [player.name for player in state.players],
            len(state.stack),
            inner._seat_accent,
            animating=animating,
            avoid_width=PANEL_WIDTH,
        )

    def _covered(self, pos) -> bool:
        """Whether a panel (or the log) drawn over the board covers ``pos``."""
        return self.log_panel.contains(pos) or any(
            rect.collidepoint(pos) for rect in self.overlay_rects
        )

    def _over_log(self, pos) -> bool:
        """Whether ``pos`` is on the log panel and no other panel covers it."""
        return self.log_panel.contains(pos) and not any(
            rect.collidepoint(pos) for rect in self.overlay_rects
        )

    def _click_log(self, pos) -> None:
        """Header click toggles the panel; the recap's box dismisses it."""
        panel = self.log_panel
        if panel.recap_rect is not None and panel.recap_rect.collidepoint(pos):
            panel.tracker.dismiss_recap()
        elif panel.header_rect is not None and panel.header_rect.collidepoint(pos):
            panel.toggle(self.renderer.inner.screen.get_height())

    def _draw_game_over(self) -> None:
        pygame = self.renderer.pygame
        screen = self.renderer.inner.screen
        width, height = screen.get_size()

        panel = pygame.Surface((520, 120), pygame.SRCALPHA)
        panel.fill((0, 0, 0, 225))
        x, y = (width - 520) // 2, (height - 120) // 2
        screen.blit(panel, (x, y))
        self.overlay_rects.append(pygame.Rect(x, y, 520, 120))

        if self.game.state.draw:
            result = "Draw"
        else:
            result = f"{self.game.state.players[self.game.state.winner].name} wins"
        self.renderer.inner.blit_text(result, x + 24, y + 20, size=34)
        self.renderer.inner.blit_text("Q / Esc to quit", x + 24, y + 70, size=20)

    def _show_error(self, message: str) -> None:
        """Show why the game stopped until a key, a click or closing the window."""
        pygame = self.renderer.pygame
        try:
            screen = self.renderer.inner.screen
            width, height = screen.get_size()
            lines = textwrap.wrap(message, 70)[:8]
            panel_width, panel_height = min(760, width - 40), 120 + 24 * len(lines)
            x, y = (width - panel_width) // 2, (height - panel_height) // 2
            panel = pygame.Surface((panel_width, panel_height), pygame.SRCALPHA)
            panel.fill((0, 0, 0, 235))
            screen.blit(panel, (x, y))
            blit = self.renderer.inner.blit_text
            blit("The game cannot go on", x + 24, y + 16, size=30)
            for number, line in enumerate(lines):
                blit(line, x + 24, y + 60 + 24 * number, size=18, color=(255, 110, 90))
            blit("Press a key to quit", x + 24, y + panel_height - 36, size=17)
            pygame.display.flip()
            pygame.event.clear()  # the input that led here must not dismiss it
            closing = (pygame.QUIT, pygame.KEYDOWN, pygame.MOUSEBUTTONDOWN)
            while pygame.event.wait().type not in closing:
                pass
        except Exception:  # noqa: BLE001 - the caller raises the message anyway
            pass

    # ------------------------------------------------------------------
    # Input
    # ------------------------------------------------------------------
    def _process_event(self, event, actions: Sequence[Action]):
        """Return ``(quit, choice)`` for one pygame event."""
        pygame = self.renderer.pygame
        if event.type == pygame.QUIT:
            return True, None
        if event.type == pygame.KEYDOWN:
            if event.key in (pygame.K_ESCAPE, pygame.K_q):
                return True, None
            if event.key in (pygame.K_DOWN, pygame.K_s):
                self.selected = (self.selected + 1) % len(actions)
                self._follow_selection = True
            elif event.key in (pygame.K_UP, pygame.K_w):
                self.selected = (self.selected - 1) % len(actions)
                self._follow_selection = True
            elif event.key in (pygame.K_RETURN, pygame.K_SPACE):
                return False, actions[self.selected]
            elif event.key == pygame.K_l:
                self.log_panel.toggle(self.renderer.inner.screen.get_height())
            elif event.key == pygame.K_r:
                self.log_panel.tracker.show_recap()
        if event.type == pygame.MOUSEWHEEL and self._over_log(self.hover_pos):
            # The wheel scrolls the log while the pointer is over it.
            self.log_panel.scroll_by(event.y * LOG_SCROLL_STEP)
            return False, None
        if event.type == pygame.MOUSEWHEEL:
            self._follow_selection = False
            self.scroll = max(
                0, min(self.max_scroll, self.scroll - event.y * ROW_HEIGHT * 3)
            )
        if (
            event.type == pygame.MOUSEBUTTONDOWN
            and event.button == 1
            and self._over_log(event.pos)
        ):
            self._click_log(event.pos)
            return False, None
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for index, rect in enumerate(self.row_rects):
                if rect is not None and rect.collidepoint(event.pos):
                    self.selected = index
                    return False, actions[index]
        if event.type == pygame.MOUSEMOTION:
            for index, rect in enumerate(self.row_rects):
                if rect is not None and rect.collidepoint(event.pos):
                    self.selected = index
                    self._follow_selection = False
            # Card hover is tracked alongside (not instead of) row hover.
            self._update_hover(event.pos)
        if event.type == getattr(pygame, "WINDOWLEAVE", None):
            self._clear_hover()
        return False, None

    def _draw_card_choice_panel(
        self,
        choices: Sequence,
        selected: int,
        source,
        requirement: str,
        allow_fail: bool,
        *,
        action: str = "search",
        instruction: str | None = None,
        fail_label: str = "Choose not to find",
        title: str | None = None,
    ) -> list:
        pygame = self.renderer.pygame
        screen = self.renderer.inner.screen
        width, height = screen.get_size()
        panel_width = min(860, width - 80)
        row_count = len(choices) + (1 if allow_fail else 0)
        panel_height = min(height - 80, row_count * ROW_HEIGHT + 145)
        x = (width - panel_width) // 2
        y = (height - panel_height) // 2

        source_card = source.card if hasattr(source, "card") else source
        source_code = getattr(source_card, "code", "?")
        source_name = getattr(source_card, "name", source_code)
        printed = getattr(source_card, "text", "") or ""
        printed = printed.replace("[[br]]", " / ").strip()

        panel = pygame.Surface((panel_width, panel_height), pygame.SRCALPHA)
        panel.fill((0, 0, 0, 220))
        screen.blit(panel, (x, y))
        self.renderer.inner.blit_text(
            title or f"{source_code} {source_name} - {action}",
            x + 16,
            y + 10,
            size=22,
        )
        self.renderer.inner.blit_text(
            instruction
            or f"Choose matching card for {requirement}; only proper cards are listed.",
            x + 16,
            y + 38,
            size=15,
            color=(220, 220, 215),
        )
        if printed:
            self.renderer.inner.blit_text(
                printed[:110],
                x + 16,
                y + 60,
                size=15,
                color=(210, 190, 145),
            )

        rows: list = []
        row_start = y + 84
        for index, card in enumerate(choices):
            row = pygame.Rect(
                x + 10, row_start + index * ROW_HEIGHT, panel_width - 20, ROW_HEIGHT
            )
            rows.append(row)
            if index == selected:
                pygame.draw.rect(screen, (70, 110, 150), row, border_radius=4)
            elements = "/".join(card.elements or ()) or "no element"
            label = (
                f"{card.code} {card.name} - {card.card_type} - cost {card.cost} "
                f"- {elements}"
            )
            if card.job:
                label += f" - job {card.job}"
            if card.categories:
                label += " - category " + ",".join(card.categories)
            self.renderer.inner.blit_text(label[:110], row.x + 8, row.y + 5, size=17)

        if allow_fail:
            index = len(choices)
            row = pygame.Rect(
                x + 10, row_start + index * ROW_HEIGHT, panel_width - 20, ROW_HEIGHT
            )
            rows.append(row)
            if selected == index:
                pygame.draw.rect(screen, (70, 110, 150), row, border_radius=4)
            self.renderer.inner.blit_text(fail_label, row.x + 8, row.y + 5, size=17)
        return rows

    def _choose_card(
        self,
        choices: Sequence,
        source,
        requirement: str,
        allow_fail: bool = True,
        **panel_options,
    ) -> object | None:
        """Let controller pick a matching deck card or choose not to find."""
        choices = tuple(choices)
        pygame = self.renderer.pygame
        selected = 0
        fail_index = len(choices) if allow_fail else -1
        option_count = len(choices) + (1 if allow_fail else 0)
        if option_count == 0:
            return None
        while True:
            self._draw()
            rows = self._draw_card_choice_panel(
                choices, selected, source, requirement, allow_fail, **panel_options
            )
            pygame.display.flip()
            event = pygame.event.wait()
            if event.type == pygame.QUIT:
                return None
            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    return None
                if event.key in (pygame.K_DOWN, pygame.K_s):
                    selected = (selected + 1) % option_count
                elif event.key in (pygame.K_UP, pygame.K_w):
                    selected = (selected - 1) % option_count
                elif event.key in (pygame.K_RETURN, pygame.K_SPACE):
                    if selected == fail_index:
                        return None
                    return choices[selected]
            if event.type == pygame.MOUSEMOTION:
                for index, rect in enumerate(rows):
                    if rect.collidepoint(event.pos):
                        selected = index
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                for index, rect in enumerate(rows):
                    if rect.collidepoint(event.pos):
                        if index == fail_index:
                            return None
                        return choices[index]

    def _choose_trigger_order(self, triggers) -> list[int]:
        """Let the human place their own auto-abilities (CR 11.8.7).

        One pick at a time, the card whose auto-ability goes on the stack
        next; the first one placed resolves last. Closing the panel keeps
        the rest in the order they triggered.
        """
        remaining = list(range(len(triggers)))
        order: list[int] = []
        while len(remaining) > 1:
            cards = tuple(triggers[index].source.card for index in remaining)
            picked = self._choose_card(
                cards,
                None,
                "auto-ability",
                allow_fail=False,
                title="Put your auto-abilities on the stack",
                instruction=(
                    "Choose the auto-ability to place next; "
                    "the first one placed resolves last."
                ),
            )
            if picked is None:
                break
            position = next(i for i, card in enumerate(cards) if card is picked)
            order.append(remaining.pop(position))
        return order + remaining

    def _draw_permanent_choice_panel(
        self,
        references: Sequence[PermanentRef],
        selected: int,
        source,
        marked: Sequence[PermanentRef] | None = None,
        done_label: str | None = None,
        error: str | None = None,
        costs: bool = False,
    ) -> list:
        pygame = self.renderer.pygame
        screen = self.renderer.inner.screen
        width, height = screen.get_size()
        panel_width = min(860, width - 80)
        row_count = len(references) + (1 if done_label else 0)
        panel_height = min(height - 80, row_count * ROW_HEIGHT + 150)
        x = (width - panel_width) // 2
        y = (height - panel_height) // 2

        source_card = source.card if hasattr(source, "card") else source
        source_code = getattr(source_card, "code", "?")
        source_name = getattr(source_card, "name", source_code)
        printed = getattr(source_card, "text", "") or ""
        printed = printed.replace("[[br]]", " / ").strip()

        panel = pygame.Surface((panel_width, panel_height), pygame.SRCALPHA)
        panel.fill((0, 0, 0, 220))
        screen.blit(panel, (x, y))
        self.renderer.inner.blit_text(
            f"{source_code} {source_name} chooses a target",
            x + 16,
            y + 10,
            size=22,
        )
        self.renderer.inner.blit_text(
            error or "Only legal targets are listed.",
            x + 16,
            y + 38,
            size=15,
            color=(255, 110, 90) if error else (220, 220, 215),
        )
        if printed:
            self.renderer.inner.blit_text(
                printed[:110],
                x + 16,
                y + 60,
                size=15,
                color=(210, 190, 145),
            )

        rows: list = []
        row_start = y + 84
        for index, reference in enumerate(references):
            permanent = self.game.resolve_permanent(reference)
            card = permanent.card
            row = pygame.Rect(
                x + 10,
                row_start + index * ROW_HEIGHT,
                panel_width - 20,
                ROW_HEIGHT,
            )
            rows.append(row)
            if index == selected:
                pygame.draw.rect(screen, (70, 110, 150), row, border_radius=4)
            state = "dull" if permanent.dull else "active"
            owner = "yours" if reference.player == self.human_player else "opponent's"
            label = (
                f"P{reference.player + 1} {reference.zone} - {card.code} "
                f"{card.name} - {card.card_type} - {state}"
            )
            if costs:
                label += f" - cost {card.cost}"
            if permanent.card.is_forward:
                label += f" - power {self.game.power_of(permanent)}"
                if permanent.damage:
                    label += f" - damage {permanent.damage}"
            label += f" - {owner}"
            if marked is not None:
                label = ("[x] " if reference in marked else "[ ] ") + label
            self.renderer.inner.blit_text(label[:110], row.x + 8, row.y + 5, size=17)
        if done_label:
            index = len(references)
            row = pygame.Rect(
                x + 10,
                row_start + index * ROW_HEIGHT,
                panel_width - 20,
                ROW_HEIGHT,
            )
            rows.append(row)
            if index == selected:
                pygame.draw.rect(screen, (70, 110, 150), row, border_radius=4)
            self.renderer.inner.blit_text(done_label, row.x + 8, row.y + 5, size=17)
        return rows

    def _choose_permanents(
        self,
        references: Sequence[PermanentRef],
        source,
        min_count: int,
        max_count: int,
    ) -> tuple[PermanentRef, ...]:
        """Ask the human for ``min_count``..``max_count`` distinct targets.

        Enter/click toggles a target; the final "Done" row (or D) confirms
        once the count is legal. Escape/quit confirms the current marks
        topped up with the first unmarked legal targets to reach the minimum.

        With a total cost limit (:func:`target_budget`), marks over it are not
        confirmed: the panel says so and the human chooses again. Only closing
        the window then chooses no target.
        """
        references = tuple(references)
        if not references or max_count <= 0:
            return ()
        pygame = self.renderer.pygame
        marked: list[PermanentRef] = []
        selected = 0
        done_index = len(references)
        budget = target_budget()
        error: str | None = None

        def total() -> int:
            return sum(self.game.resolve_permanent(r).card.cost for r in marked)

        def over() -> bool:
            return budget is not None and total() > budget

        def confirm(result):
            nonlocal error
            if not over():
                return result
            error = (
                f"The chosen targets exceed the total cost of {budget} "
                f"(total {total()}). Choose again."
            )
            return None

        def fallback() -> tuple[PermanentRef, ...]:
            extra = [ref for ref in references if ref not in marked]
            return tuple(marked + extra[: max(0, min_count - len(marked))])

        def toggle(index: int) -> tuple[PermanentRef, ...] | None:
            nonlocal error
            if index == done_index:
                return confirm(tuple(marked)) if len(marked) >= min_count else None
            error = None
            reference = references[index]
            if reference in marked:
                marked.remove(reference)
            elif len(marked) < max_count:
                marked.append(reference)
            return None

        while True:
            cost = "" if budget is None else f"; total cost {total()} of {budget}"
            done_label = f"Done ({len(marked)} chosen; {min_count}-{max_count}{cost})"
            self._draw()
            rows = self._draw_permanent_choice_panel(
                references,
                selected,
                source,
                marked,
                done_label,
                error,
                costs=budget is not None,
            )
            pygame.display.flip()
            event = pygame.event.wait()
            result = None
            if event.type == pygame.QUIT:
                return () if over() else fallback()
            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    result = confirm(fallback())
                elif event.key in (pygame.K_DOWN, pygame.K_s):
                    selected = (selected + 1) % (done_index + 1)
                elif event.key in (pygame.K_UP, pygame.K_w):
                    selected = (selected - 1) % (done_index + 1)
                elif event.key == pygame.K_d:
                    result = toggle(done_index)
                elif event.key in (pygame.K_RETURN, pygame.K_SPACE):
                    result = toggle(selected)
            if event.type == pygame.MOUSEMOTION:
                for index, rect in enumerate(rows):
                    if rect.collidepoint(event.pos):
                        selected = index
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                for index, rect in enumerate(rows):
                    if rect.collidepoint(event.pos):
                        result = toggle(index)
            if result is not None:
                return result

    def _choose_permanent(
        self,
        references: Sequence[PermanentRef],
        source,
        allow_none: bool = False,
    ) -> PermanentRef | None:
        """Ask the controlling human which legal target an effect uses.

        `allow_none` adds a trailing "Done" row for "up to N" choices.
        """
        if not references:
            return None
        pygame = self.renderer.pygame
        references = tuple(references)
        count = len(references) + int(allow_none)
        done_label = "Done - choose no more" if allow_none else None
        selected = 0

        def pick(index: int) -> PermanentRef | None:
            return references[index] if index < len(references) else None

        while True:
            self._draw()
            rows = self._draw_permanent_choice_panel(
                references, selected, source, None, done_label
            )
            pygame.display.flip()
            event = pygame.event.wait()
            if event.type == pygame.QUIT:
                return None if allow_none else references[0]
            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    return None if allow_none else references[0]
                if event.key in (pygame.K_DOWN, pygame.K_s):
                    selected = (selected + 1) % count
                elif event.key in (pygame.K_UP, pygame.K_w):
                    selected = (selected - 1) % count
                elif event.key in (pygame.K_RETURN, pygame.K_SPACE):
                    return pick(selected)
            if event.type == pygame.MOUSEMOTION:
                for index, rect in enumerate(rows):
                    if rect.collidepoint(event.pos):
                        selected = index
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                for index, rect in enumerate(rows):
                    if rect.collidepoint(event.pos):
                        return pick(index)

    def _draw_backup_overflow_panel(self, choices: Sequence, selected: int) -> list:
        pygame = self.renderer.pygame
        screen = self.renderer.inner.screen
        width, height = screen.get_size()
        panel_width = min(760, width - 80)
        panel_height = min(height - 80, len(choices) * ROW_HEIGHT + 120)
        x = (width - panel_width) // 2
        y = (height - panel_height) // 2

        panel = pygame.Surface((panel_width, panel_height), pygame.SRCALPHA)
        panel.fill((0, 0, 0, 220))
        screen.blit(panel, (x, y))
        self.renderer.inner.blit_text(
            "Choose which extra Backup(s) break", x + 16, y + 10, size=22
        )
        self.renderer.inner.blit_text(
            "Choose one Backup; reduction repeats for each extra.",
            x + 16,
            y + 38,
            size=15,
            color=(220, 220, 215),
        )

        rows: list[pygame.Rect] = []
        for index, permanent in enumerate(choices):
            row = pygame.Rect(
                x + 10,
                y + 62 + index * ROW_HEIGHT,
                panel_width - 20,
                ROW_HEIGHT,
            )
            rows.append(row)
            if index == selected:
                pygame.draw.rect(screen, (70, 110, 150), row, border_radius=4)
            card = permanent.card
            label = f"{card.code} {card.name} - {card.card_type} - cost {card.cost}"
            if permanent.dull:
                label += " - dull"
            self.renderer.inner.blit_text(label[:110], row.x + 8, row.y + 5, size=17)
        return rows

    def _choose_backup_overflow(self, choices: Sequence) -> object:
        """Ask the human controller which breakable Backup is the extra."""
        pygame = self.renderer.pygame
        selected = 0
        while True:
            self._draw()
            rows = self._draw_backup_overflow_panel(choices, selected)
            pygame.display.flip()
            event = pygame.event.wait()
            if event.type == pygame.QUIT:
                return choices[0]
            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    return choices[0]
                if event.key in (pygame.K_DOWN, pygame.K_s):
                    selected = (selected + 1) % len(choices)
                elif event.key in (pygame.K_UP, pygame.K_w):
                    selected = (selected - 1) % len(choices)
                elif event.key in (pygame.K_RETURN, pygame.K_SPACE):
                    return choices[selected]
            if event.type == pygame.MOUSEMOTION:
                for index, rect in enumerate(rows):
                    if rect.collidepoint(event.pos):
                        selected = index
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                for index, rect in enumerate(rows):
                    if rect.collidepoint(event.pos):
                        return choices[index]

    def _payment_card_for_image(self, player_index: int, row: dict | None):
        """Card of a highlighted payment row, only if the viewer may see it.

        Uses the shared visibility policy (``card_visible``) in this UI's
        reveal mode for the viewer (``human_player``): a Hand card is the
        viewer's own (or, under persist, one the viewer saw), a Backup is
        public unless face down. Anything else -- another seat's hand,
        a face-down card, a row with no card -- yields None, so no image,
        placeholder lookup or card text is produced for it.
        """
        from ..render import HIDDEN_ZONES, card_visible, known_card_ids

        card = None if row is None else row.get("card")
        if card is None or getattr(card, "face_down", False):
            return None
        zone = row.get("zone")
        known = frozenset()
        if self.reveal_mode == "persist" and zone in HIDDEN_ZONES:
            known = known_card_ids(
                self.game.state.players[player_index], zone, self.human_player
            )
        if not card_visible(
            player_index,
            zone,
            viewer=self.human_player,
            card=card,
            reveal_mode=self.reveal_mode,
            known=known,
        ):
            return None
        return card

    def _payment_side(
        self,
        player_index: int,
        row: dict | None,
        panel_x: int,
        panel_y: int,
        panel_width: int,
        panel_height: int,
    ) -> dict | None:
        """Layout of the payment picker's card column, or None for none.

        The column (image above the card's printed text and any applied
        effects) sits right of the rows, above the hint lines. It is dropped
        when the rows would get too narrow or the panel is too short.
        """
        self.last_payment_image_rect = None
        card = self._payment_card_for_image(player_index, row)
        if card is None:
            return None
        if panel_width - 24 - PAYMENT_SIDE_WIDTH - PAYMENT_SIDE_GAP < (
            PAYMENT_MIN_ROW_WIDTH
        ):
            return None
        top = panel_y + 48
        bottom = panel_y + panel_height - 76  # clear of the error and hint lines
        if bottom - top < PAYMENT_MIN_SIDE_HEIGHT:
            return None
        image_h = min(DETAIL_IMAGE_HEIGHT, bottom - top - 40)
        image = self.renderer.inner.get_inspection_card_image(card.code, image_h)
        if image.get_width() > PAYMENT_SIDE_WIDTH:
            return None
        element = card.element or "Colorless"
        markup = (
            f"{card.code} {card.name} - {card.card_type} {element} "
            f"cost {card.cost} power {card.power}",
            (card.text or "(no effect text)")
            + self._effects_markup(row.get("permanent")),
        )
        return {
            "image": image,
            "markup": markup,
            "x": panel_x + panel_width - 12 - PAYMENT_SIDE_WIDTH,
            "top": top,
            "bottom": bottom,
        }

    def _draw_payment_side(self, side: dict) -> None:
        pygame = self.renderer.pygame
        screen = self.renderer.inner.screen
        image = side["image"]
        image_rect = pygame.Rect(
            side["x"], side["top"], image.get_width(), image.get_height()
        )
        screen.blit(image, image_rect.topleft)
        pygame.draw.rect(screen, (245, 220, 150), image_rect, 1)
        self.last_payment_image_rect = image_rect
        header, text = side["markup"]
        previous_clip = screen.get_clip()
        text_y = image_rect.bottom + 6
        screen.set_clip(
            pygame.Rect(
                side["x"], text_y, PAYMENT_SIDE_WIDTH, side["bottom"] - text_y
            ).clip(previous_clip)
        )
        header_height = self.renderer.inner.render_fftcg_markup(
            header,
            side["x"],
            text_y,
            max_width=PAYMENT_SIDE_WIDTH,
            size=15,
            color=(230, 190, 80),
        )
        self.renderer.inner.render_fftcg_markup(
            text,
            side["x"],
            text_y + max(18, header_height + 4),
            max_width=PAYMENT_SIDE_WIDTH,
            size=14,
            color=(210, 210, 215),
        )
        screen.set_clip(previous_clip)

    def _payment_picker(self, action: PlayCard | ActivateAbility) -> Payment | None:
        """Let the human declare CP sources and then select the CP to spend."""
        game = self.game
        spec = game.payment_spec_for_action(action)
        if (
            spec.required_total == 0
            and spec.special_discard_name is None
            and spec.special_discard_code is None
            and not spec.sacrifice_backup
            and not spec.discard_cost
            and not spec.x_cost
            and not spec.sacrifice_forward
            and spec.dull_character_name is None
        ):
            return Payment()

        if isinstance(action, ActivateAbility):
            player_index = action.source.player
        else:
            player_index = game.decision_player
        player = game.state.players[player_index]
        source_rows = []
        for index, backup in enumerate(player.backups):
            if (
                backup.dull
                or index == spec.excluded_backup
                or not game._is_cp_backup(backup, spec)
            ):
                continue
            source_rows.append(
                {
                    "kind": "backup",
                    "index": index,
                    "elements": backup.card.elements,
                    "label": f"Backup {index + 1} {backup.card.code}",
                    "card": backup.card,
                    "zone": "backups",
                    "permanent": backup,
                }
            )
        for index, card in enumerate(player.hand):
            if (
                index == spec.excluded_hand
                or set(card.elements) & {"Light", "Dark"}
                or spec.cp_backup_element is not None
            ):
                continue
            source_rows.append(
                {
                    "kind": "discard",
                    "index": index,
                    "elements": card.elements,
                    "label": f"Discard hand {index + 1} {card.code}",
                    "card": card,
                    "zone": "hand",
                }
            )
        if spec.special_discard_name is not None:
            for index, card in enumerate(player.hand):
                if index != spec.excluded_hand and _card_name_matches(
                    card, spec.special_discard_name
                ):
                    source_rows.append(
                        {
                            "kind": "special",
                            "index": index,
                            "elements": (),
                            "label": f"Special cost: discard {card.code} {card.name}",
                            "card": card,
                            "zone": "hand",
                        }
                    )
        elif spec.special_discard_code is not None:
            for index, card in enumerate(player.hand):
                if (
                    index != spec.excluded_hand
                    and card.code == spec.special_discard_code
                ):
                    source_rows.append(
                        {
                            "kind": "special",
                            "index": index,
                            "elements": (),
                            "label": f"Special cost: discard {card.code} {card.name}",
                            "card": card,
                            "zone": "hand",
                        }
                    )

        if spec.sacrifice_backup:
            for index, backup in enumerate(player.backups):
                if index == spec.excluded_sacrifice:
                    continue
                source_rows.append(
                    {
                        "kind": "sacrifice",
                        "index": index,
                        "elements": (),
                        "label": (
                            f"Sacrifice backup {index + 1} "
                            f"{backup.card.code} {backup.card.name}"
                        ),
                        "card": backup.card,
                        "zone": "backups",
                        "permanent": backup,
                    }
                )

        if spec.sacrifice_forward:
            for index, forward in enumerate(player.forwards):
                source_rows.append(
                    {
                        "kind": "sacrifice_forward",
                        "index": index,
                        "elements": (),
                        "label": (
                            f"Cost: put Forward {index + 1} "
                            f"{forward.card.code} {forward.card.name} "
                            "into the Break Zone"
                        ),
                        "card": forward.card,
                        "zone": "forwards",
                        "permanent": forward,
                    }
                )
        if spec.dull_character_name is not None:
            for zone in ("forwards", "backups"):
                for index, character in enumerate(getattr(player, zone)):
                    if (
                        character.dull
                        or (zone == "backups" and index == spec.excluded_backup)
                        or not _card_name_matches(
                            character.card, spec.dull_character_name
                        )
                    ):
                        continue
                    source_rows.append(
                        {
                            "kind": "dull_character",
                            "index": (zone, index),
                            "elements": (),
                            "label": (
                                f"Cost: dull {character.card.code} "
                                f"{character.card.name}"
                            ),
                            "card": character.card,
                            "zone": zone,
                            "permanent": character,
                        }
                    )

        if spec.discard_cost:
            for index, card in enumerate(player.hand):
                if index != spec.excluded_hand and (
                    spec.discard_cost_name is None
                    or _card_name_matches(card, spec.discard_cost_name)
                ):
                    source_rows.append(
                        {
                            "kind": "cost_discard",
                            "index": index,
                            "elements": (),
                            "label": f"Cost: discard {card.code} {card.name}",
                            "card": card,
                            "zone": "hand",
                        }
                    )

        selected_sources: set[tuple[str, int]] = set()
        declarations = {
            (row["kind"], row["index"]): (row["elements"] or ("Colorless",))[0]
            for row in source_rows
            if row["kind"] in {"backup", "discard"}
        }
        special_discard = None
        sacrifice_backup = None
        cost_discard = None
        sacrifice_forward = None
        dull_character = None
        selected_tokens: set[int] = set()
        stage = "sources"
        selected = 0
        error = ""
        pygame = self.renderer.pygame
        screen = self.renderer.inner.screen
        panel_width = min(900, screen.get_width() - 64)
        panel_x = (screen.get_width() - panel_width) // 2
        panel_y = 48
        row_height = 26
        visible_rows = max(1, min(24, (screen.get_height() - 250) // row_height))

        def make_tokens():
            tokens = []
            for kind, index in sorted(selected_sources):
                if kind in {"special", "cost_discard"}:
                    continue
                element = declarations[(kind, index)]
                amount = 1 if kind == "backup" else game.rules.cp_per_discard
                source_row = next(
                    row
                    for row in source_rows
                    if row["kind"] == kind and row["index"] == index
                )
                tokens.extend(
                    {
                        "element": element,
                        "source": source_row["label"],
                        "source_row": source_row,
                        "number": token_index + 1,
                    }
                    for token_index in range(amount)
                )
            return tokens

        def draw_picker(rows, heading, hint, page_error):
            panel_height = min(
                screen.get_height() - 96,
                130 + visible_rows * row_height,
            )
            panel = pygame.Surface((panel_width, panel_height), pygame.SRCALPHA)
            panel.fill((13, 25, 34, 245))
            pygame.draw.rect(
                panel, (214, 177, 92), panel.get_rect(), 2, border_radius=10
            )
            screen.blit(panel, (panel_x, panel_y))
            self.renderer.inner.blit_text(
                heading, panel_x + 18, panel_y + 14, size=24, color=(242, 220, 165)
            )
            start = max(0, min(selected - visible_rows + 1, len(rows) - visible_rows))
            self.payment_row_rects = []
            side = self._payment_side(
                player_index,
                rows[selected] if 0 <= selected < len(rows) else None,
                panel_x,
                panel_y,
                panel_width,
                panel_height,
            )
            row_width = panel_width - 24
            if side is not None:
                row_width -= PAYMENT_SIDE_WIDTH + PAYMENT_SIDE_GAP
            for visible_index, row_index in enumerate(
                range(start, min(start + visible_rows, len(rows)))
            ):
                row = rows[row_index]
                rect = pygame.Rect(
                    panel_x + 12,
                    panel_y + 48 + visible_index * row_height,
                    row_width,
                    row_height,
                )
                self.payment_row_rects.append((row_index, rect))
                if selected == row_index:
                    pygame.draw.rect(screen, (70, 110, 150), rect, border_radius=4)
                label = row["label"]
                if side is not None:
                    label = self._fit_text(label, rect.w - 16, 17)
                self.renderer.inner.blit_text(label, rect.x + 8, rect.y + 4, size=17)
            if side is not None:
                self._draw_payment_side(side)
            hint_y = panel_y + panel_height - 52
            if page_error:
                self.renderer.inner.blit_text(
                    page_error,
                    panel_x + 18,
                    hint_y - 20,
                    size=16,
                    color=(255, 140, 130),
                )
            self.renderer.inner.blit_text(
                hint, panel_x + 18, hint_y, size=15, color=(210, 210, 215)
            )
            pygame.display.flip()

        while True:
            if stage == "sources":
                rows = []
                for row in source_rows:
                    key = (row["kind"], row["index"])
                    if row["kind"] == "special":
                        checked = special_discard == row["index"]
                        label = f"[{'x' if checked else ' '}] {row['label']}"
                    elif row["kind"] == "sacrifice":
                        checked = sacrifice_backup == row["index"]
                        label = f"[{'x' if checked else ' '}] {row['label']}"
                    elif row["kind"] == "cost_discard":
                        checked = cost_discard == row["index"]
                        label = f"[{'x' if checked else ' '}] {row['label']}"
                    elif row["kind"] == "sacrifice_forward":
                        checked = sacrifice_forward == row["index"]
                        label = f"[{'x' if checked else ' '}] {row['label']}"
                    elif row["kind"] == "dull_character":
                        checked = dull_character == row["index"]
                        label = f"[{'x' if checked else ' '}] {row['label']}"
                    else:
                        checked = key in selected_sources
                        label = f"[{'x' if checked else ' '}] {row['label']}"
                        if checked:
                            amount = (
                                1
                                if row["kind"] == "backup"
                                else game.rules.cp_per_discard
                            )
                            label += f" -> {amount} {declarations[key]} CP"
                        else:
                            label += " (Left/Right declares element)"
                    rows.append({**row, "label": label})
                heading = f"Payment sources - need {spec.required_total}{'+X' if spec.x_cost else ''} CP"
                hint = "Up/Down select, Space toggle, Left/Right declare, Enter choose CP, Esc cancel"
            else:
                tokens = make_tokens()
                rows = [
                    {
                        "label": (
                            f"[{'x' if index in selected_tokens else ' '}] Spend "
                            f"{token['element']} CP from {token['source']}"
                        ),
                        **{
                            key: token["source_row"][key]
                            for key in ("card", "zone", "permanent")
                            if key in token["source_row"]
                        },
                    }
                    for index, token in enumerate(tokens)
                ]
                required_elements = (
                    f"; must include {', '.join(spec.required_elements)}"
                    if spec.required_elements
                    else ""
                )
                heading = (
                    f"Spend {'at least' if spec.x_cost else 'exactly'} "
                    f"{spec.required_total} CP"
                    f"{required_elements} ({len(selected_tokens)} selected)"
                )
                hint = "Up/Down select, Space toggle CP, Enter confirm, Backspace edit sources, Esc cancel"
            draw_picker(rows, heading, hint, error)
            error = ""
            event = pygame.event.wait()
            if event.type == pygame.QUIT:
                return None
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                clicked = next(
                    (
                        row_index
                        for row_index, rect in self.payment_row_rects
                        if rect.collidepoint(event.pos)
                    ),
                    None,
                )
                if clicked is not None:
                    selected = clicked
                    event = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE)
            if event.type != pygame.KEYDOWN:
                continue
            if event.key in (pygame.K_ESCAPE, pygame.K_q):
                return None
            rows_count = len(source_rows) if stage == "sources" else len(make_tokens())
            if event.key in (pygame.K_DOWN, pygame.K_s):
                selected = (selected + 1) % max(1, rows_count)
            elif event.key in (pygame.K_UP, pygame.K_w):
                selected = (selected - 1) % max(1, rows_count)
            elif stage == "sources" and event.key in (pygame.K_LEFT, pygame.K_RIGHT):
                if rows_count:
                    row = source_rows[selected]
                    if (
                        row["kind"] not in {"special", "cost_discard"}
                        and row["elements"]
                    ):
                        key = (row["kind"], row["index"])
                        elements = row["elements"]
                        offset = elements.index(declarations[key])
                        delta = -1 if event.key == pygame.K_LEFT else 1
                        declarations[key] = elements[(offset + delta) % len(elements)]
            elif event.key == pygame.K_SPACE and rows_count:
                if stage == "sources":
                    row = source_rows[selected]
                    key = (row["kind"], row["index"])
                    if row["kind"] == "special":
                        special_discard = (
                            None if special_discard == row["index"] else row["index"]
                        )
                        if special_discard is not None:
                            selected_sources.discard(("discard", special_discard))
                    elif row["kind"] == "cost_discard":
                        cost_discard = (
                            None if cost_discard == row["index"] else row["index"]
                        )
                        if cost_discard is not None:
                            selected_sources.discard(("discard", cost_discard))
                    elif row["kind"] == "sacrifice":
                        sacrifice_backup = (
                            None if sacrifice_backup == row["index"] else row["index"]
                        )
                        if sacrifice_backup is not None:
                            selected_sources.discard(("backup", sacrifice_backup))
                    elif row["kind"] == "sacrifice_forward":
                        sacrifice_forward = (
                            None if sacrifice_forward == row["index"] else row["index"]
                        )
                    elif row["kind"] == "dull_character":
                        dull_character = (
                            None if dull_character == row["index"] else row["index"]
                        )
                        if dull_character is not None and dull_character[0] == (
                            "backups"
                        ):
                            selected_sources.discard(("backup", dull_character[1]))
                    elif key in selected_sources:
                        selected_sources.remove(key)
                    else:
                        if row["kind"] == "discard" and special_discard == row["index"]:
                            special_discard = None
                        if row["kind"] == "discard" and cost_discard == row["index"]:
                            cost_discard = None
                        if row["kind"] == "backup" and dull_character == (
                            "backups",
                            row["index"],
                        ):
                            dull_character = None
                        selected_sources.add(key)
                else:
                    if selected in selected_tokens:
                        selected_tokens.remove(selected)
                    else:
                        selected_tokens.add(selected)
            elif event.key in (pygame.K_BACKSPACE, pygame.K_LEFT) and stage == "spent":
                stage = "sources"
                selected = 0
            elif event.key in (pygame.K_RETURN, pygame.K_SPACE) and stage == "sources":
                stage = "spent"
                selected_tokens.clear()
                selected = 0
            elif event.key == pygame.K_RETURN and stage == "spent":
                tokens = make_tokens()
                payment = Payment(
                    backups=tuple(
                        sorted(
                            index
                            for kind, index in selected_sources
                            if kind == "backup"
                        )
                    ),
                    discards=tuple(
                        sorted(
                            index
                            for kind, index in selected_sources
                            if kind == "discard"
                        )
                    ),
                    backup_elements=tuple(
                        declarations[("backup", index)]
                        for index in sorted(
                            index
                            for kind, index in selected_sources
                            if kind == "backup"
                        )
                    ),
                    discard_elements=tuple(
                        declarations[("discard", index)]
                        for index in sorted(
                            index
                            for kind, index in selected_sources
                            if kind == "discard"
                        )
                    ),
                    spent_cp=tuple(
                        tokens[index]["element"] for index in sorted(selected_tokens)
                    ),
                    special_discard=special_discard,
                    sacrifice_backup=sacrifice_backup,
                    cost_discard=cost_discard,
                    sacrifice_forward=sacrifice_forward,
                    dull_character=dull_character,
                )
                if game.can_pay_action(action, payment, player_index=player_index):
                    return payment
                error = "Payment invalid: select exact required CP and cover required elements."

    def _choose(self, actions: Sequence[Action]) -> Action | None:
        if self.choice_agent is not None:
            action = self.choice_agent.choose(self.game, actions)
            if (
                isinstance(action, (PlayCard, ActivateAbility))
                and action.payment is None
            ):
                callback = getattr(self.choice_agent, "choose_payment", None)
                if callback is None:
                    raise TypeError("Choice agents must implement choose_payment")
                return callback(self.game, action)
            return action

        if actions and all(isinstance(a, DiscardToHandLimit) for a in actions):
            return self._choose_hand_discards(actions)
        pygame = self.renderer.pygame
        # Show and navigate legal actions grouped by type; nothing is dropped.
        actions = ordered_actions(self.game, actions)
        self.selected %= len(actions)
        while True:
            self._draw(actions)
            event = pygame.event.wait()
            quit_game, choice = self._process_event(event, actions)
            if quit_game:
                return None
            if choice is not None:
                if isinstance(choice, (PlayCard, ActivateAbility)):
                    payment = self._payment_picker(choice)
                    if payment is None:
                        continue
                    return replace(choice, payment=payment)
                return choice

    def _draw_hand_discard_panel(
        self, hand: Sequence, marked: Sequence[int], selected: int, count: int
    ) -> list:
        pygame = self.renderer.pygame
        screen = self.renderer.inner.screen
        width, height = screen.get_size()
        panel_width = min(860, width - 80)
        panel_height = min(height - 80, (len(hand) + 1) * ROW_HEIGHT + 100)
        x = (width - panel_width) // 2
        y = (height - panel_height) // 2
        panel = pygame.Surface((panel_width, panel_height), pygame.SRCALPHA)
        panel.fill((0, 0, 0, 220))
        screen.blit(panel, (x, y))
        blit = self.renderer.inner.blit_text
        blit("End Phase - hand limit", x + 16, y + 10, size=22)
        blit(
            f"Mark exactly {count} card(s) to discard to the Break Zone "
            f"({len(marked)} marked); Enter/click toggles, D confirms.",
            x + 16,
            y + 38,
            size=15,
            color=(220, 220, 215),
        )
        rows: list = []
        row_start = y + 64
        for index, card in enumerate(hand):
            row = pygame.Rect(
                x + 10, row_start + index * ROW_HEIGHT, panel_width - 20, ROW_HEIGHT
            )
            rows.append(row)
            if index == selected:
                pygame.draw.rect(screen, (70, 110, 150), row, border_radius=4)
            mark = "[x] " if index in marked else "[ ] "
            blit(
                f"{mark}{card.code} {card.name} - {card.card_type} - cost {card.cost}"[
                    :110
                ],
                row.x + 8,
                row.y + 5,
                size=17,
            )
        row = pygame.Rect(
            x + 10, row_start + len(hand) * ROW_HEIGHT, panel_width - 20, ROW_HEIGHT
        )
        rows.append(row)
        if selected == len(hand):
            pygame.draw.rect(screen, (70, 110, 150), row, border_radius=4)
        blit(f"Confirm discard ({len(marked)}/{count})", row.x + 8, row.y + 5, size=17)
        return rows

    def _choose_hand_discards(
        self, actions: Sequence[DiscardToHandLimit]
    ) -> DiscardToHandLimit | None:
        """Mark cards to discard, adjust freely, and confirm exactly the excess.

        Confirming is only possible with exactly the required count marked, so
        only an offered legal action can be returned. Escape/quit returns None.
        """
        pygame = self.renderer.pygame
        hand = self.game.state.players[self.game.state.turn_player].hand
        count = len(actions[0].hand_indices)
        legal = {action.hand_indices: action for action in actions}
        marked: list[int] = []
        selected = 0
        confirm_index = len(hand)

        def activate(index: int) -> DiscardToHandLimit | None:
            if index == confirm_index:
                return legal.get(tuple(sorted(marked)))
            if index in marked:
                marked.remove(index)
            elif len(marked) < count:
                marked.append(index)
            return None

        while True:
            self._draw()
            rows = self._draw_hand_discard_panel(hand, marked, selected, count)
            pygame.display.flip()
            event = pygame.event.wait()
            result = None
            if event.type == pygame.QUIT:
                return None
            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    return None
                if event.key in (pygame.K_DOWN, pygame.K_s):
                    selected = (selected + 1) % (confirm_index + 1)
                elif event.key in (pygame.K_UP, pygame.K_w):
                    selected = (selected - 1) % (confirm_index + 1)
                elif event.key == pygame.K_d:
                    result = activate(confirm_index)
                elif event.key in (pygame.K_RETURN, pygame.K_SPACE):
                    result = activate(selected)
            if event.type == pygame.MOUSEMOTION:
                for index, rect in enumerate(rows):
                    if rect.collidepoint(event.pos):
                        selected = index
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                for index, rect in enumerate(rows):
                    if rect.collidepoint(event.pos):
                        result = activate(index)
            if result is not None:
                return result

    def _wait(self, milliseconds: int) -> bool:
        """Keep the window responsive for a short delay; False on quit."""
        elapsed = 0
        while elapsed < milliseconds:
            elapsed += self.renderer.clock.tick(self.fps)
            previous = self.hover_pos
            if not self.renderer.handle_events():
                return False
            if (self.hover_pos != previous and self._update_hover(self.hover_pos)) or (
                self.fx is not None and self.fx.active()
            ):
                self._draw()
        return True

    # ------------------------------------------------------------------
    # Mulligan (CR 8.2.1.4)
    # ------------------------------------------------------------------
    def start_with_mulligan(self) -> None:
        """Offer a Keep / Mulligan dialogue before the first turn.

        Requires the game to have been constructed with ``auto_start=False``.
        The first-turn player decides first, followed by the other player.
        Each decision replaces the whole opening hand at most once.
        """
        game = self.game
        if game._started:
            raise RuntimeError("Game already started; cannot offer mulligan")

        first = game.state.turn_player
        for player_index in (first, 1 - first):
            player = game.state.players[player_index]
            is_human = player_index == self.human_player
            if is_human:
                self._draw_mulligan_dialogue(
                    player, f"Your opening hand ({player.name})"
                )
            if self._choose_mulligan(player_index):
                game.mulligan(player_index)
                if is_human:
                    self._draw_mulligan_dialogue(
                        player, f"New hand after mulligan ({player.name})", final=True
                    )

        game.start()

    def _draw_mulligan_dialogue(self, player, title: str, final: bool = False) -> None:
        pygame = self.renderer.pygame
        screen = self.renderer.inner.screen
        width, height = screen.get_size()

        # redraw board then overlay panel
        self._mulligan_dialogue_args = (player, title, final)
        self.renderer.inner.render_game(
            self.game.state,
            self.game.power_of,
            applied_effects=self.game.applied_effects,
        )
        panel_w = min(860, width - 80)
        panel_h = 200 + max(1, len(player.hand)) * 22
        x = (width - panel_w) // 2
        y = (height - panel_h) // 2
        self.overlay_rects = [pygame.Rect(x, y, panel_w, panel_h)]

        panel = pygame.Surface((panel_w, panel_h), pygame.SRCALPHA)
        panel.fill((0, 0, 0, 0))
        pygame.draw.rect(panel, (13, 25, 34, 238), panel.get_rect(), border_radius=12)
        pygame.draw.rect(
            panel, (214, 177, 92, 255), panel.get_rect(), 2, border_radius=12
        )
        screen.blit(panel, (x, y))

        self.renderer.inner.blit_text(
            title, x + 20, y + 14, size=26, color=(230, 190, 80)
        )
        for i, card in enumerate(player.hand):
            self.renderer.inner.blit_text(
                f"{card.code} {card.name} - {card.card_type} {card.element} "
                f"cost {card.cost} power {card.power}",
                x + 20,
                y + 48 + i * 22,
                size=18,
            )
        hint = "Keep this hand?" if not final else "Mulligan complete."
        self.renderer.inner.blit_text(hint, x + 20, y + panel_h - 46, size=20)
        if not final:
            self.renderer.inner.blit_text(
                "Left-click / ENTER: Keep      Right-click / M: Mulligan",
                x + 20,
                y + panel_h - 24,
                size=16,
                color=(200, 200, 200),
            )
        self._draw_hover_preview()
        pygame.display.flip()

    def _draw_ex_burst_dialogue(
        self, card, player_index: int, selected: int = 0
    ) -> list:
        pygame = self.renderer.pygame
        screen = self.renderer.inner.screen
        width, height = screen.get_size()

        panel_w = min(860, width - 80)
        panel_h = min(height - 80, 480)
        x = (width - panel_w) // 2
        y = (height - panel_h) // 2

        panel = pygame.Surface((panel_w, panel_h), pygame.SRCALPHA)
        panel.fill((13, 25, 34, 238))
        pygame.draw.rect(
            panel, (214, 177, 92, 255), panel.get_rect(), 2, border_radius=12
        )
        screen.blit(panel, (x, y))

        if self.fx is not None and self._ex_burst_t0 is not None:
            # Slam the stamp in once, then hold it beside the title.
            elapsed = pygame.time.get_ticks() - self._ex_burst_t0
            self.fx.draw_burst_stamp(
                self.renderer.inner,
                (x + panel_w - 120, y + 78),
                min(0.5, elapsed / 1500),
                scale=0.42,
            )

        player_name = self.game.state.players[player_index].name
        self.renderer.inner.render_fftcg_markup(
            "《EX-BURST》EX Burst",
            x + 20,
            y + 14,
            max_width=panel_w - 40,
            size=24,
            color=(230, 190, 80),
        )
        self.renderer.inner.blit_text(
            f"{player_name} - choose whether to trigger EX Burst",
            x + 20,
            y + 44,
            size=17,
            color=(230, 190, 80),
        )

        elements = "/".join(card.elements or ()) or card.element or "no element"
        self.renderer.inner.blit_text(
            f"{card.code} {card.name} - {card.card_type} {elements} "
            f"cost {card.cost} power {card.power}",
            x + 20,
            y + 68,
            size=17,
        )
        printed = (card.text or "").strip() or "Printed EX Burst effect"
        printed_y = y + 94
        self.renderer.inner.render_fftcg_markup(
            printed,
            x + 20,
            printed_y,
            max_width=panel_w - 40,
            size=15,
            color=(210, 210, 215),
        )

        row_h = 28
        option_y = y + panel_h - 34 - len(EX_BURST_OPTIONS) * (row_h + 20)
        rows = []
        for index, (group, label) in enumerate(EX_BURST_OPTIONS):
            # Same grouped layout as the action panel: "EX Burst" / "Pass".
            self.renderer.inner.blit_text(
                group, x + 20, option_y + 2, size=15, color=(230, 190, 80)
            )
            option_y += 20
            row = pygame.Rect(x + 26, option_y, panel_w - 46, row_h - 3)
            rows.append(row)
            if index == selected:
                pygame.draw.rect(screen, (70, 110, 150), row, border_radius=4)
            self.renderer.inner.blit_text(label, row.x + 8, row.y + 4, size=17)
            option_y += row_h

        self.renderer.inner.blit_text(
            "Arrows + ENTER / click: Trigger or Choose not to trigger; Escape: don't trigger",
            x + 20,
            y + panel_h - 22,
            size=14,
            color=(200, 200, 200),
        )
        return rows

    def _choose_ex_burst(self, card, player_index: int) -> bool:
        """Return whether the controller triggers this revealed card's EX Burst."""
        pygame = self.renderer.pygame
        selected = 0
        option_count = 2
        self._ex_burst_t0 = pygame.time.get_ticks()
        if self.fx is not None:
            self.fx.keep_active(700)

        while True:
            self._draw()
            rows = self._draw_ex_burst_dialogue(card, player_index, selected)
            pygame.display.flip()
            event = pygame.event.wait()
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    return False
                if event.key in (pygame.K_DOWN, pygame.K_s):
                    selected = (selected + 1) % option_count
                elif event.key in (pygame.K_UP, pygame.K_w):
                    selected = (selected - 1) % option_count
                elif event.key in (pygame.K_RETURN, pygame.K_SPACE):
                    return selected == 0
            if event.type == pygame.MOUSEMOTION:
                for index, row in enumerate(rows):
                    if row.collidepoint(event.pos):
                        selected = index
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                for index, row in enumerate(rows):
                    if row.collidepoint(event.pos):
                        return index == 0

    def _choose_mulligan(self, player_index: int | None = None) -> bool:
        """Return whether the specified seat replaces its opening hand."""
        player_index = self.human_player if player_index is None else player_index
        agent = self.choice_agent if player_index == self.human_player else self.ai
        if agent is not None and hasattr(agent, "choose_mulligan"):
            import inspect

            callback = agent.choose_mulligan
            args = (self.game, player_index)
            if len(inspect.signature(callback).parameters) < 2:
                args = (self.game,)
            try:
                if agent is self.ai:
                    return bool(self._think(callback, *args))
            except WindowClosed:
                return False  # keep; ``play`` then returns at once
            return bool(callback(*args))
        if player_index != self.human_player:
            return False

        pygame = self.renderer.pygame
        while True:
            event = pygame.event.wait()
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_RETURN, pygame.K_SPACE, pygame.K_k):
                    return False  # keep
                if event.key in (pygame.K_m, pygame.K_ESCAPE):
                    return True  # mulligan
            if event.type in (
                pygame.MOUSEMOTION,
                getattr(pygame, "WINDOWLEAVE", None),
            ):
                pos = event.pos if event.type == pygame.MOUSEMOTION else None
                if self._update_hover(pos) and self._mulligan_dialogue_args:
                    self._draw_mulligan_dialogue(*self._mulligan_dialogue_args)
            if event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:
                    return False  # left click: keep
                if event.button == 3:
                    return True  # right click: mulligan

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    def play(self) -> int | None:
        """Play until the game ends or the window closes."""
        game = self.game
        steps = 0
        try:
            while not game.over and steps < self.max_steps:
                if self._closed:
                    return None
                actions = game.legal_actions()
                if not actions:
                    break

                if not self.renderer.handle_events():
                    return None

                decision_player = game.decision_player
                if decision_player == self.human_player:
                    choice = self._choose(actions)
                else:
                    self._draw()
                    if not self._wait(self.ai_delay_ms):
                        return None
                    choice = self._think(self.ai.choose, game, actions)

                if choice is None:
                    return None

                game.apply(choice, player_index=decision_player)
                steps += 1

            self._draw()
            self._wait(self.end_delay_ms)
            return game.state.winner
        except WindowClosed:
            return None
        except HumanChoiceError as err:
            self._show_error(str(err))
            raise
        finally:
            self.renderer.close()
