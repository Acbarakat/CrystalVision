"""Interactive pygame play loop for the basic FFTCG engine.

The board is drawn by :class:`~crystalvision.simulation.engine.render.PygameRenderer`;
this module adds an action panel the human can drive with the keyboard or the
mouse. When it is the opponent's turn a random agent answers after a short
delay.
"""

from __future__ import annotations

from typing import Sequence

from .abilities import ActivateAbility
from .actions import Action, Attack, Block, EndTurn, Pass, PlayCard
from .agents import RandomAgent
from .render import PygameRenderer
from .rules import Game

ROW_HEIGHT = 28
PANEL_WIDTH = 900
PANEL_MARGIN = 40


def action_label(game: Game, action: Action) -> str:
    """Short human-readable label for an action."""
    player = game.active_player()
    match action:
        case PlayCard():
            card = player.hand[action.hand_index]
            paid = []
            if action.payment.backups:
                paid.append(f"dull {len(action.payment.backups)} backup(s)")
            if action.payment.discards:
                paid.append(f"discard {len(action.payment.discards)}")
            suffix = f" ({', '.join(paid)})" if paid else ""
            return f"Play {card.code} {card.name}{suffix}"
        case Attack():
            card = player.forwards[action.forward_index].card
            return f"Attack with {card.code} {card.name}"
        case Block():
            card = game.opponent().forwards[action.forward_index].card
            return f"Block with {card.code} {card.name}"
        case Pass():
            return "Pass"
        case EndTurn():
            return "End turn"
        case ActivateAbility():
            try:
                source = game.resolve_permanent(action.source)
                label = f"Activate {source.card.code} {source.card.name}"
                if action.target is not None:
                    target = game.resolve_permanent(action.target)
                    label += f" -> {target.card.code}"
                return label
            except (ValueError, AttributeError, IndexError):
                return f"Activate {action.ability_id}"
    return repr(action)


class PygameUI:
    """Play a game in a pygame window, one human seat and one random agent."""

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
    ) -> None:
        self.game = game
        self.human_player = human_player
        self.fps = fps
        self.ai_delay_ms = ai_delay_ms
        self.max_steps = max_steps
        self.end_delay_ms = end_delay_ms
        # When set, human decisions come from this agent instead of input
        # (used by the headless tests and demos).
        self.choice_agent = choice_agent
        self.ai = RandomAgent()
        self.renderer = PygameRenderer(
            game, render_mode="human", screen_height=screen_height
        )
        self.selected = 0
        self.row_rects: list = []

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------
    def _draw(self, actions: Sequence[Action] | None = None) -> None:
        self.renderer.inner.render_game(self.game.state)
        self._draw_log()
        if actions is not None:
            self._draw_action_panel(actions)

        if self.game.over:
            self._draw_game_over()

        self.renderer.pygame.display.flip()

    def _draw_action_panel(self, actions: Sequence[Action]) -> None:
        pygame = self.renderer.pygame
        screen = self.renderer.inner.screen
        width, height = screen.get_size()

        panel_width = min(PANEL_WIDTH, width - 2 * PANEL_MARGIN)
        panel_height = min(height - 2 * PANEL_MARGIN, len(actions) * ROW_HEIGHT + 130)
        x = (width - panel_width) // 2
        y = (height - panel_height) // 2

        panel = pygame.Surface((panel_width, panel_height), pygame.SRCALPHA)
        panel.fill((0, 0, 0, 215))
        screen.blit(panel, (x, y))

        title = "Your turn - arrows + Enter, or click an action"
        self.renderer.inner.blit_text(title, x + 16, y + 10, size=22)

        self.row_rects = []
        for index, action in enumerate(actions):
            row = pygame.Rect(
                x + 10, y + 44 + index * ROW_HEIGHT, panel_width - 20, ROW_HEIGHT
            )
            self.row_rects.append(row)
            if index == self.selected:
                pygame.draw.rect(screen, (70, 110, 150), row, border_radius=4)
            label = action_label(self.game, action)
            self.renderer.inner.blit_text(label, row.x + 8, row.y + 5, size=18)

        detail = self._selected_detail(actions)
        if detail:
            header, text = detail
            detail_y = y + 44 + len(actions) * ROW_HEIGHT + 10
            self.renderer.inner.blit_text(
                header, x + 16, detail_y, size=18, color=(230, 190, 80)
            )
            self.renderer.inner.blit_text(
                text[:110], x + 16, detail_y + 22, size=16, color=(210, 210, 215)
            )

    def _card_for_action(self, action: Action):
        player = self.game.active_player()
        match action:
            case PlayCard():
                return player.hand[action.hand_index]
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
        if not 0 <= self.selected < len(actions):
            return None
        card = self._card_for_action(actions[self.selected])
        if card is None:
            return None
        element = card.element or "Colorless"
        header = (
            f"{card.code} {card.name} - {card.card_type} {element} "
            f"cost {card.cost} power {card.power}"
        )
        return header, card.text or "(no effect text)"

    def _draw_log(self) -> None:
        """Show the most recent game events near the center line."""
        entries = self.game.state.log[-6:]
        if not entries:
            return
        y = self.renderer.inner.screen.get_height() // 2 + 24
        for entry in entries:
            self.renderer.inner.blit_text(
                entry[:150], 16, y, size=16, color=(220, 220, 220)
            )
            y += 18

    def _draw_game_over(self) -> None:
        pygame = self.renderer.pygame
        screen = self.renderer.inner.screen
        width, height = screen.get_size()

        panel = pygame.Surface((520, 120), pygame.SRCALPHA)
        panel.fill((0, 0, 0, 225))
        x, y = (width - 520) // 2, (height - 120) // 2
        screen.blit(panel, (x, y))

        if self.game.state.draw:
            result = "Draw"
        else:
            result = f"{self.game.state.players[self.game.state.winner].name} wins"
        self.renderer.inner.blit_text(result, x + 24, y + 20, size=34)
        self.renderer.inner.blit_text("Q / Esc to quit", x + 24, y + 70, size=20)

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
            elif event.key in (pygame.K_UP, pygame.K_w):
                self.selected = (self.selected - 1) % len(actions)
            elif event.key in (pygame.K_RETURN, pygame.K_SPACE):
                return False, actions[self.selected]
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for index, rect in enumerate(self.row_rects):
                if rect.collidepoint(event.pos):
                    self.selected = index
                    return False, actions[index]
        if event.type == pygame.MOUSEMOTION:
            for index, rect in enumerate(self.row_rects):
                if rect.collidepoint(event.pos):
                    self.selected = index
        return False, None

    def _choose(self, actions: Sequence[Action]) -> Action | None:
        if self.choice_agent is not None:
            return self.choice_agent.choose(self.game, actions)

        pygame = self.renderer.pygame
        self.selected %= len(actions)
        while True:
            self._draw(actions)
            event = pygame.event.wait()
            quit_game, choice = self._process_event(event, actions)
            if quit_game:
                return None
            if choice is not None:
                return choice

    def _wait(self, milliseconds: int) -> bool:
        """Keep the window responsive for a short delay; False on quit."""
        elapsed = 0
        while elapsed < milliseconds:
            elapsed += self.renderer.clock.tick(self.fps)
            if not self.renderer.handle_events():
                return False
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
        self.renderer.inner.render_game(self.game.state)
        panel_w = min(860, width - 80)
        panel_h = 200 + max(1, len(player.hand)) * 22
        x = (width - panel_w) // 2
        y = (height - panel_h) // 2

        panel = pygame.Surface((panel_w, panel_h), pygame.SRCALPHA)
        panel.fill((0, 0, 0, 0))
        pygame.draw.rect(panel, (13, 25, 34, 238), panel.get_rect(), border_radius=12)
        pygame.draw.rect(panel, (214, 177, 92, 255), panel.get_rect(), 2, border_radius=12)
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
        pygame.display.flip()

    def _choose_mulligan(self, player_index: int | None = None) -> bool:
        """Return whether the specified seat replaces its opening hand."""
        player_index = self.human_player if player_index is None else player_index
        agent = self.choice_agent if player_index == self.human_player else self.ai
        if agent is not None and hasattr(agent, "choose_mulligan"):
            import inspect

            callback = agent.choose_mulligan
            if len(inspect.signature(callback).parameters) >= 2:
                return bool(callback(self.game, player_index))
            return bool(callback(self.game))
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
                actions = game.legal_actions()
                if not actions:
                    break

                if not self.renderer.handle_events():
                    return None

                if game.state.turn_player == self.human_player:
                    choice = self._choose(actions)
                else:
                    self._draw()
                    if not self._wait(self.ai_delay_ms):
                        return None
                    choice = self.ai.choose(game, actions)

                if choice is None:
                    return None

                game.apply(choice)
                steps += 1

            self._draw()
            self._wait(self.end_delay_ms)
            return game.state.winner
        finally:
            self.renderer.close()
