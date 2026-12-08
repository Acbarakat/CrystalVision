"""Interactive pygame play loop for the basic FFTCG engine.

The board is drawn by :class:`~crystalvision.simulation.engine.render.PygameRenderer`;
this module adds an action panel the human can drive with the keyboard or the
mouse. When it is the opponent's turn a random agent answers after a short
delay.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Sequence

from .abilities import ActivateAbility, PermanentRef
from .actions import (
    Action,
    Attack,
    Block,
    EndTurn,
    PartyAttack,
    Pass,
    Payment,
    PlayCard,
)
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
            if action.payment is not None and action.payment.backups:
                paid.append(f"dull {len(action.payment.backups)} backup(s)")
            if action.payment is not None and action.payment.discards:
                paid.append(f"discard {len(action.payment.discards)}")
            suffix = f" ({', '.join(paid)})" if paid else ""
            return f"Play {card.code} {card.name}{suffix}"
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
                return self._choose_permanent(refs, source)
            return original_target_selector(game, controller, source, refs)

        game.ability_resolver.target_selector = select_target

        original_search_choice_selector = game.search_choice_selector

        def select_search_card(
            game, controller, source, choices, requirement, required
        ):
            if controller == self.human_player and self.choice_agent is None:
                return self._choose_card(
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

        original_ex_burst_selector = game.ex_burst_selector

        def select_ex_burst(game, player_index, card):
            if player_index == self.human_player and self.choice_agent is None:
                return self._choose_ex_burst(card, player_index)
            return original_ex_burst_selector(game, player_index, card)

        game.ex_burst_selector = select_ex_burst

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
        panel_height = min(height - 2 * PANEL_MARGIN, len(actions) * ROW_HEIGHT + 230)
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
            card = self._card_for_action(actions[self.selected])
            badges: list[str] = []
            if getattr(card, "ex_burst", False):
                badges.append("《EX-BURST》EX Burst")
            if getattr(card, "limit_break", False):
                badges.append("《LB》Limit Break")
            header_markup = header + ("[[br]]" + " ".join(badges) if badges else "")
            header_height = (
                self.renderer.inner.render_fftcg_markup(
                    header_markup,
                    x + 16,
                    detail_y,
                    max_width=panel_width - 32,
                    size=18,
                    color=(230, 190, 80),
                )
                or 22
            )
            self.renderer.inner.render_fftcg_markup(
                text,
                x + 16,
                detail_y + max(22, header_height + 4),
                max_width=panel_width - 32,
                size=16,
                color=(210, 210, 215),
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

    def _draw_card_choice_panel(
        self,
        choices: Sequence,
        selected: int,
        source,
        requirement: str,
        allow_fail: bool,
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
            f"{source_code} {source_name} - search", x + 16, y + 10, size=22
        )
        self.renderer.inner.blit_text(
            f"Choose matching card for {requirement}; only proper cards are listed.",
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
            self.renderer.inner.blit_text(
                "Choose not to find", row.x + 8, row.y + 5, size=17
            )
        return rows

    def _choose_card(
        self, choices: Sequence, source, requirement: str, allow_fail: bool = True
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
                choices, selected, source, requirement, allow_fail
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

    def _draw_permanent_choice_panel(
        self, references: Sequence[PermanentRef], selected: int, source
    ) -> list:
        pygame = self.renderer.pygame
        screen = self.renderer.inner.screen
        width, height = screen.get_size()
        panel_width = min(860, width - 80)
        panel_height = min(height - 80, len(references) * ROW_HEIGHT + 150)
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
            "Only legal targets are listed; choosing itself is excluded.",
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
            label = (
                f"P{reference.player + 1} {reference.zone} - {card.code} {card.name} "
                f"- {card.card_type} - {state}"
            )
            if permanent.card.is_forward:
                label += f" - power {self.game.power_of(permanent)}"
            self.renderer.inner.blit_text(label[:110], row.x + 8, row.y + 5, size=17)
        return rows

    def _choose_permanent(
        self, references: Sequence[PermanentRef], source
    ) -> PermanentRef | None:
        """Ask the controlling human which legal target an effect uses."""
        if not references:
            return None
        pygame = self.renderer.pygame
        references = tuple(references)
        selected = 0
        while True:
            self._draw()
            rows = self._draw_permanent_choice_panel(references, selected, source)
            pygame.display.flip()
            event = pygame.event.wait()
            if event.type == pygame.QUIT:
                return references[0]
            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    return references[0]
                if event.key in (pygame.K_DOWN, pygame.K_s):
                    selected = (selected + 1) % len(references)
                elif event.key in (pygame.K_UP, pygame.K_w):
                    selected = (selected - 1) % len(references)
                elif event.key in (pygame.K_RETURN, pygame.K_SPACE):
                    return references[selected]
            if event.type == pygame.MOUSEMOTION:
                for index, rect in enumerate(rows):
                    if rect.collidepoint(event.pos):
                        selected = index
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                for index, rect in enumerate(rows):
                    if rect.collidepoint(event.pos):
                        return references[index]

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

    def _payment_picker(self, action: PlayCard | ActivateAbility) -> Payment | None:
        """Let the human declare CP sources and then select the CP to spend."""
        game = self.game
        spec = game.payment_spec_for_action(action)
        if (
            spec.required_total == 0
            and spec.special_discard_name is None
            and spec.special_discard_code is None
            and not spec.sacrifice_backup
        ):
            return Payment()

        if isinstance(action, ActivateAbility):
            player_index = action.source.player
        else:
            player_index = game.state.turn_player
        player = game.state.players[player_index]
        source_rows = []
        for index, backup in enumerate(player.backups):
            if backup.dull or index == spec.excluded_backup:
                continue
            source_rows.append(
                {
                    "kind": "backup",
                    "index": index,
                    "elements": backup.card.elements,
                    "label": f"Backup {index + 1} {backup.card.code}",
                }
            )
        for index, card in enumerate(player.hand):
            if index == spec.excluded_hand or set(card.elements) & {"Light", "Dark"}:
                continue
            source_rows.append(
                {
                    "kind": "discard",
                    "index": index,
                    "elements": card.elements,
                    "label": f"Discard hand {index + 1} {card.code}",
                }
            )
        if spec.special_discard_name is not None:
            for index, card in enumerate(player.hand):
                if (
                    index != spec.excluded_hand
                    and card.name == spec.special_discard_name
                ):
                    source_rows.append(
                        {
                            "kind": "special",
                            "index": index,
                            "elements": (),
                            "label": f"Special cost: discard {card.code} {card.name}",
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
                        }
                    )

        if spec.sacrifice_backup:
            for index, backup in enumerate(player.backups):
                source_rows.append(
                    {
                        "kind": "sacrifice",
                        "index": index,
                        "elements": (),
                        "label": (
                            f"Sacrifice backup {index + 1} "
                            f"{backup.card.code} {backup.card.name}"
                        ),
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
                if kind == "special":
                    continue
                element = declarations[(kind, index)]
                amount = 1 if kind == "backup" else game.rules.cp_per_discard
                tokens.extend(
                    {
                        "element": element,
                        "source": source_rows[
                            next(
                                row_index
                                for row_index, row in enumerate(source_rows)
                                if row["kind"] == kind and row["index"] == index
                            )
                        ]["label"],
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
            for visible_index, row_index in enumerate(
                range(start, min(start + visible_rows, len(rows)))
            ):
                row = rows[row_index]
                rect = pygame.Rect(
                    panel_x + 12,
                    panel_y + 48 + visible_index * row_height,
                    panel_width - 24,
                    row_height,
                )
                self.payment_row_rects.append((row_index, rect))
                if selected == row_index:
                    pygame.draw.rect(screen, (70, 110, 150), rect, border_radius=4)
                self.renderer.inner.blit_text(
                    row["label"], rect.x + 8, rect.y + 4, size=17
                )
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
                heading = f"Payment sources - need {spec.required_total} CP"
                hint = "Up/Down select, Space toggle, Left/Right declare, Enter choose CP, Esc cancel"
            else:
                tokens = make_tokens()
                rows = [
                    {
                        "label": (
                            f"[{'x' if index in selected_tokens else ' '}] Spend "
                            f"{token['element']} CP from {token['source']}"
                        )
                    }
                    for index, token in enumerate(tokens)
                ]
                required_elements = (
                    f"; must include {', '.join(spec.required_elements)}"
                    if spec.required_elements
                    else ""
                )
                heading = (
                    f"Spend exactly {spec.required_total} CP"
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
                    if row["kind"] != "special" and row["elements"]:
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
                    elif row["kind"] == "sacrifice":
                        sacrifice_backup = (
                            None if sacrifice_backup == row["index"] else row["index"]
                        )
                        if sacrifice_backup is not None:
                            selected_sources.discard(("backup", sacrifice_backup))
                    elif key in selected_sources:
                        selected_sources.remove(key)
                    else:
                        if row["kind"] == "discard" and special_discard == row["index"]:
                            special_discard = None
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

        pygame = self.renderer.pygame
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
        pygame.display.flip()

    def _draw_ex_burst_dialogue(
        self, card, player_index: int, selected: int = 0
    ) -> list:
        pygame = self.renderer.pygame
        screen = self.renderer.inner.screen
        width, height = screen.get_size()

        panel_w = min(860, width - 80)
        panel_h = min(height - 80, 430)
        x = (width - panel_w) // 2
        y = (height - panel_h) // 2

        panel = pygame.Surface((panel_w, panel_h), pygame.SRCALPHA)
        panel.fill((13, 25, 34, 238))
        pygame.draw.rect(
            panel, (214, 177, 92, 255), panel.get_rect(), 2, border_radius=12
        )
        screen.blit(panel, (x, y))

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

        option_labels = ("Trigger EX Burst", "Choose not to trigger")
        option_y = y + panel_h - 78
        row_h = 28
        rows = []
        for index, label in enumerate(option_labels):
            row = pygame.Rect(x + 20, option_y + index * row_h, panel_w - 40, row_h - 3)
            rows.append(row)
            if index == selected:
                pygame.draw.rect(screen, (70, 110, 150), row, border_radius=4)
            self.renderer.inner.blit_text(label, row.x + 8, row.y + 4, size=17)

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

                decision_player = game.decision_player
                if decision_player == self.human_player:
                    choice = self._choose(actions)
                else:
                    self._draw()
                    if not self._wait(self.ai_delay_ms):
                        return None
                    choice = self.ai.choose(game, actions)

                if choice is None:
                    return None

                game.apply(choice, player_index=decision_player)
                steps += 1

            self._draw()
            self._wait(self.end_delay_ms)
            return game.state.winner
        finally:
            self.renderer.close()
