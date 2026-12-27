"""Let an :class:`LLMAgent` make the engine's in-resolution choices.

While a card effect resolves, the engine asks the controlling player to
choose through selector hooks on the ``Game``: targets, searched or played
cards, discards, "you may" effects, Elements, EX Burst, which Backup to put
into the Break Zone on overflow, how to divide damage, the order to put your
own auto-abilities on the stack (CR 11.8.7), modes ("select 1 of the
following"), a named Job, and how to pay a "you may pay" cost. By default these
are answered mechanically (first legal option). :func:`attach_choices`
replaces the hooks for the seats an LLM controls: each question becomes a
numbered list of the engine's legal options, the model answers
``{"choice": N}`` and the chosen legal option is returned to the engine,
which stays authoritative. Failures follow the agent's policy (raise
:class:`LLMChoiceError` by default; the engine's own default only with an
opt-in fallback). Seats without an LLM keep their previous hooks.
"""

from __future__ import annotations

from typing import Sequence

from ..engine.abilities import (
    EVENT_NAMES,
    PendingAbility,
    PermanentRef,
    plain_markup,
    sequential_target_selection,
    target_budget,
)
from ..engine.cards import Card
from ..engine.rules import Game
from ..engine.state import Permanent
from .observation import _card_summary, _permanent_summary

TEXT_CHARS = 300
MAX_DIVISIONS = 40


def _card_of(source) -> Card | None:
    if isinstance(source, Permanent):
        return source.card
    return source if isinstance(source, Card) else None


def source_text(source) -> str:
    """``code name: printed text`` of the card whose effect asks, or a label."""
    card = _card_of(source)
    if card is None:
        return "an effect"
    text = plain_markup(card.text)
    if len(text) > TEXT_CHARS:
        text = text[: TEXT_CHARS - 3] + "..."
    return f"{card.code} {card.name}" + (f" - {text}" if text else "")


def permanent_option(game: Game, seat: int, ref: PermanentRef) -> str:
    """A field permanent the engine offers as a target, owner and zone first."""
    permanent = game.resolve_permanent(ref)
    owner = "your" if ref.player == seat else "opponent's"
    return f"{owner} {ref.zone[:-1]}: {_permanent_summary(game, permanent)}"


def trigger_option(item: PendingAbility) -> str:
    """A pending auto-ability offered for placement: its card and trigger."""
    event = EVENT_NAMES.get(type(item.event), "an event").replace("_", " ")
    return f"auto-ability of {source_text(item.source)} (triggered by: {event})"


def divisions(total_units: int, parts: int, limit: int = MAX_DIVISIONS):
    """Ways to split ``total_units`` into ``parts`` positive integers (capped).

    Returns ``(shown, total_count)``; ``shown`` has at most ``limit`` splits.
    """
    from math import comb

    count = comb(total_units - 1, parts - 1) if parts >= 1 else 0
    shown: list[tuple[int, ...]] = []

    def walk(prefix: tuple[int, ...], left: int, slots: int) -> None:
        if len(shown) >= limit:
            return
        if slots == 1:
            shown.append((*prefix, left))
            return
        for first in range(1, left - slots + 2):
            walk((*prefix, first), left - first, slots - 1)

    if parts >= 1:
        walk((), total_units, parts)
    return shown, count


def round_robin(total: int, unit: int, parts: int) -> list[int]:
    """The engine's own default split: one unit at a time, round-robin."""
    amounts = [0] * parts
    for step in range(total // unit):
        amounts[step % parts] += unit
    return amounts


class _Choices:
    """Selector hooks for one game: LLM seats ask the model, others delegate."""

    def __init__(self, game: Game, agents: Sequence) -> None:
        self.game = game
        self.agents = list(agents)
        resolver = game.ability_resolver
        self.prev = dict(
            target=resolver.target_selector,
            multi=resolver.multi_target_selector,
            search=game.search_choice_selector,
            discard=game.discard_selector,
            optional=game.optional_selector,
            element=game.element_selector,
            ex_burst=game.ex_burst_selector,
            overflow=game.backup_overflow_selector,
            division=game.damage_division_selector,
            trigger_order=game.trigger_order_selector,
            mode=game.mode_selector,
            job=game.job_selector,
            payment=game.effect_payment_selector,
        )

    # -- plumbing ---------------------------------------------------------
    def agent(self, seat: int):
        return self.agents[seat] if 0 <= seat < len(self.agents) else None

    def ask(self, seat: int, header: str, options: list[str], source=None):
        """Index of the model's pick among ``options``, or None (opt-in fallback)."""
        agent = self.agent(seat)
        if len(options) == 1:
            agent.stats["choices_forced"] += 1
            return 0
        return agent.ask_choice(self.game, seat, header, options, source_text(source))

    def install(self) -> None:
        game, resolver = self.game, self.game.ability_resolver
        resolver.target_selector = self.target
        resolver.multi_target_selector = self.multi
        game.search_choice_selector = self.search
        game.discard_selector = self.discard
        game.optional_selector = self.optional
        game.element_selector = self.element
        game.ex_burst_selector = self.ex_burst
        game.backup_overflow_selector = self.overflow
        game.damage_division_selector = self.division
        game.trigger_order_selector = self.trigger_order
        game.mode_selector = self.mode
        game.job_selector = self.job
        game.effect_payment_selector = self.payment

    # -- targets ------------------------------------------------------------
    def target(self, game, controller, source, refs):
        if self.agent(controller) is None or not refs:
            return self.prev["target"](game, controller, source, refs)
        declinable = game.ability_resolver.target_declinable
        options = [permanent_option(game, controller, ref) for ref in refs]
        if declinable:
            options.append("No target (stop choosing)")
        elif len(options) == 1:
            self.agent(controller).stats["choices_forced"] += 1
            return refs[0]
        index = self.ask(controller, "Choose a target", options, source)
        if index is None:
            return self.prev["target"](game, controller, source, refs)
        return None if index >= len(refs) else refs[index]

    def multi(self, game, controller, source, refs, min_count, max_count):
        if self.agent(controller) is None:
            chooser = self.prev["multi"] or sequential_target_selection
            return chooser(game, controller, source, refs, min_count, max_count)
        chosen: list[PermanentRef] = []
        remaining = list(refs)
        budget = target_budget()
        limit = "" if budget is None else f", with a total cost of {budget} or less"

        def cost(picked) -> int:
            return sum(game.resolve_permanent(r).card.cost for r in picked)

        def option(ref) -> str:
            text = permanent_option(game, controller, ref)
            return text if budget is None else f"{text} | cost {cost([ref])}"

        while remaining and len(chosen) < max_count:
            need = min_count - len(chosen)
            if need >= len(remaining):  # every remaining target is required
                chosen.extend(remaining)
                break
            options = [option(r) for r in remaining]
            can_stop = need <= 0
            if can_stop:
                options.append("Done choosing targets")
            header = (
                f"Choose target {len(chosen) + 1} "
                f"(choose {min_count} to {max_count} in total{limit}"
                + (f"; already chosen: {len(chosen)}" if chosen else "")
                + (f", total cost {cost(chosen)}" if chosen and limit else "")
                + ")"
            )
            index = self.ask(controller, header, options, source)
            if index is None:  # opt-in fallback: the engine's first-legal default
                for ref in remaining:
                    if len(chosen) < max_count and (
                        budget is None or cost([*chosen, ref]) <= budget
                    ):
                        chosen.append(ref)
                break
            if can_stop and index == len(remaining):
                break
            chosen.append(remaining.pop(index))
            if budget is not None and cost(chosen) > budget:
                self.agent(controller).over_budget(
                    f"{source_text(source).split(' - ')[0]}: the chosen targets have "
                    f"a total cost of {cost(chosen)}, over the limit of {budget}"
                )
                chosen.pop()  # opt-in fallback: keep what fits, and stop
                break
        return tuple(chosen)

    # -- cards ------------------------------------------------------------------
    def search(self, game, controller, source, candidates, requirement, required):
        prev = self.prev["search"]
        if self.agent(controller) is None or not candidates:
            if prev is not None:
                return prev(game, controller, source, candidates, requirement, required)
            return candidates[0] if candidates else None
        # Identical copies are one option (shown with a count); the first copy
        # is the offered object returned to the engine.
        distinct: list[Card] = []
        copies: list[int] = []
        for card in candidates:
            for position, seen in enumerate(distinct):
                if seen == card:
                    copies[position] += 1
                    break
            else:
                distinct.append(card)
                copies.append(1)
        options = [
            _card_summary(card) + (f" x{count} copies" if count > 1 else "")
            for card, count in zip(distinct, copies)
        ]
        if not required:
            options.append("None (do not choose any card)")
        elif len(options) == 1:
            self.agent(controller).stats["choices_forced"] += 1
            return distinct[0]
        index = self.ask(controller, f"Choose a card ({requirement})", options, source)
        if index is None:
            if prev is not None:
                return prev(game, controller, source, candidates, requirement, required)
            return candidates[0]
        return None if index >= len(distinct) else distinct[index]

    def discard(self, game, player_index, hand):
        prev = self.prev["discard"]
        if self.agent(player_index) is None or not hand:
            return prev(game, player_index, hand)
        options = [_card_summary(card) for card in hand]
        if not game.discard_optional:
            index = self.ask(
                player_index, "Choose a card to discard from your hand", options
            )
            return prev(game, player_index, hand) if index is None else index
        # "You may discard": the last option declines.
        index = self.ask(
            player_index,
            "You may discard a card from your hand; choose one, or decline",
            options + ["Do not discard"],
        )
        if index is None:
            return prev(game, player_index, hand)
        return None if index >= len(hand) else index

    # -- yes/no ----------------------------------------------------------------
    def optional(self, game, player_index, source):
        if self.agent(player_index) is None:
            return self.prev["optional"](game, player_index, source)
        index = self.ask(
            player_index,
            'Do you use this optional effect ("you may")?',
            ["Yes, use the effect", "No, skip it"],
            source,
        )
        if index is None:
            return self.prev["optional"](game, player_index, source)
        return index == 0

    def ex_burst(self, game, player_index, card):
        if self.agent(player_index) is None:
            return self.prev["ex_burst"](game, player_index, card)
        index = self.ask(
            player_index,
            "Damage revealed an EX Burst card; do you trigger its EX Burst?",
            ["Yes, trigger EX Burst", "No, do not trigger it"],
            card,
        )
        if index is None:
            return self.prev["ex_burst"](game, player_index, card)
        return index == 0

    def element(self, game, player_index, source, elements):
        prev = self.prev["element"]
        if self.agent(player_index) is None or not elements:
            return prev(game, player_index, source, elements) if prev else elements[0]
        index = self.ask(player_index, "Choose an Element", list(elements), source)
        if index is None:
            return prev(game, player_index, source, elements) if prev else elements[0]
        return elements[index]

    def mode(self, game, controller, source, labels):
        """ "Select 1 of the following actions": index into ``labels``."""
        prev = self.prev["mode"]
        if self.agent(controller) is None or not labels:
            return prev(game, controller, source, labels) if prev else 0
        index = self.ask(
            controller, "Select one of these actions", list(labels), source
        )
        if index is None:
            return prev(game, controller, source, labels) if prev else 0
        return index

    def job(self, game, controller, source, jobs):
        """ "Name 1 Job": one of the Jobs printed in the card database."""
        prev = self.prev["job"]
        if self.agent(controller) is None or not jobs:
            return prev(game, controller, source, jobs) if prev else jobs[0]
        index = self.ask(controller, "Name a Job", list(jobs), source)
        if index is None:
            return prev(game, controller, source, jobs) if prev else jobs[0]
        return jobs[index]

    def payment(self, game, controller, source, payments):
        """How to pay an optional cost the player chose to pay."""
        prev = self.prev["payment"]
        if self.agent(controller) is None or not payments:
            return prev(game, controller, source, payments) if prev else payments[0]
        options = [
            "pay "
            + ", ".join(payment.spent_cp)
            + f" (dull {len(payment.backups)} Backup(s), "
            + f"discard {len(payment.discards)} card(s))"
            for payment in payments
        ]
        index = self.ask(controller, "Choose how to pay the cost", options, source)
        if index is None:
            return prev(game, controller, source, payments) if prev else payments[0]
        return payments[index]

    def overflow(self, game, player_index, choices):
        if self.agent(player_index) is None:
            return self.prev["overflow"](game, player_index, choices)
        options = [_permanent_summary(game, backup) for backup in choices]
        index = self.ask(
            player_index,
            "You control too many Backups: choose one to put into the Break Zone",
            options,
        )
        if index is None:
            return self.prev["overflow"](game, player_index, choices)
        return choices[index]

    def division(self, game, controller, source, targets, total, unit):
        prev = self.prev["division"]

        def default():
            if prev is not None:
                return prev(game, controller, source, targets, total, unit)
            return round_robin(total, unit, len(targets))

        if self.agent(controller) is None:
            return default()
        splits, count = divisions(total // unit, len(targets))
        names = [target.card.name for target in targets]
        options = [
            ", ".join(f"{name} {part * unit}" for name, part in zip(names, split))
            for split in splits
        ]
        header = f"Divide {total} damage among the targets (in steps of {unit})"
        if count > len(splits):
            header += f"; {count} ways exist, the first {len(splits)} are listed"
        index = self.ask(controller, header, options, source)
        if index is None:
            return default()
        return [part * unit for part in splits[index]]

    # -- stack ------------------------------------------------------------------
    def trigger_order(self, game, controller, triggers):
        """Placement order of the seat's own auto-abilities (CR 11.8.7)."""
        prev = self.prev["trigger_order"]
        if self.agent(controller) is None:
            return prev(game, controller, triggers) if prev is not None else None
        remaining = list(range(len(triggers)))
        order: list[int] = []
        while len(remaining) > 1:
            options = [trigger_option(triggers[i]) for i in remaining]
            index = self.ask(
                controller,
                "Put your triggered auto-abilities on the stack: choose the one "
                "to place next (the stack resolves last in, first out, so the "
                "one placed first resolves last)",
                options,
            )
            if index is None:  # opt-in fallback: the rest in trigger order
                break
            order.append(remaining.pop(index))
        return order + remaining


def attach_choices(game: Game, agents: Sequence) -> None:
    """Route the engine's in-resolution choices to the LLM agents.

    ``agents[seat]`` is an :class:`~crystalvision.simulation.llm.LLMAgent`
    (or None to keep that seat's existing hooks). Call it once per game, after
    the ``Game`` exists (and after anything else that sets selectors, such as
    ``PygameUI`` or an env's ``SeededSelectors``); seats without an LLM
    continue to use the hooks that were there.
    """
    if len(agents) != 2:
        raise ValueError("attach_choices needs one entry per seat")
    _Choices(game, agents).install()
