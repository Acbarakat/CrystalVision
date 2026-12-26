"""Heuristic sub-decisions: what an AI seat picks while an effect resolves.

``SeededSelectors(mode="heuristic")`` (``envs/pettingzoo.py``) delegates here.
The defaults (``"deterministic"``: ``targets[0]``, and the controller's own
field comes first in every target list) make an AI aim removal at its own
Forwards whenever both sides are legal (issue #119). The heuristics use the
reviewed per-card polarity table (:mod:`.polarity`):

* **Harmful** effect (damage, break, dull, freeze, bounce, "cannot block",
  ...): the strongest opposing legal target (power, then cost). When only the
  chooser's own permanents are legal, the weakest one.
* **Beneficial** effect (activate, +power, keywords, protection): the
  strongest own legal target.
* **Unknown or mixed** polarity: the engine's own default (the first legal
  target).
* **Multi-target** choices ("up to N"): the same ranking; an "up to" choice
  never adds a target on the wrong side once the right side runs out.
* **EX Burst / "you may"**: yes, except when the card's effect is harmful and
  every legal target is the chooser's own (the player can decline).
* **Effect discards**: the lowest-cost Hand card, not index 0.

Ties are broken with the selector's seeded RNG, so a game is still a pure
function of its seed. :class:`HeuristicPaymentAgent` is the matching payment
chooser (fewest discards, then the lowest discarded cost, then the fewest
Backups dulled, then a seeded tie-break). Nothing here changes a rule: every
choice is among the options the engine offered.
"""

from __future__ import annotations

import random
from typing import TYPE_CHECKING

from .abilities import ActivateAbility, PermanentRef
from .actions import Payment
from .agents import RandomAgent, pay_with
from .draws import pick, shuffle
from .polarity import polarity_entry

if TYPE_CHECKING:
    from .rules import Game

_ZONE_KIND = {"forwards": "forward", "backups": "backup", "monsters": "monster"}


def permanent_value(game: Game, ref: PermanentRef) -> tuple[int, int]:
    """(power, cost) of a field permanent; non-Forwards count as power 0."""
    permanent = game.resolve_permanent(ref)
    card = permanent.card
    power = game.power_of(permanent) if card.card_type == "Forward" else 0
    return (power, card.cost)


def _ranked(
    game: Game, refs, rng: random.Random, strongest: bool
) -> list[PermanentRef]:
    """``refs`` ordered strongest (or weakest) first, ties broken by ``rng``."""
    shuffled = list(refs)
    shuffle(rng, shuffled)
    return sorted(
        shuffled, key=lambda ref: permanent_value(game, ref), reverse=strongest
    )


def _polarity(source) -> str | None:
    entry = polarity_entry(source)
    if entry is None or entry["polarity"] not in ("harmful", "beneficial"):
        return None
    return entry["polarity"]


def pick_target(game, controller: int, source, targets, rng: random.Random):
    """One target among ``targets`` (see the module docstring)."""
    if not targets:
        return None
    polarity = _polarity(source)
    if polarity == "harmful":
        opposing = [ref for ref in targets if ref.player != controller]
        if opposing:
            return _ranked(game, opposing, rng, True)[0]
        return _ranked(game, targets, rng, False)[0]
    if polarity == "beneficial":
        own = [ref for ref in targets if ref.player == controller]
        if own:
            return _ranked(game, own, rng, True)[0]
        return _ranked(game, targets, rng, False)[0]
    return targets[0]


def pick_targets(
    game,
    controller: int,
    source,
    refs,
    min_count: int,
    max_count: int,
    rng: random.Random,
) -> tuple[PermanentRef, ...]:
    """``min_count``..``max_count`` targets among ``refs`` (same ranking)."""
    refs = list(refs)
    count = min(max_count, len(refs))
    polarity = _polarity(source)
    if polarity is None:
        # The engine's default: one pick at a time, first legal target.
        return tuple(refs[:count])
    wanted_side = (
        (lambda ref: ref.player != controller)
        if polarity == "harmful"
        else (lambda ref: ref.player == controller)
    )
    right = [ref for ref in refs if wanted_side(ref)]
    wrong = [ref for ref in refs if not wanted_side(ref)]
    chosen = _ranked(game, right, rng, True)[:count]
    if len(chosen) < min_count:
        # A required choice that only the wrong side can fill: its weakest.
        chosen += _ranked(game, wrong, rng, False)[: min_count - len(chosen)]
    return tuple(chosen)


def _only_own_targets(game, player: int, source) -> bool:
    """True if the source's harmful effect can only hit the chooser's side.

    Approximated from the table's ``kinds``: no opposing permanent of those
    kinds is on the field while the chooser has one.
    """
    entry = polarity_entry(source)
    if entry is None or entry["polarity"] != "harmful":
        return False
    kinds = set(entry["kinds"])

    def has(index: int) -> bool:
        owner = game.state.players[index]
        return any(
            "character" in kinds or _ZONE_KIND[zone] in kinds
            for zone in _ZONE_KIND
            if getattr(owner, zone)
        )

    return not has(1 - player) and has(player)


def use_ex_burst(game, player: int, card) -> bool:
    """Use an EX Burst unless its harmful effect could only hit own cards."""
    return not _only_own_targets(game, player, card)


def accept_optional(game, player: int, source) -> bool:
    """Accept a "you may" effect unless it could only hurt the chooser."""
    return not _only_own_targets(game, player, source)


def pick_discard(game, player: int, hand, rng: random.Random) -> int | None:
    """Index of the lowest-cost Hand card (``rng`` breaks ties)."""
    if not hand:
        return None
    lowest = min(card.cost for card in hand)
    return rng.choice([i for i, card in enumerate(hand) if card.cost == lowest])


def payment_score(payment, hand) -> tuple[int, int, int]:
    """Lower is better: (cards discarded, their total cost, Backups dulled)."""
    discarded = list(payment.discards)
    for extra in (payment.cost_discard, payment.special_discard):
        if extra is not None:
            discarded.append(extra)
    return (
        len(discarded),
        sum(hand[index].cost for index in discarded),
        len(payment.backups),
    )


def _row_score(row: tuple, costs: list) -> tuple[int, int, int]:
    """:func:`payment_score` of a payment row; ``costs`` of the hand cards."""
    discarded = row[1]
    if len(row) > 5:  # maybe also a cost discard and a Special's discard
        payment = Payment(*row)
        extras = (payment.cost_discard, payment.special_discard)
        discarded = [*discarded, *(index for index in extras if index is not None)]
    cost = 0
    for index in discarded:
        cost += costs[index]
    return len(discarded), cost, len(row[0])


class HeuristicPaymentAgent(RandomAgent):
    """A :class:`RandomAgent` that pays cheaply instead of at random.

    Among the engine's legal payments it takes the best :func:`payment_score`
    (a Backup-only payment always beats one that discards for CP) and breaks
    ties with its own seeded RNG. Action choice is inherited, so it can sit in
    a CLI seat or in the env's ``payment_agent`` slot.
    """

    def choose_payment(self, game: Game, action):
        rows = game.payment_rows_for_action(action)
        if not rows:
            raise ValueError(f"No legal payment available for {action!r}")
        payer = (
            action.source.player
            if isinstance(action, ActivateAbility)
            else game.decision_player
        )
        hand = game.state.players[payer].hand
        costs = [card.cost for card in hand]
        best = None
        tied: list[tuple] = []
        for row in rows:
            score = _row_score(row, costs)
            if best is None or score < best:
                best, tied = score, [row]
            elif score == best:
                tied.append(row)
        chosen = tied[0] if len(tied) == 1 else tied[pick(self.rng, len(tied))]
        return pay_with(action, chosen)


class SeatPayments:
    """Env ``payment_agent`` that routes each payment to the paying seat's agent."""

    def __init__(self, agents) -> None:
        if len(agents) != 2:
            raise ValueError("SeatPayments needs one payment agent per seat")
        self.agents = list(agents)

    def choose_payment(self, game, action):
        payer = (
            action.source.player
            if isinstance(action, ActivateAbility)
            else game.decision_player
        )
        return self.agents[payer].choose_payment(game, action)
