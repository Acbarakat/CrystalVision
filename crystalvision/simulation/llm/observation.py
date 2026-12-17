"""Readable, hidden-information-safe text views of a game for an LLM.

:func:`describe_state` renders what one seat may know (CR v3.3, the same
policy as the pygame board and ``info_set_observation``): its own hand, every
public zone and the zone sizes. The opponent's hand and both Main Decks are
never listed; "persist"/"all" reveal modes opt in to the opponent hand cards
the engine recorded as legally seen / to everything (debug only).

:func:`describe_actions` lists legal actions with stable indices (their
position in the list the engine/env returned) and the engine's own labels.
"""

from __future__ import annotations

from typing import Sequence

from ..engine.abilities import ActivateAbility, has_keyword, plain_markup
from ..engine.actions import Action, Payment, PlayCard
from ..engine.cards import Card
from ..engine.rules import Game
from ..engine.state import Permanent
from ..engine.ui import action_label, pass_hint, window_title

KEYWORDS = ("Haste", "Brave", "First Strike", "Back Attack")
REVEAL_MODES = ("forget", "persist", "all")

# Pinned to the rules the engine implements; kept short on purpose (the
# model sees it on every decision). Card text is added per card in play.
RULES_VERSION = "FFTCG Comprehensive Rules v3.3"
RULES_SUMMARY = f"""\
Rules ({RULES_VERSION}), 1v1:
- A turn: Active, Draw, Main 1, Attack, Main 2, End. Only the turn player attacks.
- Cards cost CP. Each active Backup you dull makes 1 CP of its Element; \
discarding a hand card makes 2 CP of one of its Elements. Unspent CP expires.
- Forwards you control can attack once active (not dull, not summoned this turn \
unless Haste); attacking dulls them (unless Brave). The defender may Block with \
an active Forward. Damage is dealt at once: a Forward is broken when its damage \
reaches its power; an unblocked attack deals 1 damage to the player (a card from \
their deck goes to the Damage Zone).
- You lose at 7 damage. Backups make CP and cannot attack; Monsters are Characters \
that are not Forwards unless an effect says so; Summons resolve once and go to the \
Break Zone.
- Pass means: decline to block, take no further action, or let the stack resolve. \
End turn moves to the opponent. Respond to what is on the stack before passing.
- Use only the numbered legal actions; the engine enforces every rule."""

SYSTEM_PROMPT = f"""\
You are a strong Final Fantasy Trading Card Game (FFTCG) player.
You see your own view of the game and a numbered list of every legal action.
Pick exactly ONE action from that list. Think about winning: break the \
opponent's Forwards, deal damage to the player, keep your own Forwards safe, \
develop Backups early, and block when an unblocked hit would be lethal.
Reply with ONLY a JSON object of the form {{"action": <index>}}, where <index> \
is the number of the chosen action. No other text.
When you are asked how to pay for a card or ability, you get a numbered list of \
the legal payments; reply with ONLY {{"payment": <index>}}. Paying is a real \
decision: discarding a hand card costs you that card, so prefer dulling Backups \
and discarding your least useful cards, keep strong Forwards and Summons in \
hand, and avoid wasting CP.

{RULES_SUMMARY}"""


def _element_text(elements) -> str:
    return "/".join(elements) if elements else "no element"


def _card_summary(card: Card) -> str:
    stats = f"{_element_text(card.elements)} {card.card_type}"
    if card.card_type != "Summon":
        stats += f", power {card.power}" if card.power else ""
    return f"{card.code} {card.name} ({stats}, cost {card.cost})"


def _permanent_summary(game: Game, permanent: Permanent) -> str:
    card = permanent.card
    bits = [
        f"{card.code} {card.name}",
        _element_text(game.elements_of(permanent)),
        "Forward" if permanent.is_forward else card.card_type,
    ]
    power = game.power_of(permanent)
    if power or permanent.is_forward:
        bits.append(f"power {power}")
    if permanent.damage:
        bits.append(f"damage {permanent.damage}")
    bits.append("dull" if permanent.dull else "active")
    if permanent.frozen:
        bits.append("frozen")
    keywords = [
        word for word in KEYWORDS if has_keyword(permanent, word, game.state.turn, game)
    ]
    if keywords:
        bits.append(", ".join(keywords))
    return " | ".join(bits)


def _zone_lines(game: Game, title: str, permanents: Sequence[Permanent]) -> list[str]:
    if not permanents:
        return [f"  {title}: none"]
    return [f"  {title}:"] + [
        f"    [{index}] {_permanent_summary(game, permanent)}"
        for index, permanent in enumerate(permanents)
    ]


def _cards_line(cards: Sequence[Card], limit: int = 12) -> str:
    names = [card.name for card in cards]
    if len(names) > limit:
        names = ["..."] + names[-limit:]
    return ", ".join(names) if names else "empty"


def known_opponent_hand(game: Game, seat: int, reveal_mode: str) -> list[Card]:
    """Opponent Hand cards ``seat`` may see under ``reveal_mode``.

    "forget": none. "persist": cards the engine recorded as legally seen
    that are still in that Hand (CR 7.4). "all": the whole Hand (debug).
    """
    if reveal_mode not in REVEAL_MODES:
        raise ValueError(f"reveal_mode must be one of {REVEAL_MODES}")
    hand = game.state.players[1 - seat].hand
    if reveal_mode == "all":
        return list(hand)
    if reveal_mode == "persist" and hasattr(hand, "known_to"):
        known = hand.known_to(seat)
        return [card for card in hand if id(card) in known]
    return []


def _safe_log(game: Game, reveal_mode: str, limit: int) -> list[str]:
    """The newest ``limit`` log entries, redacted like the board's log."""
    entries = list(game.state.log[-limit:]) if limit > 0 else []
    try:
        from ..render import visible_log_entries
    except ImportError:  # pygame is not installed: hidden-info wording unknown
        return [] if reveal_mode != "all" else [str(entry) for entry in entries]
    return visible_log_entries(entries, reveal_mode=reveal_mode)


def _cp_line(game: Game, seat: int) -> str:
    player = game.state.players[seat]
    backups = [
        f"{backup.card.name} ({_element_text(game.elements_of(backup))})"
        for backup in player.backups
        if not backup.dull
    ]
    discard_cp = 2 * len(player.hand)
    backup_text = ", ".join(backups) if backups else "none"
    return (
        f"CP you can make: 1 per active Backup [{backup_text}] "
        f"+ 2 per hand card discarded (up to {discard_cp})"
    )


def _stack_lines(game: Game, seat: int) -> list[str]:
    stack = game.state.stack
    if not stack:
        return []
    lines = [f"Stack ({len(stack)}), top resolves first:"]
    for item in reversed(stack):
        owner = "you" if item.controller == seat else "opponent"
        lines.append(f"  - {item.label} [{owner}]")
    return lines


def _combat_lines(game: Game, seat: int) -> list[str]:
    state = game.state
    members = state.party or ([state.attacker] if state.attacker is not None else [])
    lines = []
    if members:
        side = "you" if state.turn_player == seat else "opponent"
        lines.append(
            f"Attacking ({side}): "
            + "; ".join(
                f"{member.card.name} power {game.power_of(member)}"
                for member in members
            )
        )
    if state.blocker is not None:
        side = "opponent" if state.turn_player == seat else "you"
        lines.append(
            f"Blocking ({side}): {state.blocker.card.name} "
            f"power {game.power_of(state.blocker)}"
        )
    return lines


def _card_text_lines(cards: Sequence[Card], max_chars: int) -> list[str]:
    seen: set[str] = set()
    lines = []
    for card in cards:
        if card.code in seen or not card.text:
            continue
        seen.add(card.code)
        text = plain_markup(card.text)
        if len(text) > max_chars:
            text = text[: max_chars - 3] + "..."
        lines.append(f"  {card.code} {card.name}: {text}")
    return lines


def describe_state(
    game: Game,
    seat: int | None = None,
    *,
    reveal_mode: str = "forget",
    log_lines: int = 10,
    card_text_chars: int = 400,
) -> str:
    """Text view of ``game`` for ``seat`` (default: the seat to decide).

    Contains only information that seat may know under ``reveal_mode``.
    ``log_lines`` bounds the recent-event list (0 hides it);
    ``card_text_chars`` bounds each printed card text (0 omits the section).
    """
    if reveal_mode not in REVEAL_MODES:
        raise ValueError(f"reveal_mode must be one of {REVEAL_MODES}")
    state = game.state
    seat = game.decision_player if seat is None else seat
    me, them = state.players[seat], state.players[1 - seat]
    limit = game.rules.damage_to_lose

    lines = [
        f"Turn {state.turn}; it is "
        + ("your" if state.turn_player == seat else "the opponent's")
        + " turn.",
        f"Decision: {window_title(game)}",
    ]
    lines += _combat_lines(game, seat)
    lines += _stack_lines(game, seat)
    lines += [
        "",
        f"YOU ({me.name}): damage {me.damage}/{limit}, hand {len(me.hand)}, "
        f"deck {len(me.deck)}, break zone {len(me.break_zone)}",
        _cp_line(game, seat),
    ]
    if me.hand:
        lines.append("  Hand:")
        lines += [f"    [{i}] {_card_summary(card)}" for i, card in enumerate(me.hand)]
    else:
        lines.append("  Hand: empty")
    lines += _zone_lines(game, "Forwards", me.forwards)
    lines += _zone_lines(game, "Backups", me.backups)
    lines += _zone_lines(game, "Monsters", me.monsters)
    lines.append(f"  Damage Zone: {_cards_line(me.damage_zone)}")
    lines.append(f"  Break Zone: {_cards_line(me.break_zone)}")

    known = known_opponent_hand(game, seat, reveal_mode)
    lines += [
        "",
        f"OPPONENT ({them.name}): damage {them.damage}/{limit}, hand {len(them.hand)} "
        f"(hidden), deck {len(them.deck)}, break zone {len(them.break_zone)}",
    ]
    if known:
        lines.append(
            "  Opponent hand cards you have seen: "
            + ", ".join(_card_summary(card) for card in known)
        )
    lines += _zone_lines(game, "Forwards", them.forwards)
    lines += _zone_lines(game, "Backups", them.backups)
    lines += _zone_lines(game, "Monsters", them.monsters)
    lines.append(f"  Damage Zone: {_cards_line(them.damage_zone)}")
    lines.append(f"  Break Zone: {_cards_line(them.break_zone)}")

    if card_text_chars > 0:
        in_play = [
            *me.hand,
            *known,
            *(p.card for p in me.forwards + me.backups + me.monsters),
            *(p.card for p in them.forwards + them.backups + them.monsters),
            *(item.card for item in reversed(state.stack) if item.card is not None),
        ]
        text_lines = _card_text_lines(in_play, card_text_chars)
        if text_lines:
            lines += ["", "Card text:"] + text_lines

    log = _safe_log(game, reveal_mode, log_lines)
    if log:
        lines += ["", "Recent events:"] + [f"  {entry}" for entry in log]
    return "\n".join(lines)


def label_action(game: Game, action) -> str:
    """Human-readable label for an engine action or an env pseudo-action."""
    name = type(action).__name__
    state = game.state
    forwards = state.players[state.turn_player].forwards

    def forward(index: int) -> str:
        card = forwards[index].card
        return f"{card.code} {card.name}"

    try:
        # Sequential helpers of the AEC env (envs/pettingzoo.py).
        if name == "DiscardOne":
            card = state.players[state.turn_player].hand[action.hand_index]
            return f"Discard {card.code} {card.name} (hand limit)"
        if name == "PartyStart":
            return "Start a party attack (then choose its members)"
        if name == "PartyAdd":
            return f"Add {forward(action.forward_index)} to the party"
        if name == "PartyDeclare":
            members = ", ".join(forward(i) for i in action.forward_indices)
            return f"Declare party attack with {members}"
        label = action_label(game, action)
        if isinstance(action, (PlayCard, ActivateAbility)) and action.payment:
            label += f" [pay: {describe_payment(game, action, action.payment)}]"
        elif type(action).__name__ == "Pass":
            label += f" ({pass_hint(game)})"
        return label
    except (IndexError, ValueError, AttributeError):
        return repr(action)


def _payer(game: Game, action) -> int:
    if isinstance(action, ActivateAbility):
        return action.source.player
    return game.decision_player


def describe_payment(game: Game, action, payment: Payment) -> str:
    """One payment, spelled out: sources dulled/discarded/sacrificed and CP spent."""
    player = game.state.players[_payer(game, action)]
    parts = []

    def hand_card(index: int) -> str:
        card = player.hand[index]
        return f"{card.code} {card.name} [{_element_text(card.elements)} {card.card_type}, cost {card.cost}]"

    for index, element in zip(payment.backups, payment.backup_elements):
        parts.append(f"dull Backup {player.backups[index].card.name} for 1 {element}")
    for index, element in zip(payment.discards, payment.discard_elements):
        parts.append(f"discard {hand_card(index)} for 2 {element}")
    if payment.special_discard is not None:
        parts.append(f"discard {hand_card(payment.special_discard)} (Special cost)")
    if payment.cost_discard is not None:
        parts.append(f"discard {hand_card(payment.cost_discard)} (ability cost)")
    if payment.sacrifice_backup is not None:
        name = player.backups[payment.sacrifice_backup].card.name
        parts.append(f"put Backup {name} into the Break Zone (cost)")
    if payment.spent_cp:
        parts.append("spend " + ", ".join(payment.spent_cp))
    made = len(payment.backups) + 2 * len(payment.discards)
    if made > len(payment.spent_cp):
        parts.append(f"{made - len(payment.spent_cp)} CP expires")
    return "; ".join(parts) or "no payment needed"


def payment_price(payment: Payment) -> tuple[int, int, int]:
    """Sort key: fewest cards lost, then least wasted CP, then fewest Backups."""
    lost = (
        len(payment.discards)
        + (payment.special_discard is not None)
        + (payment.cost_discard is not None)
        + (payment.sacrifice_backup is not None)
    )
    wasted = len(payment.backups) + 2 * len(payment.discards) - len(payment.spent_cp)
    return lost, wasted, len(payment.backups)


def describe_payment_options(
    game: Game, action, options: Sequence[Payment], max_options: int = 40
) -> tuple[str, list[Payment]]:
    """Numbered legal payments (cheapest first) and the payments shown.

    Indices are positions in the returned list. Only legal payments from the
    engine are listed; past ``max_options`` the rest is cut with a note.
    """
    ordered = sorted(options, key=payment_price)  # stable: engine order breaks ties
    shown = ordered[:max_options]
    lines = [
        f"[{index}] {describe_payment(game, action, payment)}"
        for index, payment in enumerate(shown)
    ]
    if len(ordered) > len(shown):
        lines.append(f"... {len(ordered) - len(shown)} more legal payments not shown")
    return "\n".join(lines), shown


def describe_actions(
    game: Game, actions: Sequence[Action], max_actions: int = 40
) -> tuple[str, int]:
    """Numbered action list and how many actions it shows.

    Indices are positions in ``actions``. Past ``max_actions`` the list is
    cut (every shown action is still legal) and says how many are omitted.
    """
    shown = list(actions)[:max_actions]
    lines = [
        f"[{index}] {label_action(game, action)}" for index, action in enumerate(shown)
    ]
    if len(actions) > len(shown):
        lines.append(f"... {len(actions) - len(shown)} more legal actions not shown")
    return "\n".join(lines), len(shown)
