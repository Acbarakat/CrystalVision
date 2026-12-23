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

from typing import Collection, Sequence

from ..engine.abilities import ActivateAbility, has_keyword, plain_markup
from ..engine.actions import Action, Payment, PlayCard
from ..engine.cards import Card
from ..engine.rules import Game
from ..engine.state import Permanent
from ..engine.ui import action_label, pass_hint, window_title
from .prompts import local_template, render

KEYWORDS = ("Haste", "Brave", "First Strike", "Back Attack")
REVEAL_MODES = ("forget", "persist", "all")

# The system prompt (rules summary pinned to Comprehensive Rules v3.3, kept short
# on purpose: the model sees it on every decision) is the local Jinja template
# templates/history/system.j2 (the default chat-history mode; single-turn mode
# has templates/single/system.j2); card text is added per card in play.
SYSTEM_PROMPT = local_template("history/system")

MULLIGAN_KEEP = "Keep this hand"
MULLIGAN_REPLACE = (
    "Mulligan: put all {count} cards on the bottom of your deck, then draw "
    "{count} new cards (allowed once, final)"
)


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


def _safe_log(
    game: Game, reveal_mode: str, limit: int, since: int | None = None
) -> list[str]:
    """The newest ``limit`` log entries (from index ``since`` on, when given),
    redacted like the board's log."""
    log = game.state.log if since is None else game.state.log[since:]
    entries = list(log[-limit:]) if limit > 0 else []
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
        # Targets are chosen as it goes on the stack, so a response can
        # answer them (CR 11.3.3, 11.6.5, 11.11.2).
        chosen = ", ".join(
            f"{target.card.name} (power {game.power_of(target)},"
            f" damage {target.damage})"
            for target in item.targets
        )
        suffix = f" targeting {chosen}" if chosen else ""
        lines.append(f"  - {item.label} [{owner}]{suffix}")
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


def _card_text_lines(
    cards: Sequence[Card],
    max_chars: int,
    skip: Collection[str] = (),
    printed: set | None = None,
) -> list[str]:
    """``code name: text`` per distinct card, except codes in ``skip``;
    the codes printed are added to ``printed`` when given."""
    seen: set[str] = set(skip)
    lines = []
    for card in cards:
        if card.code in seen or not card.text:
            continue
        seen.add(card.code)
        if printed is not None:
            printed.add(card.code)
        text = plain_markup(card.text)
        if len(text) > max_chars:
            text = text[: max_chars - 3] + "..."
        lines.append(f"  {card.code} {card.name}: {text}")
    return lines


def state_variables(
    game: Game,
    seat: int | None = None,
    *,
    reveal_mode: str = "forget",
    log_lines: int = 10,
    card_text_chars: int = 400,
    log_since: int | None = None,
    skip_text: Collection[str] = (),
    text_codes: set | None = None,
) -> dict[str, object]:
    """The facts of the ``state`` prompt for ``seat``, as template variables.

    Each value is plain text (or the turn number) formatted from the engine;
    the template (``templates/state.j2``) only arranges them. Optional parts
    (``combat``, ``stack``, ``opponent_seen_hand``, ``card_text``, ``events``)
    are empty strings when absent. Contains only information that seat may
    know under ``reveal_mode``. ``log_lines`` bounds the recent-event list (0
    hides it); ``card_text_chars`` bounds each printed card text (0 omits it).

    The two *news* parts, ``events`` and ``card_text``, can be limited to what
    is new to a conversation that already holds the rest: ``log_since`` lists
    only the events from that index of the game log on (titled "New events"),
    ``skip_text`` names card codes whose text was already shown (omitted), and
    ``text_codes`` (a set) receives the codes whose text is printed now.
    """
    if reveal_mode not in REVEAL_MODES:
        raise ValueError(f"reveal_mode must be one of {REVEAL_MODES}")
    state = game.state
    seat = game.decision_player if seat is None else seat
    me, them = state.players[seat], state.players[1 - seat]
    limit = game.rules.damage_to_lose

    if me.hand:
        hand = "  Hand:\n" + "\n".join(
            f"    [{i}] {_card_summary(card)}" for i, card in enumerate(me.hand)
        )
    else:
        hand = "  Hand: empty"

    def board(player) -> str:
        lines = _zone_lines(game, "Forwards", player.forwards)
        lines += _zone_lines(game, "Backups", player.backups)
        lines += _zone_lines(game, "Monsters", player.monsters)
        lines.append(f"  Damage Zone: {_cards_line(player.damage_zone)}")
        lines.append(f"  Break Zone: {_cards_line(player.break_zone)}")
        return "\n".join(lines)

    known = known_opponent_hand(game, seat, reveal_mode)
    seen = (
        "  Opponent hand cards you have seen: "
        + ", ".join(_card_summary(card) for card in known)
        if known
        else ""
    )

    text_lines: list[str] = []
    if card_text_chars > 0:
        in_play = [
            *me.hand,
            *known,
            *(p.card for p in me.forwards + me.backups + me.monsters),
            *(p.card for p in them.forwards + them.backups + them.monsters),
            *(item.card for item in reversed(state.stack) if item.card is not None),
        ]
        text_lines = _card_text_lines(in_play, card_text_chars, skip_text, text_codes)
    log = _safe_log(game, reveal_mode, log_lines, log_since)
    events_title = "Recent events:" if log_since is None else "New events:"

    return {
        "turn": state.turn,
        "turn_owner": "your" if state.turn_player == seat else "the opponent's",
        "decision": window_title(game),
        "combat": "\n".join(_combat_lines(game, seat)),
        "stack": "\n".join(_stack_lines(game, seat)),
        "you_summary": (
            f"YOU ({me.name}): damage {me.damage}/{limit}, hand {len(me.hand)}, "
            f"deck {len(me.deck)}, break zone {len(me.break_zone)}"
        ),
        "you_cp": _cp_line(game, seat),
        "you_hand": hand,
        "you_board": board(me),
        "opponent_summary": (
            f"OPPONENT ({them.name}): damage {them.damage}/{limit}, "
            f"hand {len(them.hand)} (hidden), deck {len(them.deck)}, "
            f"break zone {len(them.break_zone)}"
        ),
        "opponent_seen_hand": seen,
        "opponent_board": board(them),
        "card_text": "Card text:\n" + "\n".join(text_lines) if text_lines else "",
        "events": (
            f"{events_title}\n" + "\n".join(f"  {entry}" for entry in log)
            if log
            else ""
        ),
    }


def describe_state(game: Game, seat: int | None = None, **options) -> str:
    """Text view of ``game`` for ``seat`` (default: the seat to decide).

    The local ``state`` template filled with :func:`state_variables` (same
    keyword options: ``reveal_mode``, ``log_lines``, ``card_text_chars``). The
    agent renders the same template, possibly a Langfuse version of it, once
    per decision and passes the text to the action/payment/choice prompts.
    """
    return render(
        local_template("single/state"), **state_variables(game, seat, **options)
    )


def mulligan_variables(
    game: Game, seat: int, *, card_text_chars: int = 400
) -> dict[str, object]:
    """The facts of the ``mulligan`` prompt (turn 0): ``seat``'s opening hand.

    Before the game starts there is no board, so this is the seat's own hand
    (the only information it has), whether it goes first or second, the text of
    its cards and the two numbered options (``[0]`` keep, ``[1]`` mulligan).
    The opponent's hand is never shown.
    """
    me = game.state.players[seat]
    count = len(me.hand)
    texts = _card_text_lines(me.hand, card_text_chars) if card_text_chars > 0 else []
    return {
        "going": "first" if game.state.turn_player == seat else "second",
        "hand": f"  Hand ({count} cards, deck {len(me.deck)}):\n"
        + "\n".join(f"    - {_card_summary(card)}" for card in me.hand),
        "card_text": "Card text:\n" + "\n".join(texts) if texts else "",
        "options": f"[0] {MULLIGAN_KEEP}\n[1] {MULLIGAN_REPLACE.format(count=count)}",
        "last_index": 1,
    }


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


def describe_payment(
    game: Game, action, payment: Payment, player_index: int | None = None
) -> str:
    """One payment, spelled out: sources dulled/discarded/sacrificed and CP spent.

    ``player_index`` names the payer when there is no action (a "you may pay"
    asked during resolution, possibly of the opponent).
    """
    payer = _payer(game, action) if player_index is None else player_index
    player = game.state.players[payer]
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
    if payment.sacrifice_forward is not None:
        name = player.forwards[payment.sacrifice_forward].card.name
        parts.append(f"put Forward {name} into the Break Zone (cost)")
    if payment.dull_character is not None:
        zone, index = payment.dull_character
        name = getattr(player, zone)[index].card.name
        parts.append(f"dull {name} (cost)")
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
        + (payment.sacrifice_forward is not None)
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
