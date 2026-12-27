"""Basic 1v1 FFTCG rules engine.

Implements the core game loop from Comprehensive Rules v3.3: setup and
mulligan hook, turn phases, CP payment, playing characters, combat with
blockers, party attacks, damage, field limits and the loss conditions.

Out of scope for this first version: Limit Break and Warp/Priming.
Priority and the stack follow CR v3.3 11.1 (verified against the official
v3.0 text; Game Research confirmed v3.3 is unchanged for these rules):
Summons and action/Special abilities go on the stack and their controller
regains priority (11.3.8, 11.6.11, 11.7.11). Before anyone gains priority,
rule processes and trigger placement repeat until neither has work: the turn
player places all of their pending auto-abilities in the order they choose,
then the non-turn player all of theirs (11.1.3-11.1.4, 11.8.7, 12.3); one
whose "choose" has no legal target is removed instead (11.8.4). Two
consecutive passes resolve the top object, after which the turn player gains
priority (11.1.5, 11.1.7), or end the phase/step when the stack is empty.
Priority exists in both Main Phases and in every Attack Phase step (10.1.1.2,
10.1.2.6, 10.1.3.6, 10.1.4.4); Characters are cast only by the turn player
with an empty stack and cannot be responded to (9.3.1.5, 11.4.1). Rule
processes run between First Strike and normal damage, and triggers wait until
all battle damage is dealt (15.2.3.3). EX Bursts resolve after the whole
damage, in the order dealt, and cannot be answered (6.5.2.1, 11.10.2). A
holder whose only legal action is Pass passes automatically. Outside
:meth:`Game.apply` (direct engine calls) triggers resolve at once instead.
"""

from __future__ import annotations

import copy
import itertools
import math
import random
import re
from collections import Counter
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Callable, Iterable, Iterator, Sequence

from .actions import (
    Action,
    Attack,
    Block,
    DiscardToHandLimit,
    EndTurn,
    PartyAttack,
    Pass,
    Payment,
    PaymentSpec,
    PlayCard,
)
from .abilities import (
    ACTIVATED_ABILITIES,
    AbilityResolver,
    ActivateAbility,
    CardAttacked,
    CardEnteredField,
    CardLeftField,
    LuaEffectContext,
    PendingAbility,
    PermanentRef,
    SummonCast,
    TargetBudgetError,
    TargetSelector,
    NO_EXPIRY,
    ATTACK_LIMIT,
    CANNOT_BE_BROKEN,
    DAMAGE_MULTIPLIER,
    GRANTED_AUTO,
    GRANTED_SPECIAL,
    LOSES_ABILITIES,
    LOSES_JOBS,
    CANNOT_BE_CHOSEN,
    CANNOT_BE_CHOSEN_BY_OPPONENT,
    BLOCKED_ONLY_BY_COST_OR_LESS,
    CANNOT_BE_CHOSEN_BY_SUMMONS,
    MUST_BLOCK_THIS_TURN,
    MUST_BLOCK,
    NEXT_DAMAGE_ZERO,
    REMOVE_INSTEAD_OF_BREAK_ZONE,
    TEMPORARY_FORWARD,
    activated_actions,
    has_keyword,
    static_keyword_grants,
    temporary_keyword_active,
    _card_name_matches,
    card_names,
    share_card_name,
    extra_cost_spec,
    lua_ability_for_action,
    resolve_activation,
    run_lua_effect,
    ActedFirst,
    ChoiceMade,
    ChoiceProbe,
    TargetDeclaration,
    announce_targets,
    condition_met,
    permanent_matches,
    legal_targets,
)
from .cards import LIGHT_DARK, Card, card_info
from .draws import shuffle
from .state import (
    CONTINUOUS,
    END_OF_TURN,
    PERMANENT,
    UNTIL_TURN,
    AppliedEffect,
    GameState,
    Later,
    Permanent,
    Phase,
    PlayerState,
    Step,
    field_index,
)

if TYPE_CHECKING:
    from .scripting import CardScript, LuaActivatedAbility

try:
    from .scripting import NO_CHOICE, ONE_CHOICE, OTHER_CHOICE
    from .scripting import get_registry as _get_registry
except ImportError:  # lupa (simulation group) is not installed: no card scripts
    _get_registry = None


def _holds(permanents: Sequence[Permanent], permanent: Permanent) -> bool:
    """Whether ``permanent`` itself (not an equal one) is in ``permanents``."""
    for candidate in permanents:
        if candidate is permanent:
            return True
    return False


def _power_grants_nonnegative() -> bool:
    """Whether no continuous power grant can lower a Forward's power.

    Then current power is at least printed (or overriding) power plus the
    temporary bonus. Without scripts there are no grants at all. A registry
    that does not report the check is treated as possibly negative.
    """
    if _get_registry is None:
        return True
    return getattr(_get_registry(), "power_grants_nonnegative", False)


# Elements a Backup that "can produce CP of any Element" offers (not Light/Dark).
ANY_CP_ELEMENTS = ("Fire", "Ice", "Wind", "Earth", "Lightning", "Water")
# Script keys on a player's field cards that change what that player pays.
FIELD_COST_KEYS = frozenset(
    ("play_cost_reduction", "character_cost_reduction", "summon_cost_reduction")
)
# Enum members as module globals: the priority loop compares them constantly.
_MAIN_1 = Phase.MAIN_1
_MAIN_2 = Phase.MAIN_2
_ATTACK = Phase.ATTACK
_ATTACK_DECLARATION = Step.ATTACK_DECLARATION
_BLOCKER_DECLARATION = Step.BLOCKER_DECLARATION

RESPONSE_STEPS = (Step.ATTACK_RESPONSE, Step.BLOCK_RESPONSE, Step.DAMAGE_RESOLUTION)
RESPONSE_WINDOWS = {
    Step.ATTACK_RESPONSE: "attack_declaration",
    Step.BLOCK_RESPONSE: "block_response",
    Step.DAMAGE_RESOLUTION: "damage_response",
}
"""Activation window offered in each combat priority step (WINDOW_ABILITY_SCOPES)."""


@dataclass
class StackObject:
    """A Summon or ability waiting on the stack (CR 11.1, 11.3, 11.6-11.8)."""

    kind: str  # "summon", "ability" or "trigger"
    controller: int
    label: str
    resolve: Callable[[], None]  # a Later, so that a copied game can copy it
    card: Card | None = None
    source: Permanent | None = None
    # Targets chosen as it went on the stack (CR 11.3.3, 11.6.5, 11.8.9).
    declaration: TargetDeclaration | None = None
    # A Special ability (CR 11.7), as opposed to a plain action ability.
    special: bool = False

    @property
    def targets(self) -> tuple[Permanent, ...]:
        """The targets already declared, visible to both players."""
        return self.declaration.targets if self.declaration else ()


GameAction = Action | ActivateAbility
_ACTION_KINDS = (
    DiscardToHandLimit,
    PlayCard,
    Attack,
    PartyAttack,
    Block,
    ActivateAbility,
    Pass,
    EndTurn,
)


# What stack objects do when they resolve (:class:`~.state.Later`).
def _resolve_trigger(
    game: Game, item: PendingAbility, declaration: TargetDeclaration | None
) -> None:
    game.ability_resolver.resolve_pending(game, item, declaration)


def _resolve_state_trigger(
    game: Game,
    permanent: Permanent,
    handler: Any,
    condition: Any,
    declaration: TargetDeclaration | None,
) -> None:
    permanent.state_trigger_pending = False
    owner = game._owner_index(permanent)
    if (
        owner is None
        or permanent.abilities_suppressed_turn == game.state.turn
        or not condition_met(game, owner, permanent, condition)
    ):
        game.state.record(
            f"{permanent.card.code} {permanent.card.name} auto-ability: "
            "its condition no longer holds"
        )
        return
    run_lua_effect(game, handler, owner, permanent, declaration=declaration)


def _resolve_cast(
    game: Game,
    player: PlayerState,
    card: Card,
    controller: int,
    declaration: TargetDeclaration | None,
) -> None:
    game._resolve_summon(player, card, controller, declaration)


class IllegalAction(ValueError):
    """Raised when an action is not legal in the current state."""


def _special_discard_matches(spec: PaymentSpec, card: Card) -> bool:
    """Whether ``card`` may be discarded for a Special Ability (CR 8.3.5).

    The same-name card, or the printed alternative (2-094H Rydia: "by
    discarding an Earth Summon instead"); Light/Dark rules are unchanged.
    """
    if spec.special_discard_name is not None:
        if _card_name_matches(card, spec.special_discard_name):
            return True
    elif card.code == spec.special_discard_code:
        return True
    return _alternative_discard_matches(spec.special_discard_alt, card)


def _alternative_discard_matches(
    alt: tuple[str | None, str | None] | None, card: Card
) -> bool:
    if alt is None:
        return False
    card_type, element = alt
    if card_type is not None and card.card_type != card_type:
        return False
    return element is None or element in card.elements


@lru_cache(maxsize=1024)
def _single_element_need(required: tuple[str, ...]) -> tuple[str | None, int] | None:
    """``(Element, count)`` when a cost names at most one Element.

    ``None`` for a cost that names several Elements, or lists "any" before a
    named one (:meth:`Game._covers_requirements` reads them in order): those
    need the full enumeration.
    """
    element = None
    count = 0
    seen_any = False
    for wanted in required:
        if wanted == "any":
            seen_any = True
        elif seen_any or (element is not None and wanted != element):
            return None
        else:
            element = wanted
            count += 1
    return element, count


@lru_cache(maxsize=8192)
def _covering_spends(
    generated: tuple[str, ...],
    required: tuple[str, ...],
    total: int,
    x_cost: bool,
    x_max: int | None,
) -> tuple[tuple[str, ...], ...]:
    """Every distinct way to pay a cost out of ``generated`` CP, in order.

    :meth:`Game._spend_options` that also satisfy
    :meth:`Game._covers_requirements`. Both depend only on these arguments,
    and the same few combinations come up in every game.
    """
    # Spent CP is part of the generated CP, so the generated CP must hold
    # at least as many of each named Element as the cost requires.
    needed: dict[str, int] = {}
    for element in required:
        if element != "any":
            needed[element] = needed.get(element, 0) + 1
    spec = PaymentSpec(total, required, x_cost=x_cost, x_max=x_max)
    return tuple(
        spent
        for spent in Game._spend_options(list(generated), needed.items(), spec, total)
        if Game._covers_requirements(spent, required)
    )


@lru_cache(maxsize=65536)
def _cp_reachable(
    total: int,
    needed: int,
    backups: int,
    backups_of: int,
    discards: int,
    discards_of: int,
    per_discard: int,
    capped: bool,
) -> bool:
    """Whether some choice of sources pays ``total`` CP.

    ``backups`` / ``discards`` count the usable sources and ``..._of`` those
    that can produce the named Element, of which ``needed`` CP are required.
    The generated CP must be ``total`` or, when ``capped``, at most one more:
    the payments :meth:`Game.payment_options_for_spec` lists.
    """
    most = total + 1 if capped else backups + per_discard * discards
    for used in range(discards + 1):
        made = per_discard * used
        if made > most:
            break
        # The most Backups this many discards leave room for: more Backups
        # never produce less of the named Element.
        active = min(backups, most - made)
        if made + active < total:
            continue
        if min(active, backups_of) + per_discard * min(used, discards_of) >= needed:
            return True
    return False


class CpSources:
    """The CP a player can produce right now, counted by Element.

    Answers "can this cost be paid at all?" without listing payments.
    ``backups`` maps each active Backup's position to the Elements it can
    produce and ``discards`` each hand position to the Elements its card can
    be discarded for. Both are read on the first question; the game must not
    change after that.
    """

    __slots__ = (
        "game",
        "player",
        "read",
        "backups",
        "backups_of",
        "discards",
        "discards_of",
    )

    def __init__(self, game: Game, player: PlayerState) -> None:
        self.game = game
        self.player = player
        self.read = False
        self.backups: dict[int, tuple[str, ...]] = {}
        self.backups_of: dict[str, int] = {}
        self.discards: dict[int, tuple[str, ...]] = {}
        self.discards_of: dict[str, int] = {}

    def _read(self) -> None:
        self.read = True
        game, player = self.game, self.player
        registry = _get_registry() if _get_registry is not None else None
        for index, backup in enumerate(player.backups):
            if backup.dull:
                continue
            elements = (
                ANY_CP_ELEMENTS
                if card_info(backup.card, registry).any_element_cp
                else game.elements_of(backup)
            )
            if elements:
                self.backups[index] = elements
                for element in elements:
                    self.backups_of[element] = self.backups_of.get(element, 0) + 1
        for index, card in enumerate(player.hand):
            elements = card_info(card, registry).cp_elements
            if elements:
                self.discards[index] = elements
                for element in elements:
                    self.discards_of[element] = self.discards_of.get(element, 0) + 1

    def can_pay(
        self,
        total: int,
        element: str | None,
        needed: int,
        per_discard: int,
        capped: bool = True,
        without_backups: Iterable[int | None] = (),
        without_cards: Iterable[int | None] = (),
    ) -> bool:
        """Whether ``total`` CP, ``needed`` of them of ``element``, can be
        paid without the listed Backups and hand cards (each listed once)."""
        if not self.read:
            self._read()
        backups = len(self.backups)
        backups_of = self.backups_of.get(element, 0) if needed else 0
        for index in without_backups:
            elements = self.backups.get(index)
            if elements is not None:
                backups -= 1
                if needed and element in elements:
                    backups_of -= 1
        discards = len(self.discards)
        discards_of = self.discards_of.get(element, 0) if needed else 0
        for index in without_cards:
            elements = self.discards.get(index)
            if elements is not None:
                discards -= 1
                if needed and element in elements:
                    discards_of -= 1
        return _cp_reachable(
            total,
            needed,
            backups,
            backups_of,
            discards,
            discards_of,
            per_discard,
            capped,
        )


@dataclass(frozen=True)
class GameRules:
    """Rule knobs; defaults follow Comprehensive Rules v3.3."""

    starting_hand: int = 5
    damage_to_lose: int = 7
    cp_per_discard: int = 2
    first_player_draws_one: bool = True
    require_matching_element: bool = True
    max_backups: int = 5
    hand_limit: int = 5
    max_turns: int = 100
    enforce_field_limits: bool = True
    ex_burst_on_lethal_damage: bool = True


def _lua_strings(value) -> tuple[str, ...]:
    """A Lua string list (or single string / None) as a Python tuple."""
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    return tuple(str(item) for item in value.values())


def _is_light_or_dark(card: Card) -> bool:
    return bool(set(card.elements) & LIGHT_DARK)


def _damage_multiplier_label(multiplier: int, min_cost: int | None) -> str:
    verb = "Doubles" if multiplier == 2 else f"Multiplies by {multiplier}"
    target = "Forwards" if min_cost is None else f"Forwards of cost {min_cost}+"
    return f"{verb} damage it deals to {target}"


def _forward_label(permanent: Permanent) -> str:
    card = permanent.card
    kind = "Forward" if permanent.is_forward else card.card_type
    return f"{card.code} {card.name} ({kind})"


_PARTY_ANY_ELEMENT_RE = re.compile(
    r"\bcan form a party with (?:1 )?Forwards? of any Element\b(?!\s+this turn)",
    re.IGNORECASE,
)
_PARTY_RESTRICTED_ANY_ELEMENT_RE = re.compile(
    r"\b(?P<kind>Job|Category)\s+(?P<name>.+?)\s+Forwards\s+you\s+control\s+"
    r"can\s+form\s+a\s+party\s+with\s+"
    r"(?:(?P=kind)\s+(?P=name)\s+)?Forwards\s+of\s+any\s+Element\b",
    re.IGNORECASE,
)


def _plain_party_printed(printed: str) -> str:
    printed = printed.replace("[[br]]", "\n")
    printed = re.sub(r"\[\[(?:i|b|s|ex)\]\]", "", printed)
    printed = printed.replace("[[/]]", "")
    return printed


# Printed-text parses below are pure functions of the (immutable) card text,
# read for every party candidate and block check, so they are cached by text.
@lru_cache(maxsize=4096)
def _party_any_element_text(text: str) -> bool:
    printed = _plain_party_printed(text)
    if _PARTY_RESTRICTED_ANY_ELEMENT_RE.search(printed):
        return False
    return bool(
        _PARTY_ANY_ELEMENT_RE.search(printed)
        or re.search(r"\bcan form a party with any Element\b", printed, re.I)
    )


@lru_cache(maxsize=4096)
def _party_restricted_any_element_text(text: str) -> tuple[str, str] | None:
    printed = _plain_party_printed(text)
    match = _PARTY_RESTRICTED_ANY_ELEMENT_RE.search(printed)
    if match is None:
        return None
    return match.group("kind").lower(), match.group("name").strip().lower()


def _printed_party_any_element(permanent: Permanent) -> bool:
    return _party_any_element_text(permanent.card.text or "")


def _printed_party_restricted_any_element(
    permanent: Permanent,
) -> tuple[str, str] | None:
    return _party_restricted_any_element_text(permanent.card.text or "")


@lru_cache(maxsize=4096)
def _text_clauses_of(text: str) -> tuple[str, ...]:
    """Lower-cased printed clauses (see ``Game._text_clauses``)."""
    text = re.sub(r"\[\[/?(?:br|i|ex|s)[^]]*\]\]", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    return tuple(
        clause.strip().rstrip(".").lower()
        for clause in re.split(r"[\n;.]", text)
        if clause.strip()
    )


@lru_cache(maxsize=4096)
def _unconditional_block_text(name: str, text: str, phrase: str) -> bool:
    """See ``Game._has_unconditional_block_text``."""
    names = {name.lower(), "this forward", "it"}
    for clause in _text_clauses_of(text):
        for candidate in names:
            prefix = f"{candidate} {phrase}"
            if clause.startswith(prefix):
                qualifier = clause[len(prefix) :]
                # "cannot block a Forward of ...", "cannot be blocked by a
                # Forward ...", "cannot block Forwards forming a party"
                # (2-124H) are conditional; the block rules read them.
                if not qualifier.startswith(
                    (" by a forward", " a forward", " forwards")
                ):
                    return True
    return False


def _member_matches_party_scope(member: Permanent, kind: str, value: str) -> bool:
    if kind == "job":
        return (member.card.job or "").strip().lower() == value
    if kind == "category":
        return value in {
            category.strip().lower() for category in member.card.categories
        }
    return False


def _distinct_cards(deck) -> list[Card]:
    """The deck with one object per physical copy.

    ``deck_cards`` returns the database's shared ``Card`` for every copy of a
    code; per-viewer knowledge (issue #19, CR 7.4) is tracked per instance,
    so repeated objects are shallow-copied. First occurrences keep their
    identity.
    """
    seen: set[int] = set()
    cards = []
    for card in deck:
        if id(card) in seen:
            card = copy.copy(card)
        seen.add(id(card))
        cards.append(card)
    return cards


class Game:
    """A two-player basic FFTCG game."""

    def __init__(
        self,
        decks: Sequence[Sequence[Card]],
        names: Sequence[str] = ("Player 1", "Player 2"),
        seed: int | None = None,
        rules: GameRules | None = None,
        first_player: int = 0,
        auto_start: bool = True,
        target_selector: TargetSelector | None = None,
        ex_burst_selector: Callable[[Game, int, Card], bool] | None = None,
        discard_selector: (
            Callable[[Game, int, tuple[Card, ...]], int | None] | None
        ) = None,
        optional_selector: Callable[[Game, int, Permanent | Card], bool] | None = None,
        element_selector: (
            Callable[[Game, int, Permanent | Card, Sequence[str]], str | None] | None
        ) = None,
        backup_overflow_selector: (
            Callable[[Game, int, tuple[Permanent, ...]], Permanent | None] | None
        ) = None,
        search_choice_selector: (
            Callable[
                [Game, int, Permanent | Card, tuple[Card, ...], str, bool],
                Card | None,
            ]
            | None
        ) = None,
        damage_division_selector: (
            Callable[
                [Game, int, Permanent | Card, tuple[Permanent, ...], int, int],
                Sequence[int],
            ]
            | None
        ) = None,
        trigger_order_selector: (
            Callable[[Game, int, tuple[PendingAbility, ...]], Sequence[int] | None]
            | None
        ) = None,
    ) -> None:
        if len(decks) != 2:
            raise ValueError("Exactly two decks are required")
        # lupa <= 2.8 stopgap: the card-script runtime's automatic GC is
        # stopped, so collect once per game, before this game runs a script
        # (LuaCardRegistry.full_gc). Every entry point builds a Game here:
        # FFTCGAECEnv.reset (so harness.play_game) and direct Game use.
        if _get_registry is not None:
            _get_registry().full_gc()

        self.rules = rules or GameRules()
        # What it takes to rebuild this game from scratch (engine/replay.py).
        self.seed = seed
        self.names = tuple(names)
        self.first_player = first_player
        self.initial_rules = self.rules
        self.deck_codes = tuple(tuple(card.code for card in deck) for deck in decks)
        # A ``GameRecorder`` (engine/replay.py) when the game is being recorded.
        self.recorder = None
        self.ability_resolver = AbilityResolver(target_selector)
        self._in_apply = False
        # Set while ``apply`` runs an action its caller vouches for.
        self._trusted = False
        self._trigger_hold = 0
        self.ex_burst_selector = ex_burst_selector or (
            lambda _game, _player, _card: True
        )
        self.discard_selector = discard_selector or (lambda _game, _player, _hand: None)
        # True only while a scripted "you may discard" asks the selector, so
        # interactive/LLM selectors can offer to decline (return ``None``).
        self.discard_optional = False
        self.discard_source: Card | None = None
        self.optional_selector = optional_selector or (
            lambda _game, _player, _source: True
        )
        self.element_selector = element_selector
        self.backup_overflow_selector = backup_overflow_selector or (
            lambda _game, _player, choices: choices[0] if choices else None
        )
        self.search_choice_selector = search_choice_selector
        # (game, controller, source, targets, total, unit) -> amount per
        # target for "divide N damage among them"; None = round-robin units.
        self.damage_division_selector = damage_division_selector
        # (game, controller, triggers) -> placement order of that player's
        # own pending auto-abilities (CR 11.8.7): positions into ``triggers``,
        # first placed first (so it resolves last). Asked only for two or
        # more; ``None`` (or returning ``None``) keeps the order they
        # triggered in.
        self.trigger_order_selector = trigger_order_selector
        self.rng = random.Random(seed)
        self.state = GameState(
            players=[
                PlayerState(name=names[index], deck=_distinct_cards(deck))
                for index, deck in enumerate(decks)
            ],
            turn_player=first_player,
        )
        for player in self.state.players:
            shuffle(self.rng, player.deck)
            player.draw(self.rules.starting_hand)

        self._mulligans = [False, False]
        self._started = False
        # (turn, target permanent, controller, source permanent, card code)
        self.delayed_break_watches: list[
            tuple[int, Permanent, int, Permanent, str]
        ] = []
        # "At the end of the turn, ..." delayed auto-abilities (CR 11.8.17,
        # 9.5.1.1): (turn, controller, source, Lua handler).
        self.end_of_turn_effects: list[tuple[int, int, Permanent | Card, object]] = []
        # Permanents broken together in the current rule-process pass, with
        # their controller, so abilities that watch another card leave the
        # field still see sources that left simultaneously (CR 11.1.3).
        self.rule_process_leavers: list[tuple[int, Permanent]] = []
        # Summons cast so far as (turn, controller, card); pruned at the
        # end of each turn. Query with ``cast_this_turn``.
        self.cast_history: list[tuple[int, int, Card]] = []
        # "This turn" effects that belong to no single card (CR 11.12), e.g.
        # "if a Forward receives damage this turn, the damage increases by
        # 1000": (turn, controller, kind, data, source card). See
        # ``add_turn_effect``; pruned in the end-of-turn cleanup.
        self.turn_effects: list[tuple[int, int, str, dict, Card | None]] = []
        # (game, controller, source, labels) -> 0-based index: "Select 1 of
        # the N following actions" / "Name 1 Job or 1 Element". None = first.
        self.mode_selector: (
            Callable[[Game, int, Permanent | Card, Sequence[str]], int] | None
        ) = None
        # (game, controller, source, jobs) -> Job: "Name 1 Job". None = first.
        self.job_selector: (
            Callable[[Game, int, Permanent | Card, Sequence[str]], str] | None
        ) = None
        # (game, controller, source, payments) -> Payment | None: a CP cost
        # paid while an effect resolves ("you may pay 《2》"). None = first.
        self.effect_payment_selector: (
            Callable[[Game, int, Permanent | Card, Sequence[Payment]], Payment | None]
            | None
        ) = None
        # Legal actions the last apply() settled on (take_settled_actions).
        self._settled_actions: list[GameAction] | None = None
        if auto_start:
            self.start()

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------
    def _recorded(self, kind: str, **data):
        """Context manager that records one top-level step of this game."""
        recorder = self.recorder
        if recorder is None or recorder.game is not self:
            return nullcontext()
        return recorder.step(kind, **data)

    def start(self) -> None:
        if self._started:
            raise IllegalAction("The game has already started")
        with self._recorded("start"):
            self._started = True
            self._start_turn(first=True)

    def deal_showdown_damage(self) -> None:
        """Showdown variant: deal each player to one damage below defeat.

        The damage that reaches the loss threshold does not open EX Burst, so
        the rule is switched off for this game.
        """
        with self._recorded("showdown"):
            self.rules = replace(self.rules, ex_burst_on_lethal_damage=False)
            for player in self.state.players:
                for _ in range(max(0, self.rules.damage_to_lose - 1)):
                    player.take_damage()

    @property
    def started(self) -> bool:
        """Whether the first turn has begun (mulligans are only legal before)."""
        return self._started

    def offer_mulligans(self, agent) -> list[bool]:
        """Offer every player the opening-hand mulligan (turn 0, CR 8.2.1.4).

        The first-turn player decides first, then the other; a player that
        says yes gets :meth:`mulligan`. ``agent.choose_mulligan(game,
        player_index)`` decides (a seat-routing agent such as ``SeatedAgents``
        serves both seats); an agent without ``choose_mulligan`` keeps every
        hand. Does not start the game. Returns whether each seat mulliganed.
        """
        if self._started:
            raise IllegalAction("Mulligan must happen before the first turn")
        choose = getattr(agent, "choose_mulligan", None)
        taken = [False, False]
        first = self.state.turn_player
        for player_index in (first, 1 - first):
            if choose is not None and choose(self, player_index):
                self.mulligan(player_index)
                taken[player_index] = True
        return taken

    def mulligan(self, player_index: int) -> None:
        """Put the whole opening hand on the deck bottom in hand order, then redraw.

        The current UI does not expose bottom ordering, so preserving the
        opening hand's order gives a deterministic interpretation of CR 8.2.1.4.
        """
        if self._started:
            raise IllegalAction("Mulligan must happen before the first turn")
        if self._mulligans[player_index]:
            raise IllegalAction("Already mulliganed")
        with self._recorded("mulligan", player=player_index):
            player = self.state.players[player_index]
            player.deck.extend(player.hand)
            player.hand.clear()
            player.draw(self.rules.starting_hand)
            self._mulligans[player_index] = True

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------
    @property
    def over(self) -> bool:
        state = self.state
        return state.winner is not None or state.draw

    def active_player(self) -> PlayerState:
        return self.state.players[self.state.turn_player]

    def opponent(self) -> PlayerState:
        return self.state.players[1 - self.state.turn_player]

    @property
    def decision_player(self) -> int:
        """Seat that makes the current decision (defender during block step)."""
        state = self.state
        step = state.step
        if step is _BLOCKER_DECLARATION:
            return 1 - state.turn_player
        if (
            step is not _ATTACK_DECLARATION
            and state.response_player is not None
            and self._has_priority_point()
        ):
            return state.response_player
        return state.turn_player

    def _triggers_wait(self) -> bool:
        """Triggers wait for the next priority inside :meth:`apply`, and always
        while combat or player damage is being dealt (``_holding_triggers``)."""
        return self._in_apply or self._trigger_hold > 0

    def _has_priority_point(self) -> bool:
        """Whether a player currently holds priority (CR 9.3, 10.1, 11.1).

        Main Phases and the Attack Phase steps give priority; the Block and
        Attack Declaration decisions, Active/Draw (9.1.1.2, 9.2.1.2) and the
        End Phase (no Summons/abilities, 9.5.1.1) are not modelled as windows.
        """
        state = self.state
        if state.winner is not None or state.draw:
            return False
        phase = state.phase
        if phase is _MAIN_1 or phase is _MAIN_2:
            return state.step is None
        if phase is _ATTACK:
            return state.step is None or state.step in RESPONSE_STEPS
        return False

    @staticmethod
    def _has_temporary_keyword(permanent: Permanent, keyword: str, turn: int) -> bool:
        return temporary_keyword_active(permanent, keyword, turn)

    @staticmethod
    def _text_clauses(card: Card) -> tuple[str, ...]:
        """Lower-cased printed clauses of ``card`` (cached by card text)."""
        return _text_clauses_of(card.text or "")

    def _has_unconditional_block_text(self, permanent: Permanent, phrase: str) -> bool:
        """Recognize direct printed cannot-block clauses, excluding qualifiers."""
        card = permanent.card
        return _unconditional_block_text(card.name, card.text or "", phrase)

    def _is_block_legal(self, attacker: Permanent, blocker: Permanent) -> bool:
        """Whether ``blocker`` may block the attack ``attacker`` is part of.

        Blocker-side limits apply as printed. A party is blocked as one
        Character (CR 10.1.3.4): a Forward can block it if it can legally
        block at least one member (15.1.1.9.6), so attacker-side and pairwise
        limits are checked per member and the legal blockers are their union.
        """
        turn = self.state.turn
        if not blocker.is_forward or blocker.dull:
            return False
        # Printed restrictions are abilities: a card that lost its abilities
        # this turn (3-111H Jack's Reflex) no longer has them.
        blocker_text = blocker.abilities_suppressed_turn != turn
        if self._has_temporary_keyword(blocker, "Cannot Block", turn):
            return False
        if blocker_text and self._has_unconditional_block_text(blocker, "cannot block"):
            return False
        members = self._block_attackers(attacker)
        if self._party_unblockable(members):
            return False
        if len(members) > 1 and self._own_flag(blocker, "cannot_block_party"):
            # "X cannot block Forwards forming a party" (2-124H Cagnazzo).
            return False
        for row in self._field_script_values("block_restriction"):
            # "Forwards of cost N or more cannot block" (2-100H Edea).
            min_cost = row["min_cost"]
            if min_cost is not None and blocker.card.cost >= int(min_cost):
                return False
        return any(self._member_allows_block(member, blocker) for member in members)

    def _member_allows_block(self, attacker: Permanent, blocker: Permanent) -> bool:
        """Attacker-side and pairwise limits of one attacking Forward."""
        turn = self.state.turn
        blocker_text = blocker.abilities_suppressed_turn != turn
        attacker_text = attacker.abilities_suppressed_turn != turn
        if self._has_temporary_keyword(attacker, "Cannot Be Blocked", turn):
            return False
        if attacker_text and self._has_unconditional_block_text(
            attacker, "cannot be blocked"
        ):
            return False
        if self._granted_block_restriction(attacker, blocker):
            return False
        if self._has_temporary_keyword(
            attacker, BLOCKED_ONLY_BY_COST_OR_LESS, turn
        ) and (blocker.card.cost > attacker.card.cost):
            # "can only be blocked by a Forward with a cost inferior or equal
            # to its own this turn" (2-070R Shemhazai).
            return False

        # Common printed cost/power limitations from CR 10.1.3.1.2. A script
        # with ``cannot_be_blocked_by`` rows encodes its own clause (3-057R:
        # it covers the Forwards it names, not the card by itself).
        attacker_script = self._script_for(attacker)
        if attacker_script is not None and attacker_script.spec("cannot_be_blocked_by"):
            attacker_text = False
        for clause in self._text_clauses(attacker.card) if attacker_text else ():
            if "cannot be blocked by a forward" not in clause:
                continue
            cost_limit = re.search(r"cost (\d+) or more", clause)
            if cost_limit and blocker.card.cost >= int(cost_limit.group(1)):
                return False
            if "power greater than his" in clause and self.power_of(
                blocker
            ) > self.power_of(attacker):
                return False
            if "power greater than hers" in clause and self.power_of(
                blocker
            ) > self.power_of(attacker):
                return False
        for clause in self._text_clauses(blocker.card) if blocker_text else ():
            if "cannot block a forward" not in clause:
                continue
            cost_limit = re.search(r"cost (\d+) or more", clause)
            if cost_limit and attacker.card.cost >= int(cost_limit.group(1)):
                return False
            if "power greater than his" in clause and self.power_of(
                attacker
            ) > self.power_of(blocker):
                return False
            if "power greater than hers" in clause and self.power_of(
                attacker
            ) > self.power_of(blocker):
                return False
        return True

    def _party_unblockable(self, members: list[Permanent]) -> bool:
        """ "If <this> forms a party, that party cannot be blocked" (3-054C).

        Checked live on the attacking Forwards (:meth:`_block_attackers`): 2
        or more of them, one with ``party_unblockable`` and its abilities.
        """
        return len(members) >= 2 and any(
            self._own_flag(member, "party_unblockable") for member in members
        )

    def _granted_block_restriction(
        self, attacker: Permanent, blocker: Permanent
    ) -> bool:
        """Field grants "the <spec> Forwards you control cannot be blocked by a
        Forward of cost N or more" (``cannot_be_blocked_by`` rows, 3-057R).

        Each row is a :func:`permanent_matches` spec for the attacker (on
        the source controller's side) plus ``blocker_min_cost``: blockers of
        that cost or more cannot block it. Sources without abilities grant
        none.
        """
        controller = self._owner_index(attacker)
        if controller is None:
            return False
        turn = self.state.turn
        sources = self._field_rows(self.state.players[controller]).get(
            "cannot_be_blocked_by", ()
        )
        for source in sources:
            if source.abilities_suppressed_turn == turn:
                continue
            for row in self._script_for(source).spec("cannot_be_blocked_by") or ():
                min_cost = row.get("blocker_min_cost")
                if min_cost is not None and blocker.card.cost < int(min_cost):
                    continue
                if permanent_matches(self, controller, source, attacker, row):
                    return True
        return False

    def _block_attackers(self, attacker: Permanent) -> list[Permanent]:
        """The attacking Forwards a block on ``attacker`` blocks (a party)."""
        party = self.state.party
        if party:
            party = [member for member in party if self._is_on_field(member)]
            if _holds(party, attacker):
                return party
        return [attacker]

    def _own_flag(self, permanent: Permanent, flag: str) -> bool:
        """A script flag of ``permanent`` while it has its abilities."""
        return (
            permanent.abilities_suppressed_turn != self.state.turn
            and self._script_flag(permanent, flag)
        )

    def _field_rows(self, player: PlayerState) -> dict[str, list[Permanent]]:
        """Script key -> ``player``'s field cards whose script has it.

        See :class:`~.state.FieldIndex`. A missing key means no field card has
        it, so a rule that depends on the key does not apply. Do not change
        the field while reading one of the lists.
        """
        if _get_registry is None:
            return {}
        return field_index(player, _get_registry()).rows

    def _field_script_values(
        self, key: str, controller: int | None = None
    ) -> list[Any]:
        """``key`` values of field cards with their abilities (opt. one side)."""
        values: list[Any] = []
        if _get_registry is None:
            return values
        registry = _get_registry()
        turn = self.state.turn
        players = self.state.players
        for player in players if controller is None else (players[controller],):
            for permanent in field_index(player, registry).rows.get(key, ()):
                if permanent.abilities_suppressed_turn == turn:
                    continue
                value = card_info(permanent.card, registry).script.value(key)
                if value is not None and value is not False:
                    values.append(value)
        return values

    def power_of(self, permanent: Permanent) -> int:
        """Return current power, including continuous Lua card grants.

        Printed power (or an active override) plus every ``"power"`` effect
        from :meth:`applied_effects`. Grants are recomputed on every read,
        so they track the board (who controls what, how many
        Forwards/Backups) and stop applying as soon as their source leaves
        the field or loses its abilities.

        Computed without building the rows (this is read for every
        permanent in each rule-process check): the temporary rows of
        :meth:`_power_effects` always sum to ``power_bonus``, and
        :meth:`_continuous_power` totals the continuous rows.
        """
        return self._power_of(permanent, None)

    def _power_of(self, permanent: Permanent, sources) -> int:
        """:meth:`power_of`; ``sources`` as for :meth:`_continuous_power`."""
        base = (
            permanent.power_override
            if permanent.power_override is not None
            else permanent.card.power
        )
        continuous = self._continuous_power(permanent, sources)
        if (
            permanent.power_double_turn == self.state.turn
            and permanent.power_double_sources is not None
        ):
            # "<X>'s power will double" (2-103H Kain) is a layered ongoing
            # effect (CR 11.12.4.9/.13): power changes that predate it (printed
            # power and grants of cards already on the field at that Main
            # Phase 1) are doubled; later grants and temporary bonuses add on.
            late = self._continuous_power(
                permanent, sources, exclude=permanent.power_double_sources
            )
            doubled = base + continuous - late
            if doubled > 0:
                doubled *= 2
            return doubled + late + permanent.power_bonus
        return base + permanent.power_bonus + continuous

    def _continuous_power(
        self, permanent: Permanent, sources=None, exclude=None
    ) -> int:
        """Total ``amount`` of :meth:`_continuous_power_effects`, without the rows.

        ``sources`` is :meth:`_continuous_power_sources` for each player,
        when the caller reads several permanents of an unchanged board.
        ``exclude`` (a list of permanents) skips grants from those sources.
        """
        total = 0
        players = self.state.players
        for index, player in enumerate(players):
            found = (
                self._continuous_power_sources(player)
                if sources is None
                else sources[index]
            )
            if not found or not _holds(player.forwards, permanent):
                continue
            opponent = players[1 - index]
            for source, grants in found:
                if exclude is not None and _holds(exclude, source):
                    continue
                for grant in grants:
                    total += self._power_grant_amount(
                        grant, source, permanent, player, opponent
                    )
        return total

    def add_turn_effect(
        self,
        controller: int,
        kind: str,
        data: dict | None = None,
        source: Permanent | Card | None = None,
    ) -> None:
        """Start a game-level "this turn" effect (pruned at end of turn).

        ``kind``: ``"damage_increase"`` (``amount``: every Forward that
        receives damage this turn receives that much more, 2-018C) or
        ``"prevent_damage_below_power"`` (the controller's Forwards, 2-143R).
        Effects on a group of Forwards that change their information (cannot
        attack/block this turn) lock the group at resolution (CR 11.12.4.2)
        and are per-Forward grants instead.
        """
        card = source.card if isinstance(source, Permanent) else source
        self.turn_effects.append(
            (self.state.turn, int(controller), str(kind), dict(data or {}), card)
        )

    def active_turn_effects(self, kind: str) -> list[tuple]:
        """This turn's ``turn_effects`` of ``kind``."""
        turn = self.state.turn
        return [
            entry
            for entry in self.turn_effects
            if entry[0] == turn and entry[2] == kind
        ]

    def _continuous_power_sources(
        self, player: PlayerState
    ) -> list[tuple[Permanent, tuple]]:
        """``(source, power_grants)`` for ``player``'s active grant sources."""
        sources = self._field_rows(player).get("power_grants")
        if not sources:
            return []
        registry = _get_registry()
        turn = self.state.turn
        found = []
        for source in sources:
            if source.abilities_suppressed_turn == turn:
                continue
            script = registry.get(source.card.code)
            if script and script.power_grants:
                found.append((source, script.power_grants))
        return found

    # ------------------------------------------------------------------
    # Applied effects (issue #69)
    # ------------------------------------------------------------------
    def applied_effects(self, permanent: Permanent) -> list[AppliedEffect]:
        """Every effect currently applied to ``permanent``, with provenance.

        This is the single enumeration behind :meth:`power_of`, granted
        keywords and the named Element: rows are derived from the engine's
        authoritative fields and continuous grants, and only *attributed*
        through ``Permanent.effect_records``, so a row can never outlive the
        effect it describes. Order: override, power, keywords, Element,
        other. Printed keywords/Elements, a card's own conditional
        abilities and status (damage, dull, frozen, entered turn) are not
        applied effects and are not listed.

        Continuous grants are listed once per source instance (two copies of
        Lebreau give two rows); a grant whose amount is currently 0 is
        omitted.
        """
        turn = self.state.turn
        effects: list[AppliedEffect] = []
        if permanent.power_override is not None:
            effects.append(
                self._attributed(
                    permanent,
                    "override",
                    amount=permanent.power_override,
                    **self._expiry_fields(permanent.power_override_until),
                )
            )
        effects.extend(self._power_effects(permanent))
        suppressed = permanent.abilities_suppressed_turn == turn
        if not suppressed:
            for keyword, expires in permanent.temporary_keywords.items():
                if temporary_keyword_active(permanent, keyword, turn):
                    effects.append(
                        self._attributed(
                            permanent,
                            "keyword",
                            match=keyword,
                            value=keyword,
                            **self._expiry_fields(expires),
                        )
                    )
            for keyword, source, controller in static_keyword_grants(
                self, permanent, turn, self._owner_index(permanent)
            ):
                effects.append(
                    self._continuous_effect(
                        "keyword", source, controller, value=keyword
                    )
                )
        if self._named_element_active(permanent):
            effects.append(
                self._attributed(
                    permanent,
                    "element",
                    value=permanent.named_element,
                    duration=END_OF_TURN,
                    expires_turn=turn,
                )
            )
        effects.extend(self._other_effects(permanent))
        return effects

    def _power_effects(self, permanent: Permanent) -> list[AppliedEffect]:
        """``"power"`` rows: recorded temporary bonuses, then continuous grants.

        The temporary rows always sum to ``permanent.power_bonus``: a bonus
        applied without provenance (e.g. set directly) appears as one
        unattributed row for the difference.
        """
        effects: list[AppliedEffect] = []
        bonus = permanent.power_bonus
        records = [
            record for record in permanent.effect_records if record.kind == "power"
        ]
        recorded = sum(record.amount for record in records)
        if records and recorded == bonus:
            effects.extend(records)
        elif bonus:
            effects.extend(records)
            effects.append(
                AppliedEffect(
                    kind="power", amount=bonus - recorded, duration=END_OF_TURN
                )
            )
        effects.extend(self._continuous_power_effects(permanent))
        return effects

    def _continuous_power_effects(self, permanent: Permanent) -> list[AppliedEffect]:
        """One row per (source instance, ``PowerGrant``) currently giving power."""
        effects: list[AppliedEffect] = []
        if _get_registry is None:
            return effects
        registry = _get_registry()
        for index, player in enumerate(self.state.players):
            if not any(candidate is permanent for candidate in player.forwards):
                continue
            opponent = self.state.players[1 - index]
            for source in (*player.forwards, *player.backups, *player.monsters):
                if source.abilities_suppressed_turn == self.state.turn:
                    continue
                script = registry.get(source.card.code)
                if not script:
                    continue
                for grant in script.power_grants:
                    amount = self._power_grant_amount(
                        grant, source, permanent, player, opponent
                    )
                    if amount:
                        effects.append(
                            self._continuous_effect(
                                "power",
                                source,
                                index,
                                amount=amount,
                                basis=self._power_grant_basis(grant, amount),
                            )
                        )
        return effects

    @staticmethod
    def _power_grant_basis(grant, amount: int) -> str | None:
        """Explain a scaled grant's amount, e.g. ``"1000 x 3 Backups"``."""
        nouns = {
            "backups": "Backup",
            "other_forwards": "other Forward",
            "opponent_forwards": "opponent Forward",
            "damage_received": "damage received",
            "count": "matching Character",
            "hand_cards": "card in hand",
        }
        noun = nouns.get(grant.scale or "")
        if noun is None or not grant.amount:
            return None
        count = amount // grant.amount
        if grant.scale == "hand_cards" and count != 1:
            noun = "cards in hand"
        elif grant.scale != "damage_received" and count != 1:
            noun += "s"
        return f"{grant.amount} x {count} {noun}"

    @staticmethod
    def _continuous_effect(
        kind: str, source: Permanent, controller: int, **fields
    ) -> AppliedEffect:
        return AppliedEffect(
            kind=kind,
            source_name=source.card.name,
            source_code=source.card.code,
            source_controller=controller,
            duration=CONTINUOUS,
            source_card=source.card,
            **fields,
        )

    def _expiry_fields(self, expires: int | None) -> dict:
        """``duration``/``expires_turn`` for an engine expiry turn."""
        if expires is None or expires == NO_EXPIRY:
            return {"duration": PERMANENT, "expires_turn": None}
        if expires <= self.state.turn:
            return {"duration": END_OF_TURN, "expires_turn": expires}
        return {"duration": UNTIL_TURN, "expires_turn": expires}

    @staticmethod
    def _attributed(
        permanent: Permanent, kind: str, match: str | None = None, **truth
    ) -> AppliedEffect:
        """Latest provenance record for an active effect, else unattributed.

        ``truth`` (amount/value/duration, read from the engine fields) wins
        over the record, so a record can only add *who* applied it. A
        record's own duration is kept when present (it knows the turn the
        effect was applied, e.g. "until end of turn N").
        """
        wanted = match if match is not None else truth.get("value")
        for record in reversed(permanent.effect_records):
            if record.kind == kind and (wanted is None or record.value == wanted):
                truth.pop("duration", None)
                truth.pop("expires_turn", None)
                return replace(record, **truth)
        return AppliedEffect(kind=kind, **truth)

    def _named_element_active(self, permanent: Permanent) -> bool:
        return (
            permanent.named_element is not None
            and permanent.named_element_turn == self.state.turn
        )

    def _other_effects(self, permanent: Permanent) -> list[AppliedEffect]:
        """Rows for the remaining temporary applied-effect fields."""
        turn = self.state.turn
        this_turn = {"duration": END_OF_TURN, "expires_turn": turn}
        rows: list[tuple[str, str, dict]] = []
        if permanent.cannot_break_turn == turn:
            rows.append((CANNOT_BE_BROKEN, CANNOT_BE_BROKEN, this_turn))
        if permanent.next_damage_zero_turn == turn:
            rows.append((NEXT_DAMAGE_ZERO, NEXT_DAMAGE_ZERO, this_turn))
        for multiplier, min_cost, expires in permanent.damage_multipliers:
            if expires < turn:
                continue
            label = _damage_multiplier_label(multiplier, min_cost)
            rows.append((DAMAGE_MULTIPLIER, label, self._expiry_fields(expires)))
        if permanent.break_zone_removal_turn == turn:
            rows.append(
                (REMOVE_INSTEAD_OF_BREAK_ZONE, REMOVE_INSTEAD_OF_BREAK_ZONE, this_turn)
            )
        if permanent.abilities_suppressed_turn == turn:
            rows.append((LOSES_ABILITIES, LOSES_ABILITIES, this_turn))
        limit = permanent.attack_limit
        if limit is not None and limit != 1:
            label = "Cannot attack" if limit == 0 else f"Can attack {limit} times"
            # Cleanup resets only limits above 1 (see _end_turn).
            expiry = this_turn if limit > 1 else self._expiry_fields(None)
            rows.append((ATTACK_LIMIT, label, expiry))
        if any(granted[2] >= turn for granted in permanent.granted_triggers):
            rows.append((GRANTED_AUTO, GRANTED_AUTO, this_turn))
        gained = [
            granted
            for granted in permanent.granted_abilities
            if granted.expires_turn >= turn
            and permanent.granted_uses_left.get(granted.group, 1) > 0
        ]
        if gained:
            names = ", ".join(
                dict.fromkeys(f"{g.card.name} ({g.card.code})" for g in gained)
            )
            rows.append(
                (GRANTED_SPECIAL, f"Gains Special Ability of {names}", this_turn)
            )
        if permanent.must_block_attacker is not None:
            attacker = permanent.must_block_attacker.card.name
            rows.append((MUST_BLOCK, f"Must block {attacker}", this_turn))
        if permanent.temporary_forward:
            expiry = (
                this_turn
                if permanent.forward_expires_end_of_turn
                else self._expiry_fields(None)
            )
            rows.append((TEMPORARY_FORWARD, TEMPORARY_FORWARD, expiry))
        return [
            self._attributed(permanent, "other", match=match, value=value, **expiry)
            for match, value, expiry in rows
        ]

    def _prune_effect_records(self, permanent: Permanent) -> None:
        """Drop provenance whose effect the end-of-turn cleanup just removed.

        Mirrors the cleanup in :meth:`_end_turn`: power bonuses always reset;
        everything else expires with its recorded expiry turn.
        """
        turn = self.state.turn
        permanent.effect_records[:] = [
            record
            for record in permanent.effect_records
            if record.kind != "power"
            and (
                record.duration == PERMANENT
                or (record.expires_turn is not None and record.expires_turn > turn)
            )
        ]

    def _power_grant_amount(
        self,
        grant,
        source: Permanent,
        permanent: Permanent,
        player: PlayerState,
        opponent: PlayerState,
    ) -> int:
        """Power one ``PowerGrant`` from ``source`` gives ``permanent``."""
        if grant.control_name and not self._controls_name(player, grant.control_name):
            return 0
        if grant.control_category and not self._controls_category(
            player, grant, source
        ):
            return 0
        if grant.require is not None and (
            self.count_spec_matches(grant.require, source, player)
            < grant.require.min_count
        ):
            return 0
        if grant.all_forwards is not None and not all(
            self._spec_matches(grant.all_forwards, forward, source)
            for forward in player.forwards
        ):
            return 0
        if grant.element and grant.element not in self.elements_of(permanent):
            return 0
        if grant.job or grant.card_names:
            # Job and Card Name filters are one any-of test.
            if not (
                (grant.job and self.has_job(permanent, grant.job))
                or any(
                    _card_name_matches(permanent.card, name)
                    for name in grant.card_names
                )
            ):
                return 0
        if grant.exclude_self and permanent is source:
            return 0
        if grant.max_cost is not None and permanent.card.cost > grant.max_cost:
            return 0
        if grant.condition is not None and not condition_met(
            self, self._player_index(player), source, grant.condition
        ):
            return 0
        scale = grant.scale
        if scale is None:
            return grant.amount
        if source is not permanent:
            return 0
        if scale == "self":
            return grant.amount
        if scale == "backups":
            return grant.amount * len(player.backups)
        if scale == "other_forwards":
            return grant.amount * sum(
                target is not permanent for target in player.forwards
            )
        if scale == "opponent_forwards":
            return grant.amount * len(opponent.forwards)
        if scale == "damage_received":
            # "For each point of damage you have received": the controller's
            # Damage Zone size, not damage marked on any Forward.
            return grant.amount * player.damage
        if scale == "count" and grant.count is not None:
            # "For each <spec>, <this> gains +N power" (3-006R King).
            return grant.amount * self.count_spec_matches(grant.count, source, player)
        if scale == "hand_cards":
            # "For each card in your hand" (3-133C Quina).
            return grant.amount * len(player.hand)
        return 0

    def _spec_matches(self, spec, candidate: Permanent, source: Permanent) -> bool:
        """Whether ``candidate`` matches a ``CountSpec`` (scope aside)."""
        if spec.exclude_self and candidate is source:
            return False
        if spec.dull is not None and bool(candidate.dull) != spec.dull:
            return False
        if spec.max_cost is not None and candidate.card.cost > spec.max_cost:
            return False
        if spec.names or spec.jobs:
            if not (
                any(_card_name_matches(candidate.card, name) for name in spec.names)
                or any(self.has_job(candidate, job) for job in spec.jobs)
            ):
                return False
        if spec.categories and not set(spec.categories) & set(
            candidate.card.categories
        ):
            return False
        if spec.elements and not set(spec.elements) & set(self.elements_of(candidate)):
            return False
        return True

    def count_spec_matches(self, spec, source: Permanent, player: PlayerState) -> int:
        """How many Characters match ``spec`` for ``source`` (controlled by
        ``player``): printed "for each ..." counts and "if you control ..."
        thresholds (``scripting.CountSpec``)."""
        index = self._player_index(player)
        scope = spec.scope
        if scope in ("mine", "self"):
            sides = (player,)
        elif scope in ("opponent", "opponents"):
            sides = (self.state.players[1 - index],)
        else:
            sides = tuple(self.state.players)
        kind = spec.kind.lower()
        total = 0
        for side in sides:
            if kind == "forward":
                candidates = side.forwards
            elif kind == "backup":
                candidates = side.backups
            elif kind == "monster":
                candidates = side.monsters
            else:
                candidates = (*side.forwards, *side.backups, *side.monsters)
            total += sum(
                self._spec_matches(spec, candidate, source) for candidate in candidates
            )
        return total

    @staticmethod
    def _controls_category(player: PlayerState, grant, source: Permanent) -> bool:
        """Check "if you control a [Category (X)] <type> [other than <name>]"."""
        if grant.control_type == "Forward":
            candidates = player.forwards
        elif grant.control_type == "Backup":
            candidates = player.backups
        else:
            candidates = (*player.forwards, *player.backups, *player.monsters)
        return any(
            grant.control_category in candidate.card.categories
            and not (
                grant.control_other and share_card_name(candidate.card, source.card)
            )
            for candidate in candidates
        )

    def elements_of(
        self, permanent: Permanent, include_copied: bool = True
    ) -> tuple[str, ...]:
        """Return current Elements: named override, else printed plus gains.

        ``opponent_elements`` scripts (1-103C Kimahri) also gain the current
        Elements of the opponent's Characters; ``include_copied=False`` skips
        that step (used while reading those Characters).

        The named Element is the ``"element"`` row of :meth:`applied_effects`
        (same predicate). ``gained_elements`` come from the card's own
        script (printed text), so they are intrinsic, not applied effects.
        """
        if permanent.named_element is not None and self._named_element_active(
            permanent
        ):
            return (permanent.named_element,)
        card = permanent.card
        if (
            _get_registry is not None
            and card_info(card, _get_registry()).elements == card.elements
        ):
            # Its script adds none, so it has its printed Elements wherever
            # it is and whether or not its abilities are suppressed.
            elements = card.elements
        else:
            elements = self._printed_and_gained_elements(permanent, include_copied)
        if permanent.temporary_elements:
            turn = self.state.turn
            gained = tuple(
                element
                for element, expires in permanent.temporary_elements.items()
                if expires >= turn
            )
            if gained and permanent.abilities_suppressed_turn != turn:
                elements = tuple(dict.fromkeys((*elements, *gained)))
        return elements

    def _printed_and_gained_elements(
        self, permanent: Permanent, include_copied: bool = True
    ) -> tuple[str, ...]:
        """:meth:`elements_of` without named or temporarily gained Elements."""
        players = self.state.players
        # Identity first (the usual case); the equality scan keeps the
        # original ``in`` semantics for a permanent that is not on the field.
        if not any(
            candidate is permanent
            for player in players
            for zone in (player.forwards, player.backups, player.monsters)
            for candidate in zone
        ) and not any(permanent in self._all_permanents(player) for player in players):
            return permanent.card.elements
        if _get_registry is None:
            return permanent.card.elements
        if permanent.abilities_suppressed_turn == self.state.turn:
            return permanent.card.elements
        script = _get_registry().get(permanent.card.code)
        if script is None:
            return permanent.card.elements
        elements = (*permanent.card.elements, *script.gained_elements)
        copied = script.value("opponent_elements")
        if copied is not None and include_copied:
            # "gains Elements of all the Characters opponent controls except
            # <excluded>": their current Elements, read without other copied
            # Elements so two such cards cannot loop.
            excluded = set(_lua_strings(copied["exclude"]))
            owner = self._owner_index(permanent)
            if owner is not None:
                opponent = self.state.players[1 - owner]
                for other in self._all_permanents(opponent):
                    elements += tuple(
                        element
                        for element in self.elements_of(other, include_copied=False)
                        if element not in excluded
                    )
        return tuple(dict.fromkeys(elements))

    def has_job(self, permanent: Permanent, job: str) -> bool:
        """Whether a field permanent has Job ``job`` (case-insensitive).

        Its current Jobs (:meth:`jobs_of`), or every Job for a script with
        ``all_jobs = true`` ("X has all the jobs", 1-081R Bartz). That is a
        field ability: it applies while the card is on the field and has its
        abilities. A card that lost its Jobs (3-100L Exdeath) has none.
        """
        wanted = str(job).strip().lower()
        if wanted in self.jobs_of(permanent):
            return True
        if (
            permanent.named_job is not None
            and permanent.named_job_turn == self.state.turn
        ):
            # The named Job replaces every other Job (2-138L Yuna).
            return False
            return True
        if temporary_keyword_active(permanent, LOSES_JOBS, self.state.turn):
            return False
        if permanent.abilities_suppressed_turn == self.state.turn:
            return False
        if self._owner_index(permanent) is None:
            return False
        return self._script_flag(permanent, "all_jobs")

    def jobs_of(self, permanent: Permanent) -> frozenset[str]:
        """Current Jobs of ``permanent`` (lower-cased).

        The printed Job (or the named Job that replaces it) and Jobs gained
        until end of turn, plus, for a script with ``jobs_of_my_forwards =
        true`` ("Bartz has the Jobs of the Forwards you control", 3-065L),
        the printed Jobs of every other Forward its controller controls,
        while it is on the field with its abilities. A card that "loses its
        Jobs" until end of turn (``LOSES_JOBS``, 3-100L Exdeath) has none.
        """
        turn = self.state.turn
        if temporary_keyword_active(permanent, LOSES_JOBS, turn):
            return frozenset()
        if permanent.named_job is not None and permanent.named_job_turn == turn:
            # "becomes the named Job until the end of the turn" replaces its
            # Jobs (2-138L Yuna).
            return frozenset({permanent.named_job.strip().lower()})
        job = (permanent.card.job or "").strip().lower()
        jobs = {job} if job else set()
        # Jobs gained until the end of the turn (2-087R Hashmal).
        jobs.update(
            gained.strip().lower()
            for gained, expires in permanent.temporary_jobs.items()
            if expires >= turn
        )
        if permanent.abilities_suppressed_turn == turn or not self._script_flag(
            permanent, "jobs_of_my_forwards"
        ):
            return frozenset(jobs)
        owner = self._owner_index(permanent)
        if owner is None:
            return frozenset(jobs)
        for other in self.state.players[owner].forwards:
            if other is permanent or temporary_keyword_active(other, LOSES_JOBS, turn):
                continue
            other_job = (other.card.job or "").strip().lower()
            if other_job:
                jobs.add(other_job)
        return frozenset(jobs)

    def is_broken(self, permanent: Permanent) -> bool:
        return self._is_broken(permanent, None)

    def _is_broken(self, permanent: Permanent, sources) -> bool:
        """:meth:`is_broken`; ``sources`` as for :meth:`_continuous_power`."""
        if permanent.damage <= 0 and not permanent.is_forward:
            # Only a Forward breaks for having no power; anything else needs
            # damage >= power > 0. Skips power_of (pure) for most Backups.
            return False
        power = self._power_of(permanent, sources)
        return (
            permanent.is_forward
            and power <= 0
            or (power > 0 and permanent.damage >= power)
        )

    def _player_index(self, player: PlayerState) -> int:
        """The seat of ``player``, by identity (a value comparison of two
        players compares every card they have)."""
        for index, candidate in enumerate(self.state.players):
            if candidate is player:
                return index
        return self.state.players.index(player)

    def _is_among(self, player: PlayerState, permanent: Permanent) -> bool:
        """``permanent in`` ``player``'s field cards. It nearly always is one
        of them, which identity settles without comparing any fields."""
        return (
            _holds(player.forwards, permanent)
            or _holds(player.backups, permanent)
            or _holds(player.monsters, permanent)
            or permanent in self._all_permanents(player)
        )

    def _all_permanents(self, player: PlayerState) -> Iterable[Permanent]:
        yield from player.forwards
        yield from player.backups
        yield from player.monsters

    @staticmethod
    def _script_for(card_or_permanent: Card | Permanent) -> CardScript | None:
        if _get_registry is None:
            return None
        card = (
            card_or_permanent.card
            if type(card_or_permanent) is Permanent
            else card_or_permanent
        )
        return _get_registry().get(card.code)

    def _script_flag(self, card_or_permanent: Card | Permanent, flag: str) -> bool:
        script = self._script_for(card_or_permanent)
        return bool(script is not None and script.value(flag))

    def _field_script_flag(self, flag: str, controller: int | None = None) -> bool:
        return any(self._field_script_values(flag, controller))

    def _owner_index(self, permanent: Permanent) -> int | None:
        for index, player in enumerate(self.state.players):
            if (
                _holds(player.forwards, permanent)
                or _holds(player.backups, permanent)
                or _holds(player.monsters, permanent)
            ):
                return index
        return None

    def is_protected_from(
        self,
        permanent: Permanent,
        effect: str,
        source: Permanent | Card | None,
        controller: int | None,
    ) -> bool:
        """Whether a Summon/ability may not ``effect`` this permanent.

        ``effect`` is ``"choose"`` (printed "cannot be chosen"), ``"break"``
        ("cannot be broken") or ``"dull"`` ("cannot become dull"). ``source``
        is the Summon card or ability source and ``controller`` the player
        whose Summon/ability it is (``None`` = unknown, so opponent-only
        protection never applies).

        Static protection comes from ``unselectable_by`` (choose) and
        ``effect_protection`` (break/dull) rows on the scripts of unsuppressed
        permanents controlled by the protected permanent's controller. Each
        row may set ``kind`` (``"summon"``/``"ability"``/``"any"``),
        ``opponent`` (only the opponent's Summons/abilities), ``control_name``
        ("if you control ..."), and ``target_name`` / ``target_type`` to
        protect other Characters you control instead of the source itself.
        A temporary ``CANNOT_BE_CHOSEN`` grant blocks every Summon/ability.
        """
        holder = self._owner_index(permanent)
        if holder is None:
            return False
        turn = self.state.turn
        if effect == "choose" and permanent.unselectable_elements:
            named = {
                element
                for element, expires in permanent.unselectable_elements.items()
                if expires >= turn
            }
            if named and named & set(self._source_elements(source)):
                return True
        by_summon = isinstance(source, Card) and source.card_type == "Summon"
        if effect == "choose":
            if temporary_keyword_active(permanent, CANNOT_BE_CHOSEN, turn):
                return True
            if (
                temporary_keyword_active(permanent, CANNOT_BE_CHOSEN_BY_OPPONENT, turn)
                and controller is not None
                and controller != holder
            ):
                return True
            if by_summon and temporary_keyword_active(
                permanent, CANNOT_BE_CHOSEN_BY_SUMMONS, turn
            ):
                return True
        by_backup = isinstance(source, Permanent) and source.is_backup and not by_summon
        player = self.state.players[holder]
        table_key = "unselectable_by" if effect == "choose" else "effect_protection"
        if table_key not in self._field_rows(player):
            return False
        for protector in self._all_permanents(player):
            if protector.abilities_suppressed_turn == turn:
                continue
            script = self._script_for(protector)
            if script is None:
                continue
            table = script.value(table_key)
            if table is None:
                continue
            for _, entry in table.items():
                if effect != "choose" and str(entry["effect"]) != effect:
                    continue
                if not self._protection_covers(player, protector, entry, permanent):
                    continue
                kind = str(entry["kind"] or "any")
                if kind == "summon" and not by_summon:
                    continue
                if kind == "ability" and by_summon:
                    continue
                # "Backup abilities" (3-050L Aerith): abilities of a Backup.
                if kind == "backup" and not by_backup:
                    continue
                # "If <this> is active / dull, ..." (3-064H Trey).
                if entry["if_active"] and permanent.dull:
                    continue
                if entry["if_dull"] and not permanent.dull:
                    continue
                if entry["opponent"] and (controller is None or controller == holder):
                    continue
                during = entry["during"]
                if during == "opponent_turn" and self.state.turn_player == holder:
                    continue
                if during == "your_turn" and self.state.turn_player != holder:
                    continue
                required = entry["control_name"]
                if required and not self._controls_name(player, str(required)):
                    continue
                return True
        return False

    def _source_elements(self, source: Permanent | Card | None) -> tuple[str, ...]:
        """Elements of a Summon card or of an ability's source Character."""
        if isinstance(source, Card):
            return source.elements
        if isinstance(source, Permanent):
            if self._is_on_field(source):
                return self.elements_of(source)
            return source.card.elements
        return ()

    @staticmethod
    def _protection_covers(
        player: PlayerState, protector: Permanent, entry: Any, permanent: Permanent
    ) -> bool:
        """Whether a protection row on ``protector`` covers ``permanent``."""
        target_name = entry["target_name"]
        target_type = entry["target_type"]
        if not target_name and not target_type:
            return permanent is protector
        if target_name and not _card_name_matches(permanent.card, str(target_name)):
            return False
        if target_type:
            zone = {
                "forward": player.forwards,
                "backup": player.backups,
                "monster": player.monsters,
            }.get(str(target_type).lower())
            if zone is None:
                raise ValueError(f"Unknown protection target_type: {target_type!r}")
            if not any(candidate is permanent for candidate in zone):
                return False
        return True

    def filter_target_refs(
        self,
        controller: int,
        refs: tuple[PermanentRef, ...],
        source: Permanent | Card | None,
    ) -> tuple[PermanentRef, ...]:
        """Apply unselectable restrictions and forced-target rules."""
        allowed = tuple(
            ref
            for ref in refs
            if not self.is_protected_from(
                self.resolve_permanent(ref), "choose", source, controller
            )
        )
        forced: list[PermanentRef] = []
        for ref in allowed:
            permanent = self.resolve_permanent(ref)
            owner = self._owner_index(permanent)
            if owner is None or owner == controller:
                continue
            if self._script_flag(permanent, "force_target"):
                forced.append(ref)
        return tuple(forced) if forced else allowed

    def register_break_watch(
        self,
        target: Permanent,
        controller: int,
        source: Permanent,
        card_code: str,
    ) -> None:
        """Watch ``target``: run ``source``'s delayed_break if it breaks this turn.

        Watches are kept per (target, source): a different source watching
        the same target (e.g. Cid Raines and Rygdea both hitting one Forward)
        keeps its own watch; only the same source re-marking the same target
        replaces its earlier watch. Watches from earlier turns are pruned.
        """
        self.delayed_break_watches = [
            watch
            for watch in self.delayed_break_watches
            if watch[0] == self.state.turn
            and not (watch[1] is target and watch[3] is source)
        ]
        self.delayed_break_watches.append(
            (self.state.turn, target, controller, source, card_code)
        )

    def schedule_end_of_turn(
        self, controller: int, source: Permanent | Card, handler
    ) -> None:
        """Generate an "at the end of the turn, ..." delayed auto-ability.

        CR 11.8.17.4-.5: the source/controller are those of the generating
        Summon or ability at resolution; it triggers once, this turn.
        """
        self.end_of_turn_effects.append((self.state.turn, controller, source, handler))

    def _resolve_end_of_turn_effects(self) -> None:
        """Resolve this turn's end-of-turn delayed abilities (CR 9.5.1.1).

        Turn player's first, each in generation order; effects generated
        while resolving (same turn) are resolved in the same pass.
        """
        turn = self.state.turn
        active = self.state.turn_player
        while not self.over:
            due = [entry for entry in self.end_of_turn_effects if entry[0] == turn]
            if not due:
                return
            self.end_of_turn_effects = [
                entry for entry in self.end_of_turn_effects if entry[0] != turn
            ]
            due.sort(key=lambda entry: entry[1] != active)
            for _turn, controller, source, handler in due:
                if self.over:
                    return
                run_lua_effect(self, handler, controller, source)
                self._drain_end_phase_triggers()

    def _drain_end_phase_triggers(self) -> None:
        """Rule processes, then resolve queued auto-abilities (CR 9.5.1.4).

        No Summon or action/special ability can be used in the End Phase, so
        nothing can respond: triggers resolve in stack order even inside
        :meth:`apply`, instead of leaking into the next turn's priority.
        """
        resolver = self.ability_resolver
        while not self.over:
            self._apply_rule_processes()
            if not resolver.stack:
                return
            resolver.resolve_pending(self, resolver.stack.pop())

    def _resolve_break_watches(self, event: CardLeftField) -> None:
        if event.zone != "break_zone":
            return
        matches = [
            watch
            for watch in self.delayed_break_watches
            if watch[0] == self.state.turn and watch[1] is event.source
        ]
        matched = {id(watch) for watch in matches}
        self.delayed_break_watches = [
            watch for watch in self.delayed_break_watches if id(watch) not in matched
        ]
        for _turn, _target, controller, source, code in matches:
            script = self._script_for(source)
            if script is None:
                continue
            handler = script.handlers.get("delayed_break")
            if handler is not None:
                run_lua_effect(self, handler, controller, source, event)

    def _can_attack(self, permanent: Permanent) -> bool:
        if permanent.dull:
            return False
        turn = self.state.turn
        if permanent.temporary_keywords and self._has_temporary_keyword(
            permanent, "Cannot Attack", turn
        ):
            return False
        if permanent.attacked_turn == turn:
            attack_limit = (
                permanent.attack_limit if permanent.attack_limit is not None else 1
            )
            attack_limit = max(attack_limit, self._scripted_attack_limit(permanent))
            if permanent.attacks_this_turn >= attack_limit:
                return False
        if permanent.entered_turn == turn:
            return has_keyword(permanent, "Haste", turn, self)
        return True

    def _scripted_attack_limit(self, permanent: Permanent) -> int:
        """A printed conditional "can attack twice in the same turn".

        ``attack_limit = { amount = 2, condition = {...} }``
        (:func:`condition_met`, checked when the attack is declared; 3-065L
        Bartz). 1 when the script has none, its condition fails, or the
        card has lost its abilities.
        """
        if permanent.abilities_suppressed_turn == self.state.turn:
            return 1
        script = self._script_for(permanent)
        row = script.spec("attack_limit") if script is not None else None
        if not row:
            return 1
        controller = self._owner_index(permanent)
        if controller is None or not condition_met(
            self, controller, permanent, row.get("condition")
        ):
            return 1
        return int(row.get("amount", 2))

    def _cannot_party(self, permanent: Permanent) -> bool:
        """ "<this> cannot form parties" (3-091C Berserker)."""
        return permanent.abilities_suppressed_turn != self.state.turn and (
            self._script_flag(permanent, "cannot_party")
        )

    # ------------------------------------------------------------------
    # Cost payment
    # ------------------------------------------------------------------
    def _cp_from_payment(self, player: PlayerState, payment: Payment) -> list[str]:
        if len(payment.backup_elements) != len(payment.backups):
            raise IllegalAction("Declare the element produced by each Backup")
        if len(payment.discard_elements) != len(payment.discards):
            raise IllegalAction("Declare the element produced by each discarded card")
        cp: list[str] = []
        for index, element in zip(payment.backups, payment.backup_elements):
            if not self._backup_can_produce(player.backups[index], element):
                raise IllegalAction(f"Backup {index} cannot produce {element} CP")
            cp.append(element)
        for index, element in zip(payment.discards, payment.discard_elements):
            if element not in player.hand[index].elements:
                raise IllegalAction(f"Discard {index} cannot produce {element} CP")
            cp.extend([element] * self.rules.cp_per_discard)
        return cp

    def _backup_can_produce(self, backup: Permanent, element: str) -> bool:
        # A Backup produces CP of its current Elements (CR 7.3.3), including
        # gained ones (1-103C Kimahri).
        return element in self.elements_of(backup) or self._script_flag(
            backup, "backup_any_element"
        )

    def _validate_payment(
        self, player: PlayerState, payment: Payment, hand_index: int | None = None
    ) -> None:
        if len(set(payment.backups)) != len(payment.backups):
            raise IllegalAction("Duplicate backup in payment")
        if len(set(payment.discards)) != len(payment.discards):
            raise IllegalAction("Duplicate discard in payment")
        if hand_index is not None and hand_index in payment.discards:
            raise IllegalAction("Cannot discard the card being played")
        if payment.special_discard is not None:
            if not 0 <= payment.special_discard < len(player.hand):
                raise IllegalAction("Special ability discard is not in hand")
            if payment.special_discard == hand_index:
                raise IllegalAction("Cannot discard the card being played")
            if payment.special_discard in payment.discards:
                raise IllegalAction("One card cannot pay both discard costs")
        if payment.sacrifice_backup is not None:
            if not 0 <= payment.sacrifice_backup < len(player.backups):
                raise IllegalAction("No Backup to sacrifice")
            if payment.sacrifice_backup in payment.backups:
                raise IllegalAction("A Backup cannot produce CP and be sacrificed")

        if payment.sacrifice_forward is not None:
            if not 0 <= payment.sacrifice_forward < len(player.forwards):
                raise IllegalAction("No Forward to put into the Break Zone")
        if payment.dull_character is not None:
            zone, index = payment.dull_character
            if zone not in ("forwards", "backups"):
                raise IllegalAction("Only a Forward or Backup can be dulled")
            characters = getattr(player, zone)
            if not 0 <= index < len(characters):
                raise IllegalAction("No Character to dull")
            if characters[index].dull:
                raise IllegalAction("The Character to dull is already dull")
            if zone == "backups" and (
                index in payment.backups or index == payment.sacrifice_backup
            ):
                raise IllegalAction("A Backup cannot pay two costs")
            if zone == "forwards" and index == payment.sacrifice_forward:
                raise IllegalAction("A Forward cannot pay two costs")

        if payment.cost_discard is not None:
            if not 0 <= payment.cost_discard < len(player.hand):
                raise IllegalAction("Ability discard cost is not in hand")
            if payment.cost_discard == hand_index:
                raise IllegalAction("Cannot discard the card being played")
            if payment.cost_discard in payment.discards:
                raise IllegalAction("One card cannot pay both discard costs")
            if payment.cost_discard == payment.special_discard:
                raise IllegalAction("One card cannot pay both discard costs")

        for index in payment.backups:
            if not 0 <= index < len(player.backups):
                raise IllegalAction(f"No backup at index {index}")
            if player.backups[index].dull:
                raise IllegalAction(f"Backup {index} is already dull")
        for index in payment.discards:
            if not 0 <= index < len(player.hand):
                raise IllegalAction(f"No card in hand at index {index}")
            if set(player.hand[index].elements) & LIGHT_DARK:
                raise IllegalAction("Light/Dark cards cannot be discarded for CP")
        if len(payment.backup_elements) != len(payment.backups):
            raise IllegalAction("Declare the element produced by each Backup")
        if len(payment.discard_elements) != len(payment.discards):
            raise IllegalAction("Declare the element produced by each discarded card")
        for index, element in zip(payment.backups, payment.backup_elements):
            if not self._backup_can_produce(player.backups[index], element):
                raise IllegalAction(f"Backup {index} cannot produce {element} CP")
        for index, element in zip(payment.discards, payment.discard_elements):
            if element not in player.hand[index].elements:
                raise IllegalAction(f"Discard {index} cannot produce {element} CP")

    def _is_cp_backup(self, backup: Permanent, spec: PaymentSpec) -> bool:
        """Whether ``backup`` may produce CP for ``spec`` (``cp_backup_element``:
        only Backups of that Element, whatever Element they produce)."""
        return spec.cp_backup_element is None or (
            spec.cp_backup_element in self.elements_of(backup)
        )

    @staticmethod
    def _covers_requirements(spent: Sequence[str], required: Sequence[str]) -> bool:
        available = Counter(spent)
        for element in required:
            if element == "any":
                if not any(available.values()):
                    return False
                chosen = next(key for key, count in available.items() if count)
                available[chosen] -= 1
            elif available[element] > 0:
                available[element] -= 1
            else:
                return False
        return True

    def _can_pay_spec(
        self, spec: PaymentSpec, payment: Payment, player_index: int | None = None
    ) -> bool:
        player = (
            self.active_player()
            if player_index is None
            else self.state.players[player_index]
        )
        try:
            self._validate_payment(player, payment, spec.excluded_hand)
        except IllegalAction:
            return False
        needs_special = (
            spec.special_discard_code is not None
            or spec.special_discard_name is not None
        )
        if needs_special != (payment.special_discard is not None):
            return False
        if payment.special_discard is not None:
            special_card = player.hand[payment.special_discard]
            if not _special_discard_matches(spec, special_card):
                return False
        if spec.excluded_backup in payment.backups:
            return False
        if spec.cp_backup_element is not None and (
            payment.discards
            or any(
                not self._is_cp_backup(player.backups[index], spec)
                for index in payment.backups
            )
        ):
            return False
        if spec.sacrifice_backup != (payment.sacrifice_backup is not None):
            return False
        if (
            payment.sacrifice_backup is not None
            and payment.sacrifice_backup == spec.excluded_sacrifice
        ):
            return False
        if spec.sacrifice_forward != (payment.sacrifice_forward is not None):
            return False
        if spec.discard_cost != (payment.cost_discard is not None):
            return False
        if (
            payment.cost_discard is not None
            and spec.discard_cost_name is not None
            and not _card_name_matches(
                player.hand[payment.cost_discard], spec.discard_cost_name
            )
        ):
            return False
        if (spec.dull_character_name is not None) != (
            payment.dull_character is not None
        ):
            return False
        if payment.dull_character is not None:
            zone, index = payment.dull_character
            dulled = getattr(player, zone)[index]
            if zone == "backups" and index == spec.excluded_backup:
                return False
            if not _card_name_matches(dulled.card, spec.dull_character_name):
                return False
        if spec.x_cost:
            if len(payment.spent_cp) < spec.required_total:
                return False
        elif len(payment.spent_cp) != spec.required_total:
            return False
        if len(payment.spent_cp) == 0:
            return not payment.backups and not payment.discards
        try:
            generated = self._cp_from_payment(player, payment)
        except IllegalAction:
            return False
        available = Counter(generated)
        spent = Counter(payment.spent_cp)
        if any(count > available[element] for element, count in spent.items()):
            return False
        return self._covers_requirements(payment.spent_cp, spec.required_elements)

    def can_pay(
        self, card: Card, payment: Payment, hand_index: int | None = None
    ) -> bool:
        return self._can_pay_spec(
            self.card_payment_spec(card, hand_index),
            payment,
            self.decision_player,
        )

    def can_pay_action(
        self,
        action: Action,
        payment: Payment,
        player_index: int | None = None,
    ) -> bool:
        if player_index is None:
            player_index = self._payer_for(action)
        return self._can_pay_spec(
            self.payment_spec_for_action(action), payment, player_index
        )

    def card_payment_spec(
        self,
        card: Card,
        hand_index: int | None = None,
        player_index: int | None = None,
    ) -> PaymentSpec:
        required_total = 0 if card.cost == 0 else max(card.cost, len(card.elements))
        requirements = (
            ()
            if (
                required_total == 0
                or not self.rules.require_matching_element
                or _is_light_or_dark(card)
            )
            else card.elements
        )
        player = self.state.players[
            self.decision_player if player_index is None else player_index
        ]
        player_index = self._player_index(player)
        script = self._script_for(card)
        if script is not None and script.data is not None:
            reduction = script.value("cost_reduction")
            if reduction is not None:
                required_name = reduction["control_name"]
                condition = reduction["condition"]
                if (
                    not required_name or self._controls_name(player, str(required_name))
                ) and condition_met(self, player_index, None, condition):
                    if reduction["set_to"] is not None:
                        # "the cost for playing X onto the field becomes N"
                        required_total = min(required_total, int(reduction["set_to"]))
                    else:
                        # ``floor = 1``: "(it cannot become 0)" (2-113R Drace).
                        floor = int(reduction["floor"] or 0)
                        required_total = max(
                            min(floor, required_total),
                            required_total - int(reduction["amount"] or 0),
                        )
            per_damage = script.value("cost_reduction_per_damage")
            if per_damage is not None:
                # "reduced by N for each point of damage you have received"
                # (2-081L Gabranth).
                required_total = max(
                    0, required_total - int(per_damage) * player.damage
                )
            per_break_zone = script.value("cost_reduction_per_break_zone")
            if per_break_zone is not None:
                # "reduced by N for each [Job (X)] of different name put into
                # your Break Zone" (2-109H Golbez).
                job = str(per_break_zone["job"] or "").strip().lower()
                names = {
                    card.name
                    for card in player.break_zone
                    if (card.job or "").strip().lower() == job
                }
                required_total = max(
                    0,
                    required_total - int(per_break_zone["amount"] or 1) * len(names),
                )
            per_category = script.value("cost_reduction_per_category")
            if per_category is not None:
                category = str(per_category["category"])
                amount = int(per_category["amount"] or 1)
                reduction_count = sum(
                    category in forward.card.categories for forward in player.forwards
                )
                required_total = max(0, required_total - amount * reduction_count)
        required_total = self._play_cost_reduction(player, card, required_total)
        required_total = self._summon_cost_reduction(player, card, required_total)
        required_total = self._character_cost_reduction(player, card, required_total)
        only = script.value("pay_only_element") if script is not None else None
        if only and required_total:
            # "You can only pay with <Element> CP to play X" (2-007L): every
            # CP of the cost must be of that Element.
            requirements = (str(only),) * required_total
        source_rule = script.spec("cast_cp_from") if script is not None else None
        return PaymentSpec(
            required_total,
            requirements,
            excluded_hand=hand_index,
            cp_backup_element=(str(source_rule["element"]) if source_rule else None),
        )

    def _play_cost_reduction(
        self, player: PlayerState, card: Card, required_total: int
    ) -> int:
        """Apply ``play_cost_reduction`` rows of the player's field Characters.

        "The cost required to play [Card Name (X)] onto the field is reduced
        by N (it cannot become 0)" (3-025C Emina, 3-044C Harley): each row on
        an unsuppressed Character ``player`` controls has ``name`` (``|``
        alternatives), optional ``kind`` and ``amount``; ``floor`` is the
        lowest cost it can reduce to. A floor never raises a cost already
        below it.
        """
        if card.card_type == "Summon" or required_total <= 0:
            return required_total
        for permanent in self._field_rows(player).get("play_cost_reduction", ()):
            if permanent.abilities_suppressed_turn == self.state.turn:
                continue
            for _, row in (
                self._script_for(permanent).value("play_cost_reduction").items()
            ):
                names = [name for name in str(row["name"] or "").split("|") if name]
                if names and not any(_card_name_matches(card, n) for n in names):
                    continue
                kind = row["kind"]
                if kind and card.card_type != str(kind):
                    continue
                amount = int(row["amount"] or 0)
                floor = int(row["floor"] or 0)
                required_total = max(
                    min(floor, required_total), required_total - amount
                )
        return required_total

    def _character_cost_reduction(
        self, player: PlayerState, card: Card, required_total: int
    ) -> int:
        """Apply "the cost required to play your <filter> Forwards onto the
        field is reduced by N" field abilities (2-141H Refia).

        Rows ``character_cost_reduction = { kind, job, amount, floor }`` on
        the player's field cards with their abilities; ``floor = 1`` is "(it
        cannot become 0)".
        """
        if card.card_type == "Summon" or required_total <= 0:
            return required_total
        for row in self._field_script_values(
            "character_cost_reduction", self._player_index(player)
        ):
            kind = row["kind"]
            if kind and str(kind) != card.card_type:
                continue
            job = row["job"]
            if job and (card.job or "").strip().lower() != str(job).strip().lower():
                continue
            floor = int(row["floor"] or 0)
            required_total = max(
                min(floor, required_total), required_total - int(row["amount"] or 0)
            )
        return required_total

    def _summon_cost_reduction(
        self, player: PlayerState, card: Card, required_total: int
    ) -> int:
        """Apply Summon cost increases, then the caster's reductions.

        ``summon_cost_increase = { amount, scope }`` on any unsuppressed field
        permanent raises the cost of Summons cast by ``scope`` (``"opponent"``
        of that permanent's controller, ``"mine"`` or ``"all"``). Increases
        apply first so a reduction's floor ("it cannot become 0") is checked
        against the increased total.
        """
        if card.card_type != "Summon":
            return required_total
        required_total += self._summon_cost_increase(player)
        if required_total <= 0:
            return required_total
        for permanent in self._all_permanents(player):
            script = self._script_for(permanent)
            if script is None:
                continue
            reduction = script.value("summon_cost_reduction")
            if reduction is None:
                continue
            element = reduction["element"]
            if element and str(element) not in card.elements:
                continue
            card_name = reduction["card_name"]
            if card_name and not _card_name_matches(card, str(card_name)):
                continue
            amount = int(reduction["amount"] or 0)
            floor = int(reduction["floor"] or 0)
            # A floor never raises a cost that is already below it.
            required_total = max(min(floor, required_total), required_total - amount)
        return required_total

    def _summon_cost_increase(self, caster: PlayerState) -> int:
        caster_index = self._player_index(caster)
        increase = 0
        for index, holder in enumerate(self.state.players):
            for permanent in self._field_rows(holder).get("summon_cost_increase", ()):
                if permanent.abilities_suppressed_turn == self.state.turn:
                    continue
                entry = self._script_for(permanent).value("summon_cost_increase")
                scope = str(entry["scope"] or "all")
                if scope == "opponent" and index == caster_index:
                    continue
                if scope == "mine" and index != caster_index:
                    continue
                if scope not in ("opponent", "mine", "all"):
                    raise ValueError(f"Unknown summon_cost_increase scope: {scope!r}")
                increase += int(entry["amount"] or 0)
        return increase

    @staticmethod
    def _controls_name(player: PlayerState, name: str) -> bool:
        """Whether ``player`` controls a Character named ``name``.

        ``name`` may list alternatives separated by ``|`` ("if you control
        [Card Name (Galuf)] or [Card Name (Kelger)]", 3-038H Xezat).
        """
        wanted = [part for part in str(name).split("|") if part.strip()]
        return any(
            _card_name_matches(permanent.card, alternative)
            for permanent in (*player.forwards, *player.backups, *player.monsters)
            for alternative in wanted
        )

    def _pay(self, player: PlayerState, payment: Payment) -> None:
        for index in payment.backups:
            player.backups[index].dull = True

    @staticmethod
    def _spend_options(
        generated: list[str], needed, spec: PaymentSpec, required_total: int
    ) -> tuple[tuple[str, ...], ...]:
        """Distinct sorted spends of ``generated`` CP, in first-seen order.

        Empty when ``generated`` holds fewer of a named Element than the
        cost requires (``needed``: element/count pairs).
        """
        if any(generated.count(element) < count for element, count in needed):
            return ()
        if spec.x_cost:
            spend_sizes = range(
                required_total,
                min(
                    len(generated),
                    required_total
                    + (spec.x_max if spec.x_max is not None else len(generated)),
                )
                + 1,
            )
        else:
            spend_sizes = (required_total,)
        # First-seen order: a set's iteration order follows the per-process
        # str hash seed.
        return tuple(
            dict.fromkeys(
                tuple(sorted(generated[token] for token in token_ids))
                for size in spend_sizes
                for token_ids in itertools.combinations(range(len(generated)), size)
            )
        )

    def payment_options_for_spec(
        self,
        spec: PaymentSpec,
        *,
        include_extra_sources: bool = False,
        limit: int | None = None,
        player_index: int | None = None,
    ) -> list[Payment]:
        """Enumerate legal declared payments for agents and headless callers.

        Interactive callers can instead collect sources and spent CP separately,
        allowing deliberate over-generation. The default list keeps generated CP
        close to the exact cost to avoid noisy agent action spaces.
        """
        return [
            Payment(*row)
            for row in self._payment_rows(
                spec,
                include_extra_sources=include_extra_sources,
                limit=limit,
                player_index=player_index,
            )
        ]

    def _payment_rows(
        self,
        spec: PaymentSpec,
        *,
        include_extra_sources: bool = False,
        limit: int | None = None,
        player_index: int | None = None,
    ) -> list[tuple]:
        """:meth:`payment_options_for_spec` as plain tuples of the
        :class:`Payment` fields: a caller that picks one of a few hundred
        builds only that ``Payment(*row)``."""
        player = (
            self.active_player()
            if player_index is None
            else self.state.players[player_index]
        )
        backups = [
            index
            for index, source in enumerate(player.backups)
            if not source.dull
            and index != spec.excluded_backup
            and self._is_cp_backup(source, spec)
        ]
        discards = [
            index
            for index, card in enumerate(player.hand)
            if index != spec.excluded_hand
            and LIGHT_DARK.isdisjoint(card.elements)
            and spec.cp_backup_element is None
        ]
        special_indices: list[int | None] = (
            [
                index
                for index, card in enumerate(player.hand)
                if _special_discard_matches(spec, card) and index != spec.excluded_hand
            ]
            if spec.special_discard_code is not None
            or spec.special_discard_name is not None
            else [None]
        )
        sacrifice_indices: list[int | None] = (
            [
                index
                for index in range(len(player.backups))
                if index != spec.excluded_sacrifice
            ]
            if spec.sacrifice_backup
            else [None]
        )
        cost_discard_indices: list[int | None] = (
            [
                index
                for index, card in enumerate(player.hand)
                if spec.discard_cost_name is None
                or _card_name_matches(card, spec.discard_cost_name)
            ]
            if spec.discard_cost
            else [None]
        )
        # Field costs paid by other Characters: (sacrificed Forward, dulled
        # Character) pairs; a single Forward cannot pay both.
        sacrifice_forward_indices: list[int | None] = (
            list(range(len(player.forwards))) if spec.sacrifice_forward else [None]
        )
        dull_candidates: list[tuple[str, int] | None] = (
            [
                (zone, index)
                for zone in ("forwards", "backups")
                for index, character in enumerate(getattr(player, zone))
                if not character.dull
                and not (zone == "backups" and index == spec.excluded_backup)
                and _card_name_matches(character.card, spec.dull_character_name)
            ]
            if spec.dull_character_name is not None
            else [None]
        )
        field_costs = [
            (sacrificed, dulled)
            for sacrificed in sacrifice_forward_indices
            for dulled in dull_candidates
            if sacrificed is None or dulled != ("forwards", sacrificed)
        ]
        rows: list[tuple] = []
        if not (
            special_indices
            and sacrifice_indices
            and cost_discard_indices
            and field_costs
        ):
            return rows  # a required non-CP cost has no candidate
        cp_per_discard = self.rules.cp_per_discard
        required_total = spec.required_total
        # Generated CP depends only on how many sources are used (a discard
        # adds cp_per_discard CP of any of its Elements). Except for X costs
        # and extra-source listings it must be required_total or one more.
        per_discard = max(cp_per_discard, 0)
        if required_total > len(backups) + per_discard * len(discards):
            # Every source together falls short of the cost, so no Backup
            # count below has a feasible discard count: nothing to list.
            return rows
        # Elements each Backup can produce, read on its first use: a call with
        # a limit may never reach some of them.
        backup_element_options: dict[int, tuple[str, ...]] = {}

        def element_options(index: int) -> tuple[str, ...]:
            found = backup_element_options.get(index)
            if found is None:
                backup = player.backups[index]
                found = backup_element_options[index] = (
                    ANY_CP_ELEMENTS
                    if self._script_flag(backup, "backup_any_element")
                    else tuple(dict.fromkeys(self.elements_of(backup)))
                )
            return found

        discard_element_options = {
            index: tuple(dict.fromkeys(player.hand[index].elements))
            for index in discards
        }
        max_generated = (
            math.inf if include_extra_sources or spec.x_cost else required_total + 1
        )
        only_cp = special_indices == sacrifice_indices == cost_discard_indices == [
            None
        ] and field_costs == [(None, None)]
        for backup_count in range(len(backups) + 1):
            if backup_count > max_generated:
                break  # more Backups only generate more CP
            discard_counts = [
                count
                for count in range(len(discards) + 1)
                if required_total <= backup_count + per_discard * count <= max_generated
            ]
            if not discard_counts:
                continue
            # Every choice of discards and their Elements, with the CP it adds.
            discard_choices = [
                (
                    indices,
                    elements,
                    tuple(
                        element for element in elements for _ in range(cp_per_discard)
                    ),
                )
                for count in discard_counts
                for indices in itertools.combinations(discards, count)
                for elements in itertools.product(
                    *(discard_element_options[index] for index in indices)
                )
            ]
            for backup_indices in itertools.combinations(backups, backup_count):
                for backup_elements in itertools.product(
                    *(element_options(index) for index in backup_indices)
                ):
                    for discard_indices, discard_elements, discarded in discard_choices:
                        for spent_cp in _covering_spends(
                            backup_elements + discarded,
                            spec.required_elements,
                            required_total,
                            spec.x_cost,
                            spec.x_max,
                        ):
                            # Every other _can_pay_spec check holds by
                            # construction here; it only rejects
                            # producing CP and spending none.
                            if not spent_cp and (backup_indices or discard_indices):
                                continue
                            sources = (
                                backup_indices,
                                discard_indices,
                                backup_elements,
                                discard_elements,
                                spent_cp,
                            )
                            if only_cp:
                                rows.append(sources)
                                if limit is not None and len(rows) >= limit:
                                    return rows
                                continue
                            for (
                                special_discard,
                                sacrifice_backup,
                                cost_discard,
                                (sacrifice_forward, dull_character),
                            ) in itertools.product(
                                special_indices,
                                sacrifice_indices,
                                cost_discard_indices,
                                field_costs,
                            ):
                                if (
                                    special_discard is not None
                                    and special_discard in discard_indices
                                ):
                                    continue
                                if sacrifice_backup in backup_indices:
                                    continue
                                if cost_discard is not None and (
                                    cost_discard in discard_indices
                                    or cost_discard == special_discard
                                    or cost_discard == spec.excluded_hand
                                ):
                                    continue
                                if dull_character is not None and (
                                    dull_character == ("backups", sacrifice_backup)
                                    or dull_character[0] == "backups"
                                    and dull_character[1] in backup_indices
                                ):
                                    continue
                                rows.append(
                                    (
                                        *sources,
                                        special_discard,
                                        sacrifice_backup,
                                        cost_discard,
                                        sacrifice_forward,
                                        dull_character,
                                    )
                                )
                                if limit is not None and len(rows) >= limit:
                                    return rows
        return rows

    def payment_options(self, hand_index: int) -> list[Payment]:
        """List declared payments for a card in hand (for non-interactive agents)."""
        payer = self.decision_player
        card = self.state.players[payer].hand[hand_index]
        return self.payment_options_for_spec(
            self.card_payment_spec(card, hand_index, payer),
            limit=256,
            player_index=payer,
        )

    def _payer_for(self, action: Action) -> int:
        """Seat that pays for ``action``: the source's controller or the decider."""
        if isinstance(action, ActivateAbility):
            return action.source.player
        return self.decision_player

    def payment_spec_for_action(self, action: Action) -> PaymentSpec:
        if isinstance(action, PlayCard):
            payer = self.decision_player
            card = self.state.players[payer].hand[action.hand_index]
            return self.card_payment_spec(card, action.hand_index, payer)
        if isinstance(action, ActivateAbility):
            definition = ACTIVATED_ABILITIES.get(action.ability_id)
            source = self.resolve_permanent(action.source)
            lua_ability, granted = lua_ability_for_action(
                self, action.ability_id, source
            )
            if definition is None and lua_ability is None:
                raise IllegalAction(f"Unknown activated ability: {action.ability_id}")
            if granted is not None and granted.free:
                return PaymentSpec(0)
            cp_cost = (
                definition.cp_cost if definition is not None else lua_ability.cp_cost
            )
            special = bool(lua_ability and lua_ability.special_discard)
            excluded_backup = (
                action.source.index if action.source.zone == "backups" else None
            )
            special_alt = (
                lua_ability.special_discard_alt
                if special and lua_ability is not None
                else None
            )
            x_cost = bool(lua_ability and lua_ability.x_cost)
            payer_hand = self.state.players[action.source.player].hand
            return PaymentSpec(
                len(cp_cost),
                tuple(cp_cost),
                excluded_backup=excluded_backup,
                special_discard_name=source.card.name if special else None,
                special_discard_alt=special_alt,
                sacrifice_backup=bool(lua_ability and lua_ability.sacrifice_backup),
                discard_cost=bool(lua_ability and lua_ability.discard_cost),
                **extra_cost_spec(lua_ability, action.source),
                x_cost=x_cost,
                x_max=(
                    max((card.cost for card in payer_hand), default=0)
                    if x_cost
                    else None
                ),
            )
        return PaymentSpec(0)

    def payment_options_for_action(
        self, action: Action, player_index: int | None = None
    ) -> list[Payment]:
        return [
            Payment(*row) for row in self.payment_rows_for_action(action, player_index)
        ]

    def payment_rows_for_action(
        self, action: Action, player_index: int | None = None
    ) -> list[tuple]:
        """:meth:`payment_options_for_action` as tuples of ``Payment`` fields."""
        return self._payment_rows(
            self.payment_spec_for_action(action),
            limit=256,
            player_index=(
                self._payer_for(action) if player_index is None else player_index
            ),
        )

    def ability_payments(
        self,
        cp_cost: Sequence[str],
        excluded_backup: int | None = None,
        special_discard_code: str | None = None,
        special_discard_name: str | None = None,
        sacrifice_backup: bool = False,
        player_index: int | None = None,
        discard_cost: bool = False,
        x_cost: bool = False,
        limit: int | None = None,
        special_discard_alt: tuple[str | None, str | None] | None = None,
        **extra_costs: Any,
    ) -> list[Payment]:
        """Enumerate valid payments for a CP or same-name discard ability cost.

        ``limit`` caps the number of returned payments (default 256); pass
        ``limit=1`` when only checking whether any legal payment exists.
        ``extra_costs`` are further :class:`PaymentSpec` fields (named
        discard, excluded sacrifice, sacrificed Forward, dulled Character).
        """
        payer = self.state.turn_player if player_index is None else player_index
        spec = PaymentSpec(
            len(cp_cost),
            tuple(cp_cost),
            excluded_backup=excluded_backup,
            special_discard_code=special_discard_code,
            special_discard_name=special_discard_name,
            special_discard_alt=special_discard_alt,
            sacrifice_backup=sacrifice_backup,
            discard_cost=discard_cost,
            x_cost=x_cost,
            x_max=(
                max((c.cost for c in self.state.players[payer].hand), default=0)
                if x_cost
                else None
            ),
            **extra_costs,
        )
        return self.payment_options_for_spec(
            spec, limit=limit if limit is not None else 256, player_index=player_index
        )

    def can_pay_ability(
        self,
        cp_cost: Sequence[str],
        payment: Payment,
        excluded_backup: int | None = None,
        special_discard_code: str | None = None,
        special_discard_name: str | None = None,
        sacrifice_backup: bool = False,
        player_index: int | None = None,
        discard_cost: bool = False,
        x_cost: bool = False,
        special_discard_alt: tuple[str | None, str | None] | None = None,
        **extra_costs: Any,
    ) -> bool:
        return self._can_pay_spec(
            PaymentSpec(
                len(cp_cost),
                tuple(cp_cost),
                excluded_backup=excluded_backup,
                special_discard_code=special_discard_code,
                special_discard_name=special_discard_name,
                special_discard_alt=special_discard_alt,
                sacrifice_backup=sacrifice_backup,
                discard_cost=discard_cost,
                x_cost=x_cost,
                **extra_costs,
            ),
            payment,
            player_index,
        )

    def pay_ability(self, payment: Payment, player_index: int | None = None) -> None:
        """Apply the already validated CP and non-CP ability costs."""
        player = (
            self.active_player()
            if player_index is None
            else self.state.players[player_index]
        )
        for index in payment.backups:
            player.backups[index].dull = True
        indices = set(payment.discards)
        if payment.special_discard is not None:
            indices.add(payment.special_discard)
        if payment.cost_discard is not None:
            indices.add(payment.cost_discard)
        for index in sorted(indices, reverse=True):
            card = player.hand.pop(index)
            player.break_zone.append(card)
            self.state.record(f"{card.code} is discarded to pay an ability cost")
        if payment.sacrifice_backup is not None:
            backup = player.backups.pop(payment.sacrifice_backup)
            player.break_zone.append(backup.card)
            self.state.record(
                f"{backup.card.code} is put in the Break Zone to pay an ability cost"
            )
            self._queue_leave_field(
                player, backup, "break_zone", False, was_backup=True
            )
        if payment.dull_character is not None:
            zone, index = payment.dull_character
            dulled = getattr(player, zone)[index]
            dulled.dull = True
            self.state.record(f"{dulled.card.code} is dulled to pay an ability cost")
        if payment.sacrifice_forward is not None:
            forward = player.forwards.pop(payment.sacrifice_forward)
            player.break_zone.append(forward.card)
            self.state.record(
                f"{forward.card.code} is put in the Break Zone to pay an ability cost"
            )
            self._queue_leave_field(
                player, forward, "break_zone", False, was_forward=True
            )

    def resolve_permanent(self, reference: PermanentRef) -> Permanent:
        """Resolve a field reference produced by the ability action API."""
        try:
            player = self.state.players[reference.player]
            zone = getattr(player, reference.zone)
            return zone[reference.index]
        except (AttributeError, IndexError) as error:
            raise IllegalAction(
                "Ability source or target is no longer on the field"
            ) from error

    # ------------------------------------------------------------------
    # Legal actions
    # ------------------------------------------------------------------
    def legal_actions(self) -> list[GameAction]:
        return self._legal_actions()

    def _legal_actions(self, want: GameAction | None = None) -> list[GameAction]:
        """:meth:`legal_actions`; with ``want``, only the entries of its kind.

        :meth:`apply` validates one action, so it asks only for the entries
        that could match it: those of its action type (for a PlayCard, only
        that hand card's), built by the same branches in the same order,
        without the payment checks for everything else.
        """
        if self.over:
            return []
        kind = (
            None
            if want is None
            else next((cls for cls in _ACTION_KINDS if isinstance(want, cls)), None)
        )
        hand_index = want.hand_index if kind is PlayCard else None

        state = self.state
        if state.hand_discard_pending:
            if kind is not None and kind is not DiscardToHandLimit:
                return []
            # 9.5.1.2: the turn player chooses exactly the excess cards.
            hand = state.players[state.turn_player].hand
            excess = len(hand) - self.rules.hand_limit
            return [
                DiscardToHandLimit(indices)
                for indices in itertools.combinations(range(len(hand)), excess)
            ]
        seat = self.decision_player
        phase = state.phase
        step = state.step

        if step is None and (phase is _MAIN_1 or phase is _MAIN_2):
            # CR 9.3.1.5: only the turn player, with an empty stack, deploys
            # Characters (and declares the shortcuts below). Either player may
            # cast Summons / use abilities while holding priority (9.3.1.6-7).
            deploys = seat == state.turn_player and not state.stack
            closing: GameAction = EndTurn() if deploys else Pass()
            actions: list[GameAction] = []
            if kind is None or kind is not type(closing):
                actions = self._priority_actions(
                    seat,
                    kind,
                    hand_index,
                    summons_only=not deploys,
                    attacks=deploys and phase is _MAIN_1,
                )
            if kind is None or kind is type(closing):
                actions.append(closing)
            return actions

        if step is None and phase is _ATTACK:
            # Attack Preparation Step (10.1.1.2): either player may cast a
            # Summon or use an ability; the turn player's Attack is a shortcut
            # for passing until the Attack Declaration Step.
            actions = []
            if kind is not Pass:
                actions = self._priority_actions(
                    seat,
                    kind,
                    hand_index,
                    summons_only=True,
                    attacks=seat == state.turn_player and not state.stack,
                )
            if kind is None or kind is Pass:
                actions.append(Pass())
            return actions

        if step is _ATTACK_DECLARATION:
            # 10.1.4.6 -> 10.1.2: declare another attack or none (no priority).
            actions = self._attacks_of_kind(kind)
            # 10.1.2.1.3: the phase cannot end while a Forward that must
            # attack (2-072C Reddas) can still attack and has not attacked.
            if (kind is None or kind is Pass) and not self._compulsory_attackers():
                actions.append(Pass())
            return actions

        if step in RESPONSE_STEPS:
            # Summons and abilities usable in a response step.
            actions = []
            if kind is not Pass:
                actions = self._priority_actions(
                    seat,
                    kind,
                    hand_index,
                    summons_only=True,
                    attacks=False,
                    window=RESPONSE_WINDOWS[step],
                )
            if kind is None or kind is Pass:
                actions.append(Pass())
            return actions

        if step is _BLOCKER_DECLARATION:
            actions = []
            attacker = state.attacker
            if attacker is None:
                return [Pass()] if kind is None or kind is Pass else []
            forwards = self.opponent().forwards
            turn = state.turn
            # "If possible, it must block [<attacker>] this turn": a Forward
            # that must block and can block this attacker must be the blocker.
            forced = [
                Block(index)
                for index, forward in enumerate(forwards)
                if (
                    forward.must_block_attacker is attacker
                    or temporary_keyword_active(forward, MUST_BLOCK_THIS_TURN, turn)
                )
                and self._is_block_legal(attacker, forward)
            ]
            if not forced:
                # 10.1.3.1.3: Forwards that must block (2-129L Cecil) are the
                # required choice when one can legally block.
                forced = [
                    Block(index)
                    for index, forward in enumerate(forwards)
                    if self._own_flag(forward, "must_block")
                    and self._is_block_legal(attacker, forward)
                ]
            if not forced and any(
                self._own_flag(member, "must_be_blocked")
                for member in self._block_attackers(attacker)
            ):
                # "Opponent must block X if possible" (2-088C Ba'Gamnan): any
                # legal block, but declining is not allowed.
                forced = [
                    Block(index)
                    for index, forward in enumerate(forwards)
                    if self._is_block_legal(attacker, forward)
                ]
            if forced:
                return forced if kind is None or kind is Block else []
            if kind is None or kind is Block:
                actions.extend(
                    Block(index)
                    for index, forward in enumerate(forwards)
                    if self._is_block_legal(attacker, forward)
                )
            if kind is None or kind is ActivateAbility:
                defender = 1 - self.state.turn_player
                actions.extend(
                    activated_actions(self, defender, window="blocker_declaration")
                )
            if kind is None or kind is Pass:
                actions.append(Pass())
            return actions

        return []

    def _priority_actions(
        self,
        seat: int,
        kind: type | None,
        hand_index: int | None,
        *,
        summons_only: bool,
        attacks: bool,
        window: str | None = None,
    ) -> list[GameAction]:
        """Cards from hand, then attacks, then activated abilities: what the
        priority holder can do besides passing. What they can pay with is
        worked out once for all of it, and only if something asks."""
        sources = CpSources(self, self.state.players[seat])
        actions: list[GameAction] = []
        if kind is None or kind is PlayCard:
            actions += self._hand_play_actions(
                seat,
                summons_only=summons_only,
                hand_index=hand_index,
                sources=sources,
            )
        if attacks:
            actions += self._attacks_of_kind(kind)
        if kind is None or kind is ActivateAbility:
            actions += activated_actions(self, seat, window=window, sources=sources)
        return actions

    def _attacks_of_kind(self, kind: type | None) -> list[GameAction]:
        """The attacks and party attacks to list for ``kind`` (None: all)."""
        actions: list[GameAction] = []
        if kind is None or kind is Attack:
            actions += self._attack_actions()
        if kind is None or kind is PartyAttack:
            actions += self._party_attack_actions()
        return actions

    def _compulsory_attackers(self) -> list[Permanent]:
        """Turn player's Forwards that must attack and still can (10.1.2.1.3).

        ``must_attack = true`` scripts ("X must attack at least once per turn
        if possible", 2-072C Reddas) that have not attacked this turn and can
        attack now. Attacking in a party counts as attacking.
        """
        turn = self.state.turn
        return [
            forward
            for forward in self.active_player().forwards
            if forward.attacked_turn != turn
            and self._own_flag(forward, "must_attack")
            and forward.is_forward
            and self._can_attack(forward)
        ]

    def _hand_play_actions(
        self,
        player_index: int,
        summons_only: bool = False,
        hand_index: int | None = None,
        sources: CpSources | None = None,
    ) -> list[PlayCard]:
        """Payable cards ``player_index`` may play from hand right now.

        Main Phases allow every card type; response windows and the Attack
        Phase preparation step allow only Summons (``summons_only``).
        ``hand_index`` checks only that hand card. ``sources`` is the
        player's :class:`CpSources` when the caller already has it.
        """
        player = self.state.players[player_index]
        rules = self.rules
        registry = _get_registry() if _get_registry is not None else None
        if summons_only:
            # Most response windows find no Summon in hand and end here.
            for card in player.hand:
                if card.card_type == "Summon" or card_info(card, registry).back_attack:
                    break
            else:
                return []
        # CR 7.7.4 + official FAQ: normal Backup play cannot place
        # a sixth Backup when five are already controlled. The
        # controller must first reduce Backups. Effects/simultaneous
        # placement still reach _enforce_field_limits (12.4.8).
        backups_full = (
            rules.enforce_field_limits and len(player.backups) >= rules.max_backups
        )
        # Without cost changes on the field, a card's cost depends only on it.
        first, second = self.state.players
        changed_costs = (
            not self._field_rows(player).keys().isdisjoint(FIELD_COST_KEYS)
            or "summon_cost_increase" in self._field_rows(first)
            or "summon_cost_increase" in self._field_rows(second)
        )
        if sources is None:
            sources = CpSources(self, player)
        actions: list[PlayCard] = []
        for index, card in enumerate(player.hand):
            if hand_index is not None and index != hand_index:
                continue
            info = card_info(card, registry)
            if card.card_type != "Summon":
                if summons_only and not info.back_attack:
                    # CR 15.2.5.2: a Character with Back Attack is cast at Summon
                    # timing (any priority in a Main or Attack Phase).
                    continue
                if backups_full and card.card_type == "Backup":
                    continue
                # CR 7.7.3/12.4.6: cannot deploy a duplicate non-generic name
                if self._duplicate_name_blocked(player, card) or (
                    info.light_dark is not None
                    and not self._light_dark_play_allowed(player, card)
                ):
                    continue
            if changed_costs or info.own_cost_rules:
                spec = self.card_payment_spec(card, index, player_index=player_index)
                payable = self._spec_payable(spec, player_index, sources)
            else:
                required = info.requirements if rules.require_matching_element else ()
                need = _single_element_need(required)
                if need is None or rules.cp_per_discard < 1:
                    payable = self._spec_payable(
                        PaymentSpec(info.base_cost, required, excluded_hand=index),
                        player_index,
                        sources,
                    )
                else:
                    payable = sources.can_pay(
                        info.base_cost,
                        *need,
                        rules.cp_per_discard,
                        without_cards=(index,),
                    )
            if payable:
                actions.append(PlayCard(index))
        return actions

    def _spec_payable(
        self, spec: PaymentSpec, player_index: int, sources: CpSources
    ) -> bool:
        """Whether a CP cost without other costs has any payment.

        The same answer as ``payment_options_for_spec(spec, limit=1)``, which
        still decides the costs :class:`CpSources` does not cover.
        """
        need = _single_element_need(spec.required_elements)
        if (
            need is None
            or self.rules.cp_per_discard < 1
            or len(spec.required_elements) > spec.required_total
            or spec.cp_backup_element is not None
        ):
            return bool(
                self.payment_options_for_spec(spec, limit=1, player_index=player_index)
            )
        return sources.can_pay(
            spec.required_total,
            *need,
            self.rules.cp_per_discard,
            without_cards=(spec.excluded_hand,),
        )

    def ability_payable(
        self,
        ability: LuaActivatedAbility,
        controller: int,
        zone: str,
        index: int,
        sources: CpSources | None = None,
    ) -> bool:
        """Whether any payment exists for a Lua ability of a field card.

        The same answer as :meth:`ability_payments` with ``limit=1`` for the
        card at ``zone``/``index`` of ``controller``. Costs that name several
        Elements, put a Forward into the Break Zone or dull a named Character
        are still enumerated.
        """
        player = self.state.players[controller]
        source = getattr(player, zone)[index]
        excluded_backup = index if zone == "backups" else None
        need = _single_element_need(ability.cp_cost)
        if (
            need is None
            or self.rules.cp_per_discard < 1
            or ability.sacrifice_forward
            or ability.dull_character_name
        ):
            special = ability.special_discard
            return bool(
                self.ability_payments(
                    ability.cp_cost,
                    excluded_backup=excluded_backup,
                    special_discard_name=source.card.name if special else None,
                    special_discard_alt=(
                        ability.special_discard_alt if special else None
                    ),
                    sacrifice_backup=ability.sacrifice_backup,
                    player_index=controller,
                    discard_cost=ability.discard_cost,
                    x_cost=ability.x_cost,
                    limit=1,
                    **extra_cost_spec(ability, PermanentRef(controller, zone, index)),
                )
            )
        if sources is None:
            sources = CpSources(self, player)
        # The CP cost by itself; most abilities have no other cost to pay
        # with cards, and those that do cannot be paid if this cannot.
        if not sources.can_pay(
            len(ability.cp_cost),
            *need,
            self.rules.cp_per_discard,
            capped=not ability.x_cost,
            without_backups=(excluded_backup,),
        ):
            return False
        if not (
            ability.special_discard or ability.sacrifice_backup or ability.discard_cost
        ):
            return True
        # One candidate for each cost that is not CP; None: no such cost.
        specials: Sequence[int | None] = (None,)
        if ability.special_discard:
            specials = [
                position
                for position, card in enumerate(player.hand)
                if _card_name_matches(card, source.card.name)
                or _alternative_discard_matches(ability.special_discard_alt, card)
            ]
        sacrifices: Sequence[int | None] = (None,)
        if ability.sacrifice_backup:
            excluded = extra_cost_spec(
                ability, PermanentRef(controller, zone, index)
            ).get("excluded_sacrifice")
            sacrifices = [
                position
                for position in range(len(player.backups))
                if position != excluded
            ]
        discards: Sequence[int | None] = (None,)
        if ability.discard_cost:
            name = ability.discard_cost_name or None
            discards = [
                position
                for position, card in enumerate(player.hand)
                if name is None or _card_name_matches(card, name)
            ]
        if not (specials and sacrifices and discards):
            return False
        return any(
            sources.can_pay(
                len(ability.cp_cost),
                *need,
                self.rules.cp_per_discard,
                capped=not ability.x_cost,
                without_backups={excluded_backup, sacrifice},
                without_cards={special, discard},
            )
            for special in specials
            for sacrifice in sacrifices
            for discard in discards
            if discard is None or discard != special
        )

    def _attack_actions(self) -> list[Attack]:
        return [
            Attack(index)
            for index, forward in enumerate(self.active_player().forwards)
            if forward.is_forward and self._can_attack(forward)
        ]

    def _party_element_requirement_met(self, party: Sequence[Permanent]) -> bool:
        """CR 10.1.2.1 / 15.1.1.9.2, with printed any-Element exceptions."""
        if len(party) < 2:
            return True
        if self._field_script_flag(
            "party_any_element", controller=self.state.turn_player
        ):
            return True
        if any(self._script_flag(member, "party_any_element") for member in party):
            return True

        controlled = list(self.active_player().forwards)
        source_members = [*controlled, *party]
        if any(_printed_party_any_element(member) for member in source_members):
            return True

        restricted_scopes = [
            scope
            for member in source_members
            if (scope := _printed_party_restricted_any_element(member)) is not None
        ]
        for kind, value in restricted_scopes:
            if all(
                (
                    self.has_job(member, value)
                    if kind == "job"
                    else _member_matches_party_scope(member, kind, value)
                )
                for member in party
            ):
                return True

        element_sets = [set(self.elements_of(member)) for member in party]
        shared_elements = element_sets[0].intersection(*element_sets[1:])
        return bool(shared_elements)

    def _attack_phase_start_can_change_elements(
        self, party: Sequence[Permanent]
    ) -> bool:
        if self.state.phase is Phase.ATTACK:
            return False
        forwards = self.active_player().forwards
        if "@attack_phase_start" not in self._field_rows(self.active_player()):
            forwards = ()
        source_members = [*forwards, *party]
        for member in source_members:
            if member.abilities_suppressed_turn == self.state.turn:
                continue
            script = self._script_for(member)
            if script is not None and script.handlers.get("attack_phase_start"):
                return True
        return False

    def _party_may_match_after_attack_phase_start(
        self, party: Sequence[Permanent]
    ) -> bool:
        if self._party_element_requirement_met(party):
            return True
        if (
            self.state.phase is Phase.ATTACK
            or not self._attack_phase_start_can_change_elements(party)
        ):
            return False

        # Shipped Mime (1-173C) names an Element at Attack Phase start.
        source_members = [*self.active_player().forwards, *party]
        mime = next(
            # rules_code: a reprint of 1-173C is the same card (issue #68).
            (member for member in source_members if member.card.rules_code == "1-173C"),
            None,
        )
        if mime is None:
            return False
        candidates = ["Fire", "Ice", "Wind", "Earth", "Lightning", "Water"]
        selector = getattr(self, "element_selector", None)
        chosen = (
            selector(self, self.state.turn_player, mime, candidates)
            if selector is not None
            else candidates[0]
        )
        if chosen not in candidates:
            chosen = candidates[0]

        named_element = mime.named_element
        named_element_turn = mime.named_element_turn
        mime.named_element = chosen
        mime.named_element_turn = self.state.turn
        try:
            return self._party_element_requirement_met(party)
        finally:
            mime.named_element = named_element
            mime.named_element_turn = named_element_turn

    def _party_attack_actions(self) -> list[PartyAttack]:
        """Every party (2+ eligible Forwards) the turn player may declare."""
        forwards = self.active_player().forwards
        eligible = [
            index
            for index, forward in enumerate(forwards)
            if forward.is_forward
            and self._can_attack(forward)
            and not self._cannot_party(forward)
        ]
        if len(eligible) < 2:
            return []
        # What :meth:`_party_element_requirement_met` reads, once for all the
        # parties: whether any party at all is allowed, else each Forward's
        # own exception, Elements and the "<Job/Category> ... of any Element"
        # scopes in play.
        any_party = self._field_script_flag(
            "party_any_element", controller=self.state.turn_player
        ) or any(_printed_party_any_element(forward) for forward in forwards)
        joins_any = {}
        elements = {}
        scopes = []
        if not any_party:
            for index in eligible:
                forward = forwards[index]
                joins_any[index] = self._script_flag(forward, "party_any_element")
                elements[index] = frozenset(self.elements_of(forward))
            scopes = [
                scope
                for forward in forwards
                if (scope := _printed_party_restricted_any_element(forward)) is not None
            ]
        may_change = not any_party and self._attack_phase_start_can_change_elements(())
        actions: list[PartyAttack] = []
        for size in range(2, len(eligible) + 1):
            for combination in itertools.combinations(eligible, size):
                if not (
                    any_party
                    or any(joins_any[index] for index in combination)
                    or frozenset.intersection(
                        *(elements[index] for index in combination)
                    )
                ):
                    # Neither an exception of its own nor a shared Element.
                    if not scopes and not may_change:
                        continue
                    party = [forwards[index] for index in combination]
                    if not self._party_may_match_after_attack_phase_start(party):
                        continue
                actions.append(PartyAttack(combination))
        return actions

    # ------------------------------------------------------------------
    # Applying actions
    # ------------------------------------------------------------------
    def apply(
        self,
        action: GameAction,
        player_index: int | None = None,
        trusted: bool = False,
    ) -> None:
        """Validate and apply ``action``, then settle priority.

        After ``apply`` returns, :meth:`take_settled_actions` hands over the
        next decision's legal actions. With a recorder attached
        (``engine/replay.py``) the accepted action, and every choice made
        while it resolved, is appended to the game's record; a rejected action
        is not.

        ``trusted`` skips the legality checks. It is for a caller that took
        ``action`` from this game's own legal actions (and its payment from
        this game's own payments) with nothing changed since, as a search does
        millions of times. An illegal action then corrupts the game instead of
        raising :class:`IllegalAction`.
        """
        recorder = self.recorder
        if recorder is None or recorder.game is not self:
            return self._apply(action, player_index, trusted)
        with recorder.step("action", action=action, player=self.decision_player):
            return self._apply(action, player_index, trusted)

    def _apply(
        self,
        action: GameAction,
        player_index: int | None = None,
        trusted: bool = False,
    ) -> None:
        self._settled_actions = None
        if not trusted:
            self._check_legal(action, player_index)
        seat = self.decision_player
        state = self.state
        self._in_apply = True
        self._trusted = trusted
        try:
            match action:
                case PlayCard():
                    state.intent = None
                    self._play_card(action)
                case ActivateAbility():
                    state.intent = None
                    resolve_activation(self, action)
                case Attack() | PartyAttack():
                    if state.step is Step.ATTACK_DECLARATION:
                        self._declare(action)
                    else:
                        # Pass priority until the Attack Declaration Step; the
                        # attack is declared there if still legal (10.1.2).
                        state.intent = ("attack", action)
                        self._priority_pass(seat)
                case Block():
                    self._declare_block(action)
                case Pass():
                    self._pass(seat)
                case DiscardToHandLimit():
                    self._discard_to_hand_limit(action)
                case EndTurn():
                    # Pass priority through the rest of the turn; the
                    # opponent still gets each window it can use (11.1.6).
                    state.intent = ("end_turn",)
                    self._priority_pass(seat)
                case _:
                    raise IllegalAction(f"Unknown action: {action!r}")
            # Starts with the rule processes (12.3) of what just happened.
            self._run_priority()
        finally:
            self._in_apply = False
            self._trusted = False

    def _check_legal(self, action: GameAction, player_index: int | None) -> None:
        """Raise :class:`IllegalAction` unless ``action`` may be taken now."""
        if self.over:
            raise IllegalAction("The game is over")
        if player_index is not None and player_index != self.decision_player:
            raise IllegalAction("Action submitted by the wrong player")

        # Only the entries that could match ``action`` (same result as
        # scanning the full list); a party attack is validated below instead.
        legal_actions = (
            [] if isinstance(action, PartyAttack) else self._legal_actions(action)
        )
        if isinstance(action, PlayCard):
            legal = any(
                isinstance(candidate, PlayCard)
                and candidate.hand_index == action.hand_index
                for candidate in legal_actions
            )
            if legal and action.payment is None:
                raise IllegalAction("Payment must be selected before playing the card")
        elif isinstance(action, ActivateAbility):
            legal = any(
                isinstance(candidate, ActivateAbility)
                and candidate.ability_id == action.ability_id
                and candidate.source == action.source
                and candidate.target == action.target
                for candidate in legal_actions
            )
            if legal and not action.payment:
                spec = self.payment_spec_for_action(action)
                if (
                    spec.required_total
                    or spec.special_discard_code
                    or spec.special_discard_name
                    or spec.sacrifice_backup
                ):
                    raise IllegalAction("Payment must be selected before activating")
        elif isinstance(action, PartyAttack):
            # Full legality is re-checked at declaration, after Attack Phase
            # start triggers (e.g. Mime naming an Element) have resolved.
            legal = self._attacks_declarable()
            if legal:
                self._party_precheck(action, raise_errors=True)
        else:
            legal = action in legal_actions
        if not legal:
            raise IllegalAction(f"Illegal action: {action!r}")

    # ------------------------------------------------------------------
    # Priority and the stack (CR 11.1)
    # ------------------------------------------------------------------
    def _attacks_declarable(self) -> bool:
        state = self.state
        if self.decision_player != state.turn_player:
            return False
        if state.step is Step.ATTACK_DECLARATION:
            return True
        return not state.stack and (
            (state.phase is Phase.MAIN_1 and state.step is None)
            or (state.phase is Phase.ATTACK and state.step is None)
        )

    def _party_precheck(self, action: PartyAttack, raise_errors: bool = False) -> bool:
        """Party legality before Attack Phase start triggers (CR 10.1.2.1)."""
        player = self.active_player()
        indices = tuple(action.forward_indices)
        error = None
        if len(indices) < 2 or len(set(indices)) != len(indices):
            error = "A party attack needs two or more distinct Forwards"
        elif any(
            not 0 <= index < len(player.forwards)
            or not player.forwards[index].is_forward
            or not self._can_attack(player.forwards[index])
            for index in indices
        ):
            error = "Every party member must be able to attack"
        elif any(self._cannot_party(player.forwards[index]) for index in indices):
            error = "A party member cannot form parties"
        else:
            party = [player.forwards[index] for index in indices]
            if not self._party_element_requirement_met(
                party
            ) and not self._attack_phase_start_can_change_elements(party):
                error = (
                    "Party members must share the same Element "
                    "unless printed rules permit otherwise"
                )
        if error and raise_errors:
            raise IllegalAction(error)
        return error is None

    def declare_targets(
        self,
        handler: Any,
        controller: int,
        source: Permanent | Card,
        event: Any = None,
        x_value: int = 0,
        paid_power: int | None = None,
    ) -> TargetDeclaration | None:
        """Choose a Summon/ability's targets as it is put on the stack.

        A "choose" is declared on cast/activation (CR 11.3.3, 11.6.5, 11.7.5,
        11.8.9), so the opponent can respond before it resolves; resolution
        replays these choices and only checks they are still valid (11.11.2).
        The effect runs once on a copy of the game, in recording mode, so
        every choice goes through the usual selectors (human, agent, LLM) and
        nothing else happens; the copy is then discarded. An effect that begins
        with its only choice makes it without a copy (:class:`ChoiceProbe`).
        Returns ``None`` (choose on resolution, as "select" effects do,
        11.11.5.1) outside :meth:`apply`, or when the handler's script has no
        target choice to declare.
        """
        registry = _get_registry() if _get_registry is not None else None
        if handler is None or registry is None or not self._in_apply:
            return None
        choice = registry.target_choice(handler)
        if choice == NO_CHOICE:
            return None
        if choice == OTHER_CHOICE:
            return TargetDeclaration()
        if choice == ONE_CHOICE:
            declaration = TargetDeclaration()
            declaration.recording = True
            context = LuaEffectContext(
                self,
                controller,
                source,
                event,
                x_value,
                declaration,
                paid_power=paid_power,
            )
            try:
                handler(ChoiceProbe(context))
            except ChoiceMade:
                pass
            except ActedFirst:
                declaration = None
            except TargetBudgetError:
                raise
            except Exception:  # noqa: BLE001 - choose on resolution instead
                return None
            if declaration is not None:
                declaration.recording = False
                announce_targets(self, declaration, controller, source)
                return declaration
        from .clone import clone, discard

        resolver = self.ability_resolver
        # Selectors (UI, agents) are shared with the copy, never copied.
        memo: dict[int, Any] = {id(self.state.log): []}
        for selector in (
            resolver.target_selector,
            resolver.multi_target_selector,
            self.ex_burst_selector,
            self.discard_selector,
            self.optional_selector,
            self.element_selector,
            self.backup_overflow_selector,
            self.search_choice_selector,
            self.damage_division_selector,
            self.mode_selector,
            self.job_selector,
            self.effect_payment_selector,
            getattr(self, "hand_selector", None),
            self.trigger_order_selector,
        ):
            if selector is not None:
                memo[id(selector)] = selector
        copy, copy_source, copy_event = clone((self, source, event), memo)
        # id(permanent on the copy) -> the real permanent, for every field card.
        originals: dict[int, Permanent] = {}
        for player in self.state.players:
            for zone in ("forwards", "backups", "monsters"):
                for permanent in getattr(player, zone):
                    twin = memo.get(id(permanent))
                    if twin is not None:
                        originals[id(twin)] = permanent

        def real_ref(ref: PermanentRef) -> PermanentRef | None:
            """The same field card's reference on the real game."""
            real = originals.get(id(copy.resolve_permanent(ref)))
            if real is None:  # made while declaring: not on the real game
                return None
            zone = getattr(self.state.players[ref.player], ref.zone)
            return PermanentRef(
                ref.player, ref.zone, next(i for i, p in enumerate(zone) if p is real)
            )

        def ask(select, refs, *args):
            """Offer the real game's players the choice; answer in copy refs."""
            offered = {}
            for ref in refs:
                twin = real_ref(ref)
                if twin is not None:
                    offered[twin] = ref
            if not offered:
                return None if not args else ()
            resolver.target_declinable = copy.ability_resolver.target_declinable
            try:
                picked = select(self, controller, source, tuple(offered), *args)
            finally:
                resolver.target_declinable = False
            if picked is None:
                return None
            if isinstance(picked, PermanentRef):
                return offered[picked]
            return tuple(offered[ref] for ref in picked)

        # Targets are chosen by the real selectors, shown the real game.
        copy.ability_resolver.target_selector = lambda _g, _c, _s, refs: ask(
            resolver.target_selector, refs
        )
        if resolver.multi_target_selector is not None:
            copy.ability_resolver.multi_target_selector = (
                lambda _g, _c, _s, refs, low, high: ask(
                    resolver.multi_target_selector, refs, low, high
                )
            )
        # Any other choice the effect makes (discard, search, "you may") is
        # not a target: it uses the plain defaults and is made on resolution.
        copy.ex_burst_selector = lambda _game, _player, _card: True
        copy.discard_selector = lambda _game, _player, _hand: None
        copy.optional_selector = lambda _game, _player, _source: True
        copy.element_selector = None
        copy.backup_overflow_selector = lambda _game, _player, choices: (
            choices[0] if choices else None
        )
        copy.search_choice_selector = None
        copy.damage_division_selector = None
        copy.trigger_order_selector = None
        copy._in_apply = True  # a nested Summon waits on the stack, as for real
        declaration = TargetDeclaration()
        declaration.recording = True
        real_search = self.search_choice_selector
        if real_search is not None:
            # Break Zone cards are shared with the copy; ask the real seat.
            declaration.card_selector = lambda cards, requirement: real_search(
                self, controller, source, cards, requirement, True
            )
        try:
            try:
                run_lua_effect(
                    copy,
                    handler,
                    controller,
                    copy_source,
                    copy_event,
                    x_value,
                    declaration=declaration,
                    paid_power=paid_power,
                )
            except TargetBudgetError:
                raise
            except Exception:  # noqa: BLE001 - choose on resolution instead
                return None
            declaration.translate(originals)
        finally:
            discard(copy)
        announce_targets(self, declaration, controller, source)
        return declaration

    def push_stack(self, item: StackObject) -> None:
        """Put a cast Summon / activated ability on the stack (11.3.2, 11.6).

        Its controller regains priority (11.3.8, 11.6.11, 11.7.11). Outside
        :meth:`apply` (direct engine calls) it resolves at once.
        """
        if not self._in_apply:
            item.resolve()
            return
        state = self.state
        state.stack.append(item)
        state.response_passed = set()
        state.response_player = item.controller
        state.record(f"{item.label} is put on the stack")

    def _place_triggers(self) -> None:
        """Place the pending triggered auto-abilities on the stack (11.8.7).

        The turn player places all of their pending auto-abilities in the
        order they choose, then the non-turn player all of theirs, whatever
        event each came from. The stack resolves LIFO, so the non-turn
        player's resolve first and each player's own order is reversed.
        Each one declares its targets as it is placed (11.8.9). One whose
        required "choose" has no legal target is removed at once instead,
        with all of its effects, and nobody can respond to it (11.8.4); the
        others are still placed. Auto-abilities triggered while placing wait
        for the next pass of :meth:`_settle_triggers`. Anything placed means
        both players must forfeit priority again before the next resolution.
        """
        resolver = self.ability_resolver
        if not resolver.stack:
            return
        turn = self.state.turn_player
        placed = False
        for controller in (turn, 1 - turn):
            self._order_own_triggers(controller)
            own = [item for item in resolver.stack if item.controller == controller]
            if not own:
                continue
            resolver.stack = [
                item for item in resolver.stack if item.controller != controller
            ]
            for item in own:
                placed = self._place_trigger(item) or placed
        if placed:
            self.state.response_passed = set()

    def _order_own_triggers(self, controller: int) -> None:
        """Let ``controller`` order their own pending auto-abilities (11.8.7).

        Asks :attr:`trigger_order_selector` for two or more, then applies
        the order with :meth:`AbilityResolver.order_own_triggers`.
        """
        resolver = self.ability_resolver
        slots = [
            index
            for index, item in enumerate(resolver.stack)
            if item.controller == controller
        ]
        selector = self.trigger_order_selector
        if len(slots) < 2 or selector is None:
            return
        order = selector(self, controller, tuple(resolver.stack[i] for i in slots))
        if order is None:
            return
        order = [int(position) for position in order]
        if sorted(order) != list(range(len(slots))):
            raise ValueError(
                f"Trigger order must list each of the {len(slots)} "
                f"auto-abilities once: {order!r}"
            )
        resolver.order_own_triggers(
            self, controller, [slots[position] for position in order]
        )

    def _place_trigger(self, item: PendingAbility) -> bool:
        """Declare one auto-ability's targets and put it on the stack.

        Returns False when it was removed instead (no legal target, 11.8.4).
        """
        label = f"{item.source.card.code} {item.source.card.name} auto-ability"
        # Its targets are chosen as it is placed (11.8.9).
        declaration = self.declare_targets(
            item.lua_handler, item.controller, item.source, item.event
        )
        if self._trigger_has_no_target(item, declaration):
            self.state.record(f"{label} has no legal target and is removed")
            return False

        self.state.stack.append(
            StackObject(
                "trigger",
                item.controller,
                label,
                Later(_resolve_trigger, self, item, declaration),
                source=item.source,
                declaration=declaration,
            )
        )
        self.state.record(f"{label} is put on the stack")
        return True

    def _trigger_has_no_target(
        self, item: PendingAbility, declaration: TargetDeclaration | None
    ) -> bool:
        """Whether a required "choose" of ``item`` has no legal target (11.8.4)."""
        if item.lua_handler is not None:
            return declaration is not None and declaration.no_legal_target
        definition = item.definition
        return (
            definition.target_forwards
            and item.target is None
            and not legal_targets(self, item.controller)
        )

    def _settle_triggers(self) -> None:
        """Rule processes, then trigger placement, until neither has work.

        CR 11.1.3-11.1.4, 11.8.7 and 12.3: before anyone gains priority, all
        rule processes are resolved, then the pending auto-abilities are put
        on the stack (turn player's, then non-turn player's); this repeats
        until no rule process and no auto-ability is left.
        """
        resolver = self.ability_resolver
        for _guard in range(10000):
            self._apply_rule_processes()
            if self.over:
                return
            # State-triggered auto-abilities go on the stack too (11.8.18).
            self._check_state_triggers()
            if not resolver.stack:
                return
            self._place_triggers()
        raise RuntimeError("Trigger placement did not settle")

    @contextmanager
    def _holding_triggers(self) -> Iterator[None]:
        """Queue every auto-ability triggered inside the block until it ends.

        Combat damage (First Strike damage included, CR 15.2.3.3) and a
        player's damage with its EX Bursts (6.5.2.1, 11.10.2) finish before
        any auto-ability they trigger is placed. Inside :meth:`apply` these
        wait for the next priority anyway; in direct engine calls they
        resolve when the outermost block ends.
        """
        self._trigger_hold += 1
        try:
            yield
        finally:
            self._trigger_hold -= 1
        if not self.over:
            self.ability_resolver.resolve_all(self)

    @property
    def priority_player(self) -> int | None:
        """The seat holding priority now, or ``None`` outside a priority window.

        CR 11.1: the holder may cast/activate (``PlayCard`` /
        ``ActivateAbility``) or forfeit priority (``Pass``).
        """
        if not self._has_priority_point():
            return None
        state = self.state
        if state.response_player is None:
            return state.turn_player
        return state.response_player

    def _check_state_triggers(self) -> None:
        """Put state-triggered auto-abilities on the stack (CR 11.8.18).

        A script's ``state_trigger = { condition = {...}, on_resolve = fn }``
        triggers whenever its :func:`condition_met` condition holds for its
        controller and it is not already on the stack ("If your opponent
        doesn't control Forwards, put <this> into the Break Zone", 3-142H).
        The condition is checked again on resolution; the card must still be
        on the field with its abilities.
        """
        turn = self.state.turn
        for index, player in enumerate(self.state.players):
            if "state_trigger" not in self._field_rows(player):
                continue
            # Declaring a trigger's targets can change the field ("when
            # chosen" abilities resolve at once), so walk the live zones.
            for permanent in self._all_permanents(player):
                if (
                    permanent.state_trigger_pending
                    or permanent.abilities_suppressed_turn == turn
                ):
                    continue
                script = self._script_for(permanent)
                row = script.spec("state_trigger") if script is not None else None
                if not row or not condition_met(
                    self, index, permanent, row.get("condition")
                ):
                    continue
                self._push_state_trigger(index, permanent, row)

    def _push_state_trigger(
        self, controller: int, permanent: Permanent, row: dict[str, Any]
    ) -> None:
        handler = row.get("on_resolve")
        condition = row.get("condition")
        permanent.state_trigger_pending = True
        declaration = self.declare_targets(handler, controller, permanent)
        self.state.stack.append(
            StackObject(
                "trigger",
                controller,
                f"{permanent.card.code} {permanent.card.name} auto-ability",
                Later(
                    _resolve_state_trigger,
                    self,
                    permanent,
                    handler,
                    condition,
                    declaration,
                ),
                source=permanent,
                declaration=declaration,
            )
        )
        self.state.response_passed = set()
        self.state.record(
            f"{permanent.card.code} {permanent.card.name} auto-ability triggers"
        )

    def _priority_pass(self, seat: int) -> None:
        """``seat`` forfeits priority (11.1.6, 11.1.7)."""
        state = self.state
        state.response_passed.add(seat)
        if 1 - seat not in state.response_passed:
            state.response_player = 1 - seat
            return
        state.response_passed = set()
        if state.stack:
            item = state.stack.pop()
            state.record(f"{item.label} resolves")
            item.resolve()
            state.response_player = state.turn_player  # 11.1.5
            return
        state.response_player = None
        self._end_priority_step()

    def _run_priority(self) -> None:
        """Settle rule processes and triggers, then hand out priority.

        A holder whose only legal action is Pass forfeits automatically, as
        does the turn player while a pass-through shortcut (Attack / End
        turn) is pending and the stack is empty.
        """
        settled = False
        state = self.state
        for _guard in range(100000):
            if state.winner is not None or state.draw:
                return
            if not settled:
                self._settle_triggers()
            if not self._has_priority_point():
                return
            seat = state.response_player
            if seat is None:
                seat = state.response_player = state.turn_player
            if not (state.intent and not state.stack and seat == state.turn_player):
                actions = self.legal_actions()
                # Same test as ``actions == [Pass()]`` (dataclass equality needs
                # the exact class), without building a Pass for each check.
                if len(actions) != 1 or type(actions[0]) is not Pass:
                    # The decision is settled on this exact state: keep the list
                    # for take_settled_actions() so the caller need not rebuild it.
                    self._settled_actions = actions
                    return
            # A pass that only hands priority to the other player changes
            # nothing that rule processes and state triggers read, so what
            # was just settled still is.
            settled = 1 - seat not in state.response_passed
            self._priority_pass(seat)
        raise RuntimeError("Priority loop did not settle")

    def take_settled_actions(self) -> list[GameAction] | None:
        """:meth:`legal_actions` as found at the end of the last :meth:`apply`.

        ``apply`` ends by settling priority, which computes the next
        decision's legal actions. A caller that asks right after ``apply``
        returns, before anything else changes the game, gets that list
        instead of rebuilding it. Returns it once; ``None`` when it was not
        computed (no priority holder, game over) or was already taken.
        """
        actions = getattr(self, "_settled_actions", None)
        self._settled_actions = None
        return actions

    def _end_priority_step(self) -> None:
        """Both players passed with an empty stack: end the phase/step."""
        state = self.state
        if state.phase is Phase.MAIN_1:
            self._begin_attack_phase()  # 9.3.1.2 -> 10.1.1
            state.step = None
        elif state.phase is Phase.ATTACK and state.step is None:
            intent, state.intent = state.intent, None
            if intent and intent[0] == "attack":
                if self._declaration_still_legal(intent[1]):
                    self._declare(intent[1])
                else:
                    state.record("The declared attack is no longer legal")
                    state.step = Step.ATTACK_DECLARATION
            elif self._compulsory_attackers():
                # 10.1.2.1.3: a Forward must attack, so the phase goes on to
                # the Attack Declaration Step instead of ending.
                state.record("A Forward must attack: declare an attack")
                state.step = Step.ATTACK_DECLARATION
            else:
                self._end_attack_phase(keep_end_turn=bool(intent))
        elif state.step is Step.ATTACK_RESPONSE:
            if self._attacking_members():
                state.step = Step.BLOCKER_DECLARATION
            else:
                state.record("The attack ends: no attacking Forward remains")
                self._after_combat()
        elif state.step is Step.BLOCK_RESPONSE:
            if state.blocker is not None:
                self._resolve_combat()
            else:
                self._resolve_unblocked()
            state.step = Step.DAMAGE_RESOLUTION  # 10.1.4.3-4
        elif state.step is Step.DAMAGE_RESOLUTION:
            self._after_combat()
        elif state.phase is Phase.MAIN_2:
            state.intent = None
            self._end_turn()

    def _declaration_still_legal(self, action) -> bool:
        if isinstance(action, Attack):
            return action in self._attack_actions()
        return self._party_precheck(action) and self._party_element_requirement_met(
            [self.active_player().forwards[i] for i in action.forward_indices]
        )

    def _declare(self, action) -> None:
        if isinstance(action, Attack):
            if action not in self._attack_actions():
                raise IllegalAction(f"Illegal action: {action!r}")
            self._declare_attack(action)
        else:
            self._declare_party_attack(action)

    def _end_attack_phase(self, keep_end_turn: bool = False) -> None:
        state = self.state
        state.phase = Phase.MAIN_2
        state.step = None
        state.response_player = None
        state.response_passed = set()
        if keep_end_turn:
            state.intent = ("end_turn",)
        state.record("Attack phase ends")

    def _after_combat(self) -> None:
        """Disband the party and return to Attack Declaration (10.1.4.5-6)."""
        self._clear_combat()
        self.state.step = Step.ATTACK_DECLARATION

    def _play_card(self, action: PlayCard) -> None:
        controller = self.decision_player
        player = self.state.players[controller]
        if action.payment is None:
            raise IllegalAction("Payment must be selected before playing the card")
        card = player.hand[action.hand_index]
        if not self._trusted and not self.can_pay(
            card, action.payment, action.hand_index
        ):
            raise IllegalAction(f"Cannot pay for {card.code}")

        self._pay(player, action.payment)
        discarded_cards = [player.hand[index] for index in action.payment.discards]
        for index in sorted(
            {action.hand_index, *action.payment.discards}, reverse=True
        ):
            player.hand.pop(index)
        player.break_zone.extend(discarded_cards)

        self.state.record(f"{player.name} plays {card.code} {card.name}")

        if card.card_type == "Summon":
            self.cast_summon(player, card, controller)
            return

        permanent = Permanent(
            card,
            dull=card.card_type == "Backup"
            or (
                card.card_type == "Forward"
                and not self._script_flag(card, "enters_undulled")
                and self._field_script_flag("entry_dulls_other_forwards")
            ),
            entered_turn=self.state.turn,
        )
        if card.card_type == "Forward":
            player.forwards.append(permanent)
        elif card.card_type == "Backup":
            player.backups.append(permanent)
        elif card.card_type == "Monster":
            player.monsters.append(permanent)

        self._enforce_field_limits(player)
        if self._script_flag(card, "entry_dulls_other_forwards"):
            for field_player in self.state.players:
                for forward in field_player.forwards:
                    if forward is not permanent:
                        forward.dull = True
        if self._is_among(player, permanent):
            self.ability_resolver.collect(
                self,
                CardEnteredField(
                    self.state.turn_player,
                    permanent,
                    controller=self._player_index(player),
                    from_zone="hand",
                ),
            )
            self.ability_resolver.resolve_all(self)

    def deploy_card(
        self,
        player: PlayerState,
        card: Card,
        *,
        dull: bool = False,
        suppress_auto: bool = False,
        from_zone: str | None = None,
    ) -> Permanent:
        """Put a card onto the field without paying its cost.

        Used by effects that search and play a card. Entry triggers still run
        unless ``suppress_auto`` is set (Golbez's played Forwards).
        ``from_zone`` ("hand", "deck", "break_zone", ...) is reported on the
        entry event ("enters your field other than from your hand", 2-015H;
        "enters the field from the Break Zone", 3-082R Scarmiglione).
        """
        permanent = Permanent(
            card,
            dull=dull
            or card.card_type == "Backup"
            or (
                card.card_type == "Forward"
                and not self._script_flag(card, "enters_undulled")
                and self._field_script_flag("entry_dulls_other_forwards")
            ),
            entered_turn=self.state.turn,
        )
        permanent.auto_abilities_suppressed = bool(suppress_auto)
        if card.card_type == "Forward":
            player.forwards.append(permanent)
        elif card.card_type == "Backup":
            player.backups.append(permanent)
        elif card.card_type == "Monster":
            player.monsters.append(permanent)
        self._enforce_field_limits(player)
        if self._script_flag(card, "entry_dulls_other_forwards"):
            for field_player in self.state.players:
                for forward in field_player.forwards:
                    if forward is not permanent:
                        forward.dull = True
        self.state.record(f"{card.code} is put onto the field")
        if self._is_among(player, permanent):
            self.ability_resolver.collect(
                self,
                CardEnteredField(
                    self.state.turn_player,
                    permanent,
                    controller=self._player_index(player),
                    from_zone=from_zone,
                ),
            )
            self.ability_resolver.resolve_all(self)
        return permanent

    def cast_this_turn(self, controller: int, name: str | None = None) -> bool:
        """True if ``controller`` cast a Summon (named ``name``) this turn."""
        turn = self.state.turn
        return any(
            when == turn
            and who == controller
            and (name is None or _card_name_matches(cast, name))
            for when, who, cast in self.cast_history
        )

    def cast_summon(self, player: PlayerState, card: Card, controller: int) -> None:
        """Move a paid Summon to the stack (11.3.2, 11.3.11).

        Cast triggers (11.3.8) are placed above it at the next priority.
        """
        self.cast_history.append((self.state.turn, controller, card))
        self.ability_resolver.collect(self, SummonCast(controller, card))
        self.ability_resolver.resolve_all(self)
        handler = (
            _get_registry().handler(card.code, "play")
            if _get_registry is not None
            else None
        )
        # "Choose" targets are declared as the Summon is cast (11.3.3).
        declaration = self.declare_targets(handler, controller, card)
        self.push_stack(
            StackObject(
                "summon",
                controller,
                f"{card.code} {card.name} (Summon)",
                Later(_resolve_cast, self, player, card, controller, declaration),
                card=card,
                declaration=declaration,
            )
        )

    def _resolve_summon(
        self,
        player: PlayerState,
        card: Card,
        controller: int | None = None,
        declaration: TargetDeclaration | None = None,
    ) -> None:
        """Run a Summon's effect, then put it in its owner's Break Zone (11.11.10)."""
        if controller is None:
            controller = self.state.turn_player
        handler = (
            _get_registry().handler(card.code, "play")
            if _get_registry is not None
            else None
        )

        if handler is not None:
            run_lua_effect(self, handler, controller, card, declaration=declaration)
        player.break_zone.append(card)

    def _declare_attack(self, action: Attack) -> None:
        player = self.active_player()
        self._begin_attack_phase()
        forward = player.forwards[action.forward_index]

        if forward.attacked_turn != self.state.turn:
            forward.attacks_this_turn = 0
        forward.attacked_turn = self.state.turn
        forward.attacks_this_turn += 1
        if not has_keyword(forward, "Brave", self.state.turn, self):
            forward.dull = True
        self.state.attacker = forward
        self.state.record(f"{player.name} attacks with {forward.card.code}")
        self.ability_resolver.collect(
            self, CardAttacked(self.state.turn_player, forward)
        )
        self.ability_resolver.resolve_all(self)
        self._offer_attack_response()

    def _begin_attack_phase(self) -> None:
        """Enter the Attack Phase and fire its start triggers once (CR 9.4.1)."""
        if self.state.phase is Phase.ATTACK:
            return
        from .abilities import AttackPhaseStart

        self.state.phase = Phase.ATTACK
        self.ability_resolver.collect(self, AttackPhaseStart(self.state.turn_player))
        self.ability_resolver.resolve_all(self)

    def _declare_party_attack(self, action: PartyAttack) -> None:
        player = self.active_player()
        indices = tuple(action.forward_indices)
        if len(indices) < 2 or len(set(indices)) != len(indices):
            raise IllegalAction("A party attack needs two or more distinct Forwards")
        if any(
            not 0 <= index < len(player.forwards)
            or not player.forwards[index].is_forward
            or not self._can_attack(player.forwards[index])
            for index in indices
        ):
            raise IllegalAction("Every party member must be able to attack")
        if any(self._cannot_party(player.forwards[index]) for index in indices):
            raise IllegalAction("A party member cannot form parties")

        party = [player.forwards[index] for index in indices]
        if not self._party_element_requirement_met(party):
            if not self._attack_phase_start_can_change_elements(party):
                raise IllegalAction(
                    "Party members must share the same Element "
                    "unless printed rules permit otherwise"
                )
        self._begin_attack_phase()
        if not self._party_element_requirement_met(party):
            raise IllegalAction(
                "Party members must share the same Element "
                "unless printed rules permit otherwise"
            )

        for member in party:
            if member.attacked_turn != self.state.turn:
                member.attacks_this_turn = 0
            member.attacked_turn = self.state.turn
            member.attacks_this_turn += 1
            if not has_keyword(member, "Brave", self.state.turn, self):
                member.dull = True
        self.state.attacker = party[0]
        self.state.party = party
        codes = ", ".join(member.card.code for member in party)
        self.state.record(f"{player.name} attacks with a party of {codes}")
        for member in party:
            self.ability_resolver.collect(
                self, CardAttacked(self.state.turn_player, member, party=True)
            )
        self.ability_resolver.resolve_all(self)
        self._offer_attack_response()

    def _offer_attack_response(self) -> None:
        """Attack Declaration Step priority (10.1.2.5-6), turn player first."""
        self._open_priority_step(Step.ATTACK_RESPONSE)

    def _open_priority_step(self, step: Step) -> None:
        state = self.state
        state.step = step
        state.response_passed = set()
        state.response_player = state.turn_player

    def _declare_block(self, action: Block) -> None:
        attacker = self.state.attacker
        if attacker is None:
            raise IllegalAction("There is no attacking Forward to block")
        defender = self.opponent()
        blocker = defender.forwards[action.forward_index]
        if not self._is_block_legal(attacker, blocker):
            raise IllegalAction("Forward is not a legal blocker")

        self.state.blocker = blocker
        attacking = self._attacking_members()
        if len(attacking) == 1:
            blocked_label = _forward_label(attacking[0])
        elif attacking:
            blocked_label = "party attack by " + ", ".join(
                _forward_label(member) for member in attacking
            )
        else:
            blocked_label = "attacking Forward"
        self.state.record(f"{_forward_label(blocker)} blocks {blocked_label}")
        from .abilities import CardBlocked

        self.ability_resolver.collect(
            self,
            CardBlocked(
                1 - self.state.turn_player, blocker, attacker, tuple(attacking)
            ),
        )
        self.ability_resolver.resolve_all(self)

        self._open_priority_step(Step.BLOCK_RESPONSE)  # 10.1.3.5-6

    def _pass(self, seat: int | None = None) -> None:
        state = self.state
        seat = self.decision_player if seat is None else seat
        if state.step is Step.BLOCKER_DECLARATION:
            # No block: the Block Declaration Step still gives priority
            # (10.1.3.6) before the unblocked damage (10.1.4.1).
            state.record("No block is declared")
            self._open_priority_step(Step.BLOCK_RESPONSE)
        elif state.step is Step.ATTACK_DECLARATION:
            if self._compulsory_attackers():
                # 10.1.2.1.3: a Forward that must attack still can.
                raise IllegalAction("A Forward must attack this turn if possible")
            self._end_attack_phase()  # 10.1.2.7: no attack declared
        elif self._has_priority_point():
            if (
                state.phase is Phase.ATTACK
                and state.step is None
                and seat == state.turn_player
                and not state.stack
            ):
                state.intent = ("no_attack",)
            self._priority_pass(seat)
        else:
            raise IllegalAction("Nothing to pass")

    def _end_turn(self) -> None:
        state = self.state
        player = self.active_player()

        # 9.5.1.1: "at the end of the turn" delayed auto-abilities resolve
        # before the hand-size discard and before damage / until-end-of-turn
        # effects are removed.
        state.phase = Phase.END
        self._resolve_end_of_turn_effects()
        if self.over:
            return

        # 9.5.1.2: a hand above the limit waits for the turn player to choose
        # the discards (a special action, no stack); cleanup resumes after.
        if len(player.hand) > self.rules.hand_limit:
            state.hand_discard_pending = True
            state.record(
                f"{player.name} must discard "
                f"{len(player.hand) - self.rules.hand_limit} card(s) to the hand limit"
            )
            return
        self._finish_end_turn()

    def _discard_to_hand_limit(self, action: DiscardToHandLimit) -> None:
        state = self.state
        player = self.active_player()
        state.hand_discard_pending = False
        for index in sorted(action.hand_indices, reverse=True):
            card = player.hand.pop(index)
            player.break_zone.append(card)
            state.record(f"{player.name} discards {card.code} {card.name}")
        self._finish_end_turn()

    def _finish_end_turn(self) -> None:
        """Cleanup (9.5.1.3): remove damage/effects, then start the next turn."""
        state = self.state
        for game_player in state.players:
            self._revert_end_of_turn_forwards(game_player)
            for permanent in self._all_permanents(game_player):
                # Most cards carry none of this, so look before changing it.
                if permanent.damage:
                    permanent.damage = 0
                if permanent.power_bonus:
                    permanent.power_bonus = 0
                if permanent.attack_limit and permanent.attack_limit > 1:
                    permanent.attack_limit = 1
                if permanent.must_block_attacker is not None:
                    permanent.must_block_attacker = None
                if permanent.power_override_until == state.turn:
                    permanent.power_override = None
                    permanent.power_override_until = None
                if permanent.named_element_turn == state.turn:
                    permanent.named_element = None
                    permanent.named_element_turn = None
                if permanent.abilities_used_turn is not None:
                    permanent.abilities_used_turn = None
                if permanent.abilities_suppressed_turn == state.turn:
                    permanent.abilities_suppressed_turn = None
                if permanent.once_per_turn_used:
                    permanent.once_per_turn_used.clear()
                if permanent.damage_multipliers:
                    permanent.damage_multipliers = [
                        grant
                        for grant in permanent.damage_multipliers
                        if grant[2] > state.turn
                    ]
                if permanent.damaged_by:
                    permanent.damaged_by.clear()
                if permanent.granted_triggers:
                    permanent.granted_triggers[:] = [
                        granted
                        for granted in permanent.granted_triggers
                        if granted[2] > state.turn
                    ]
                if permanent.granted_abilities:
                    permanent.granted_abilities[:] = [
                        granted
                        for granted in permanent.granted_abilities
                        if granted.expires_turn > state.turn
                    ]
                if permanent.granted_uses_left:
                    live_groups = {g.group for g in permanent.granted_abilities}
                    permanent.granted_uses_left = {
                        group: left
                        for group, left in permanent.granted_uses_left.items()
                        if group in live_groups
                    }
                if permanent.temporary_keywords:
                    permanent.temporary_keywords = {
                        keyword: expires
                        for keyword, expires in permanent.temporary_keywords.items()
                        if expires > state.turn or expires == NO_EXPIRY
                    }
                if permanent.lost_keywords:
                    permanent.lost_keywords = {
                        keyword: when
                        for keyword, when in permanent.lost_keywords.items()
                        if when > state.turn
                    }
                if permanent.unselectable_elements:
                    permanent.unselectable_elements = {
                        element: expires
                        for element, expires in permanent.unselectable_elements.items()
                        if expires > state.turn
                    }
                if permanent.next_damage_reduction:
                    permanent.next_damage_reduction = []
                if permanent.temporary_elements:
                    permanent.temporary_elements = {
                        element: expires
                        for element, expires in permanent.temporary_elements.items()
                        if expires > state.turn
                    }
                if permanent.temporary_jobs:
                    permanent.temporary_jobs = {
                        job: expires
                        for job, expires in permanent.temporary_jobs.items()
                        if expires > state.turn
                    }
                if permanent.named_job_turn == state.turn:
                    permanent.named_job = None
                    permanent.named_job_turn = None
                if permanent.power_double_turn == state.turn:
                    permanent.power_double_turn = None
                    permanent.power_double_sources = None
                if permanent.effect_records:
                    self._prune_effect_records(permanent)
        self.delayed_break_watches = [
            watch for watch in self.delayed_break_watches if watch[0] > state.turn
        ]
        self.end_of_turn_effects = [
            entry for entry in self.end_of_turn_effects if entry[0] > state.turn
        ]
        self.cast_history = [
            entry for entry in self.cast_history if entry[0] > state.turn
        ]
        self.turn_effects = [
            entry for entry in self.turn_effects if entry[0] > state.turn
        ]

        state.phase = Phase.END
        if state.turn >= self.rules.max_turns:
            state.draw = True
            state.record("Turn limit reached")
            return
        state.turn_player = 1 - state.turn_player
        state.turn += 1
        self._start_turn()

    def _start_turn(self, first: bool = False) -> None:
        state = self.state
        player = self.active_player()

        state.phase = Phase.ACTIVE
        # "The <filter> opponent controls won't activate at the controller's
        # Active Phase" (2-026L Vayne): rows on the other player's field.
        held = self._field_script_values("opponent_no_activate", 1 - state.turn_player)
        for permanent in self._all_permanents(player):
            stays = permanent.frozen or permanent.skip_next_activation
            if stays:
                permanent.frozen = False
                permanent.skip_next_activation = False
            # "X does not activate during the Active Phase" (3-131H Ghido).
            if (
                stays
                or not permanent.dull
                or self._own_flag(permanent, "no_active_phase_activate")
                or any(self._no_activate_covers(row, permanent) for row in held)
            ):
                continue
            permanent.dull = False

        state.phase = Phase.DRAW
        draw_amount = 2
        if first and self.rules.first_player_draws_one:
            draw_amount = 1
        for _ in range(draw_amount):
            if not player.deck:
                self._lose(state.turn_player)
                return
            player.draw()

        state.phase = Phase.MAIN_1
        for permanent in self._all_permanents(player):
            if permanent.power_double_turn == state.turn:
                # "At the beginning of your next turn's Main Phase 1 ... power
                # will double": grants already in place are doubled.
                permanent.power_double_sources = [
                    source
                    for side in state.players
                    for source in self._all_permanents(side)
                ]
        state.step = None
        state.attacker = None
        state.blocker = None
        state.party = []
        state.response_player = None
        state.response_passed = set()
        state.intent = None
        state.stack.clear()
        state.record(f"Turn for {player.name}")
        # "At the beginning of your Main Phase 1" (placed before priority).
        from .abilities import MainPhaseStart

        self.ability_resolver.collect(self, MainPhaseStart(state.turn_player))
        self.ability_resolver.resolve_all(self)

    @staticmethod
    def _no_activate_covers(row, permanent: Permanent) -> bool:
        kind = row["kind"]
        if kind and str(kind).lower() == "forward" and not permanent.is_forward:
            return False
        if kind and str(kind).lower() == "backup" and not permanent.is_backup:
            return False
        min_cost = row["min_cost"]
        if min_cost is not None and permanent.card.cost < int(min_cost):
            return False
        return True

    # ------------------------------------------------------------------
    # Hand / deck zone effects
    # ------------------------------------------------------------------
    def draw_cards(self, player_index: int, amount: int = 1) -> list[Card]:
        """Draw by effect; a player who must draw from an empty deck loses."""
        player = self.state.players[player_index]
        drawn: list[Card] = []
        for _ in range(max(0, int(amount))):
            if not player.deck:
                self.state.record(f"{player.name} cannot draw from an empty deck")
                self._lose(player_index)
                break
            drawn.extend(player.draw(1))
        if drawn:
            self.state.record(f"{player.name} draws {len(drawn)} card(s)")
        return drawn

    # ------------------------------------------------------------------
    # Per-viewer knowledge of hidden cards (issue #19 persist mode)
    # ------------------------------------------------------------------
    def reveal_cards(self, owner: int, zone: str, viewers, cards=None) -> None:
        """Seats ``viewers`` legally see ``cards`` (default: all) in a hidden zone.

        The single entry point for recording knowledge: the cards stay known
        to those viewers only, until each one leaves the zone (CR 7.4). The
        Hand and Main Deck remain hidden Zones (CR 7.6.1); renderers in
        "persist" mode show known cards to their viewer only.
        """
        if zone not in ("hand", "deck"):
            raise ValueError(f"Not a hidden zone: {zone!r}")
        self.state.players[owner].reveal(zone, list(viewers), cards)

    def look_at_hand(self, viewer: int, owner: int) -> int:
        """``viewer`` looks at ``owner``'s whole hand; returns its size."""
        hand = self.state.players[owner].hand
        self.reveal_cards(owner, "hand", (viewer,))
        self.state.record(
            f"{self.state.players[viewer].name} looks at "
            f"{self.state.players[owner].name}'s hand"
        )
        return len(hand)

    def discard_from_hand(self, player_index: int, amount: int = 1) -> int:
        """``player_index`` discards ``amount`` cards they choose from hand.

        The discarding player chooses each card via ``discard_selector``
        (``None`` picks the first card). Fewer cards in hand discard all.
        """
        player = self.state.players[player_index]
        discarded = 0
        for _ in range(max(0, int(amount))):
            if not player.hand:
                break
            index = self.discard_selector(self, player_index, tuple(player.hand))
            if index is None:
                index = 0
            if not 0 <= int(index) < len(player.hand):
                raise ValueError(f"Discard choice out of range: {index!r}")
            card = player.hand.pop(int(index))
            player.break_zone.append(card)
            discarded += 1
            self.state.record(f"{player.name} discards {card.code} {card.name}")
        return discarded

    def mill(self, player_index: int, amount: int = 1) -> list[Card]:
        """Put the top ``amount`` cards of a player's deck into their Break Zone."""
        player = self.state.players[player_index]
        moved: list[Card] = []
        for _ in range(max(0, int(amount))):
            if not player.deck:
                break
            card = player.deck.pop(0)
            player.break_zone.append(card)
            moved.append(card)
        if moved:
            self.state.record(
                f"{player.name} puts the top {len(moved)} card(s) of their deck "
                "into the Break Zone: "
                + ", ".join(f"{card.code} {card.name}" for card in moved)
            )
        return moved

    # ------------------------------------------------------------------
    # Field limits
    # ------------------------------------------------------------------
    def _break(
        self,
        player: PlayerState,
        permanent: Permanent,
        cause: tuple[str | None, int | None] | None = None,
    ) -> None:
        """Break a field permanent. ``cause`` is ``(kind, controller)`` of the
        Summon or ability that broke it (``None``: a rule process/battle)."""
        if permanent.cannot_break_turn == self.state.turn:
            return
        # Only a permanent still on the field can break (CR 11.8.16 reads it
        # just before it leaves); a stale reference must not re-trigger.
        if not any(
            candidate is permanent
            for permanents in (player.forwards, player.backups, player.monsters)
            for candidate in permanents
        ):
            return
        was_backup = permanent in player.backups
        was_monster = permanent in player.monsters
        was_forward = permanent in player.forwards
        for permanents in (player.forwards, player.backups, player.monsters):
            for index, candidate in enumerate(permanents):
                if candidate is permanent:
                    permanents.pop(index)
                    break
        player.break_zone.append(permanent.card)
        self.state.record(f"{permanent.card.code} breaks")
        self._queue_leave_field(
            player,
            permanent,
            "break_zone",
            True,
            was_backup=was_backup,
            was_monster=was_monster,
            was_forward=was_forward,
            cause=cause,
        )

    def _queue_leave_field(
        self,
        player: PlayerState,
        permanent: Permanent,
        zone: str,
        broken: bool,
        was_backup: bool = False,
        was_monster: bool = False,
        was_forward: bool = False,
        cause: tuple[str | None, int | None] | None = None,
    ) -> None:
        """Emit CardLeftField after a permanent has left the field."""
        if (
            zone == "break_zone"
            and permanent.break_zone_removal_turn == self.state.turn
            and permanent.card in player.break_zone
        ):
            # Mandatory per-card replacement ("if it is put from the field
            # into the Break Zone this turn, remove it from the game
            # instead", CR 11.12.5); applied before optional global ones.
            player.break_zone.remove(permanent.card)
            player.removed_from_game.append(permanent.card)
            zone = "removed_from_game"
            self.state.record(
                f"{permanent.card.code} is removed from the game instead of "
                "being put into the Break Zone"
            )
        if zone == "break_zone" and permanent.card.card_type != "Summon":
            if _get_registry is not None:
                registry = _get_registry()
                # "If a Character is put from the field into the Break Zone, you
                # may remove it from the game instead" is global: the source can
                # belong to either player, and that source's controller chooses.
                for source_player in self.state.players:
                    applies = any(
                        (script := registry.get(source.card.code)) is not None
                        and script.replace_break_zone_with_removal
                        for source in (
                            *source_player.forwards,
                            *source_player.backups,
                            *source_player.monsters,
                        )
                    )
                    if applies and self.optional_selector(
                        self, self._player_index(source_player), permanent
                    ):
                        player.break_zone.remove(permanent.card)
                        player.removed_from_game.append(permanent.card)
                        zone = "removed_from_game"
                        break
        try:
            from .abilities import CardLeftField
        except ImportError:
            return
        player_index = self._player_index(player)
        event = CardLeftField(
            player_index,
            permanent,
            permanent.card,
            zone=zone,
            broken=broken,
            was_backup=was_backup,
            was_monster=was_monster,
            was_forward=was_forward,
            cause_kind=cause[0] if cause else None,
            cause_controller=cause[1] if cause else None,
        )
        self.ability_resolver.collect(self, event)
        self.ability_resolver.resolve_all(self)
        self._resolve_break_watches(event)

    def break_permanent(
        self,
        player: PlayerState,
        permanent: Permanent,
        cause: tuple[str | None, int | None] | None = None,
    ) -> None:
        """Break a field permanent (public helper for card scripts)."""
        self._break(player, permanent, cause)

    def _deal_forward_damage(
        self,
        permanent: Permanent,
        amount: int,
        source: str,
        dealers: Sequence[Permanent] = (),
    ) -> int:
        """Deal + log damage received by a Forward, including prevented attempts."""
        requested = int(amount)
        applied = self.deal_damage(
            permanent, requested, source=tuple(dealers), kind="battle"
        )
        if permanent.is_forward:
            source_label = source or "unknown source"
            target_label = _forward_label(permanent)
            self.state.record(
                f"{target_label} takes {applied} damage from {source_label}"
                f" [{requested} requested; {applied} applied]"
            )
        return applied

    @staticmethod
    def _damage_dealers(source) -> tuple[Permanent, ...]:
        """Characters dealing damage: one Permanent, a party, or none."""
        if isinstance(source, Permanent):
            return (source,)
        if isinstance(source, (tuple, list)):
            return tuple(item for item in source if isinstance(item, Permanent))
        return ()

    def _damage_multiplier(
        self, dealers: tuple[Permanent, ...], permanent: Permanent
    ) -> int:
        """Product of "double the damage" replacements of the dealers.

        Printed (script ``damage_replacements``) and granted
        (``Permanent.damage_multipliers``) replacements of every dealing
        Character still on the field with its abilities apply once each
        (CR 11.12.5.5). A party deals its damage as one Forward
        (CR 15.1.1.9.1), so a member's replacement doubles the party's damage.
        """
        if not permanent.is_forward:
            return 1
        turn = self.state.turn
        cost = permanent.card.cost
        factor = 1
        for dealer in dealers:
            if dealer.abilities_suppressed_turn == turn or not self._is_on_field(
                dealer
            ):
                continue
            script = self._script_for(dealer)
            printed = script.damage_replacements if script is not None else ()
            for replacement in printed:
                if replacement.min_cost is None or cost >= replacement.min_cost:
                    factor *= replacement.multiplier
            for multiplier, min_cost, expires in dealer.damage_multipliers:
                if expires >= turn and (min_cost is None or cost >= min_cost):
                    factor *= multiplier
        return factor

    def deal_damage(
        self, permanent: Permanent, amount: int, source=None, kind: str | None = None
    ) -> int:
        """Deal damage to a field permanent; returns the damage applied.

        ``source`` is the dealing Character (a ``Permanent``), a party
        (sequence of Permanents) or a Summon / unknown (no dealer). ``kind``
        says what dealt it: ``"battle"``, ``"summon"``, ``"ability"`` (auto,
        action or field ability, or a Character's EX Burst) or ``"special"``
        (a Special Ability); ``None`` is unknown.

        Replacement effects (CR 11.12.5): a "next damage becomes 0" shield is
        used first, then every other applicable replacement is applied once
        (11.12.5.5) in the order the receiving card's controller chooses
        (11.12.5.7), modelled as the order giving the least damage: receiving
        "becomes 0" / "less than its power becomes 0" / halve / reduce rows,
        the dealers' doubling, and "the damage increases by N" effects.
        Damage a Forward actually takes is remembered per dealer this turn.
        """
        dealers = self._damage_dealers(source)
        if amount <= 0:
            return 0
        turn = self.state.turn
        reductions = [
            reduce for when, reduce in permanent.next_damage_reduction if when == turn
        ]
        permanent.next_damage_reduction = []  # "the next damage" is this one
        if permanent.next_damage_zero_turn == turn:
            permanent.next_damage_zero_turn = None
            return 0
        # Knight (1-165C/1-166C): damage to another Forward forming a party
        # with Knight becomes 0 instead (CR 10.1.4.2.1 replacement effect).
        if (
            self.state.party
            and any(member is permanent for member in self.state.party)
            and any(
                other is not permanent and self._script_flag(other, "party_damage_zero")
                for other in self.state.party
            )
        ):
            return 0
        steps = self._damage_replacements(permanent, dealers, kind, reductions)
        if steps is None:
            return 0
        amount = self._least_damage(int(amount), steps)
        if amount <= 0:
            return 0
        permanent.damage += amount
        if permanent.is_forward:
            for dealer in dealers:
                permanent.damaged_by.append((self.state.turn, dealer))
        return amount

    @staticmethod
    def _least_damage(amount: int, steps: list) -> int:
        """Apply every replacement once, in the order giving the least damage."""
        if not steps:
            return amount
        if len(steps) == 1:
            return max(0, steps[0](amount))
        best = None
        for order in itertools.permutations(steps):
            value = amount
            for step in order:
                value = max(0, step(value))
            best = value if best is None else min(best, value)
        return best

    def _dealer_is(self, dealer: Permanent, card_type: str) -> bool:
        """Whether a dealing Character is (or, once gone, was) ``card_type``."""
        wanted = card_type.lower()
        for player in self.state.players:
            if any(candidate is dealer for candidate in player.backups):
                return wanted == "backup"
            if any(candidate is dealer for candidate in player.forwards):
                return wanted == "forward"
            if any(candidate is dealer for candidate in player.monsters):
                return wanted == "monster"
        return dealer.card.card_type.lower() == wanted

    def _damage_replacements(
        self,
        permanent: Permanent,
        dealers: tuple[Permanent, ...],
        kind: str | None,
        reductions: list[int],
    ) -> list | None:
        """Replacement steps for one damage event; ``None`` = becomes 0.

        Receiving side: ``prevent_damage_below_power`` field flags and turn
        effects (Minwu, 2-139C Larsa, 2-143R Rosa), and ``damage_received``
        rows on the scripts of the receiving permanent's controller's cards:

        .. code-block:: lua

            damage_received = {
                -- effect: "zero" | "halve" (rounded up to 1000) | "reduce"
                { effect = "zero", target = "forwards", dealer_type = "Backup" },
            }

        ``target``: ``"self"`` (default), ``"forwards"`` (Forwards you
        control), ``"other_forwards"`` or ``"characters"``; optional ``job``
        / ``name`` filters on the damaged card, ``dealer_type`` (the dealing
        Character's type), ``kind`` (list of damage kinds), ``while_dull``
        (the damaged card is dull) and ``amount`` (for ``reduce``).

        Dealing side: the dealers' doubling and ``damage_dealt`` rows
        (``{ effect = "zero", to = "forward"|"player"|"any", while_dull }``),
        plus ``damage_increase`` turn effects for Forwards.
        """
        turn = self.state.turn
        steps: list = []
        owner_index = self._owner_index(permanent)
        if owner_index is not None:
            owner = self.state.players[owner_index]
            own_forward = any(candidate is permanent for candidate in owner.forwards)
            below_power = own_forward and (
                self._field_script_flag("prevent_damage_below_power", owner_index)
                or any(
                    entry[1] == owner_index
                    for entry in self.active_turn_effects("prevent_damage_below_power")
                )
            )
            if below_power:
                power = self.power_of(permanent)
                steps.append(lambda value, power=power: 0 if value < power else value)
            for protector in self._all_permanents(owner):
                if protector.abilities_suppressed_turn == turn:
                    continue
                script = self._script_for(protector)
                rows = script.value("damage_received") if script is not None else None
                if rows is None:
                    continue
                for _, row in rows.items():
                    if not self._damage_row_applies(
                        row, protector, permanent, owner, dealers, kind
                    ):
                        continue
                    effect = str(row["effect"] or "zero")
                    if effect == "zero":
                        return None
                    if effect == "halve":
                        steps.append(lambda value: math.ceil(value / 2000) * 1000)
                    elif effect == "reduce":
                        cut = int(row["amount"] or 0)
                        steps.append(lambda value, cut=cut: value - cut)
                    else:
                        raise ValueError(f"Unknown damage_received effect: {effect!r}")
        for cut in reductions:
            steps.append(lambda value, cut=cut: value - cut)
        factor = self._damage_multiplier(dealers, permanent)
        if factor != 1:
            steps.append(lambda value, factor=factor: value * factor)
        if self._dealt_damage_becomes_zero(dealers, "forward"):
            return None
        if permanent.is_forward:
            for entry in self.active_turn_effects("damage_increase"):
                extra = int(entry[3].get("amount", 0))
                steps.append(lambda value, extra=extra: value + extra)
        for change in self._damage_modifier_amounts(permanent, kind):
            steps.append(lambda value, change=change: value + change)
        return steps

    def _damage_modifier_amounts(
        self, permanent: Permanent, kind: str | None
    ) -> list[int]:
        """Signed amounts of the ``damage_modifiers`` rows covering this damage.

        Rows on field Characters with their abilities: ``amount`` (negative
        reduces, "receives N less damage"; positive increases, "the damage
        increases by N instead"), ``turn`` (``"mine"`` / ``"opponent"``,
        whose turn relative to the row's holder), ``from`` (``"effect"`` =
        Summons and abilities, Special Abilities included; ``"battle"``) and
        ``scope``: ``"self"`` (default, the holder), ``"party"`` (the holder
        or a Forward forming a party with it, 3-136C White Mage) or ``"all"``
        (any Forward, 3-016H Palom). Each one is a replacement step of
        :meth:`_damage_replacements`.
        """
        if _get_registry is None or not permanent.is_forward:
            return []
        party = self.state.party
        changes: list[int] = []
        for index in (0, 1):
            for holder, row in self._script_rows("damage_modifiers", index):
                scope = str(row["scope"] or "self")
                if scope == "self":
                    if holder is not permanent:
                        continue
                elif scope == "party":
                    in_party = any(m is holder for m in party) and any(
                        m is permanent for m in party
                    )
                    if holder is not permanent and not in_party:
                        continue
                elif scope != "all":
                    raise ValueError(f"Unknown damage_modifiers scope: {scope!r}")
                whose = row["turn"]
                if whose is not None and (
                    (str(whose) == "mine") != (self.state.turn_player == index)
                ):
                    continue
                source = row["from"]
                if source is not None:
                    by_effect = kind in ("summon", "ability", "special")
                    if str(source) == "effect" and not by_effect:
                        continue
                    if str(source) == "battle" and kind != "battle":
                        continue
                changes.append(int(row["amount"] or 0))
        return changes

    def _script_rows(self, key: str, controller: int):
        """``(holder, row)`` for each row of list ``key`` on ``controller``'s
        field cards with their abilities."""
        player = self.state.players[controller]
        if key not in self._field_rows(player):
            return
        turn = self.state.turn
        for holder in self._all_permanents(player):
            if holder.abilities_suppressed_turn == turn:
                continue
            script = self._script_for(holder)
            rows = script.value(key) if script is not None else None
            for _, row in rows.items() if rows is not None else ():
                yield holder, row

    def _damage_row_applies(
        self,
        row,
        protector: Permanent,
        permanent: Permanent,
        owner: PlayerState,
        dealers: tuple[Permanent, ...],
        kind: str | None,
    ) -> bool:
        """Whether a ``damage_received`` row covers this damage event."""
        target = str(row["target"] or "self")
        if target == "self":
            if permanent is not protector:
                return False
        elif target in ("forwards", "other_forwards"):
            if not any(candidate is permanent for candidate in owner.forwards):
                return False
            if target == "other_forwards" and permanent is protector:
                return False
        elif target != "characters":
            raise ValueError(f"Unknown damage_received target: {target!r}")
        job = row["job"]
        if job and not self.has_job(permanent, str(job)):
            return False
        name = row["name"]
        if name and not _card_name_matches(permanent.card, str(name)):
            return False
        if row["while_dull"] and not permanent.dull:
            return False
        dealer_type = row["dealer_type"]
        if dealer_type and not any(
            self._dealer_is(dealer, str(dealer_type)) for dealer in dealers
        ):
            return False
        kinds = _lua_strings(row["kind"])
        if kinds and kind not in kinds:
            return False
        return True

    def _dealt_damage_becomes_zero(
        self, dealers: tuple[Permanent, ...], target: str
    ) -> bool:
        """A dealer's ``damage_dealt`` row makes its damage 0 (``target``:
        ``"forward"`` or ``"player"``): 2-088C Ba'Gamnan, 2-124H Cagnazzo."""
        turn = self.state.turn
        for dealer in dealers:
            if dealer.abilities_suppressed_turn == turn or not self._is_on_field(
                dealer
            ):
                continue
            script = self._script_for(dealer)
            rows = script.value("damage_dealt") if script is not None else None
            if rows is None:
                continue
            for _, row in rows.items():
                to = str(row["to"] or "any")
                if to not in ("any", target):
                    continue
                if row["while_dull"] and not dealer.dull:
                    continue
                if str(row["effect"] or "zero") == "zero":
                    return True
        return False

    def become_forward(
        self,
        permanent: Permanent,
        power: int | None = None,
        expire_end_of_turn: bool = False,
    ) -> None:
        """Turn a field permanent into a Forward (printed power if not given).

        The permanent keeps its identity, controller and dull state; if it was
        not already a Forward it is appended to its owner's Forward row. Name
        and one-Light/Dark limits are re-checked afterwards. By default the
        conversion lasts; `expire_end_of_turn=True` reverts at end of turn.
        """
        for player in self.state.players:
            for permanents in (player.forwards, player.backups, player.monsters):
                for index, candidate in enumerate(permanents):
                    if candidate is not permanent:
                        continue
                    if permanent.is_forward:
                        pass
                    else:
                        permanents.pop(index)
                        player.forwards.append(permanent)
                    permanent.power_bonus = 0
                    if power is not None:
                        permanent.power_bonus = int(power) - permanent.card.power
                    permanent.temporary_forward = True
                    permanent.forward_expires_end_of_turn = expire_end_of_turn
                    if permanent.card.card_type != "Forward":
                        permanent.forward_restore_zone = permanents
                    else:
                        permanent.forward_restore_zone = None
                    self.state.record(f"{permanent.card.code} becomes a Forward")
                    self._apply_rule_processes()
                    self._enforce_field_limits(player)
                    return

    def _duplicate_name_blocked(self, player: PlayerState, card: Card) -> bool:
        """CR 7.7.3/12.4.6: a non-generic CHARACTER name can't repeat.

        One non-generic Character (Forward/Backup/Monster) per name; generic
        exempt. **Summons are not Characters** (5.2.3.1.1) and aren't on the
        field, so a Summon doesn't count toward the limit nor is a Summon
        blocked by a same-name Character. e.g. Bahamut Forward + Bahamut
        Summon can coexist. (Pending Game Research verification.)
        """
        if not self.rules.enforce_field_limits or card.generic:
            return False
        if card.card_type == "Summon":
            return False
        registry = _get_registry() if _get_registry is not None else None
        # The index holds the names of the non-generic Characters.
        return not field_index(player, registry).names.isdisjoint(
            card_info(card, registry).names
        )

    def _light_dark_play_allowed(self, player: PlayerState, card: Card) -> bool:
        # The limit is on Characters on the field: Summons are not Characters
        # (5.2.3.1.1), so a Light/Dark Summon is cast even while a Light/Dark
        # Character is there (3-145L Ultima / 3-147L Zodiark reduce their cost
        # for exactly that case).
        if card.card_type == "Summon":
            return True
        element = next((value for value in card.elements if value in LIGHT_DARK), None)
        if element is None or self._script_flag(card, "light_dark_exempt"):
            return True
        if any(
            self._script_flag(permanent, "light_dark_limit_exception")
            and element in permanent.card.elements
            for permanent in self._field_rows(player).get(
                "light_dark_limit_exception", ()
            )
        ):
            return True
        return not any(
            element in permanent.card.elements
            for permanent in self._all_permanents(player)
        )

    def _enforce_field_limits(self, player: PlayerState) -> None:
        if not self.rules.enforce_field_limits:
            return

        while len(player.backups) > self.rules.max_backups:
            player_index = next(
                index
                for index, candidate in enumerate(self.state.players)
                if candidate is player
            )
            breakable = [
                permanent
                for permanent in player.backups
                if permanent.cannot_break_turn != self.state.turn
            ]
            if not breakable:
                # No legal Backup can reduce the excess. Never spin forever;
                # callers/printed effects must respect their cannot-break
                # restrictions. The normal max-Backup case always has choices.
                break

            chosen = self.backup_overflow_selector(self, player_index, tuple(breakable))
            if chosen is None:
                chosen = breakable[0]
            if not any(chosen is candidate for candidate in breakable):
                raise IllegalAction(
                    "Backup overflow selection must choose an offered Backup "
                    "that is not protected from breaking"
                )
            self._break(player, chosen)

        all_permanents = [
            *player.forwards,
            *player.backups,
            *player.monsters,
        ]
        # Cards with the generic icon have no one-per-name limit (7.7.3.1);
        # Summons aren't Characters on the field (5.2.3.1.1). Two cards
        # sharing any Card Name (aliases included, 3-034H) are a duplicate.
        named = [
            permanent
            for permanent in all_permanents
            if permanent.card.card_type != "Summon" and not permanent.card.generic
        ]
        names = [card_names(permanent.card) for permanent in named]
        duplicates = (
            [
                permanent
                for permanent in named
                if any(
                    other is not permanent
                    and share_card_name(other.card, permanent.card)
                    for other in named
                )
            ]
            # As many different names as the cards have: none is shared.
            if len(frozenset().union(*names)) != sum(map(len, names))
            else ()
        )
        for permanent in duplicates:
            self._break(player, permanent)

        light_dark = [
            permanent
            for permanent in self._all_permanents(player)
            if not LIGHT_DARK.isdisjoint(permanent.card.elements)
            and not (self._script_flag(permanent, "light_dark_limit_exception"))
        ]
        if len(light_dark) > 1:
            for permanent in light_dark:
                self._break(player, permanent)

    # ------------------------------------------------------------------
    # Combat and damage
    # ------------------------------------------------------------------
    def _attacking_members(self) -> list[Permanent]:
        party = [member for member in self.state.party if self._is_on_field(member)]
        if party:
            return party
        attacker = self.state.attacker
        if attacker is not None and self._is_on_field(attacker):
            return [attacker]
        return []

    def _resolve_combat(self) -> None:
        """Deal battle damage (10.1.4.1-10.1.4.3).

        Auto-abilities triggered by any of it, First Strike damage included,
        are placed only once all of it is dealt (15.2.3.3, 10.1.4.3).
        """
        with self._holding_triggers():
            self._deal_battle_damage()

    def _first_strike_checkpoint(self) -> None:
        """Between First Strike and normal damage (CR 15.2.3.3).

        Rule processes run before the turn player gains this priority
        (11.1.3), so a Forward broken by First Strike damage is put in the
        Break Zone and deals no damage (12.4.5). Nobody can cast a Summon or
        use an ability in this priority, so no window is offered, and the
        auto-abilities it triggered wait until normal damage is dealt.
        """
        self._apply_rule_processes()

    def _deal_battle_damage(self) -> None:
        blocker = self.state.blocker
        members = self._attacking_members()
        if not members:
            return
        if blocker is None:
            self._resolve_unblocked()
            return
        if not self._is_on_field(blocker):
            # CR 10.1.3.2-.3, 10.1.4.1-.2 (+ FAQ [6-088L]): once a blocker is
            # declared the attack stays blocked; with the blocker gone there
            # is no battle damage and no damage to the player.
            self.state.record(
                "The blocking Forward left the field: the attack stays blocked "
                "and deals no damage"
            )
            return

        atk_first = all(
            has_keyword(member, "First Strike", self.state.turn, self)
            for member in members
        )
        blk_first = has_keyword(blocker, "First Strike", self.state.turn, self)

        # Forwards still on the field are still in the battle: First Strike
        # damage breaks a Forward before normal damage, so it deals none
        # (_first_strike_checkpoint), while one that cannot be broken stays.
        def attack_damage_details() -> list[tuple[Permanent, int]]:
            living = [member for member in members if self._is_on_field(member)]
            return [(member, self.power_of(member)) for member in living]

        def attack_damage() -> int:
            return sum(amount for _member, amount in attack_damage_details())

        def attack_damage_source() -> str:
            details = attack_damage_details()
            if not details:
                return "no remaining attacking Forward"
            if len(details) == 1:
                return _forward_label(details[0][0])
            contributions = ", ".join(
                f"{_forward_label(member)} ({amount} power)"
                for member, amount in details
            )
            return f"party attack by {contributions}"

        def attack_dealers() -> tuple[Permanent, ...]:
            return tuple(member for member, _amount in attack_damage_details())

        def blocker_target() -> Permanent | None:
            living = [member for member in members if self._is_on_field(member)]
            return living[0] if living else None

        def blocker_hits() -> None:
            target = blocker_target()
            if target is None or not self._is_on_field(blocker):
                return
            self._deal_forward_damage(
                target, self.power_of(blocker), _forward_label(blocker), (blocker,)
            )

        if atk_first and blk_first:
            self._deal_forward_damage(
                blocker, attack_damage(), attack_damage_source(), attack_dealers()
            )
            blocker_hits()
        elif atk_first:
            self._deal_forward_damage(
                blocker, attack_damage(), attack_damage_source(), attack_dealers()
            )
            self._first_strike_checkpoint()
            if not self.over:
                blocker_hits()  # only if the blocker is still on the field
        elif blk_first:
            blocker_hits()
            self._first_strike_checkpoint()
            if not self.over and attack_damage_details():
                self._deal_forward_damage(
                    blocker, attack_damage(), attack_damage_source(), attack_dealers()
                )
        else:
            self._deal_forward_damage(
                blocker, attack_damage(), attack_damage_source(), attack_dealers()
            )
            blocker_hits()

    def _clear_combat(self) -> None:
        self.state.attacker = None
        self.state.blocker = None
        self.state.party = []
        self.state.step = None
        self.state.response_player = None
        self.state.response_passed = set()
        self.state.intent = None

    def _is_on_field(self, permanent: Permanent) -> bool:
        return self._owner_index(permanent) is not None

    def _resolve_unblocked(self) -> None:
        """Unblocked attack: 1 damage to the defender, then its triggers."""
        with self._holding_triggers():
            self._deal_unblocked_damage()

    def _deal_unblocked_damage(self) -> None:
        defender = self.opponent()
        attacker = self.state.attacker
        party = [member for member in self.state.party if self._is_on_field(member)]
        if party:
            members = party
        elif attacker is not None and self._is_on_field(attacker):
            members = [attacker]
        else:
            return
        self.state.record(f"Unblocked attack on {defender.name}")
        # A party attack deals one point of damage, not one per member (CR 10.1.2).
        dealt = self._damage_player(
            1 - self.state.turn_player, 1, source=tuple(members)
        )
        if not dealt:
            # The damage became 0 (2-088C Ba'Gamnan): nothing was dealt, so
            # "when X deals damage to your opponent" does not trigger.
            return
        from .abilities import CardDamagedOpponent

        for member in members:
            if self._is_on_field(member):
                self.ability_resolver.collect(
                    self, CardDamagedOpponent(self.state.turn_player, member)
                )
                self.ability_resolver.resolve_all(self)

    def damage_player(
        self, player_index: int, amount: int = 1, source: Permanent | None = None
    ) -> int:
        """Deal damage to a player (public helper for card scripts)."""
        return self._damage_player(player_index, amount, source=source)

    def _ex_burst_suppressed(self, dealers: tuple[Permanent, ...], card: Card) -> bool:
        """A dealer's ``suppress_ex_burst_damage`` covers ``card``.

        ``true`` suppresses every card its damage puts in the Damage Zone
        (1-122H Exdeath); ``{ max_cost = N }`` only cards of cost N or less
        (2-118C Arborous Simulacrum).
        """
        turn = self.state.turn
        for dealer in dealers:
            if dealer.abilities_suppressed_turn == turn:
                continue
            script = self._script_for(dealer)
            value = (
                script.value("suppress_ex_burst_damage") if script is not None else None
            )
            if value is None or value is False:
                continue
            if value is True:
                return True
            max_cost = value["max_cost"]
            if max_cost is None or card.cost <= int(max_cost):
                return True
        return False

    def _damage_player(
        self,
        player_index: int,
        amount: int = 1,
        source: Permanent | Sequence[Permanent] | None = None,
    ) -> int:
        """Deal ``amount`` damage to a player, then resolve its EX Bursts.

        Returns the points dealt. ``source`` is the dealing Character or the
        attacking party. A dealer whose ``damage_dealt`` row makes damage to
        players 0 (2-088C Ba'Gamnan, 2-124H Cagnazzo while dull) deals
        nothing. Every point goes to the Damage Zone first, then each
        revealed EX Burst resolves in the order dealt; EX Bursts never use
        the stack and nobody can respond to them (6.5.2.1, 11.10.2).
        Auto-abilities triggered by the damage or by an EX Burst are placed
        only after the last one (11.8.7).
        """
        if self.over or amount <= 0:
            return 0
        with self._holding_triggers():
            return self._deal_player_damage(player_index, amount, source)

    def _deal_player_damage(
        self,
        player_index: int,
        amount: int,
        source: Permanent | Sequence[Permanent] | None,
    ) -> int:
        dealers = self._damage_dealers(source)
        player = self.state.players[player_index]
        if self._dealt_damage_becomes_zero(dealers, "player"):
            self.state.record(f"Damage to {player.name} becomes 0")
            return 0
        burst_cards: list[Card] = []
        dealt = 0
        for _ in range(amount):
            card = player.take_damage()
            if card is None:
                self._win(1 - player_index)
                return dealt
            dealt += 1
            reaches_loss = player.damage >= self.rules.damage_to_lose
            if (
                card.ex_burst
                and not self._ex_burst_suppressed(dealers, card)
                and not (reaches_loss and not self.rules.ex_burst_on_lethal_damage)
            ):
                burst_cards.append(card)
            # CR 6.5.3 ends this damage resolution at the loss threshold.
            if reaches_loss:
                break
        # Field abilities that watch the Damage Zone apply at once (2-074C).
        self._damage_zone_checks()
        # Place the whole damage batch first, then resolve its EX Bursts in
        # the order revealed. EX Bursts are optional and do not use the stack.
        for card in burst_cards:
            self._resolve_ex_burst(player_index, card)
        if dealt:
            from .abilities import PlayerReceivedDamage

            for _ in range(dealt):
                self.ability_resolver.collect(self, PlayerReceivedDamage(player_index))
                self.ability_resolver.resolve_all(self)
        self.state.record(f"{player.name} takes {dealt} damage ({player.damage})")
        if player.damage >= self.rules.damage_to_lose:
            self._win(1 - player_index)
        return dealt

    def _damage_zone_checks(self) -> bool:
        """ "If you have received N points of damage, put X into the Break
        Zone" field abilities (2-074C): ``break_zone_at_damage = N``.

        Applied at once, without the stack (CR 11.9.1, 11.9.3); the card is
        put into the Break Zone, not broken (15.1.1.3.2). True if any moved.
        """
        moved = False
        turn = self.state.turn
        for player in self.state.players:
            for permanent in list(
                self._field_rows(player).get("break_zone_at_damage", ())
            ):
                if permanent.abilities_suppressed_turn == turn:
                    continue
                threshold = self._script_for(permanent).value("break_zone_at_damage")
                if player.damage < int(threshold):
                    continue
                if not any(
                    candidate is permanent for candidate in self._all_permanents(player)
                ):
                    continue
                self.put_permanent_in_break_zone(player, permanent)
                moved = True
        return moved

    def put_permanent_in_break_zone(
        self, player: PlayerState, permanent: Permanent
    ) -> None:
        """Move a field permanent into the Break Zone by effect (not broken)."""
        for zone in (player.forwards, player.backups, player.monsters):
            for index, candidate in enumerate(zone):
                if candidate is permanent:
                    was_backup = zone is player.backups
                    was_monster = zone is player.monsters
                    was_forward = zone is player.forwards
                    zone.pop(index)
                    player.break_zone.append(permanent.card)
                    self.state.record(f"{permanent.card.code} is put in the Break Zone")
                    self._queue_leave_field(
                        player,
                        permanent,
                        "break_zone",
                        False,
                        was_backup=was_backup,
                        was_monster=was_monster,
                        was_forward=was_forward,
                    )
                    return

    def _resolve_ex_burst(self, player_index: int, card: Card) -> bool:
        """Resolve an optional EX Burst immediately, outside the ability stack."""
        if not card.ex_burst or not self.ex_burst_selector(self, player_index, card):
            return False
        if _get_registry is None:
            return False
        registry = _get_registry()
        handler = (
            registry.handler(card.code, "play")
            if card.card_type == "Summon"
            else registry.handler(card.code, "ex_burst")
        )
        if handler is None:
            return False
        self.state.record(f"{card.code} EX Burst resolves")
        run_lua_effect(self, handler, player_index, card)
        return True

    def put_card_in_damage_zone(
        self, player_index: int, card: Card, *, by_damage: bool = False
    ) -> None:
        """Move a card to Damage Zone; only damage-caused placement checks EX.

        Effects that deal damage should pass ``by_damage=True``. A plain zone
        move must not produce an EX Burst.
        """
        self.put_cards_in_damage_zone(player_index, (card,), by_damage=by_damage)

    def put_cards_in_damage_zone(
        self,
        player_index: int,
        cards: Sequence[Card],
        *,
        by_damage: bool = False,
    ) -> None:
        """Place a batch in Damage Zone, then resolve eligible EX Bursts in order."""
        player = self.state.players[player_index]
        batch = tuple(cards)
        player.damage_zone.extend(batch)
        if by_damage:
            for card in batch:
                self._resolve_ex_burst(player_index, card)

    def _revert_end_of_turn_forwards(self, player: PlayerState) -> None:
        """Undo end-of-turn Forward conversions before end-phase cleanup."""
        for permanent in list(player.forwards):
            if not (
                permanent.temporary_forward and permanent.forward_expires_end_of_turn
            ):
                continue
            player.forwards.remove(permanent)
            permanent.temporary_forward = False
            permanent.power_bonus = 0
            permanent.forward_expires_end_of_turn = False
            restore_zone = permanent.forward_restore_zone
            permanent.forward_restore_zone = None
            if restore_zone is not None:
                restore_zone.append(permanent)

    def _apply_rule_processes(self) -> None:
        """Apply break checks and loss conditions before priority (12.3)."""
        if self.over:
            return

        # CR 11.1.3: everything broken at this check breaks simultaneously;
        # repeat while those breaks produce new rule processes.
        while not self.over:
            players = self.state.players
            turn = self.state.turn
            # When no continuous power grant is negative (every shipped
            # script; the registry checks on load), current power is at least
            # ``permanent.power`` (printed or overriding power plus temporary
            # bonus). A permanent whose ``power`` already exceeds its damage
            # then cannot be broken, so its grants need not be read: the same
            # verdict as _is_broken, which nearly every permanent gets this way.
            # The scan only reads the board, so each side's power grant
            # sources are looked up at most once, when a permanent first needs
            # its exact power.
            floor_settles = _power_grants_nonnegative()
            sources = None
            batch = []
            for index, player in enumerate(players):
                for zone in (player.forwards, player.backups, player.monsters):
                    for permanent in zone:
                        damage = permanent.damage
                        card = permanent.card
                        if damage <= 0:
                            if (
                                card.card_type != "Forward"
                                and not permanent.temporary_forward
                            ):
                                continue  # never broken (_is_broken's first case)
                            damage = 0
                        if floor_settles:
                            override = permanent.power_override
                            power = card.power if override is None else override
                            if power + permanent.power_bonus > damage:
                                continue  # power > damage >= 0: not broken
                        if sources is None:
                            sources = [
                                self._continuous_power_sources(side) for side in players
                            ]
                        if (
                            self._is_broken(permanent, sources)
                            and permanent.cannot_break_turn != turn
                        ):
                            batch.append((index, permanent))
            if not batch:
                if (
                    "break_zone_at_damage" in self._field_rows(players[0])
                    or "break_zone_at_damage" in self._field_rows(players[1])
                ) and self._damage_zone_checks():
                    continue
                break
            previous = self.rule_process_leavers
            self.rule_process_leavers = previous + batch
            try:
                for index, broken in batch:
                    self._break(self.state.players[index], broken)
            finally:
                self.rule_process_leavers = previous

        first, second = self.state.players
        limit = self.rules.damage_to_lose
        if len(first.damage_zone) < limit and len(second.damage_zone) < limit:
            return
        defeated = [
            index
            for index, player in enumerate(self.state.players)
            if player.damage >= limit
        ]
        if len(defeated) == 2:
            self.state.draw = True
            self.state.phase = Phase.END
            self.state.record("Both players are defeated; draw")
        elif defeated:
            self._win(1 - defeated[0])

    def _win(self, player_index: int) -> None:
        self.state.winner = player_index
        self.state.phase = Phase.END
        self.state.record(f"{self.state.players[player_index].name} wins")

    def _lose(self, player_index: int) -> None:
        self._win(1 - player_index)

    def play_out(self, agent, max_steps: int = 5000) -> int | None:
        """Play until the game ends; return the winning player index."""
        steps = 0
        while not self.over and steps < max_steps:
            actions = self.legal_actions()
            if not actions:
                break
            self.apply(agent.choose(self, actions))
            steps += 1
        return self.state.winner

    # ------------------------------------------------------------------
    # Debugging
    # ------------------------------------------------------------------
    def render(self) -> str:
        lines = []
        for index, player in enumerate(self.state.players):
            marker = "*" if index == self.state.turn_player else " "
            lines.append(
                f"{marker} {player.name}: hand={len(player.hand)} "
                f"deck={len(player.deck)} damage={player.damage} "
                f"forwards={len(player.forwards)} backups={len(player.backups)} "
                f"break={len(player.break_zone)}"
            )
        lines.append(
            f"  turn={self.state.turn} phase={self.state.phase.value}"
            + (f" step={self.state.step.value}" if self.state.step else "")
        )
        return "\n".join(lines)
