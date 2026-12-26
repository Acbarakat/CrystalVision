"""The printing table: what a card is, as a row of numbers.

A row holds what the rules ask about a card again and again: its cost, names,
Elements, keywords and activated abilities, and flags for every script key.
Rows are written when a printing is first seen, never change, and are shared by
all games of the process.
"""

from __future__ import annotations

from array import array
from functools import lru_cache

from .. import cards, rules
from ..abilities import ActivateAbility
from ..cards import Card, card_info
from ..scripting import get_registry
from . import layout as at

ELEMENTS = ("Fire", "Ice", "Wind", "Earth", "Lightning", "Water", "Light", "Dark")
KINDS = {
    "Forward": at.FORWARD,
    "Backup": at.BACKUP,
    "Monster": at.MONSTER,
    "Summon": at.SUMMON,
}
WINDOWS = {None: 0, "": 0, "attack_declaration": 1, "block_response": 2}
OTHER_WINDOW = 3

#: Script keys -> flags of the printing. 0: the rules in ``core.py`` need not
#: know. The engine plays games with a key that is missing here.
KEYS = {
    "activated": 0,  # these four are rows of their own
    "activated2": 0,
    "activated3": 0,
    "activated4": 0,
    "all_jobs": 0,
    "also_named": 0,  # in the names
    "attack_limit": at.LIMIT_RULE,
    "backup_any_element": at.ANY_CP,
    "block_restriction": at.BLOCK_RULE,
    "break_zone_at_damage": at.BREAK_RULE,
    "cannot_be_blocked_by": at.BLOCK_RULE,
    "cannot_block_party": at.BLOCK_RULE,
    "cannot_party": at.CANNOT_PARTY,
    "cast_cp_from": at.OWN_COST,
    "character_cost_reduction": at.FIELD_COST,
    "character_enter_filter": 0,  # belongs to @character_enter
    "conditional_keywords": at.OWN_KEYWORD_RULE,
    "cost_reduction": at.OWN_COST,
    "cost_reduction_per_break_zone": at.OWN_COST,
    "cost_reduction_per_category": at.OWN_COST,
    "cost_reduction_per_damage": at.OWN_COST,
    "damage_dealt": at.DAMAGE_RULE,
    "damage_modifiers": at.DAMAGE_RULE,
    "damage_received": at.DAMAGE_RULE,
    "damage_replacements": at.DAMAGE_RULE,
    "effect_protection": 0,  # targets only, as the next ones marked so
    "enters_undulled": at.ENTRY_RULE,
    "entry_dulls_other_forwards": at.ENTRY_RULE,
    "force_target": 0,  # targets
    "forwards_lose_keywords": at.KEYWORD_RULE,
    "gained_elements": 0,  # in the Elements
    "global_attack": 0,  # in the events, as the next two
    "global_enter": 0,
    "global_leave": 0,
    "jobs_of_my_forwards": 0,
    "keywords": 0,
    "light_dark_exempt": at.LIGHT_DARK_RULE,
    "light_dark_limit_exception": at.LIGHT_DARK_RULE,
    "must_attack": at.MUST_ATTACK,
    "must_be_blocked": at.BLOCK_RULE,
    "must_block": at.BLOCK_RULE,
    "no_active_phase_activate": at.ACTIVATION_RULE,
    "no_effect_play_from_hand": 0,
    "opponent_cannot_use_abilities": at.LOCKS,
    "opponent_elements": at.PARTY_RULE | at.FIELD_COST | at.ODD_NEED,
    "opponent_no_activate": at.ACTIVATION_RULE,
    "party_any_element": at.PARTY_RULE,
    "party_damage_zero": at.DAMAGE_RULE,
    "party_grants": at.KEYWORD_RULE,
    "party_unblockable": at.BLOCK_RULE,
    "pay_only_element": at.OWN_COST,
    "play_cost_reduction": at.FIELD_COST,
    "power_grants": at.POWER_GRANTS,
    "prevent_damage_below_power": at.DAMAGE_RULE,
    "replace_break_zone_with_removal": 0,  # in the events
    "state_trigger": at.STATE_TRIGGER,
    "static_grants": at.KEYWORD_RULE,
    "summon_cast_scope": 0,
    "summon_cost_increase": at.SUMMON_COST,
    "summon_cost_reduction": at.FIELD_COST,
    "suppress_ex_burst_damage": at.DAMAGE_RULE,
    "unreturnable_by_opponent": 0,  # targets
    "unselectable_by": 0,  # targets
}
#: Handlers of a script -> events of the printing. 0: Summons, targets and EX
#: Bursts, which ``core.py`` leaves to the engine anyway.
EVENTS = {
    "ally_chosen_by_opponent": 0,
    "attack": at.ON_ATTACK,
    "attack_2": at.ON_ATTACK,
    "attack_phase_start": at.ON_ATTACK_PHASE,
    "backup_broken": at.ON_LEAVE | at.ON_ANY_LEAVE,
    "block": at.ON_BLOCK,
    "block_2": at.ON_BLOCK,
    "blocked": at.ON_BLOCKED,
    "broken": at.ON_LEAVE,
    "character_enter": at.ON_ANY_ENTER,
    "chosen": 0,
    "chosen_by_opponent": 0,
    "damage_opponent": at.ON_DAMAGE_OPPONENT,
    "damaged_forward_break_zone": at.ON_ANY_LEAVE,
    "delayed_break": 0,
    "enter_field": at.ON_ENTER,
    "ex_burst": 0,
    "forwards_chosen_by_opponent": 0,
    "leave_field": at.ON_LEAVE,
    "main_phase_1_start": at.ON_MAIN_1,
    "opponent_receive_damage": at.ON_OPPONENT_DAMAGE,
    "play": 0,
    "receive_damage": at.ON_RECEIVE_DAMAGE,
    "summon_cast": 0,
}
WIDER_EVENTS = {
    "global_attack": at.ON_ANY_ATTACK,
    "global_enter": at.ON_ANY_ENTER,
    "global_leave": at.ON_ANY_LEAVE,
    "replace_break_zone_with_removal": at.ON_ANY_LEAVE,
}


def _bits(flags) -> int:
    """The sum of the flags whose condition holds."""
    return sum(flag for flag, holds in flags if holds)


def elements(values) -> int:
    return sum(1 << ELEMENTS.index(value) for value in set(values))


def _order(values) -> int:
    return sum(
        ELEMENTS.index(value) + 1 << 4 * i
        for i, value in enumerate(dict.fromkeys(values))
    )


@lru_cache(maxsize=None)
def need(requirements: tuple[str, ...]) -> tuple[int, int, bool]:
    """The Element and count of CP a cost needs, and whether it needs more."""
    single = rules._single_element_need(requirements)
    if single is None:
        return 0, 0, True
    element, count = single
    return (ELEMENTS.index(element) if element else 0), count, False


class NotFlat(ValueError):
    """The block has no way to say this."""


class Printings:
    """The table for one script registry."""

    def __init__(self, registry) -> None:
        self.registry = registry
        self.epoch = cards._info_epoch  # changes when the scripts are read again
        self.table = array("i", bytes(4 * at.PRINTINGS_MAX * at.Q_SIZE))
        self.cards: list[Card | None] = [None]  # number 0 is no card
        self.abilities: list[tuple[str, ...]] = [()]
        #: what ``play.py`` made of the numbers of an ability
        self.actions: dict[int, ActivateAbility] = {}
        self._numbers: dict[Card, int] = {}
        self._names: dict[str, int] = {}

    def number(self, card: Card) -> int:
        found = self._numbers.get(card)
        return self._add(card) if found is None else found

    def _name(self, name: str) -> int:
        return self._names.setdefault(name, len(self._names))

    def _add(self, card: Card) -> int:
        number = len(self.cards)
        if number >= at.PRINTINGS_MAX:
            raise NotFlat("Too many printings: raise PRINTINGS_MAX")
        try:
            row = self._row(card)
        except (KeyError, ValueError) as error:  # a script does something new
            raise NotFlat(f"No row for {card.code}: {error}") from error
        self.table[number * at.Q_SIZE : (number + 1) * at.Q_SIZE] = array("i", row)
        self.cards.append(card)
        info = card_info(card, self.registry)
        self.abilities.append(tuple(ability.id for ability in info.activations))
        self._numbers[card] = number
        return number

    def _row(self, card: Card) -> list[int]:
        info, text = card_info(card, self.registry), card.text or ""
        if not self.registry.power_grants_nonnegative:
            raise ValueError("core.py expects power grants that never lower power")
        element, count, odd = need(tuple(info.requirements))
        flags, events = 0, 0
        for key in info.keys:
            if key.startswith("@"):
                events |= EVENTS[key[1:]]
            else:
                flags |= KEYS[key]
                events |= WIDER_EVENTS.get(key, 0)

        def keyword(name: str) -> bool:
            return self.registry.has_keyword(card.code, name) or card.has_keyword(name)

        flags |= _bits(
            (
                (at.GENERIC, card.multicard),
                (at.HASTE, keyword("Haste")),
                (at.BRAVE, keyword("Brave")),
                (at.FIRST_STRIKE, keyword("First Strike")),
                (at.BACK_ATTACK, info.back_attack),
                (at.EX_BURST, card.ex_burst),
            )
        )
        if info.own_cost_rules:
            flags |= at.OWN_COST
        if odd:
            flags |= at.ODD_NEED
        if any(
            "cannot block" in clause or "cannot be blocked" in clause
            for clause in rules._text_clauses_of(text)
        ):
            flags |= at.BLOCK_RULE
        if (
            rules._party_any_element_text(text)
            or rules._party_restricted_any_element_text(text)
            or events & at.ON_ATTACK_PHASE
        ):
            flags |= at.PARTY_RULE
        names = [self._name(name) for name in sorted(info.names)]
        abilities = [self._ability(ability) for ability in info.activations]
        if len(names) > at.NAMES_MAX or len(abilities) > at.ABILITIES_MAX:
            raise ValueError(f"{card.code}: too many names or abilities for a row")
        row = [0] * at.Q_SIZE
        row[at.Q_FLAGS] = flags
        row[at.Q_EVENTS] = events
        row[at.Q_KIND] = KINDS[card.card_type]
        row[at.Q_POWER] = int(card.power or 0)
        row[at.Q_COST] = info.base_cost
        row[at.Q_PRICE] = int(card.cost)
        row[at.Q_NEED] = element
        row[at.Q_COUNT] = count
        row[at.Q_LIGHT_DARK] = (
            ELEMENTS.index(info.light_dark) if info.light_dark else -1
        )
        row[at.Q_ELEMENTS] = elements(info.elements or ())
        row[at.Q_CP] = elements(info.cp_elements)
        row[at.Q_ORDER] = _order(info.elements or ())
        row[at.Q_CP_ORDER] = _order(info.cp_elements)
        row[at.Q_NNAMES] = len(names)
        row[at.Q_NABILITIES] = len(abilities)
        row[at.Q_NAMES : at.Q_NAMES + len(names)] = names
        for i, ability in enumerate(abilities):
            start = at.Q_ABILITIES + i * at.A_SIZE
            row[start : start + at.A_SIZE] = ability
        return row

    def _ability(self, ability) -> list[int]:
        element, count, odd = need(tuple(ability.cp_cost))
        row = [0] * at.A_SIZE
        row[at.A_FLAGS] = _bits(
            (
                (at.TURN_ONLY, ability.turn_only),
                (at.ONCE, ability.once_per_turn),
                (at.DULLS, ability.dull_source),
                (at.X_COST, ability.x_cost),
                (at.SPECIAL, ability.special_discard),
                (at.SACRIFICE_BACKUP, ability.sacrifice_backup),
                (at.DISCARD, ability.discard_cost),
                (
                    at.ODD,
                    odd
                    or ability.sacrifice_forward
                    or ability.dull_character_name
                    or ability.dull_named
                    or ability.sacrifice_named
                    or ability.special_discard_alt,
                ),
                (at.CONDITION, ability.condition is not None),
                (
                    at.OTHER_BACKUP,
                    ability.sacrifice_backup
                    and (ability.discard_source or ability.remove_source),
                ),
            )
        )
        row[at.A_WINDOW] = WINDOWS.get(ability.window, OTHER_WINDOW)
        row[at.A_NEED] = element
        row[at.A_COUNT] = count
        row[at.A_COST] = len(ability.cp_cost)
        row[at.A_DAMAGE] = ability.min_controller_damage
        name = ability.discard_cost_name
        row[at.A_NAME] = self._name(name.strip().lower()) if name else -1
        return row


_table: Printings | None = None


def current_printings() -> Printings:
    """The table for the card scripts as they are now, shared by all games."""
    global _table
    registry = get_registry()
    if (
        _table is None
        or _table.registry is not registry
        or _table.epoch != cards._info_epoch
    ):
        _table = Printings(registry)
    return _table
