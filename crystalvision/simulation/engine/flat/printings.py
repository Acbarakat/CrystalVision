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
from ..polarity import polarity_entry
from ..scripting import (
    ANY_CHOICE,
    HANDLER_KEYS,
    NO_CHOICE,
    ONE_CHOICE,
    OTHER_CHOICE,
    get_registry,
)
from . import layout as at
from .field_abilities import FieldAbilities
from .programs import Compiler, NoProgram
from .schema import HANDLERS, TEXTS

ELEMENTS = ("Fire", "Ice", "Wind", "Earth", "Lightning", "Water", "Light", "Dark")
KINDS = {
    "Forward": at.FORWARD,
    "Backup": at.BACKUP,
    "Monster": at.MONSTER,
    "Summon": at.SUMMON,
}
WINDOWS = {None: 0, "": 0, "attack_declaration": 1, "block_response": 2}
OTHER_WINDOW = 3

AIMS = {"harmful": at.HARMS, "beneficial": at.HELPS}
CHOICES = {
    NO_CHOICE: at.CHOOSES_NOT,
    ANY_CHOICE: at.CHOOSES_ANY,
    ONE_CHOICE: at.CHOOSES_ONCE,
    OTHER_CHOICE: at.CHOOSES_ELSEWHERE,
}
FIELD = {"forward": 1, "backup": 2, "monster": 4, "character": 7}
FIRST_ROWS = 256  # the table grows when it needs more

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
    "character_cost_reduction": at.FIELD_COST,  # rows (``field_abilities.py``)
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
    "effect_protection": 0,  # rows, as "unselectable_by"
    "enters_undulled": at.ENTRY_RULE,
    "entry_dulls_other_forwards": at.ENTRY_RULE,
    "force_target": 0,  # targets only, as the next ones marked so
    "forwards_lose_keywords": at.KEYWORD_RULE,
    "gained_elements": 0,  # in the Elements
    "global_attack": 0,  # in the events, as the next two
    "global_enter": 0,
    "global_leave": 0,
    "jobs_of_my_forwards": 0,
    "keywords": 0,
    "light_dark_exempt": at.LIGHT_DARK_EXEMPT,
    "light_dark_limit_exception": at.LIGHT_DARK_EXCEPTION,
    "must_attack": at.MUST_ATTACK,
    "must_be_blocked": at.BLOCK_RULE,
    "must_block": at.BLOCK_RULE,
    "no_active_phase_activate": at.ACTIVATION_RULE,
    "no_effect_play_from_hand": 0,
    "opponent_cannot_use_abilities": at.LOCKS,
    "opponent_elements": at.PARTY_RULE | at.ODD_NEED,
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
    "static_grants": at.KEYWORD_GRANTS,
    "summon_cast_scope": 0,
    "summon_cost_increase": at.SUMMON_COST,
    "summon_cost_reduction": at.FIELD_COST,
    "suppress_ex_burst_damage": at.DAMAGE_RULE,
    "unreturnable_by_opponent": 0,  # targets
    "unselectable_by": 0,
}
#: Handlers of a script -> events of the printing. 0: nothing that happens to others
#: starts them.
EVENTS = {
    "ally_chosen_by_opponent": at.ON_CHOSEN,
    "attack": at.ON_ATTACK,
    "attack_2": at.ON_ATTACK,
    "attack_phase_start": at.ON_ATTACK_PHASE,
    "backup_broken": at.ON_LEAVE | at.ON_ANY_LEAVE,
    "block": at.ON_BLOCK,
    "block_2": at.ON_BLOCK,
    "blocked": at.ON_BLOCKED,
    "broken": at.ON_LEAVE,
    "character_enter": at.ON_ANY_ENTER,
    "chosen": at.ON_CHOSEN,
    "chosen_by_opponent": at.ON_CHOSEN,
    "damage_opponent": at.ON_DAMAGE_OPPONENT,
    "damaged_forward_break_zone": at.ON_ANY_LEAVE,
    "delayed_break": 0,
    "enter_field": at.ON_ENTER,
    "ex_burst": 0,
    "forwards_chosen_by_opponent": at.ON_CHOSEN,
    "leave_field": at.ON_LEAVE,
    "main_phase_1_start": at.ON_MAIN_1,
    "opponent_receive_damage": at.ON_OPPONENT_DAMAGE,
    "play": 0,
    "receive_damage": at.ON_RECEIVE_DAMAGE,
    "summon_cast": at.ON_SUMMON,
}
#: Script keys -> flags in ``Q_MORE``
MORE_KEYS = {
    "all_jobs": at.ALL_JOBS,
    "character_enter_filter": at.ENTER_FILTER,
    "force_target": at.FORCE_TARGET,
    "global_attack": at.EVERY_ATTACK,
    "global_leave": at.EVERY_LEAVE,
    "jobs_of_my_forwards": at.JOB_RULE,
    "replace_break_zone_with_removal": at.REMOVES_BROKEN,
    "unreturnable_by_opponent": at.UNRETURNABLE,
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


LUA_KEYS = {event: key for key, event in HANDLER_KEYS.items()}


class NotFlat(ValueError):
    """The block has no way to say this."""


class Printings:
    """The table for one script registry.

    A row is a printing or room for what the programs of the scripts consist of. A
    position in the table is as good as its number, so one never moves."""

    ELEMENTS = ELEMENTS

    def __init__(self, registry) -> None:
        self.registry = registry
        self.epoch = cards._info_epoch  # changes when the scripts are read again
        self.table = array("i", bytes(4 * FIRST_ROWS * at.Q_SIZE))
        self.cards: list[Card | None] = [None]  # number 0 is no card
        self.abilities: list[tuple[str, ...]] = [()]
        #: a handler's place in the table -> its Lua function, and its key: one of
        #: HANDLERS or the id of an ability
        self.handlers: dict[int, tuple] = {}
        self.places: dict[tuple, int] = {}  # the other way round
        self.texts: list[str] = list(TEXTS)
        #: why a handler has no program: ``(card code, key)`` -> words
        self.no_program: dict[tuple[str, str], str] = {}
        self._compilers: dict[str, Compiler | str] = {}
        self._texts = {text: i for i, text in enumerate(TEXTS)}
        self._once: dict[str, int] = {}
        self._categories: dict[str, int] = {}
        self._free = self._end = 0  # the room for programs that was not used yet
        #: what ``play.py`` made of the numbers of an ability
        self.actions: dict[int, ActivateAbility] = {}
        #: and ``ismcts.py``: ``BlockPlay.choice_codes`` -> the number of a key
        self.keys: dict[int, int] = {}
        #: and ``waiting.py``: what it is called on the stack
        self.labels: dict[tuple[int, int], tuple[str, bool]] = {}
        #: and ``rest.py``: copies of the cards, for all games that rested once
        self.copies: dict[int, Card] = {}
        self._ranks = array("i")
        self._numbers: dict[Card, int] = {}
        self._names: dict[str, int] = {}
        self.names: list[str] = []
        self.field_abilities = FieldAbilities(self)

    def number(self, card: Card) -> int:
        found = self._numbers.get(card)
        return self._add(card) if found is None else found

    # ------------------------------------------------------------------
    # What programs consist of (``programs.py``)
    # ------------------------------------------------------------------
    def name(self, name: str) -> int:
        """The number of a card name or a Job, in lower case."""
        found = self._names.get(name)
        if found is None:
            found = self._names[name] = len(self.names)
            self.names.append(name)
        return found

    def names_at(self, place: int) -> list[str]:
        """The names that :meth:`numbers` wrote there."""
        first = place + 1
        return [self.names[i] for i in self.table[first : first + self.table[place]]]

    def text(self, text: str) -> int:
        """The number of a text that is compared as it is."""
        found = self._texts.get(text)
        if found is None:
            found = self._texts[text] = len(self.texts)
            self.texts.append(text)
        return found

    def once(self, key: str) -> int:
        """The bit of something that an effect does once per turn."""
        number = self._once.setdefault(key, len(self._once))
        if number > 30:
            raise NoProgram("More than 31 effects that are once per turn")
        return 1 << number

    def once_keys(self, bits: int) -> list[str]:
        """The other way round."""
        return [key for key, number in self._once.items() if bits >> number & 1]

    def once_bits(self, used: dict[str, int], turn: int) -> int:
        """The bits of those that were used in ``turn``, if a program knows them."""
        known = [key for key in used if used[key] == turn and key in self._once]
        return sum(1 << self._once[key] for key in known)

    def categories(self, names) -> tuple[int, int]:
        """The bits of categories, in two numbers."""
        bits = 0
        for name in names:
            bits |= 1 << self._categories.setdefault(name, len(self._categories))
        if bits >> 60:
            raise ValueError("More than 60 categories")
        return bits & (1 << 30) - 1, bits >> 30

    def new_row(self) -> int:
        number = len(self.cards)
        if number >= at.PRINTINGS_MAX:
            raise NotFlat("Too many printings: raise PRINTINGS_MAX")
        if (number + 1) * at.Q_SIZE > len(self.table):
            self.table.extend(array("i", bytes(4 * len(self.table))))
        self.cards.append(None)
        self.abilities.append(())
        return number

    def ranks(self) -> array:
        """For each printing, how many codes here come before its own."""
        if len(self._ranks) != len(self.cards):
            codes = ["" if card is None else card.code for card in self.cards]
            order = {code: i for i, code in enumerate(sorted(set(codes)))}
            self._ranks = array("i", [order[code] for code in codes])
        return self._ranks

    def room(self, count: int) -> int:
        """Where ``count`` numbers can be written; less than a row."""
        if self._end - self._free < count:
            self._free = self.new_row() * at.Q_SIZE
            self._end = self._free + at.Q_SIZE
        place, self._free = self._free, self._free + count
        return place

    def fill(self, place: int, numbers) -> None:
        for i, number in enumerate(numbers):
            self.table[place + i] = number

    def numbers(self, numbers) -> int:
        """Where these are written, after how many they are."""
        place = self.room(1 + len(numbers))
        self.fill(place, (len(numbers), *numbers))
        return place

    def spec(self, known: dict[str, int]) -> int:
        """Where a description of targets is written: ``SP_`` name -> number."""
        row = [at.NONE] * at.SP_SIZE
        for name in (
            "SCOPE",
            "COSTS",
            "UP_TO",
            "ELEMENTS",
            "NOT_ELEMENTS",
            "NAMES",
            "JOBS",
        ):
            row[getattr(at, f"SP_{name}")] = 0
        for name in ("NOT_NAMES", "CATEGORIES", "CATEGORIES_2", "ANY", "NEXT"):
            row[getattr(at, f"SP_{name}")] = 0
        row[at.SP_NOT_SELF] = 0
        for name, number in known.items():
            row[getattr(at, name)] = number
        place = self.room(at.SP_SIZE)
        self.fill(place, row)
        return place

    def compiler(self, script) -> Compiler:
        found = self._compilers.get(script.code)
        if found is None:
            try:
                found = Compiler(self, script.source)
            except NoProgram as error:
                found = str(error)
            self._compilers[script.code] = found
        if isinstance(found, str):
            raise NoProgram(found)
        return found

    def filter(self, script) -> int:
        """What ``character_enter_filter`` asks for, 0 if only the engine knows."""
        try:
            compiler = self.compiler(script)
            return self.spec(compiler.spec(compiler.result["character_enter_filter"]))
        except NoProgram:
            return 0

    def handler(self, script, key: str, path: tuple[str, ...], function) -> int:
        """The record of a handler of ``script``: ``path`` says where it is there."""
        found = self.places.get((script.code, key))
        if found is not None:
            return found
        first = choices = 0
        try:
            first, choices = self.compiler(script).handler(*path)
        except NoProgram as error:
            self.no_program[script.code, key] = str(error)
        place = self.room(at.H_SIZE)
        kind = CHOICES[self.registry.target_choice(function)]
        number = HANDLERS.index(key) if key in HANDLERS else len(HANDLERS)
        self.fill(place, (first, kind, choices, number))
        self.handlers[place] = function, key
        self.places[script.code, key] = place
        return place

    # ------------------------------------------------------------------
    # Rows
    # ------------------------------------------------------------------
    def _add(self, card: Card) -> int:
        number = self.new_row()
        try:
            row = self._row(card)
        except (KeyError, ValueError) as error:  # a script does something new
            raise NotFlat(f"No row for {card.code}: {error}") from error
        self.table[number * at.Q_SIZE : (number + 1) * at.Q_SIZE] = array("i", row)
        self.cards[number] = card
        info = card_info(card, self.registry)
        self.abilities[number] = tuple(ability.id for ability in info.activations)
        self._numbers[card] = number
        return number

    def _row(self, card: Card) -> list[int]:
        info, text = card_info(card, self.registry), card.text or ""
        if not self.registry.power_grants_nonnegative:
            raise ValueError("core.py expects power grants that never lower power")
        element, count, odd = need(tuple(info.requirements))
        flags, events, more = 0, 0, 0
        for key in info.keys:
            if key.startswith("@"):
                events |= EVENTS[key[1:]]
            else:
                flags |= KEYS[key]
                more |= MORE_KEYS.get(key, 0)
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
        names = [self.name(name) for name in sorted(info.names)]
        script = info.script
        abilities = [
            self._ability(script, i, ability)
            for i, ability in enumerate(info.activations)
        ]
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
        row[at.Q_PRINTED] = elements(card.elements)
        row[at.Q_TITLE] = self.text(card.name)
        row[at.Q_TYPE] = self.text(card.card_type)
        row[at.Q_JOB] = self.name((card.job or "").strip().lower())
        row[at.Q_CATEGORIES : at.Q_CATEGORIES + 2] = self.categories(card.categories)
        row[at.Q_WATCHES] = -1
        aim = polarity_entry(card)
        if aim is not None:
            row[at.Q_AIM] = AIMS.get(aim["polarity"], at.NEITHER)
            row[at.Q_AIMS_AT] = sum(FIELD[kind] for kind in set(aim["kinds"]))
        if script is not None:
            always = self.field_abilities
            row[at.Q_POWERS] = always.rows(always.powers, info)
            row[at.Q_KEYWORDS] = always.rows(always.keywords, info)
            row[at.Q_GRANTS] = always.rows(always.grants, info)
            row[at.Q_PROTECTS] = always.protections(info)
            row[at.Q_DAMAGE] = always.damage(script)
            row[at.Q_OWN_COST] = always.own_cost(script)
            row[at.Q_COSTS] = always.costs(script)
            if script.value("summon_cast_scope") == "mine":
                more |= at.OWN_SUMMONS
            watched = script.spec("global_enter")
            if watched:
                kind = watched.get("kind") if isinstance(watched, dict) else None
                row[at.Q_WATCHES] = KINDS[kind] if kind else at.WATCHES_ALL
            if more & at.ENTER_FILTER:
                row[at.Q_FILTER] = self.filter(script)
            for key, function in script.handlers.items():
                handler = self.handler(script, key, (LUA_KEYS[key],), function)
                row[at.Q_ON + HANDLERS.index(key)] = handler
        row[at.Q_MORE] = more
        row[at.Q_NNAMES] = len(names)
        row[at.Q_NABILITIES] = len(abilities)
        row[at.Q_NAMES : at.Q_NAMES + len(names)] = names
        for i, ability in enumerate(abilities):
            start = at.Q_ABILITIES + i * at.A_SIZE
            row[start : start + at.A_SIZE] = ability
        return row

    def _ability(self, script, number: int, ability) -> list[int]:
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
                (at.SPENDS_SOURCE, ability.discard_source),
                (at.REMOVES_SOURCE, ability.remove_source),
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
        row[at.A_NAME] = self.name(name.strip().lower()) if name else -1
        key = ability.id.split(":lua-")[1]
        path = key, "on_resolve"
        row[at.A_HANDLER] = self.handler(script, ability.id, path, ability.handler)
        if ability.condition is not None:
            try:
                row[at.A_TEST] = self.compiler(script).test(key, "condition")
            except NoProgram as error:
                self.no_program[script.code, f"{ability.id} condition"] = str(error)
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
