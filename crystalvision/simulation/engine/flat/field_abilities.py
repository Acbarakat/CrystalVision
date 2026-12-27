"""Field abilities as rows of the printing table.

What a card's script says about power, keywords and costs as long as the card is
there is data in the Lua file, not a function. Each entry becomes a row that
``board.py`` reads. The rows of one kind form a list; :data:`~.layout.NONE` instead of
its first row means that only the engine knows the rule.
"""

from __future__ import annotations

from typing import Any

from . import layout as at
from .programs import CHARACTERS, KEYWORDS, MOST, Compiler, NoProgram, split

SCALES = {
    "backups": {"SP_ZONES": 2, "SP_SCOPE": 1},
    "other_forwards": {"SP_ZONES": 1, "SP_SCOPE": 1, "SP_NOT_SELF": 1},
    "opponent_forwards": {"SP_ZONES": 1, "SP_SCOPE": 2},
}
KINDS = {"Forward": 1, "Backup": 2, "Monster": 4, "Summon": 8}
UNDONE = {"choose": at.NOT_CHOSEN, "break": at.NOT_BROKEN, "dull": at.NOT_DULLED}
CAUSES = {
    "any": at.FROM_ANY,
    "summon": at.FROM_SUMMON,
    "ability": at.FROM_ABILITY,
    "backup": at.FROM_BACKUP,
}


class FieldAbilities(Compiler):
    """Writes the rows of a script into ``table``, the printing table."""

    def __init__(self, table) -> None:
        super().__init__(table, "return {}")

    def rows(self, make, info) -> int:
        """Where the first of the rows is that ``make`` finds for a card
        (``cards.CardInfo``)."""
        try:
            return self.linked(make(info), at.G_SIZE, at.G_NEXT)
        except NoProgram:
            return at.NONE

    # Descriptions
    def count_spec(self, spec) -> dict[str, int]:
        """What a ``scripting.CountSpec`` describes."""
        known = {
            "SP_ZONES": KINDS.get(spec.kind.capitalize(), CHARACTERS),
            "SP_SCOPE": self.side(spec.scope),
            "SP_NOT_SELF": int(spec.exclude_self),
        }
        if spec.dull is not None:
            known["SP_DULL"] = int(spec.dull)
        if spec.max_cost is not None:
            known["SP_MAX"] = spec.max_cost
        if spec.categories:
            first, second = self.table.categories(spec.categories)
            known["SP_CATEGORIES"], known["SP_CATEGORIES_2"] = first, second
        if spec.elements:
            known["SP_ELEMENTS"] = self.elements(spec.elements)
        known.update(self.name_or_job(spec.names, spec.jobs))
        return known

    @staticmethod
    def side(scope: str) -> int:
        return {"mine": 1, "self": 1, "opponent": 2, "opponents": 2}.get(scope, 0)

    def elements(self, names) -> int:
        return sum(1 << self.table.ELEMENTS.index(name) for name in set(names))

    def name_or_job(self, names, jobs) -> dict[str, int]:
        """A card with one of the names or one of the Jobs."""
        parts = []
        if names:
            parts.append({"SP_NAMES": self.names(names)})
        if jobs:
            parts.append({"SP_JOBS": self.names(jobs)})
        if len(parts) < 2:
            return parts[0] if parts else {}
        zones, following = {"SP_ZONES": CHARACTERS}, 0
        for part in parts:
            following = self.table.spec({**zones, **part, "SP_NEXT": following})
        return {"SP_ANY": following}

    # Power
    def powers(self, info) -> list[dict[int, int]]:
        """``power_grants``."""
        return [self.power(info, grant) for grant in info.script.power_grants]

    def power(self, info, grant) -> dict[int, int]:
        needed = self.required(grant.condition)
        if grant.control_name:
            needed.append({at.C_NAMES: self.names(split(grant.control_name))})
        if grant.control_category:
            kind = KINDS.get(grant.control_type, CHARACTERS)
            first, second = self.table.categories([grant.control_category])
            spec = {"SP_ZONES": kind, "SP_SCOPE": 1}
            spec.update(SP_CATEGORIES=first, SP_CATEGORIES_2=second)
            if grant.control_other:  # none of the names of the card itself
                spec["SP_NOT_NAMES"] = self.names(sorted(info.names))
            needed.append(self.counts(at.COUNTS_FIELD, spec, 1))
        if grant.require is not None:
            spec = self.count_spec(grant.require)
            least = grant.require.min_count
            needed.append(self.counts(at.COUNTS_FIELD, spec, least))
        if grant.all_forwards is not None:
            spec = self.count_spec(grant.all_forwards)
            spec.update(SP_ZONES=1, SP_SCOPE=1)
            needed.append(self.counts(at.COUNTS_OTHERS, spec, 0, 0))
        row = {at.G_WHAT: grant.amount, at.G_IF: self.conditions(needed)}
        to = {"SP_ZONES": 1, "SP_NOT_SELF": int(grant.exclude_self)}
        if grant.element:
            to["SP_ELEMENTS"] = self.elements([grant.element])
        if grant.max_cost is not None:
            to["SP_MAX"] = grant.max_cost
        to.update(self.name_or_job(grant.card_names, [grant.job] if grant.job else []))
        if grant.scale is None:
            row[at.G_TO] = self.table.spec(to)
        elif len(to) > 2 or grant.exclude_self:
            raise NoProgram("Power for only the card itself, if it fits")
        else:
            row.update(self.scale(grant))
        return row

    def scale(self, grant) -> dict[int, int]:
        """How often a card gets the power that it gives itself."""
        how = at.COUNTS_FIELD
        if grant.scale == "self":
            return {}
        if grant.scale == "count" and grant.count is not None:
            spec = self.count_spec(grant.count)
        elif grant.scale in SCALES:
            spec = SCALES[grant.scale]
        elif grant.scale in ("damage_received", "hand_cards"):
            hand = grant.scale == "hand_cards"
            how = at.COUNTS_HAND if hand else at.COUNTS_DAMAGE
            spec = {"SP_ZONES": 15, "SP_SCOPE": 1}
        else:
            raise NoProgram(f"Power for each {grant.scale}")
        return {at.G_EACH: how, at.G_SPEC: self.table.spec(spec)}

    # Keywords
    def keyword(self, name: str) -> int:
        if name not in KEYWORDS:
            raise NoProgram(f"The keyword {name}")
        return KEYWORDS[name]

    def grants(self, info) -> list[dict[int, int]]:
        """``static_grants``: keywords for the controller's cards."""
        found = []
        for grant in info.script.static_grants:
            needed = self.required(grant.condition)
            if grant.min_damage is not None:
                needed.append({at.C_DAMAGE: grant.min_damage})
            to = {"SP_ZONES": CHARACTERS, "SP_NOT_SELF": int(grant.exclude_self)}
            if grant.max_cost is not None:
                to["SP_MAX"] = grant.max_cost
            if grant.category is not None:
                first, second = self.table.categories([grant.category])
                to.update(SP_CATEGORIES=first, SP_CATEGORIES_2=second)
            if grant.element is not None:
                to["SP_ELEMENTS"] = self.elements([grant.element])
            jobs = [] if grant.job is None else [grant.job]
            to.update(self.name_or_job(split(grant.card_name), jobs))
            row = {
                at.G_WHAT: self.keyword(grant.keyword),
                at.G_TO: self.table.spec(to),
                at.G_FORWARDS: int(grant.kind == "Forward"),
                at.G_IF: self.conditions(needed),
                at.G_POWER: at.NONE,
            }
            found.append(row)
        return found

    def keywords(self, info) -> list[dict[int, int]]:
        """``conditional_keywords``: those that the card has itself."""
        found = []
        for entry in info.script.spec("conditional_keywords") or ():
            needed = self.required(entry.get("condition"))
            names, damage = entry.get("control_name"), entry.get("min_damage")
            if names:
                needed.append({at.C_NAMES: self.names(split(names))})
            if damage is not None:
                needed.append({at.C_DAMAGE: int(damage)})
            if entry.get("require") is not None:
                from ..scripting import count_spec

                spec = count_spec(MissingIsNone(entry["require"]))
                known = self.count_spec(spec)
                needed.append(self.counts(at.COUNTS_FIELD, known, spec.min_count))
            power = entry.get("min_power")
            if not needed and power is None:
                continue  # a row without a condition never applies
            row = {
                at.G_WHAT: self.keyword(str(entry["keyword"])),
                at.G_IF: self.conditions(needed),
                at.G_POWER: at.NONE if power is None else int(power),
            }
            found.append(row)
        return found

    # Protection
    def protections(self, info) -> int:
        """Where the rows of ``unselectable_by`` and ``effect_protection`` start."""
        rows = []
        for key in ("unselectable_by", "effect_protection"):
            for entry in info.script.spec(key) or ():
                what = "choose" if key == "unselectable_by" else str(entry["effect"])
                rows.append(self.protection(UNDONE[what], entry))
        return self.linked(rows, at.U_SIZE, at.U_NEXT)

    def protection(self, what: int, entry: dict) -> dict[int, int]:
        name, kind = entry.get("target_name"), entry.get("target_type")
        dull = at.NONE
        if entry.get("if_active") or entry.get("if_dull"):
            dull = int(bool(entry.get("if_dull")))
        named = entry.get("control_name")
        return {
            at.U_WHAT: what,
            at.U_ITSELF: int(not name and not kind),
            at.U_NAME: self.table.name(str(name).strip().lower()) if name else at.NONE,
            at.U_ZONES: KINDS[str(kind).capitalize()] if kind else CHARACTERS,
            at.U_FROM: CAUSES[str(entry.get("kind") or "any")],
            at.U_OPPONENT: int(bool(entry.get("opponent"))),
            at.U_DULL: dull,
            at.U_TURN: {"your_turn": 1, "opponent_turn": 2}.get(entry.get("during"), 0),
            at.U_NAMES: self.names(split(named)),
        }

    # Damage
    def damage(self, script) -> int:
        """The first row about damage."""
        rows = []
        for key, make in DAMAGE.items():
            given = script.spec(key)
            if given is not None and given is not False:
                rows += make(self, given)
        return self.linked(rows, at.D_SIZE, at.D_NEXT)

    def about_damage(self, what: int, whose: int = 0, **known) -> dict[int, int]:
        row = {at.D_WHAT: what, at.D_WHOSE: whose, at.D_NAME: at.NONE}
        row.update({at.D_KINDS: 15, at.D_COST: at.NONE})
        row.update({getattr(at, f"D_{name}"): value for name, value in known.items()})
        return row

    def takes(self, given: list) -> list[dict[int, int]]:
        """``damage_received``."""
        rows = []
        for entry in given:
            known = {"DULL": int(bool(entry.get("while_dull")))}
            if entry.get("job"):
                known["JOB"] = self.names([str(entry["job"])])
            if entry.get("name"):
                known["NAME"] = self.table.name(str(entry["name"]).strip().lower())
            if entry.get("dealer_type"):
                known["DEALERS"] = KINDS[str(entry["dealer_type"]).capitalize()]
            kinds = entry.get("kind")
            if kinds:
                kinds = [kinds] if isinstance(kinds, str) else kinds
                known["KINDS"] = sum(1 << DEALT_BY[kind] for kind in set(kinds))
            effect = str(entry.get("effect") or "zero")
            if effect == "reduce":
                known["AMOUNT"] = -int(entry.get("amount") or 0)
            whose = COVERED[str(entry.get("target") or "self")]
            rows.append(self.about_damage(TAKES[effect], whose, **known))
        return rows

    def takes_no_little(self, _given) -> list[dict[int, int]]:
        """``prevent_damage_below_power``."""
        return [self.about_damage(at.TAKES_NO_LITTLE, at.OF_FORWARDS)]

    def changes(self, given: list) -> list[dict[int, int]]:
        """``damage_modifiers``."""
        rows = []
        for entry in given:
            known = {"AMOUNT": int(entry.get("amount") or 0)}
            if entry.get("turn") is not None:
                known["TURN"] = 1 if entry["turn"] == "mine" else 2
            by = entry.get("from")
            if by in ("effect", "battle"):
                battle = 1 << at.BY_NOTHING
                known["KINDS"] = battle if by == "battle" else 15 - battle
            scopes = {"self": at.OF_ITSELF, "party": at.OF_PARTY, "all": at.OF_ALL}
            whose = scopes[str(entry.get("scope") or "self")]
            rows.append(self.about_damage(at.CHANGES, whose, **known))
        return rows

    def shields_party(self, _given) -> list[dict[int, int]]:
        """``party_damage_zero``."""
        return [self.about_damage(at.SHIELDS_PARTY)]

    def deals_none(self, given: list) -> list[dict[int, int]]:
        """``damage_dealt``."""
        whom = {"forward": at.TO_FORWARD, "player": at.TO_PLAYER}
        whom["any"] = at.TO_FORWARD | at.TO_PLAYER
        rows = []
        for entry in given:
            if str(entry.get("effect") or "zero") == "zero":
                to = whom.get(str(entry.get("to") or "any"), 0)
                dull = int(bool(entry.get("while_dull")))
                rows.append(self.about_damage(at.DEALS_NONE, to, DULL=dull))
        return rows

    def deals_times(self, given: list) -> list[dict[int, int]]:
        """``damage_replacements``."""
        rows = []
        for entry in given:
            known = {"AMOUNT": int(entry.get("multiplier") or 2)}
            if entry.get("min_cost") is not None:
                known["COST"] = int(entry["min_cost"])
            rows.append(self.about_damage(at.DEALS_TIMES, **known))
        return rows

    def no_burst(self, given) -> list[dict[int, int]]:
        """``suppress_ex_burst_damage``."""
        most = None if given is True else given.get("max_cost")
        cost = MOST if most is None else int(most)
        return [self.about_damage(at.NO_BURST, COST=cost)]

    # Costs
    def cost(self, script, kinds: dict[str, Any]) -> int:
        """The first of the rows that ``kinds`` (script key -> what makes them) finds."""
        rows = []
        try:
            for key, make in kinds.items():
                given = script.spec(key)
                if given is not None and given is not False:
                    rows += make(self, given)
        except NoProgram:
            return at.NONE
        return self.linked(rows, at.K_SIZE, at.K_NEXT)

    def own_cost(self, script) -> int:
        return self.cost(script, OWN_COSTS)

    def costs(self, script) -> int:
        return self.cost(script, COSTS)

    def reduction(self, given: dict) -> list[dict[int, int]]:
        """``cost_reduction``."""
        needed = self.required(given.get("condition"))
        if given.get("control_name"):
            needed.append({at.C_NAMES: self.names(split(given["control_name"]))})
        row = {
            at.K_WHAT: at.COSTS_LESS,
            at.K_AMOUNT: int(given.get("amount") or 0),
            at.K_FLOOR: int(given.get("floor") or 0),
            at.K_IF: self.conditions(needed),
        }
        if given.get("set_to") is not None:
            row[at.K_WHAT], row[at.K_AMOUNT] = at.COSTS_SET, int(given["set_to"])
        return [row]

    def per_damage(self, amount) -> list[dict[int, int]]:
        return [{at.K_WHAT: at.COSTS_LESS_DAMAGE, at.K_AMOUNT: int(amount)}]

    def per_break_zone(self, given: dict) -> list[dict[int, int]]:
        job = self.table.name(str(given.get("job") or "").strip().lower())
        amount = int(given.get("amount") or 1)
        return [{at.K_WHAT: at.COSTS_LESS_BREAK, at.K_AMOUNT: amount, at.K_JOB: job}]

    def per_category(self, given: dict) -> list[dict[int, int]]:
        first, second = self.table.categories([str(given["category"])])
        row = {
            at.K_WHAT: at.COSTS_LESS_FIELD,
            at.K_AMOUNT: int(given.get("amount") or 1),
            at.K_CATEGORIES: first,
            at.K_CATEGORIES_2: second,
        }
        return [row]

    def only(self, element) -> list[dict[int, int]]:
        """``pay_only_element``."""
        number = self.table.ELEMENTS.index(str(element))
        return [{at.K_WHAT: at.COSTS_ONLY, at.K_ELEMENTS: number}]

    def unknown(self, _given) -> list[dict[int, int]]:
        raise NoProgram("Another way to pay")

    def for_others(self, what: int, given: dict, kinds: int) -> dict[int, int]:
        """A row about the cost of other cards."""
        kind = given.get("kind")
        if kind and str(kind) not in KINDS:
            raise NoProgram(f"The cost of a {kind}")
        return {
            at.K_WHAT: what,
            at.K_AMOUNT: int(given.get("amount") or 0),
            at.K_FLOOR: int(given.get("floor") or 0),
            at.K_KINDS: KINDS[str(kind)] if kind else kinds,
            at.K_JOB: at.NONE,
        }

    def for_play(self, given: list) -> list[dict[int, int]]:
        rows = []
        for entry in given:
            row = self.for_others(at.COSTS_PLAY, entry, CHARACTERS)
            names = [name for name in str(entry.get("name") or "").split("|") if name]
            row[at.K_NAMES] = self.names(names)
            rows.append(row)
        return rows

    def for_characters(self, given: dict) -> list[dict[int, int]]:
        row = self.for_others(at.COSTS_CHARACTER, given, CHARACTERS)
        if given.get("job"):
            row[at.K_JOB] = self.table.name(str(given["job"]).strip().lower())
        return [row]

    def for_summons(self, given: dict) -> list[dict[int, int]]:
        row = self.for_others(at.COSTS_SUMMON, given, 8)
        if given.get("element"):
            row[at.K_ELEMENTS] = self.elements([str(given["element"])])
        if given.get("card_name"):
            row[at.K_NAMES] = self.names([str(given["card_name"])])
        return [row]

    def more_for_summons(self, given: dict) -> list[dict[int, int]]:
        row = self.for_others(at.COSTS_SUMMON_MORE, given, 8)
        row[at.K_SIDE] = {"all": 0, "mine": 1, "opponent": 2}[given.get("scope", "all")]
        return [row]


class MissingIsNone(dict):
    """Entries of a script table: one that is missing is nil."""

    def __missing__(self, _key) -> None:
        return None


TAKES = {"zero": at.TAKES_NONE, "halve": at.TAKES_HALF, "reduce": at.TAKES_LESS}
COVERED = {
    "self": at.OF_ITSELF,
    "forwards": at.OF_FORWARDS,
    "other_forwards": at.OF_OTHERS,
    "characters": at.OF_ALL,
}
DEALT_BY = {
    "battle": at.BY_NOTHING,
    "summon": at.BY_SUMMON,
    "ability": at.BY_ABILITY,
    "special": at.BY_SPECIAL,
}
DAMAGE = {
    "damage_received": FieldAbilities.takes,
    "prevent_damage_below_power": FieldAbilities.takes_no_little,
    "damage_modifiers": FieldAbilities.changes,
    "party_damage_zero": FieldAbilities.shields_party,
    "damage_dealt": FieldAbilities.deals_none,
    "damage_replacements": FieldAbilities.deals_times,
    "suppress_ex_burst_damage": FieldAbilities.no_burst,
}
#: In the order in which ``Game.card_payment_spec`` applies them
OWN_COSTS = {
    "cost_reduction": FieldAbilities.reduction,
    "cost_reduction_per_damage": FieldAbilities.per_damage,
    "cost_reduction_per_break_zone": FieldAbilities.per_break_zone,
    "cost_reduction_per_category": FieldAbilities.per_category,
    "pay_only_element": FieldAbilities.only,
    "cast_cp_from": FieldAbilities.unknown,
}
COSTS = {
    "play_cost_reduction": FieldAbilities.for_play,
    "character_cost_reduction": FieldAbilities.for_characters,
    "summon_cost_reduction": FieldAbilities.for_summons,
    "summon_cost_increase": FieldAbilities.more_for_summons,
}
