"""Card scripts as programs of numbers, which ``effects.py`` runs on a block.

:class:`Compiler` turns a handler of a Lua script into nodes in the printing table:
``N_OP`` says what a node does, ``N_A`` to ``N_D`` are other nodes or plain numbers,
and ``N_NEXT`` is the statement that follows. The script itself is the only source;
what is not in the tables below raises :class:`NoProgram`, and the engine then runs the
script in Lua as before.

A value of a program is one number, and the compiler knows its type:

* ``number``; ``truth``, which is 0 or 1; ``text``, the number of a string;
* ``target``: the uid of a permanent; ``list``: where in the room of the program
  several of them are.

``NONE`` is nil. A type whose nil matters may be nil, except for ``truth``.
"""

from __future__ import annotations

from typing import Any

from . import layout as at
from .lua import NotRead, literal, parse

ZONES = {"forward": 1, "backup": 2, "monster": 4, "character": 7}
#: The same for cards that are not on the field
CARDS = {**ZONES, "summon": 8, "any": 15, "card": 15}
SCOPES = {
    "mine": 1,
    "self": 1,
    "own": 1,
    "opponent": 2,
    "opponents": 2,
    "all": 0,
    "any": 0,
}
#: Whose hand: ``LuaEffectContext._scope_players``
HANDS = {
    "mine": 1,
    "self": 1,
    "you": 1,
    "opponent": 2,
    "opponents": 2,
    "each": 0,
    "all": 0,
    "both": 0,
}
KEYWORDS = {
    "Haste": at.HASTE,
    "Brave": at.BRAVE,
    "First Strike": at.FIRST_STRIKE,
    "Cannot Attack": at.CANNOT_ATTACK,
    "Cannot Block": at.CANNOT_BLOCK,
    "Cannot Be Chosen": at.UNCHOSEN,
    "Cannot Be Chosen By Opponent": at.UNCHOSEN_BY_OPPONENT,
    "Cannot Be Chosen By Summons": at.UNCHOSEN_BY_SUMMONS,
    "Cannot Be Blocked": at.UNBLOCKED,
    "Must Block": at.MUST_BLOCK,
}
#: Those that a card can lose for a turn
LOSABLE = {name: KEYWORDS[name] for name in ("Haste", "Brave", "First Strike")}
#: Operations of ``ctx`` without a choice of their own:
#: name -> (node, types of the arguments, type of the result, whether it acts).
#: ``(type, value)`` is an argument that may be left out.
CONTEXT: dict[str, tuple] = {
    "source": (at.V_SOURCE, (), "target", False),
    "attacked_forward": (at.V_EVENT_SOURCE, (), "target", False),
    "event_player": (at.V_EVENT_PLAYER, (), "number", False),
    "leave_zone": (at.V_EVENT_ZONE, (), "text", False),
    "left_card_name": (at.V_EVENT_TITLE, (), "text", False),
    "is_party_attack": (at.V_PARTY, (), "truth", False),
    "has_attacking_element": (at.V_ATTACKS_WITH, ("element",), "truth", False),
    "summons_on_stack": (at.V_SUMMONS, (), "number", False),
    "own_forward_count": (at.V_FORWARDS, (), "number", False),
    "controls_card_name": (at.V_CONTROLS, ("name",), "truth", False),
    "cast_this_turn": (at.V_CAST, (("name", at.NONE),), "truth", False),
    "is_blocking": (at.V_IS_BLOCKING, ("target",), "truth", False),
    "source_is_attacker": (at.V_SOURCE_ATTACKS, (), "truth", False),
    "source_is_blocker": (at.V_SOURCE_BLOCKS, (), "truth", False),
    "attacking_forward": (at.V_ATTACKER, (), "target", False),
    "blocking_forward": (at.V_BLOCKER, (), "target", False),
    "has_blocker": (at.V_HAS_BLOCKER, (), "truth", False),
    "controller_damage": (at.V_DAMAGE_TAKEN, (), "number", False),
    "is_my_turn": (at.V_MY_TURN, (), "truth", False),
    "x_value": (at.V_X, (), "number", False),
    "sacrificed_power": (at.V_PAID_POWER, (), "number", False),
    "hand_count": (at.V_HAND, (("hands", 1),), "number", False),
    "forwards": (at.V_LIST_FORWARDS, (("scope", 0),), "list", False),
    "draw": (at.V_DRAW, (("number", 1),), "nothing", True),
    "activate_backups": (at.V_ACTIVATE_BACKUPS, (), "nothing", True),
    "deal_damage_opponent_forwards": (at.V_SWEEP, ("number",), "nothing", True),
    "discard_card": (at.V_MAY_DISCARD, (), "truth", True),
    "discard_card_mandatory": (at.V_DISCARD, (), "truth", True),
    "damage_controller": (at.V_DAMAGE_ME, ("number",), "nothing", True),
    "mark_delayed_break": (at.V_WATCH, ("target",), "nothing", True),
    "put_top_card_on_bottom": (at.V_TOP_TO_BOTTOM, (), "nothing", True),
    "party_members": (at.V_PARTY_MEMBERS, (), "list", False),
    "entered_from": (at.V_ENTERED_FROM, (), "text", False),
    "add_to_hand": (at.V_TO_HAND, ("card",), "nothing", True),
    "put_on_top_of_deck": (at.V_TO_TOP, ("card",), "nothing", True),
    "put_on_bottom_of_deck": (at.V_TO_BOTTOM, ("card",), "nothing", True),
    "put_card_in_break_zone": (at.V_TO_BREAK, ("card",), "nothing", True),
    "remove_card_from_game": (at.V_TO_REMOVED, ("card",), "nothing", True),
    "mill": (at.V_MILL, (("hands", 2), ("number", 1)), "number", True),
    "draw_cards": (at.V_DRAW_CARDS, (("hands", 1), ("number", 1)), "number", True),
    "damage_player": (
        at.V_DAMAGE_PLAYERS,
        (("hands", 2), ("number", 1)),
        "nothing",
        True,
    ),
    "discard_from_hand": (
        at.V_DISCARD_FROM,
        (("hands", 2), ("number", 1)),
        "number",
        True,
    ),
    "may": (at.V_MAY, (), "truth", True),
    "mark_once_per_turn": (at.V_ONCE, (("once", 0),), "truth", True),
}
#: The same for a permanent, whose uid is the first argument
TARGET: dict[str, tuple] = {
    "power": (at.V_POWER, (), "number", False),
    "cost": (at.V_COST, (), "number", False),
    "damage": (at.V_DAMAGED, (), "number", False),
    "is_active": (at.V_IS_ACTIVE, (), "truth", False),
    "is_dull": (at.V_IS_DULL, (), "truth", False),
    "is_forward": (at.V_IS_FORWARD, (), "truth", False),
    "is_on_field": (at.V_ON_FIELD, (), "truth", False),
    "has_name": (at.V_HAS_NAME, ("name",), "truth", False),
    "has_element": (at.V_HAS_ELEMENT, ("element",), "truth", False),
    "card": (at.V_CARD_OF, (), "card", False),
    "same_as": (at.V_SAME, ("target",), "truth", False),
    "deal_damage": (at.V_DAMAGE, ("number",), "nothing", True),
    "gain_power": (at.V_GAIN_POWER, ("number",), "nothing", True),
    "set_power": (at.V_SET_POWER, ("number",), "nothing", True),
    "suppress_abilities": (at.V_SUPPRESS, (), "nothing", True),
    "prevent_break": (at.V_UNBREAKABLE, (), "nothing", True),
    "prevent_next_damage": (at.V_SHIELD, (), "nothing", True),
    "dull": (at.V_DULL, (), "nothing", True),
    "activate": (at.V_ACTIVATE, (), "nothing", True),
    "freeze": (at.V_FREEZE, (), "nothing", True),
    "destroy": (at.V_DESTROY, (), "truth", True),
    "return_to_hand": (at.V_RETURN, (), "nothing", True),
    "remove_keyword": (at.V_LOSE, ("losable",), "nothing", True),
    "put_in_break_zone": (at.V_PUT_IN_BREAK, (), "nothing", True),
    "remove_from_game": (at.V_REMOVE, (), "nothing", True),
    "grant_keyword": (at.V_GRANT, ("keyword",), "nothing", True),
}
EVENT_FIELDS = {
    "zone": (at.V_EVENT_ZONE, "text"),
    "player": (at.V_EVENT_PLAYER, "number"),
    "broken": (at.V_EVENT_BROKEN, "truth"),
    "was_backup": (at.V_WAS_BACKUP, "truth"),
    "was_forward": (at.V_WAS_FORWARD, "truth"),
}
#: What a condition may count besides permanents
PLACES = {
    "hand": at.COUNTS_HAND,
    "break_zone": at.COUNTS_BREAK,
    "removed_from_game": at.COUNTS_REMOVED,
    "damage": at.COUNTS_DAMAGE,
}
#: What there is in a list
ITEMS = {"list": "target", "cards": "card"}
MINE = ("mine", "self", "you")
MOST = -at.NONE  # more than there can be of anything
CHARACTERS = 7
ARITHMETIC = {"+": at.V_ADD, "-": at.V_SUBTRACT, "*": at.V_MULTIPLY}
COMPARED = {
    "<": (at.V_LESS, False),
    ">": (at.V_LESS, True),
    "<=": (at.V_AT_MOST, False),
    ">=": (at.V_AT_MOST, True),
}
LITERALS = ("true", "false", "number", "string")
SEARCHES = ("search_card_name", "search_card_names", "search_card_type")
CARD_KINDS = {
    "Forward": at.FORWARD,
    "Backup": at.BACKUP,
    "Monster": at.MONSTER,
    "Summon": at.SUMMON,
}


class NoProgram(ValueError):
    """A handler that only Lua can run."""


class Local:
    """A local variable: a number of the running program, or something that is known
    here already (``constant``): a function, a table or the context."""

    def __init__(self, kind: str, slot: int = -1, constant: Any = None) -> None:
        self.kind = kind
        self.slot = slot
        self.constant = constant


def split(names: Any) -> list[str]:
    """Alternatives of a Card Name: ``"Galuf|Kelger"``."""
    return [name for name in str(names or "").split("|") if name.strip()]


def replaced(value: Any, given: dict[str, tuple]) -> Any:
    """An expression with other expressions for some of its names."""
    if not isinstance(value, tuple) or not value:
        return value
    if value[0] == "name" and len(value) == 2:
        return given.get(value[1], value)
    if value[0] in ("function", "local", "in", "for"):
        names = value[1] if value[0] != "for" else (value[1],)
        if not given.keys().isdisjoint(names):
            raise NoProgram("Two variables of the same name")
    return tuple([replaced(item, given) for item in value])


def sets(value: Any, name: str) -> bool:
    """Whether these statements give the variable ``name`` another value."""
    if not isinstance(value, tuple) or not value:
        return False
    if value[0] == "set" and value[1] == ("name", name):
        return True
    return any(sets(item, name) for item in value)


class Compiler:
    """Makes the programs of one script. ``table`` is the printing table."""

    def __init__(self, table, source: str) -> None:
        self.table = table
        self.acts = False
        self.kinds = ZONES
        self.file: dict[str, Local] = {}
        self.scope: list[dict[str, Local]] = []  # of the statement at hand
        self.result: dict[str, Any] = {}
        try:
            block = parse(source)
        except NotRead as error:
            raise NoProgram(str(error)) from error
        for statement in block:
            if statement[0] == "local" and len(statement[1]) == 1:
                value = statement[2][0] if statement[2] else ("nil",)
                self.file[statement[1][0]] = Local("constant", constant=value)
            elif statement[0] == "return" and statement[1]:
                self.result = self.fields(statement[1][0])
            else:
                raise NoProgram(f"{statement[0]} outside of a function")

    def fields(self, value: tuple) -> dict[str, Any]:
        """The named entries of a table in the script."""
        value = self.known(value)
        if value[0] != "table":
            raise NoProgram("Not a table")
        return {key[1]: item for key, item in value[1] if key and key[0] == "string"}

    def known(self, value: tuple) -> tuple:
        """What a name stands for that never changes, or a call of a function of the
        file that only returns something."""
        while True:
            if value[0] == "name":
                local = self.found(value[1], self.scope)
                if local is None or local.kind != "constant":
                    return value
                value = local.constant
                continue
            if value[0] != "call" or value[1][0] != "name":
                return value
            made = self.known(value[1])
            if made[0] != "function" or len(made[2]) != 1:
                return value
            returned = made[2][0]
            if returned[0] != "return" or len(returned[1]) != 1:
                return value
            given = dict.fromkeys(made[1], ("nil",))
            given.update(zip(made[1], map(self.known, value[2])))
            value = replaced(returned[1][0], given)

    def handler(self, *path: str) -> tuple[int, int]:
        """The first statement of the function at ``path`` in the script's table, and
        how often it can choose: 0, 1 or more."""
        entries, value = self.result, None
        for key in path:
            value = self.known(entries.get(key, ("nil",)))
            entries = self.fields(value) if value[0] == "table" else {}
        if value is None or value[0] != "function":
            raise NoProgram("Not a function")
        self.slots = self.choices = self.loops = self.depth = 0
        self.scope = []
        scope = [{name: Local("nil") for name in value[1]}]
        if value[1]:
            scope[0][value[1][0]] = Local("context")
        self.returns: list[str] = []
        first = self.block(value[2], scope)
        return first or self.node(at.V_DO, self.node(at.V_NOTHING)), self.choices

    def test(self, *path: str) -> int:
        """The same for a function that says whether an ability can be used. It must
        not change or choose anything."""
        self.acts = False
        first, choices = self.handler(*path)
        if self.acts or choices or set(self.returns) - {"truth", "nil"}:
            raise NoProgram("Not a condition")
        return first

    # Statements
    def node(self, op: int, a: int = 0, b: int = 0, c: int = 0, d: int = 0) -> int:
        place = self.table.room(at.N_SIZE)
        self.table.fill(place, (op, a, b, c, d, 0))
        return place

    def slot(self) -> int:
        if self.slots >= at.LOCALS_MAX:
            raise NoProgram("Too many variables")
        self.slots += 1
        return self.slots - 1

    def block(self, statements: tuple, outer: list) -> int:
        """The first node of a block; 0 for an empty one."""
        scope = [*outer, {}]
        before, self.scope = self.scope, scope
        first = last = 0
        for statement in statements:
            node = getattr(self, "do_" + statement[0], self.unknown)(statement, scope)
            if not node:
                continue
            if last:
                self.table.fill(last + at.N_NEXT, (node,))
            first, last = first or node, node
        self.scope = before
        return first

    def unknown(self, statement: tuple, _scope: list) -> int:
        raise NoProgram(f"The statement {statement[0]}")

    def do_local(self, statement: tuple, scope: list) -> int:
        _, names, values = statement
        if len(names) != 1:
            raise NoProgram("Several variables at once")
        value = values[0] if values else ("nil",)
        if value[0] in ("function", "table"):
            scope[-1][names[0]] = Local("constant", constant=value)
            return 0
        if value == ("nil",):
            local = Local("nil", self.slot())
            scope[-1][names[0]] = local
            return self.node(at.V_SET, local.slot, self.constant(at.NONE))
        node, kind = self.value(value, scope)
        if kind in ("context", "event", "nothing"):
            raise NoProgram(f"A variable for {kind}")
        local = scope[-1][names[0]] = Local(kind, self.slot())
        return self.node(at.V_SET, local.slot, node)

    def do_set(self, statement: tuple, scope: list) -> int:
        _, target, value = statement
        if target[0] != "name":
            raise NoProgram("A change in a table")
        local = self.look_up(target[1], scope)
        node, kind = self.value(value, scope)
        if local.slot < 0 or local.kind not in (kind, "nil") and kind != "nil":
            raise NoProgram(f"{target[1]} changes its type")
        if local.kind == "nil":
            local.kind = kind
        return self.node(at.V_SET, local.slot, node)

    def do_do(self, statement: tuple, scope: list) -> int:
        node, _kind = self.value(statement[1], scope)
        return self.node(at.V_DO, node)

    def do_if(self, statement: tuple, scope: list) -> int:
        _, cases, otherwise = statement
        rest = self.block(otherwise, scope) if otherwise else 0
        # The last case first, because each one refers to those after it. What runs
        # in between was counted already.
        for condition, block in reversed(cases):
            test = self.truth(condition, scope)
            rest = self.node(at.V_IF, test, self.block(block, scope), rest)
        return rest

    def do_return(self, statement: tuple, scope: list) -> int:
        if not statement[1]:
            self.returns.append("nil")
            return self.node(at.V_RETURN, 0)
        if len(statement[1]) != 1:
            raise NoProgram("Several results")
        node, kind = self.value(statement[1][0], scope)
        self.returns.append(kind)
        return self.node(at.V_RETURN, node)

    def do_in(self, statement: tuple, scope: list) -> int:
        _, names, value, block = statement
        if value[:2] != ("call", ("name", "ipairs")) or len(names) != 2:
            raise NoProgram("A loop that is not over a list")
        node, kind = self.value(value[2][0], scope)
        if kind not in ITEMS:
            raise NoProgram(f"A loop over {kind}")
        place, item = self.slot(), self.slot()
        inner = [*scope, {names[0]: Local("number", place)}]
        inner[-1][names[1]] = Local(ITEMS[kind], item)
        return self.node(at.V_EACH, item, node, self.body(block, inner), place)

    def body(self, block: tuple, scope: list) -> int:
        """The block of a loop: a choice in there counts as several."""
        before = self.choices
        node = self.block(block, scope)
        if self.choices > before:
            self.choices += 1
        return node

    # Values
    def constant(self, value: int) -> int:
        return self.node(at.V_CONSTANT, value)

    def found(self, name: str, scope: list) -> Local | None:
        for names in reversed(scope):
            if name in names:
                return names[name]
        return self.file.get(name)

    def look_up(self, name: str, scope: list) -> Local:
        local = self.found(name, scope)
        if local is None:
            raise NoProgram(f"The name {name}")
        return local

    def settled(self, value: Any) -> Any:
        """An argument that is known here, for a function that has other names."""
        if not isinstance(value, tuple) or not value:
            return value
        if value[0] == "name" and len(value) == 2:
            known = self.known(value)
            if known[0] == "name":
                raise NoProgram(f"The argument {known[1]}")
            return self.settled(known)
        return tuple([self.settled(item) for item in value])

    def value(self, value: tuple, scope: list) -> tuple[int, str]:
        """The node of an expression and its type."""
        return getattr(self, "of_" + NAMES.get(value[0], value[0]), self.not_known)(
            value, scope
        )

    def not_known(self, value: tuple, _scope: list) -> tuple[int, str]:
        raise NoProgram(f"The expression {value[0]}")

    def of_nil(self, _value, _scope) -> tuple[int, str]:
        return self.constant(at.NONE), "nil"

    def of_true(self, _value, _scope) -> tuple[int, str]:
        return self.constant(1), "truth"

    def of_false(self, _value, _scope) -> tuple[int, str]:
        return self.constant(0), "truth"

    def of_number(self, value, _scope) -> tuple[int, str]:
        number = value[1]
        if number != int(number) or abs(number) >= -at.NONE:
            raise NoProgram(f"The number {number}")
        return self.constant(int(number)), "number"

    def of_string(self, value, _scope) -> tuple[int, str]:
        return self.constant(self.table.text(value[1])), "text"

    def of_name(self, value, scope) -> tuple[int, str]:
        local = self.look_up(value[1], scope)
        if local.kind == "constant":
            return self.value(local.constant, [])
        if local.kind == "context":
            return 0, "context"
        if local.slot < 0:
            raise NoProgram(f"The value of {value[1]}")
        return self.node(at.V_LOCAL, local.slot), local.kind

    def of_index(self, value, scope) -> tuple[int, str]:
        _, owner, key = value
        node, kind = self.value(owner, scope)
        if kind in ITEMS:
            place = self.typed(key, "number", scope)
            return self.node(at.V_ITEM, node, place), ITEMS[kind]
        name = key[1] if key[0] == "string" else None
        if kind == "context" and name == "controller":
            return self.node(at.V_SEAT), "number"
        if kind == "context" and name == "event":
            return self.node(at.V_EVENT), "event"
        if kind == "event" and name in EVENT_FIELDS:
            op, result = EVENT_FIELDS[name]
            return self.node(op), result
        raise NoProgram(f"{kind}.{name}")

    def of_not(self, value, scope) -> tuple[int, str]:
        return self.node(at.V_NOT, self.truth(value[1], scope)), "truth"

    def of_minus(self, value, scope) -> tuple[int, str]:
        node = self.typed(value[1], "number", scope)
        return self.node(at.V_SUBTRACT, self.constant(0), node), "number"

    def of_length(self, value, scope) -> tuple[int, str]:
        node, kind = self.value(value[1], scope)
        if kind not in ITEMS:
            raise NoProgram(f"The length of {kind}")
        return self.node(at.V_LENGTH, node), "number"

    def truth(self, value: tuple, scope: list) -> int:
        """A node that is 1 or 0, as Lua sees the value."""
        if value[0] == "binary" and value[1] in ("and", "or"):
            op = at.V_AND if value[1] == "and" else at.V_OR
            left = self.truth(value[2], scope)
            return self.node(op, left, self.truth(value[3], scope))
        node, kind = self.value(value, scope)
        if kind == "truth":
            return node
        if kind == "nil":
            return self.node(at.V_GIVEN, node)
        if kind in ("number", "text", "target", "card", "event"):
            return self.node(at.V_GIVEN, node)
        raise NoProgram(f"Whether {kind} is true")

    def typed(self, value: tuple, kind: str, scope: list) -> int:
        node, found = self.value(value, scope)
        if found != kind:
            raise NoProgram(f"{found}, not {kind}")
        return node

    def of_binary(self, value, scope) -> tuple[int, str]:
        _, operator, left, right = value
        if operator in ("and", "or"):
            return self.either(operator, left, right, scope)
        if operator in ("==", "~="):
            a, one = self.value(left, scope)
            b, other = self.value(right, scope)
            same = one == other and one in ("number", "text", "truth")
            if not same and "nil" not in (one, other):
                raise NoProgram(f"Whether {one} is {other}")
            node = self.node(at.V_EQUAL, a, b)
            return self.node(at.V_NOT, node) if operator == "~=" else node, "truth"
        if operator not in ARITHMETIC and operator not in COMPARED:
            raise NoProgram(f"The operator {operator}")
        a = self.typed(left, "number", scope)
        b = self.typed(right, "number", scope)
        if operator in ARITHMETIC:
            return self.node(ARITHMETIC[operator], a, b), "number"
        op, swapped = COMPARED[operator]
        return self.node(op, b, a) if swapped else self.node(op, a, b), "truth"

    def either(self, operator, left, right, scope) -> tuple[int, str]:
        """``left and right`` or ``left or right`` as a value."""
        if operator == "and":
            test = self.truth(left, scope)
            node, kind = self.value(right, scope)
            if kind == "truth":
                return self.node(at.V_AND, test, node), kind
            return self.node(at.V_CHOICE, test, node, self.constant(at.NONE)), kind
        node, kind = self.value(left, scope)
        other, second = self.value(right, scope)
        if kind == "truth" and second == "truth":
            return self.node(at.V_OR, node, other), kind
        if kind == "truth" or second not in (kind, "nil") and kind != "nil":
            raise NoProgram(f"{kind} or {second}")
        return self.node(at.V_ELSE, node, other), second if kind == "nil" else kind

    # Calls
    def of_call(self, value, scope) -> tuple[int, str]:
        _, function, arguments = value
        if function[0] != "name":
            raise NoProgram("A call of a value")
        local = self.look_up(function[1], scope)
        body = local.constant if local.kind == "constant" else None
        if body is None or body[0] != "function":
            raise NoProgram(f"The function {function[1]}")
        if self.depth > 4:
            raise NoProgram("Functions that call each other")
        first, last, inner = 0, 0, {}
        for i, name in enumerate(body[1]):
            given = arguments[i] if i < len(arguments) else ("nil",)
            known = self.known(given)
            if known[0] == "table" or known[0] in LITERALS and not sets(body[2], name):
                inner[name] = Local("constant", constant=self.settled(known))
                continue
            node, kind = self.value(given, scope)
            if kind == "context":
                inner[name] = Local("context")
                continue
            inner[name] = Local(kind, self.slot())
            setting = self.node(at.V_SET, inner[name].slot, node)
            if first:
                self.table.fill(last + at.N_NEXT, (setting,))
            first, last = first or setting, setting
        returns, self.returns = self.returns, []
        self.depth += 1
        block = self.block(body[2], [inner])
        self.depth -= 1
        kinds, self.returns = set(self.returns) - {"nil"}, returns
        if len(kinds) > 1:
            raise NoProgram("Results of several types")
        kind = kinds.pop() if kinds else "nothing"
        return self.node(at.V_CALL, first, block), kind

    def of_method(self, value, scope) -> tuple[int, str]:
        _, owner, name, arguments = value
        node, kind = self.value(owner, scope)
        if kind == "target":
            if name not in TARGET:
                raise NoProgram(f"target:{name}")
            return self.operation(TARGET[name], arguments, scope, node)
        if kind != "context":
            raise NoProgram(f"{kind}:{name}")
        if name in CONTEXT:
            return self.operation(CONTEXT[name], arguments, scope)
        special = getattr(self, "ctx_" + name, None)
        if special is None:
            raise NoProgram(f"ctx:{name}")
        return special(arguments, scope)

    def operation(self, row, arguments, scope, *first) -> tuple[int, str]:
        op, kinds, result, acts = row
        self.acts |= acts
        if len(arguments) > len(kinds):
            raise NoProgram("Too many arguments")
        nodes = list(first)
        for i, kind in enumerate(kinds):
            given = arguments[i] if i < len(arguments) else ("nil",)
            if isinstance(kind, tuple):
                kind, default = kind
                if given == ("nil",):
                    nodes.append(self.constant(default))
                    continue
            if kind in ("number", "target", "card"):
                nodes.append(self.typed(given, kind, scope))
            else:
                nodes.append(self.constant(self.known_text(kind, given)))
        return self.node(op, *nodes), result

    def written(self, value: tuple) -> Any:
        """A text, number or truth that the script writes out; None for nil."""
        value = self.known(value)
        if value[0] in ("string", "number"):
            return value[1]
        if value[0] in ("true", "false", "nil"):
            return {"true": True, "false": False, "nil": None}[value[0]]
        raise NoProgram("Only known when it runs")

    def known_text(self, kind: str, value: tuple) -> int:
        """The number of a text that means something: a name, an Element."""
        text = self.written(value)
        if not isinstance(text, str):
            raise NoProgram(f"{text!r} as {kind}")
        if kind == "name":
            return self.table.name(text.strip().lower())
        if kind == "once":
            return self.table.once(text)
        known = {"scope": SCOPES, "hands": HANDS, "keyword": KEYWORDS}.get(kind)
        if kind == "losable":
            known = LOSABLE
        if kind == "element":
            known = {name: 1 << i for i, name in enumerate(self.table.ELEMENTS)}
        if text not in known:
            raise NoProgram(f"{text!r} as {kind}")
        return known[text]

    def ctx_discard_opponent_card(self, arguments, scope) -> tuple[int, str]:
        one = self.constant(1)
        node = self.node(at.V_DISCARD_FROM, self.constant(2), one)
        return self.node(at.V_LESS, self.constant(0), node), "truth"

    def ctx_return_card_from_break_zone(self, arguments, scope) -> tuple[int, str]:
        if len(arguments) != 1 or arguments[0][0] != "string":
            raise NoProgram("A choice in the Break Zone")
        only = arguments[0][1] == "Character"
        return self.node(at.V_RETURN_CARD, only), "truth"

    def ctx_play_from_break_zone(self, arguments, scope) -> tuple[int, str]:
        kind, limit, dull = [
            self.written(value) for value in (*arguments, *3 * (("nil",),))
        ][:3]
        if kind not in (None, "Character", "Forward", "Backup", "Monster"):
            raise NoProgram(f"Play a {kind}")
        kinds = (
            CHARACTERS if kind == "Character" else 1 << CARD_KINDS[kind or "Forward"]
        )
        most = MOST if limit is None else int(limit)
        self.acts = True
        how = kinds | at.PLAYED_DULL if dull else kinds
        return self.node(at.V_PLAY_BROKEN, how, most), "target"

    # Searches
    def ctx_search_card_name(self, arguments, scope) -> tuple[int, str]:
        return self.search([self.written(arguments[0])])

    def ctx_search_card_names(self, arguments, scope) -> tuple[int, str]:
        value = self.known(arguments[0])
        if value[0] != "table":
            raise NoProgram("Names that are not written out")
        return self.search([self.written(item) for _, item in value[1]])

    def ctx_search_card_type(self, arguments, scope) -> tuple[int, str]:
        given = [self.written(argument) for argument in arguments]
        kind, category, name = (*given, None, None)[:3]
        if kind not in CARD_KINDS:
            raise NoProgram(f"A search for {kind!r}")
        return self.search([name] if name else [], CARD_KINDS[kind], category)

    def search(self, names, kind=None, category=None) -> tuple[int, str]:
        spec = {"SP_ZONES": CARDS["any"] if kind is None else 1 << kind}
        if category:
            first, second = self.table.categories((category,))
            spec["SP_CATEGORIES"], spec["SP_CATEGORIES_2"] = first, second
        spec["SP_NAMES"] = self.names([str(name) for name in names])
        self.acts = True
        return self.node(at.V_SEARCH, self.table.spec(spec)), "truth"

    def ctx_search(self, arguments, _scope) -> tuple[int, str]:
        spec = self.card_spec(arguments[0] if arguments else ("nil",))
        self.acts = True
        return self.node(at.V_FIND, self.table.spec(spec)), "card"

    # Cards that are not on the field
    def zone_cards(self, arguments, every: int) -> tuple[int, str]:
        """``ctx:select_cards`` and ``ctx:cards``."""
        value = self.known(arguments[0]) if arguments else ("nil",)
        if value[0] not in ("nil", "table"):
            raise NoProgram("A description that is not written out")
        entries = value[1] if value[0] == "table" else ()
        given = {key[1]: item for key, item in entries if key}
        zone = self.written(given.pop("zone", ("nil",))) or "break_zone"
        scope = self.written(given.pop("scope", ("nil",))) or "mine"
        places = {"break_zone": 0, "hand": at.FROM_HAND}
        if every:
            places["removed_from_game"] = at.FROM_REMOVED
        if zone not in places or scope not in HANDS:
            raise NoProgram(f"Cards of {scope} in {zone}")
        rest = tuple([(("string", key), item) for key, item in given.items()])
        spec = self.card_spec(("table", rest))
        spec["SP_SCOPE"] = HANDS[scope]
        where = places[zone] | every
        return self.node(at.V_CARDS, self.table.spec(spec), where), "cards"

    def ctx_select_cards(self, arguments, _scope) -> tuple[int, str]:
        return self.zone_cards(arguments, 0)

    def ctx_cards(self, arguments, _scope) -> tuple[int, str]:
        return self.zone_cards(arguments, at.EVERY_CARD)

    def ctx_play_card(self, arguments, scope) -> tuple[int, str]:
        node = self.typed(arguments[0], "card", scope)
        dull = len(arguments) > 1 and bool(self.written(arguments[1]))
        self.acts = True
        return self.node(at.V_PLAY_CARD, node, int(dull)), "target"

    # Choices
    def chosen(self, spec: int, several: bool, listed: bool) -> tuple[int, str]:
        self.choices += 1
        op = at.V_CHOOSE_SOME if several else at.V_CHOOSE
        return self.node(op, spec, listed), "list" if listed else "target"

    def filtered(self, zones, scope=None, **known) -> tuple[int, str]:
        """The older helpers: one target, with a few filters."""
        spec = {"SP_ZONES": zones, "SP_SCOPE": 0, "SP_COUNT": 1}
        # They take any other scope for both sides.
        spec["SP_SCOPE"] = {"mine": 1, "self": 1, "opponent": 2, "opponents": 2}.get(
            scope, 0
        )
        spec.update({key: value for key, value in known.items() if value is not None})
        return self.chosen(self.table.spec(spec), False, False)

    def ctx_choose_forward(self, _arguments, _scope) -> tuple[int, str]:
        return self.filtered(1)

    def ctx_choose_opponent_forward(self, _arguments, _scope) -> tuple[int, str]:
        return self.filtered(1, "opponent")

    def ctx_choose_backup(self, _arguments, _scope) -> tuple[int, str]:
        return self.filtered(2)

    def ctx_choose_character(self, arguments, _scope) -> tuple[int, str]:
        return self.filtered(7, *[self.written(value) for value in arguments])

    def ctx_choose_forward_filtered(self, arguments, _scope) -> tuple[int, str]:
        given = [self.written(value) for value in arguments]
        scope, most, condition = (*given, None, None, None)[:3]
        dull = {"dull": 1, "active": 0}.get(condition)
        damaged = 1 if condition == "damaged" else None
        return self.filtered(1, scope, SP_MAX=most, SP_DULL=dull, SP_DAMAGED=damaged)

    def ctx_choose_forward_cost(self, arguments, _scope) -> tuple[int, str]:
        scope, least, most = [self.written(value) for value in arguments]
        return self.filtered(1, scope, SP_MIN=least, SP_MAX=most)

    def ctx_choose_backup_filtered(self, arguments, _scope) -> tuple[int, str]:
        given = [self.written(value) for value in arguments]
        scope, least, most = (*given, None, None, None)[:3]
        return self.filtered(2, scope, SP_MIN=least, SP_MAX=most)

    def ctx_choose_target(self, arguments, _scope) -> tuple[int, str]:
        spec = self.spec(arguments[0] if arguments else ("nil",), {"slots"})
        spec["SP_COUNT"] = 1
        return self.chosen(self.table.spec(spec), True, False)

    def ctx_choose_targets(self, arguments, _scope) -> tuple[int, str]:
        spec = self.spec(arguments[0] if arguments else ("nil",))
        return self.chosen(self.table.spec(spec), True, True)

    def ctx_has_target(self, arguments, _scope) -> tuple[int, str]:
        spec = self.spec(arguments[0] if arguments else ("nil",))
        return self.node(at.V_HAS_TARGET, self.table.spec(spec)), "truth"

    def ctx_all_matching(self, arguments, _scope) -> tuple[int, str]:
        given = arguments[0] if arguments else ("nil",)
        spec = self.table.spec(self.spec(given, {"snapshot"}))
        value = self.known(given)
        for key, item in value[1] if value[0] == "table" else ():
            if key == ("string", "snapshot") and self.written(item):
                self.choices += 2  # it is no choice that a probe can make
                return self.node(at.V_SNAPSHOT, spec), "list"
        return self.node(at.V_LIST, spec), "list"

    def ctx_select_mode(self, arguments, scope) -> tuple[int, str]:
        labels = self.known(arguments[0])
        if labels[0] != "table" or len(labels[1]) > 8:
            raise NoProgram("Actions that are not written out")
        texts = [self.table.text(self.written(item)) for _, item in labels[1]]
        given = self.known(arguments[1]) if len(arguments) > 1 else ("table", ())
        if given[0] == "nil":
            given = ("table", ())
        if given[0] != "table" or any(key for key, _ in given[1]):
            raise NoProgram("Whether an action can be selected")
        first = 0
        for _, item in reversed(given[1]):
            node = self.node(at.V_DO, self.truth(item, scope))
            self.table.fill(node + at.N_NEXT, (first,))
            first = node
        self.choices += 1
        return self.node(at.V_MODE, self.table.numbers(texts), first), "number"

    def ctx_count(self, arguments, _scope) -> tuple[int, str]:
        how, spec = self.counted(self.plain(arguments[0]) or {} if arguments else {})
        return self.node(at.V_COUNT, how, self.table.spec(spec)), "number"

    def ctx_condition(self, arguments, _scope) -> tuple[int, str]:
        given = self.plain(arguments[0]) if arguments else None
        return self.node(at.V_MEETS, self.conditions(self.required(given))), "truth"

    def ctx_has_card(self, arguments, _scope) -> tuple[int, str]:
        given = dict(self.plain(arguments[0]) or {}) if arguments else {}
        place, scope = given.pop("zone", None), given.pop("scope", None) or "mine"
        places = {"hand": at.COUNTS_HAND, None: at.COUNTS_BREAK}
        places["break_zone"] = at.COUNTS_BREAK
        if place not in places or scope not in HANDS:
            raise NoProgram(f"Cards of {scope} in {place}")
        spec = self.card_spec(literal(given))
        spec["SP_SCOPE"] = HANDS[scope]
        count = self.node(at.V_COUNT, places[place], self.table.spec(spec))
        return self.node(at.V_LESS, self.constant(0), count), "truth"

    # Conditions
    def names(self, names) -> int:
        """Where the numbers of these names are, 0 for none."""
        numbers = [self.table.name(name.strip().lower()) for name in names]
        return self.table.numbers(numbers) if numbers else 0

    def linked(self, rows, size: int, next_field: int) -> int:
        """Write ``rows`` (field -> number) as a list. Returns where it starts."""
        following = 0
        for row in reversed(list(rows)):
            numbers = [0] * size
            for field, number in row.items():
                numbers[field] = number
            numbers[next_field] = following
            following = self.table.room(size)
            self.table.fill(following, numbers)
        return following

    def counts(self, how: int, spec: dict[str, int], least: int, most: int = MOST):
        """The condition that there are so many of what ``spec`` describes."""
        return {
            at.C_COUNTS: how,
            at.C_SPEC: self.table.spec(spec),
            at.C_MIN: least,
            at.C_MAX: most,
        }

    def required(self, given: dict | None) -> list[dict[int, int]]:
        """What ``abilities.condition_met`` checks."""
        if given is None:
            return []
        rest = dict(given)
        turn, names = rest.pop("turn", None), rest.pop("control_name", None)
        row = {at.C_DAMAGE: int(rest.pop("min_damage", None) or 0)}
        if turn is not None:
            row[at.C_TURN] = 1 if turn in MINE else 2
        if names:
            row[at.C_NAMES] = self.names(split(names))
        found = [row]
        least, most = rest.pop("min", None), rest.pop("max", None)
        if rest.pop("min_source_jobs", None) is not None:
            raise NoProgram("How many Jobs a card has")
        if least is not None or most is not None:
            bounds = int(least or 0), MOST if most is None else int(most)
            found.append(self.counts(*self.counted(rest), *bounds))
        return found

    def counted(self, given: dict) -> tuple[int, dict[str, int]]:
        """How ``abilities.count_matching`` counts, and what."""
        rest = dict(given)
        zone, distinct = rest.pop("zone", "field"), rest.pop("distinct", None)
        if zone == "field":
            if distinct not in (None, "element"):
                raise NoProgram(f"Every different {distinct}")
            how = at.COUNTS_ELEMENTS if distinct else at.COUNTS_FIELD
            return how, self.spec(literal(rest))
        if distinct is not None or zone not in PLACES:
            raise NoProgram(f"Every different {distinct} in {zone}")
        return PLACES[zone], self.card_spec(literal(rest))

    def conditions(self, rows) -> int:
        return self.linked(rows, at.C_SIZE, at.C_NEXT)

    def plain(self, value: tuple) -> Any:
        """A constant of the script as Python has it."""
        value = self.known(value)
        if value[0] != "table":
            return self.written(value)
        if all(key is None for key, _ in value[1]) and value[1]:
            return [self.plain(item) for _, item in value[1]]
        if any(key is None or key[0] != "string" for key, _ in value[1]):
            raise NoProgram("A list with names")
        return {key[1]: self.plain(item) for key, item in value[1]}

    def card_spec(self, value: tuple) -> dict[str, int]:
        """What a description of cards that are not on the field asks for
        (``card_matches``)."""
        self.kinds = CARDS
        try:
            found = self.spec(value)
        finally:
            self.kinds = ZONES
        wrong = found.keys() & {"SP_DULL", "SP_DAMAGED", "SP_ATTACKING", "SP_BLOCKING"}
        if wrong or found.get("SP_NOT_SELF"):
            raise NoProgram("A card that is not on the field cannot be that")
        return found

    def spec(self, value: tuple, ignored=frozenset()) -> dict[str, int]:
        """What a table that describes targets asks for (``matching_refs``)."""
        value = self.known(value)
        found: dict[str, int] = {"SP_ZONES": 7, "SP_COUNT": 1}
        if self.kinds is CARDS:
            found["SP_ZONES"] = CARDS["any"]
        if value[0] == "nil":
            return found
        if value[0] != "table":
            raise NoProgram("A description that is not written out")
        for key, item in value[1]:
            if key is None or key[0] != "string":
                raise NoProgram("A list as a description")
            if key[1] not in ignored:
                self.spec_entry(found, key[1], self.known(item))
        return found

    def spec_entry(self, found: dict[str, int], key: str, item: tuple) -> None:
        if key in ("element", "exclude_element", "name", "exclude_name", "job"):
            texts = self.texts(item)
            if key.endswith("element"):
                bits = sum(1 << self.table.ELEMENTS.index(text) for text in set(texts))
                found["SP_ELEMENTS" if key == "element" else "SP_NOT_ELEMENTS"] = bits
                return
            names = [self.table.name(text.strip().lower()) for text in texts]
            place = {"name": "SP_NAMES", "exclude_name": "SP_NOT_NAMES"}
            found[place.get(key, "SP_JOBS")] = self.table.numbers(names)
        elif key == "category":
            first, second = self.table.categories(self.texts(item))
            found["SP_CATEGORIES"], found["SP_CATEGORIES_2"] = first, second
        elif key == "cost" and item[0] == "table":
            costs = [self.written(cost) for _, cost in item[1]]
            if any(cost != int(cost) or not 0 <= cost < 31 for cost in costs):
                raise NoProgram(f"cost = {costs} in a description")
            found["SP_COSTS"] = sum(1 << int(cost) for cost in set(costs))
        elif key == "any_of":
            following = 0
            if item[0] != "table":
                raise NoProgram("Alternatives that are not written out")
            for _, alternative in reversed(item[1]):
                # The zones and side of an alternative are its own.
                other = self.spec(alternative, {"scope"})
                other["SP_NEXT"] = following
                following = self.table.spec(other)
            found["SP_ANY"] = following
        else:
            self.spec_value(found, key, self.written(item))

    def spec_value(self, found: dict[str, int], key: str, value: Any) -> None:
        if value is None:
            return
        numbers = {"count": "SP_COUNT", "min_cost": "SP_MIN", "max_cost": "SP_MAX"}
        truths = {
            "up_to": "SP_UP_TO",
            "dull": "SP_DULL",
            "damaged": "SP_DAMAGED",
            "attacking": "SP_ATTACKING",
            "blocking": "SP_BLOCKING",
            "exclude_self": "SP_NOT_SELF",
        }
        if key == "kind" and str(value).strip().lower() in self.kinds:
            found["SP_ZONES"] = self.kinds[str(value).strip().lower()]
        elif key == "scope" and value in SCOPES:
            found["SP_SCOPE"] = SCOPES[value]
        elif key in numbers and value == int(value):
            found[numbers[key]] = int(value)
        elif key in truths and isinstance(value, bool):
            found[truths[key]] = int(value)
        elif key == "cost" and value == int(value):
            found["SP_MIN"] = found["SP_MAX"] = int(value)
        else:
            raise NoProgram(f"{key} = {value!r} in a description")

    def texts(self, value: tuple) -> list[str]:
        if value[0] == "table":
            return [str(self.written(item)) for _, item in value[1]]
        return [str(self.written(value))]


#: Expressions whose method cannot be named after their sign
NAMES = {"-": "minus", "#": "length"}
