"""Reads the part of Lua that card scripts are written in.

:func:`parse` turns a script into nested tuples, which ``programs.py`` makes a
program of numbers of. The scripts themselves stay the only source of what a card
does, and Lua still runs every one that ``programs.py`` cannot express.

Statements::

    ("local", names, values)    ("set", target, value)    ("do", call)
    ("if", ((condition, block), ...), otherwise or None)  ("return", values)
    ("for", name, first, last, step, block)
    ("in", names, value, block)                           ("while", condition, block)
    ("break",)

Expressions::

    ("nil",) ("true",) ("false",) ("number", n) ("string", s) ("name", s)
    ("index", value, key)       ("call", function, arguments)
    ("method", value, name, arguments)
    ("function", parameters, block, line)
    ("table", ((key or None, value), ...))
    ("not", value) ("-", value) ("#", value) ("binary", operator, left, right)
"""

from __future__ import annotations

import re
from sys import intern
from typing import Any

TOKEN = re.compile(
    r"""
    (?P<space>\s+|--\[\[.*?\]\]|--[^\n]*)
  | (?P<number>0[xX][0-9a-fA-F]+|\d+\.?\d*)
  | (?P<name>[A-Za-z_]\w*)
  | (?P<string>"(?:[^"\\\n]|\\.)*"|'(?:[^'\\\n]|\\.)*')
  | (?P<symbol>\.\.\.|\.\.|==|~=|<=|>=|//|[-+*/%^#<>=(){}\[\];:,.])
    """,
    re.VERBOSE | re.DOTALL,
)
KEYWORDS = frozenset(
    "and break do else elseif end false for function if in local nil not or repeat "
    "return then true until while goto".split()
)
#: How tightly each operator binds; those of a higher level bind first
LEVELS = {
    "or": 1,
    "and": 2,
    **dict.fromkeys(("<", ">", "<=", ">=", "~=", "=="), 3),
    "..": 4,
    **dict.fromkeys(("+", "-"), 5),
    **dict.fromkeys(("*", "/", "//", "%"), 6),
}
UNARY = 7
ESCAPES = {"n": "\n", "t": "\t", "\\": "\\", '"': '"', "'": "'"}


class NotRead(ValueError):
    """Lua that this reader does not know."""


def tokens(source: str) -> list[tuple[str, str, int]]:
    """``(kind, text, line)`` of each word; a keyword's kind is its text."""
    found, position, line = [], 0, 1
    while position < len(source):
        match = TOKEN.match(source, position)
        if match is None:
            raise NotRead(f"line {line}: {source[position : position + 20]!r}")
        kind, text = match.lastgroup, intern(match[0])
        if kind != "space":
            if kind == "symbol" or text in KEYWORDS:
                kind = text
            found.append((kind, text, line))
        line += text.count("\n")
        position = match.end()
    found.append(("end of file", "", line))
    return found


class Reader:
    """A recursive descent parser."""

    def __init__(self, source: str) -> None:
        self.tokens = tokens(source)
        self.position = 0

    @property
    def kind(self) -> str:
        return self.tokens[self.position][0]

    def take(self) -> str:
        text = self.tokens[self.position][1]
        self.position += 1
        return text

    def accept(self, kind: str) -> bool:
        if self.kind != kind:
            return False
        self.position += 1
        return True

    def expect(self, kind: str) -> str:
        if self.kind != kind:
            line = self.tokens[self.position][2]
            raise NotRead(f"line {line}: {self.kind!r}, not {kind!r}")
        return self.take()

    # Statements
    def block(self) -> tuple:
        found = []
        while self.kind not in ("end", "else", "elseif", "until", "end of file"):
            if self.accept(";"):
                continue
            if self.accept("return"):
                values = ()
                if self.kind not in ("end", "else", "elseif", ";", "end of file"):
                    values = self.expressions()
                self.accept(";")
                found.append(("return", values))
                break
            found.append(self.statement())
        return tuple(found)

    def statement(self) -> tuple:
        if self.accept("local"):
            if self.accept("function"):
                name = self.expect("name")
                return ("local", (name,), (self.function(),))
            names = [self.expect("name")]
            while self.accept(","):
                names.append(self.expect("name"))
            values = self.expressions() if self.accept("=") else ()
            return ("local", tuple(names), values)
        if self.accept("if"):
            return self.choice()
        if self.accept("for"):
            return self.loop()
        if self.accept("while"):
            condition = self.expression()
            self.expect("do")
            return ("while", condition, self.closed())
        if self.accept("break"):
            return ("break",)
        value = self.suffixed()
        if self.accept("="):
            return ("set", value, self.expression())
        if value[0] not in ("call", "method"):
            raise NotRead(f"line {self.tokens[self.position][2]}: not a statement")
        return ("do", value)

    def closed(self) -> tuple:
        block = self.block()
        self.expect("end")
        return block

    def choice(self) -> tuple:
        cases = []
        while True:
            condition = self.expression()
            self.expect("then")
            cases.append((condition, self.block()))
            if not self.accept("elseif"):
                break
        otherwise = self.block() if self.accept("else") else None
        self.expect("end")
        return ("if", tuple(cases), otherwise)

    def loop(self) -> tuple:
        names = [self.expect("name")]
        if self.accept("="):
            limits = self.expressions()
            self.expect("do")
            if not 2 <= len(limits) <= 3:
                raise NotRead("A numeric loop needs two or three numbers")
            step = limits[2] if len(limits) == 3 else ("number", 1)
            return ("for", names[0], limits[0], limits[1], step, self.closed())
        while self.accept(","):
            names.append(self.expect("name"))
        self.expect("in")
        value = self.expression()
        self.expect("do")
        return ("in", tuple(names), value, self.closed())

    # Expressions
    def expressions(self) -> tuple:
        found = [self.expression()]
        while self.accept(","):
            found.append(self.expression())
        return tuple(found)

    def expression(self, level: int = 0) -> tuple:
        if self.kind in ("not", "-", "#"):
            operator = self.take()
            left = (operator, self.expression(UNARY))
        else:
            left = self.simple()
        while LEVELS.get(self.kind, 0) > level:
            operator = self.take()
            bound = LEVELS[operator]
            # ``..`` groups to the right, the others to the left.
            right = self.expression(bound - 1 if operator == ".." else bound)
            left = ("binary", operator, left, right)
        return left

    def simple(self) -> tuple:
        kind = self.kind
        if kind in ("nil", "true", "false"):
            return (self.take(),)
        if kind == "number":
            text = self.take()
            return ("number", float(text) if "." in text else int(text, 0))
        if kind == "string":
            return ("string", self.string())
        if kind == "{":
            return self.table()
        if self.accept("function"):
            return self.function()
        return self.suffixed()

    def string(self) -> str:
        text = self.take()[1:-1]

        def escaped(match: re.Match) -> str:
            if match[1] not in ESCAPES:
                raise NotRead(f"The escape {match[0]!r}")
            return ESCAPES[match[1]]

        return re.sub(r"\\(.)", escaped, text)

    def table(self) -> tuple:
        self.expect("{")
        items = []
        while not self.accept("}"):
            key = None
            if self.accept("["):
                key = self.expression()
                self.expect("]")
                self.expect("=")
            elif self.kind == "name" and self.tokens[self.position + 1][0] == "=":
                key = ("string", self.take())
                self.take()
            items.append((key, self.expression()))
            if not (self.accept(",") or self.accept(";")) and self.kind != "}":
                raise NotRead(f"line {self.tokens[self.position][2]}: in a table")
        return ("table", tuple(items))

    def function(self) -> tuple:
        line = self.tokens[self.position][2]
        self.expect("(")
        names = []
        while not self.accept(")"):
            names.append(self.expect("name"))
            if self.kind != ")":
                self.expect(",")
        return ("function", tuple(names), self.closed(), line)

    def suffixed(self) -> tuple:
        if self.accept("("):
            value = self.expression()
            self.expect(")")
        else:
            value = ("name", self.expect("name"))
        while True:
            if self.accept("."):
                value = ("index", value, ("string", self.expect("name")))
            elif self.accept("["):
                value = ("index", value, self.expression())
                self.expect("]")
            elif self.accept(":"):
                name = self.expect("name")
                value = ("method", value, name, self.arguments())
            elif self.kind in ("(", "{", "string"):
                value = ("call", value, self.arguments())
            else:
                return value

    def arguments(self) -> tuple:
        if self.kind == "{":
            return (self.table(),)
        if self.kind == "string":
            return (("string", self.string()),)
        self.expect("(")
        if self.accept(")"):
            return ()
        found = self.expressions()
        self.expect(")")
        return found


def parse(source: str) -> tuple:
    """The statements of a script. Raises :class:`NotRead`."""
    reader = Reader(source)
    block = reader.block()
    reader.expect("end of file")
    return block


def literal(value: Any) -> tuple:
    """A Python value as :func:`parse` would have read it."""
    if isinstance(value, dict):
        entries = [(literal(key), literal(item)) for key, item in value.items()]
        return "table", tuple(entries)
    if isinstance(value, (list, tuple)):
        return "table", tuple([(None, literal(item)) for item in value])
    if isinstance(value, bool):
        return ("true",) if value else ("false",)
    if value is None:
        return ("nil",)
    return ("string", value) if isinstance(value, str) else ("number", value)
