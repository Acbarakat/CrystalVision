"""Prepares the engine's Python for Cython (build time only).

The compiled engine (``compiled.py``) is made from the ``.py`` files of the
Python one. Cython makes typed code fast and leaves the rest nearly as slow
as before, so this module works out types and removes what keeps a function
in Python, from what the sources already say. Nothing here changes what the
rules do, and every line keeps its number, so tracebacks point into the real
files.

Types come from annotations. A class declared in one of the ``.pxd`` files is
a *typed class*; ``Permanent | None``, ``list[Permanent]`` or a dataclass
field ``players: list[PlayerState]`` say what a variable or its elements are.
``int``, ``str`` or ``list`` are never used as C types: Lua hands the rules
floats, and a zone is not exactly a list. Cython checks the class of every
value stored in a typed variable, so a wrong annotation raises ``TypeError``
instead of going unnoticed.

What :func:`write` changes:

* functions and methods get a C entry point (``cpdef``) in the ``.pxd``, with
  the types of parameters, results and local variables;
* a generator expression that is used up on the spot (``any(...)``,
  ``tuple(...)``, ``next(..., None)``) and a comprehension over typed objects
  become a function of their own with a plain loop, because C functions cannot
  contain generators and comprehension variables cannot have types;
* a property of a typed class is a method plus ``property(method)``, and typed
  code calls the method directly;
* a static method of a typed class becomes a normal one;
* a method that is not called but passed on (``selector = self.choose``)
  becomes ``getattr(self, "choose")``; Cython would forget ``self``;
* an imported typed class stays a name of the module, which Cython would drop;
* an import of a module that is only a ``.pxd`` in C goes (``flat/arrays.py``);
* ``functools.lru_cache`` is the one of ``_native``, which keeps less and writes less;
* a dataclass gets a ``__repr__``; the one Cython writes fails in any thread
  but the one that imported the module;
* ``object.__setattr__(x, "name", value)``, which sets an attribute past a
  frozen dataclass or a ``__setattr__``, is a plain C assignment.
"""

from __future__ import annotations

import ast
import copy
import re
from dataclasses import dataclass, field
from pathlib import Path

# A *kind* says what is known about a value: the name of a typed class,
# ``("of", kind)`` for something with such elements, ``("map", kind)`` for a
# dictionary with such values, ``NONE`` for None, or None for "anything".
NONE = "None"
EMPTY = ("of", NONE)

_SEQUENCES = {
    "list",
    "tuple",
    "set",
    "frozenset",
    "Sequence",
    "Iterable",
    "Iterator",
    "Collection",
}
_CONSUMERS = {"tuple", "list", "set", "frozenset", "sorted", "sum", "min", "max"}
_CONSUMER_METHODS = {"join", "extend", "update", "fromkeys"}
_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
_SCOPES = (ast.FunctionDef, ast.Lambda)
_NOT_LIFTED = (
    ast.Lambda,
    ast.NamedExpr,
    ast.Await,
    ast.Yield,
    ast.YieldFrom,
)
GETTER = "_prop_"


def merge(kinds) -> object:
    """The kind of a value that is one of ``kinds``."""
    kinds = set(kinds)
    rest = kinds - {NONE}
    if not rest:
        return NONE if kinds else None
    if len(rest) > 1:
        rest -= {EMPTY}
    return rest.pop() if len(rest) == 1 else None


@dataclass
class World:
    """What the sources of all compiled modules say about their classes."""

    #: their names, such as ``engine.rules``
    modules: set[str] = field(default_factory=set)
    classes: set[str] = field(default_factory=set)
    typed: set[str] = field(default_factory=set)
    attributes: dict[tuple[str, str], object] = field(default_factory=dict)
    properties: set[tuple[str, str]] = field(default_factory=set)
    statics: set[tuple[str, str]] = field(default_factory=set)
    fields: set[tuple[str, str]] = field(default_factory=set)
    methods: set[tuple[str, str]] = field(default_factory=set)
    returns: dict[object, object] = field(default_factory=dict)
    #: annotated variables of the modules, and functions imported ``as`` a name
    globals: dict[str, object] = field(default_factory=dict)
    aliases: dict[str, str] = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Annotations
    # ------------------------------------------------------------------
    def annotated(self, node: ast.expr | None) -> object:
        """The kind an annotation promises."""
        if node is None:
            return None
        if isinstance(node, ast.Constant):
            if node.value is None:
                return NONE
            if isinstance(node.value, str):
                return self.annotated(ast.parse(node.value, mode="eval").body)
            return None
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            return merge([self.annotated(node.left), self.annotated(node.right)])
        if isinstance(node, ast.Name):
            return node.id if node.id in self.classes else None
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            inner = node.slice
            items = inner.elts if isinstance(inner, ast.Tuple) else [inner]
            items = [i for i in items if not _is(i, ...)]
            if node.value.id in _SEQUENCES:
                element = merge([self.annotated(item) for item in items])
                return ("of", element) if element not in (None, NONE) else None
            if node.value.id in ("dict", "Mapping") and len(items) == 2:
                value = self.annotated(items[1])
                return ("map", value) if value not in (None, NONE) else None
        return None

    # ------------------------------------------------------------------
    # Reading the sources
    # ------------------------------------------------------------------
    def read(self, tree: ast.Module, pxd: str) -> None:
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                for name in node.names:
                    if name.asname is not None:
                        self.aliases[name.asname] = name.name
        for node in tree.body:
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                kind = self.annotated(node.annotation)
                known = self.globals.setdefault(node.target.id, kind)
                if known != kind:
                    self.globals[node.target.id] = None
            if isinstance(node, ast.FunctionDef):
                kind = self.annotated(node.returns)
                known = self.returns.setdefault(node.name, kind)
                if known != kind:
                    self.returns[node.name] = None
            elif isinstance(node, ast.ClassDef):
                self._read_class(node)
        owner = None
        for line in pxd.splitlines():
            if match := re.match(r"cdef class (\w+)(?:\((\w+)\))?", line):
                owner = match[1]
                inherited = [name for base, name in self.fields if base == match[2]]
                self.fields.update((owner, name) for name in inherited)
            elif match := re.match(r"\s+cdef (?:public|readonly) (\w+) (\w+)$", line):
                self.fields.add((owner, match[2]))
                if match[1] in self.classes:
                    self.attributes[owner, match[2]] = match[1]

    def _read_class(self, node: ast.ClassDef) -> None:
        with_setter = {
            decorator.value.id
            for item in node.body
            if isinstance(item, ast.FunctionDef)
            for decorator in item.decorator_list
            if isinstance(decorator, ast.Attribute)
        }
        for item in node.body:
            if isinstance(item, ast.AnnAssign):
                self.attributes[node.name, item.target.id] = self.annotated(
                    item.annotation
                )
            elif isinstance(item, ast.FunctionDef):
                kind = self.annotated(item.returns)
                self.returns[node.name, item.name] = kind
                decorators = [ast.unparse(d) for d in item.decorator_list]
                if decorators == ["property"]:
                    self.attributes[node.name, item.name] = kind
                if node.name in self.typed:
                    if "property" not in decorators and item.name not in with_setter:
                        self.methods.add((node.name, item.name))
                    if decorators == ["property"] and item.name not in with_setter:
                        self.properties.add((node.name, item.name))
                    elif decorators == ["staticmethod"]:
                        self.statics.add((node.name, item.name))
                if item.name == "__init__":
                    for line in ast.walk(item):
                        if isinstance(line, ast.AnnAssign) and isinstance(
                            line.target, ast.Attribute
                        ):
                            self.attributes.setdefault(
                                (node.name, line.target.attr),
                                self.annotated(line.annotation),
                            )

    def drop_statics_used_by_class(self, trees: list[ast.Module]) -> None:
        """``Game.helper(...)`` has no instance to call a method on."""
        for tree in trees:
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                    self.statics.discard((node.value.id, node.attr))

    # ------------------------------------------------------------------
    # Expressions
    # ------------------------------------------------------------------
    def kind(self, node: ast.AST | None, env: dict[str, object]) -> object:
        """What is known about the value of ``node``."""
        if isinstance(node, ast.Name):
            return env.get(node.id, self.globals.get(node.id))
        if isinstance(node, ast.Constant):
            return NONE if node.value is None else None
        if isinstance(node, ast.NamedExpr):
            return self.kind(node.value, env)
        if isinstance(node, ast.IfExp):
            return merge([self.kind(node.body, env), self.kind(node.orelse, env)])
        if isinstance(node, ast.BoolOp):
            return merge([self.kind(value, env) for value in node.values])
        if isinstance(node, ast.Attribute):
            owner = self.kind(node.value, env)
            return self.attributes.get((owner, node.attr))
        if isinstance(node, ast.Subscript):
            owner = self.kind(node.value, env)
            if isinstance(node.slice, ast.Slice):
                return owner if _is_container(owner) else None
            return owner[1] if _is_container(owner) else None
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            return self._container(
                [
                    (
                        self.elements(item.value, env)
                        if isinstance(item, ast.Starred)
                        else self.kind(item, env)
                    )
                    for item in node.elts
                ]
            )
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            kind = merge([self.kind(node.left, env), self.kind(node.right, env)])
            return kind if _is_container(kind) else None
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
            return self._container([self.kind(node.elt, self.inside(node, env))])
        if isinstance(node, ast.Call):
            return self._call(node, env)
        return None

    @staticmethod
    def _container(kinds: list) -> object:
        if not kinds:
            return EMPTY
        element = merge(kinds)
        return ("of", element) if element is not None else None

    def _call(self, node: ast.Call, env: dict[str, object]) -> object:
        function = node.func
        if isinstance(function, ast.Name):
            if function.id in env:
                return None
            if function.id in self.classes:
                return function.id
            if function.id in _SEQUENCES | {"reversed", "sorted"}:
                if not node.args:
                    return EMPTY
                element = self.elements(node.args[0], env)
                return ("of", element) if element is not None else None
            name = self.aliases.get(function.id, function.id)
            return self.returns.get(name)
        if isinstance(function, ast.Attribute):
            if function.attr == "__new__" and node.args:  # Game.__new__(Game)
                made = node.args[0]
                known = isinstance(made, ast.Name) and made.id in self.classes
                return made.id if known else None
            owner = self.kind(function.value, env)
            if isinstance(owner, str):
                return self.returns.get((owner, function.attr))
            if _is_container(owner):
                if owner[0] == "map" and function.attr == "get":
                    default = [self.kind(arg, env) for arg in node.args[1:]]
                    return merge([owner[1], *default])
                if owner[0] == "map" and function.attr == "values":
                    return ("of", owner[1])
                if function.attr == "pop" and owner[0] == "of":
                    return owner[1]
        return None

    def elements(self, node: ast.expr, env: dict[str, object]) -> object:
        """What iterating ``node`` gives."""
        kind = self.kind(node, env)
        return kind[1] if isinstance(kind, tuple) and kind[0] == "of" else None

    def loop(self, target: ast.expr, iterated: ast.expr, env) -> dict[str, object]:
        """Kinds of the loop variables of ``for target in iterated``."""
        kinds = dict.fromkeys(_names(target))
        if (
            _is_call(iterated, "enumerate")
            and isinstance(target, ast.Tuple)
            and len(target.elts) == 2
        ):
            target, iterated = target.elts[1], iterated.args[0]
        if isinstance(target, ast.Name):
            kinds[target.id] = self.elements(iterated, env)
        return kinds

    def inside(self, node, env: dict[str, object]) -> dict[str, object]:
        """The variables as seen by the element of comprehension ``node``."""
        env = dict(env)
        for generator in node.generators:
            env.update(self.loop(generator.target, generator.iter, env))
        return env

    def variables(
        self, function: ast.FunctionDef, owner: str | None, outer: dict | None = None
    ) -> dict[str, object]:
        """The kind of every parameter and local variable of ``function``."""
        env = dict(outer or {})
        bound = _bound(function)
        for name in bound:
            env[name] = None
        given: dict[str, list] = {}
        arguments = function.args
        parameters = arguments.posonlyargs + arguments.args
        for index, argument in enumerate(parameters + arguments.kwonlyargs):
            kind = self.annotated(argument.annotation)
            if index == 0 and owner is not None:
                kind = owner
            given[argument.arg] = [kind]
        for special in (arguments.vararg, arguments.kwarg):
            if special is not None:
                given[special.arg] = [None]
        assignments = _Assignments(function)
        # An annotated variable is what it says, whatever is assigned to it.
        promised = {
            name: kind
            for name, node in assignments.annotations.items()
            if (kind := self.annotated(node)) not in (None, NONE)
        }
        # Each round knows more variables, so more of what is assigned.
        while True:
            found = {}
            for name in bound:
                if name in promised:
                    found[name] = promised[name]
                    continue
                kinds = list(given.get(name, []))
                for value, how in assignments.of.get(name, ()):
                    if how == "opaque":
                        kinds.append(None)
                    elif how == "value":
                        kinds.append(self.kind(value, env))
                    elif how == "element":
                        kinds.append(self.elements(value, env))
                    else:
                        target, iterated = value
                        kinds.append(self.loop(target, iterated, env)[name])
                found[name] = merge(kinds)
            if all(env[name] == kind for name, kind in found.items()):
                return env
            env.update(found)


def _is(node: ast.AST, value: object) -> bool:
    return isinstance(node, ast.Constant) and node.value is value


def _is_container(kind: object) -> bool:
    return isinstance(kind, tuple)


def _is_call(node: ast.AST, *names: str) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in names
    )


def _names(target: ast.AST) -> list[str]:
    """The variables that assigning to ``target`` sets: in ``a, b.x = ...``
    that is ``a``, not ``b``."""
    return [
        n.id
        for n in ast.walk(target)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    ]


class _Assignments(ast.NodeVisitor):
    """Everything assigned to each local variable of one function."""

    def __init__(self, function: ast.FunctionDef) -> None:
        self.of: dict[str, list[tuple[object, str]]] = {}
        self.annotations: dict[str, ast.expr] = {}
        for statement in function.body:
            self.visit(statement)

    def _bind(self, target: ast.AST, value: object, how: str) -> None:
        if isinstance(target, ast.Name):
            self.of.setdefault(target.id, []).append((value, how))
        elif isinstance(target, (ast.Tuple, ast.List, ast.Starred)):
            for name in _names(target):
                self.of.setdefault(name, []).append((None, "opaque"))

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            if isinstance(target, ast.Tuple) and all(
                isinstance(item, ast.Name) for item in target.elts
            ):
                same = isinstance(node.value, ast.Tuple) and len(
                    node.value.elts
                ) == len(target.elts)
                for index, item in enumerate(target.elts):
                    if same:  # a, b = x, y
                        self._bind(item, node.value.elts[index], "value")
                    else:  # first, second = state.players
                        self._bind(item, node.value, "element")
            else:
                self._bind(target, node.value, "value")
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if isinstance(node.target, ast.Name):
            self.annotations[node.target.id] = node.annotation
            self.of.setdefault(node.target.id, [])
        if node.value is not None:
            self._bind(node.target, node.value, "value")
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        self._bind(node.target, None, "opaque")
        self.generic_visit(node)

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        self._bind(node.target, node.value, "value")
        self.generic_visit(node)

    def visit_For(self, node: ast.For) -> None:
        for name in _names(node.target):
            self.of.setdefault(name, []).append(((node.target, node.iter), "loop"))
        self.generic_visit(node)

    def visit_withitem(self, node: ast.withitem) -> None:
        if node.optional_vars is not None:
            for name in _names(node.optional_vars):
                self.of.setdefault(name, []).append((None, "opaque"))
        self.generic_visit(node)

    def _named(self, node) -> None:
        if node.name:
            self.of.setdefault(node.name, []).append((None, "opaque"))
        self.generic_visit(node)

    visit_ExceptHandler = visit_MatchAs = visit_MatchStar = _named

    def visit_Import(self, node) -> None:
        for name in node.names:
            bound = (name.asname or name.name).partition(".")[0]
            self.of.setdefault(bound, []).append((None, "opaque"))

    visit_ImportFrom = visit_Import

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.of.setdefault(node.name, []).append((None, "opaque"))
        for inner in ast.walk(node):
            if isinstance(inner, ast.Nonlocal):
                for name in inner.names:
                    self.of.setdefault(name, []).append((None, "opaque"))

    def visit_Lambda(self, node: ast.Lambda) -> None:
        pass


def _bound(function: ast.FunctionDef) -> set[str]:
    """The names that are local to ``function``."""
    arguments = function.args
    names = {
        a.arg
        for a in arguments.posonlyargs
        + arguments.args
        + arguments.kwonlyargs
        + [x for x in (arguments.vararg, arguments.kwarg) if x is not None]
    }
    names.update(_Assignments(function).of)
    for statement in function.body:
        for node in ast.walk(statement):
            if isinstance(node, (ast.Global, ast.Nonlocal)):
                names.difference_update(node.names)
    return names


# ----------------------------------------------------------------------
# Rewriting
# ----------------------------------------------------------------------
class _Rewriter(ast.NodeTransformer):
    """Rewrites expressions of one function; :class:`Module` turns the result
    into edits of the source text. ``env`` holds the kinds of the variables in
    scope, ``local`` the names that are not globals."""

    def __init__(self, module: Module, env: dict, local: set[str]) -> None:
        self.module = module
        self.world = module.world
        self.env = env
        self.local = local

    def within(self, env: dict, local: set[str]) -> _Rewriter:
        return _Rewriter(self.module, env, local)

    # -- properties and methods -----------------------------------------
    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        name = (self.world.kind(node.value, self.env), node.attr)
        node = self.generic_visit(node)
        if not isinstance(node.ctx, ast.Load):
            return node
        if name in self.world.properties:
            method = ast.Attribute(node.value, GETTER + node.attr, ast.Load())
            return ast.Call(method, [], [])
        if name in self.world.methods and not getattr(node, "is_called", False):
            function = ast.Name("getattr", ast.Load())
            return ast.Call(function, [node.value, ast.Constant(node.attr)], [])
        return node

    # -- generator expressions and comprehensions ----------------------
    def visit_Call(self, node: ast.Call) -> ast.AST:
        function = node.func
        name = function.id if isinstance(function, ast.Name) else None
        first = node.args[0] if node.args else None
        if isinstance(first, ast.GeneratorExp) and not node.keywords:
            if name in ("any", "all") and len(node.args) == 1:
                if lifted := self._lift(first, name, None):
                    return lifted
            if name == "next" and (
                len(node.args) == 1
                or isinstance(node.args[1], (ast.Constant, ast.Name))
            ):
                if lifted := self._lift(first, name, (node.args[1:] or [None])[0]):
                    return lifted
        if isinstance(first, ast.GeneratorExp) and (
            name in _CONSUMERS
            or isinstance(function, ast.Attribute)
            and function.attr in _CONSUMER_METHODS
        ):
            node.args[0] = ast.ListComp(first.elt, first.generators)
        return self.generic_visit(node)

    def _comprehension(self, node) -> ast.AST:
        kinds = self.world.inside(node, self.env)
        targets = [n for g in node.generators for n in _names(g.target)]
        if not isinstance(node, ast.GeneratorExp) and any(
            kinds[name] in self.module.usable for name in targets
        ):
            if lifted := self._lift(node, type(node).__name__, None):
                return lifted
        # Not lifted: rewritten where it is, in its own scope.
        env = dict(self.env)
        for index, generator in enumerate(node.generators):
            inner = self.within(env, self.local | set(targets))
            generator.iter = inner.visit(generator.iter)
            env = {**env, **self.world.loop(generator.target, generator.iter, env)}
            inner = self.within(env, self.local | set(targets))
            generator.ifs = [inner.visit(test) for test in generator.ifs]
        inner = self.within(env, self.local | set(targets))
        for part in ("elt", "key", "value"):
            if hasattr(node, part):
                setattr(node, part, inner.visit(getattr(node, part)))
        return node

    visit_ListComp = visit_SetComp = visit_DictComp = _comprehension
    visit_GeneratorExp = _comprehension

    def _lift(self, node, what: str, default: ast.expr | None) -> ast.Call | None:
        """``node`` as a call to a new function that loops over it."""
        if any(isinstance(inner, _NOT_LIFTED) for inner in ast.walk(node)):
            return None
        targets = {n for g in node.generators for n in _names(g.target)}
        if targets & {
            inner.id
            for inner in ast.walk(node.generators[0].iter)
            if isinstance(inner, ast.Name)
        }:
            return None  # the outer variable of that name is read first
        used = [
            inner.id
            for part in (node, default)
            if part is not None
            for inner in ast.walk(part)
            if isinstance(inner, ast.Name)
        ]
        free = [n for n in dict.fromkeys(used) if n in self.local and n not in targets]
        kinds = self.world.inside(node, self.env)
        body: list[ast.stmt]
        done: list[ast.stmt]
        start: list[ast.stmt] = []
        if what in ("any", "all"):
            test = node.elt if what == "any" else ast.UnaryOp(ast.Not(), node.elt)
            found = ast.Return(ast.Constant(what == "any"))
            body = [ast.If(test, [found], [])]
            done = [ast.Return(ast.Constant(what != "any"))]
        elif what == "next":
            body = [ast.Return(node.elt)]
            done = [
                (
                    ast.Raise(ast.Name("StopIteration", ast.Load()), None)
                    if default is None
                    else ast.Return(default)
                )
            ]
        else:
            result = ast.Name("result_", ast.Load())
            stored = ast.Name("result_", ast.Store())
            done = [ast.Return(result)]
            if what == "DictComp":
                start = [ast.Assign([stored], ast.Dict([], []))]
                place = ast.Subscript(result, node.key, ast.Store())
                body = [ast.Assign([place], node.value)]
            else:
                empty = (
                    ast.List([], ast.Load())
                    if what == "ListComp"
                    else ast.Call(ast.Name("set", ast.Load()), [], [])
                )
                start = [ast.Assign([stored], empty)]
                add = "append" if what == "ListComp" else "add"
                method = ast.Attribute(result, add, ast.Load())
                body = [ast.Expr(ast.Call(method, [node.elt], []))]
        for generator in reversed(node.generators):
            for test in reversed(generator.ifs):
                body = [ast.If(test, body, [])]
            body = [ast.For(generator.target, generator.iter, body, [])]
        name = f"lifted_{len(self.module.lifted)}_"
        self.module.lifted.append("")  # keeps the number of an inner one apart
        place = int(name.split("_")[1])
        parameters = [ast.arg(n) for n in free]
        arguments = ast.arguments([], parameters, None, [], [], None, [])
        function = ast.FunctionDef(name, arguments, start + body + done, [], None)
        env = {n: self.env.get(n) for n in free} | {n: kinds[n] for n in targets}
        inner = self.within(env, set(free) | targets)
        function.body = [inner.visit(statement) for statement in function.body]
        self.module.lifted[place] = ast.unparse(ast.fix_missing_locations(function))
        result_type = {
            "any": "bint",
            "all": "bint",
            "ListComp": "list",
            "SetComp": "set",
            "DictComp": "dict",
        }.get(what, "object")
        types = {n: k for n, k in env.items() if k in self.module.usable}
        self.module.functions.append(
            _locals_line({n: k for n, k in types.items() if n in targets}, "")
            + f"cdef {result_type} {name}("
            + ", ".join(f"{types.get(n, 'object')} {n}" for n in free)
            + (") except -1" if result_type == "bint" else ")")
        )
        return ast.Call(
            ast.Name(name, ast.Load()), [ast.Name(n, ast.Load()) for n in free], []
        )

    def visit_Lambda(self, node: ast.Lambda) -> ast.AST:
        names = {argument.arg for argument in node.args.args}
        used = {n.id for n in ast.walk(node.body) if isinstance(n, ast.Name)}
        plain = not (
            node.args.vararg
            or node.args.kwarg
            or node.args.kwonlyargs
            or node.args.defaults
            or used & self.local - names
            or any(
                isinstance(inner, (*_NOT_LIFTED, *_COMPREHENSIONS))
                for inner in ast.walk(node.body)
            )
        )
        if plain:  # a sort key that needs nothing from around it
            name = f"lifted_{len(self.module.lifted)}_"
            function = ast.FunctionDef(
                name, node.args, [ast.Return(node.body)], [], None
            )
            self.module.lifted.append(ast.unparse(ast.fix_missing_locations(function)))
            return ast.Name(name, ast.Load())
        env = {**self.env, **dict.fromkeys(names)}
        node.body = self.within(env, self.local | names).visit(node.body)
        return node


def _locals_line(types: dict[str, str], indent: str) -> str:
    if not types:
        return ""
    given = ", ".join(f"{name}={kind}" for name, kind in sorted(types.items()))
    return f"{indent}@cython.locals({given})\n"


def typed_classes(pxd: str) -> set[str]:
    """The classes a ``.pxd`` file declares."""
    return set(re.findall(r"^cdef class (\w+)", pxd, re.MULTILINE))


def _declared(pxd: str) -> set[str]:
    """``name`` or ``Class.name`` of the functions it declares itself."""
    names, owner = set(), None
    for line in pxd.splitlines():
        if match := re.match(r"cdef class (\w+)", line):
            owner = match[1]
        elif line and not line[0].isspace():
            owner = None
        if match := re.match(r"\s*c?p?def [^(]*?(\w+)\(", line):
            names.add(f"{owner}.{match[1]}" if owner and line[0] == " " else match[1])
    return names


class Module:
    """One module on its way to Cython."""

    def __init__(
        self, name: str, source: str, tree: ast.Module, pxd: str, world: World
    ) -> None:
        self.name = name  # "engine.rules": below the translated package
        self.pxd = pxd
        self.world = world
        self.tree = tree
        self.own = typed_classes(pxd)
        #: typed classes that may be named in this module's ``.pxd``
        self.usable = self.own | {
            name.strip()
            for line in re.findall(r"^from \S+ cimport (.*)$", pxd, re.MULTILINE)
            for name in line.split(",")
            if name.strip()[:1].isupper()
        }
        self.lifted: list[str] = []
        self.functions: list[str] = []  # declarations for the ``.pxd``
        self.methods: dict[str, list[str]] = {}
        self.edits: list[tuple[int, int, bytes]] = []
        self.skipped: list[tuple[str, str]] = []
        self.shows_fields = False
        self.data = source.encode("utf-8")
        self.lines = [0]
        for line in self.data.splitlines(keepends=True):
            self.lines.append(self.lines[-1] + len(line))

    # -- text ----------------------------------------------------------
    def _start(self, node: ast.AST) -> int:
        return self.lines[node.lineno - 1] + node.col_offset

    def _end(self, node: ast.AST) -> int:
        return self.lines[node.end_lineno - 1] + node.end_col_offset

    def _line(self, number: int) -> bytes:
        return self.data[self.lines[number - 1] : self.lines[number]].rstrip(b"\n")

    def _replace(self, start: int, end: int, text: str) -> None:
        """Replace a piece of source; line breaks in it stay in number."""
        missing = self.data[start:end].count(b"\n") - text.count("\n")
        if missing:
            text = text[:-1] + "\n" * missing + text[-1:]
        self.edits.append((start, end, text.encode("utf-8")))

    def _fill_blank(self, number: int, text: str) -> bool:
        """Put ``text`` on line ``number`` if it is blank."""
        if number < 1 or number >= len(self.lines) or self._line(number).strip():
            return False
        start = self.lines[number - 1]
        if any(start <= edit[0] <= self.lines[number] for edit in self.edits):
            return False
        self.edits.append((start, start, text.encode("utf-8")))
        return True

    def _rewrite(self, node: ast.AST, rewriter: _Rewriter) -> None:
        """Edit the text of the expressions of ``node`` that change."""
        for name, value in ast.iter_fields(node):
            for child in value if isinstance(value, list) else [value]:
                if isinstance(child, ast.FunctionDef):
                    self._inner_function(child, rewriter)
                elif isinstance(child, ast.Expr) and self._sets(child, rewriter):
                    owner, name, value = child.value.args
                    text = f"{ast.unparse(owner)}.{name.value} = "
                    self._replace(self._start(child), self._start(value), text)
                    self._rewrite_expression(value, rewriter)
                    end = self._end(value)
                    self._replace(end, self._end(child), "")
                elif isinstance(child, ast.expr):
                    self._rewrite_expression(child, rewriter)
                elif isinstance(child, ast.AST):
                    self._rewrite(child, rewriter)

    def _sets(self, node: ast.Expr, rewriter: _Rewriter) -> bool:
        """Whether ``node`` is ``object.__setattr__(typed, "field", value)``."""
        call = node.value
        if not isinstance(call, ast.Call) or len(call.args) != 3:
            return False
        name = ast.unparse(call.func)
        owner = self.world.kind(call.args[0], rewriter.env)
        return (
            name in ("object.__setattr__", "set_attribute")
            and isinstance(call.args[1], ast.Constant)
            and (owner, call.args[1].value) in self.world.fields
            and owner in self.usable
        )

    def _rewrite_expression(self, node: ast.expr, rewriter: _Rewriter) -> None:
        before = ast.dump(node)
        lifted, functions = len(self.lifted), len(self.functions)
        after = rewriter.visit(copy.deepcopy(node))
        if before == ast.dump(after):
            return
        # The smallest piece of text that covers the change: go down as long
        # as the outermost node itself is the same.
        parts = list(self._children(node))
        changed = list(self._children(after))
        if (
            type(node) is type(after)
            and not isinstance(node, (*_COMPREHENSIONS, ast.Lambda, ast.JoinedStr))
            and len(parts) == len(changed)
            and self._shell(node) == self._shell(after)
        ):
            del self.lifted[lifted:], self.functions[functions:]
            for part in parts:
                self._rewrite_expression(part, rewriter)
            return
        text = ast.unparse(ast.fix_missing_locations(after))
        start, end = self._start(node), self._end(node)
        if not text.endswith((")", "]", "}")) or self.data[start:end].count(b"\n"):
            text = f"({text})"
        self._replace(start, end, text)

    @staticmethod
    def _children(node: ast.AST):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.keyword):
                yield child.value
            elif isinstance(child, ast.expr):
                yield child

    @staticmethod
    def _shell(node: ast.AST) -> list:
        """What ``node`` is apart from its child expressions."""
        shell = []
        for name, value in ast.iter_fields(node):
            items = value if isinstance(value, list) else [value]
            for item in items:
                if isinstance(item, ast.keyword):
                    shell.append((name, item.arg))
                elif isinstance(item, ast.expr):
                    # Its caller may want a generator to become a list.
                    shell.append((name, isinstance(item, ast.GeneratorExp)))
                elif isinstance(item, ast.AST):
                    shell.append((name, type(item)))
                else:
                    shell.append((name, item))
        return shell

    def _inner_function(self, function: ast.FunctionDef, outer: _Rewriter) -> None:
        env = self.world.variables(function, None, outer.env)
        self._rewrite(function, outer.within(env, outer.local | _bound(function)))

    # -- functions -----------------------------------------------------
    def translate(self, python: set[str]) -> None:
        """Work out every edit and declaration; ``python``: names of functions
        that some call needs as Python functions."""
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Call):
                node.func.is_called = True
        known = _declared(self.pxd)
        for node in self.tree.body:
            if isinstance(node, ast.FunctionDef):
                self._function(node, None, node.name in known, python)
            elif isinstance(node, ast.ClassDef):
                for item in node.body:
                    if isinstance(item, ast.FunctionDef):
                        declared = f"{node.name}.{item.name}" in known
                        self._function(item, node.name, declared, python)
                self._repr(node)

    def _repr(self, node: ast.ClassDef) -> None:
        """Give a typed dataclass a ``__repr__`` that works in every thread."""
        if node.name not in self.own or not any(
            ast.unparse(decorator).startswith("dataclass")
            for decorator in node.decorator_list
        ):
            return
        if any(getattr(item, "name", None) == "__repr__" for item in node.body):
            return
        names = tuple(
            item.target.id
            for item in node.body
            if isinstance(item, ast.AnnAssign)
            and "repr=False" not in ast.unparse(item).replace(" ", "")
        )
        text = f"    def __repr__(self): return show_fields(self, {names!r})"
        # Blank lines after the class or between its functions; some of them
        # already hold something else.
        lines = [node.end_lineno + 1, node.end_lineno + 2]
        for item in node.body:
            if isinstance(item, ast.FunctionDef):
                decorators = [d.lineno for d in item.decorator_list]
                lines.append(min([item.lineno, *decorators]) - 1)
        if not any(self._fill_blank(line, text) for line in lines):
            raise ValueError(f"{self.name}: no blank line after class {node.name}")
        self.shows_fields = True

    def _function(
        self,
        function: ast.FunctionDef,
        owner: str | None,
        declared: bool,
        python: set[str],
    ) -> None:
        name = function.name
        decorators = [ast.unparse(d) for d in function.decorator_list]
        label = f"{owner}.{name}" if owner else name
        static = (owner, name) in self.world.statics
        is_method = owner is not None and not (
            {"staticmethod", "classmethod"} & set(decorators)
        )
        env = self.world.variables(function, owner if is_method else None)
        self._rewrite(function, _Rewriter(self, env, _bound(function)))
        indent = "    " if owner else ""
        arguments = function.args
        first_line = min(
            [function.lineno] + [d.lineno for d in function.decorator_list]
        )
        if (owner, name) in self.world.properties:
            getter = GETTER + name
            if self._fill_blank(
                function.end_lineno + 1, f"{indent}{name} = property({getter})"
            ):
                decorator = function.decorator_list[0]
                self.edits.append(
                    (self._start(decorator) - 1, self._end(decorator), b"")
                )
                start = self.data.index(name.encode(), self._start(function))
                self.edits.append((start, start, GETTER.encode()))
                name, decorators = getter, []
            else:
                raise ValueError(f"{self.name}: no blank line after property {label}")
        elif static:
            decorator = function.decorator_list[0]
            self.edits.append((self._start(decorator) - 1, self._end(decorator), b""))
            start = self.data.index(b"(", self._start(function)) + 1
            extra = b"self, " if arguments.args or arguments.kwonlyargs else b"self"
            self.edits.append((start, start, extra))
            decorators = []
        # Cython cannot share a typed variable with an inner function, and a C
        # function cannot have any.
        closures = self._closures(function)
        shared = {
            node.id
            for inner in closures
            for node in ast.walk(inner)
            if isinstance(node, ast.Name)
        }
        types = {
            name: kind
            for name, kind in env.items()
            if kind in self.usable and (name == "self" or name not in shared)
        }
        parameters = arguments.posonlyargs + arguments.args
        given = {a.arg for a in parameters + arguments.kwonlyargs}
        local = {n: k for n, k in types.items() if n not in given}
        reason = (
            self._why_not(function, name, decorators, owner, python)
            or closures
            and f"closure at line {function.lineno + closures[0].lineno - 1}"
            or None
        )
        if reason is not None:
            self.skipped.append((label, reason))
            # Still a Python function, but its variables can have types.
            if types and not decorators and not name.startswith("__") and not declared:
                every = {n: k for n, k in types.items() if n != "self"}
                if every:
                    text = _locals_line(every, indent).rstrip()
                    self._fill_blank(first_line - 1, text)
            return
        if declared:
            return
        plain = len(parameters) - len(arguments.defaults)
        parts = ["self"] if static else []
        for index, argument in enumerate(parameters):
            if index == 0 and owner is not None and not static:
                parts.append(argument.arg)
                continue
            kind = types.get(argument.arg, "object")
            parts.append(f"{kind} {argument.arg}" + ("=*" if index >= plain else ""))
        for argument, default in zip(arguments.kwonlyargs, arguments.kw_defaults):
            kind = types.get(argument.arg, "object")
            parts.append(f"{kind} {argument.arg}" + ("" if default is None else "=*"))
        returned = self.world.annotated(function.returns)
        result = returned if returned in self.usable else "object"
        text = _locals_line(local, indent)
        text += f"{indent}cpdef {result} {name}({', '.join(parts)})"
        if owner is None:
            self.functions.append(text)
        else:
            self.methods.setdefault(owner, []).append(text)

    def _why_not(
        self,
        function: ast.FunctionDef,
        name: str,
        decorators: list[str],
        owner: str | None,
        python: set[str],
    ) -> str | None:
        """Why ``function`` cannot be a C function; None if it can."""
        if owner is not None and owner not in self.own:
            return "class is not typed"
        if name.startswith("__"):
            return "special method"
        if decorators:
            return "decorated"
        if function.args.vararg or function.args.kwarg:
            return "* or ** parameters"
        if name in python:
            return "called without an earlier argument"
        for statement in function.body:
            for node in ast.walk(statement):
                if isinstance(node, (ast.Yield, ast.YieldFrom)):
                    return "generator"
        return None

    def _closures(self, function: ast.FunctionDef) -> list[ast.AST]:
        """The functions and generators still inside ``function``, rewritten."""
        text = self._edited(self.lines[function.lineno - 1], self._end(function))
        lines = text.decode("utf-8")
        if lines[0] == " ":
            tree = ast.parse("if 1:\n" + lines).body[0]
        else:
            tree = ast.parse(lines)
        return [
            node
            for statement in tree.body[0].body
            for node in ast.walk(statement)
            if isinstance(node, (*_SCOPES, ast.GeneratorExp, ast.ClassDef))
        ]

    # -- results -------------------------------------------------------
    def _edited(self, start: int, end: int) -> bytes:
        out, position = [], start
        for a, b, text in sorted(self.edits):
            if a < start or b > end:
                continue
            out += [self.data[position:a], text]
            position = b
        return b"".join([*out, self.data[position:end]])

    def python(self, functions: dict[str, set[str]], package: str) -> str:
        """The rewritten ``.py``; ``functions``: C functions per module."""
        for node, module in self._loaded_imports():
            end = self._end(node)
            if module not in self.world.modules and module in self._cimported():
                # Only C has these names; the ``.pxd`` brings them.
                self.edits.append((self._start(node), end, b""))
                continue
            types = [
                name.name
                for name in node.names
                if name.asname is None and name.name in self.usable
            ]
            if types:
                # For Cython these name C types, which others cannot import.
                kept = ", ".join(f"{name}={name}" for name in types)
                self.edits.append((end, end, f"; globals().update({kept})".encode()))
            names = sorted(
                functions.get(module, set()).intersection(
                    name.name for name in node.names if name.asname in (None, name.name)
                )
            )
            if names:
                # Also import them as C functions, so calls skip Python. Here
                # and not in the ``.pxd``, where two modules that use each
                # other can only share types.
                text = f"; from cython.cimports.{package}.{module} import "
                self.edits.append((end, end, (text + ", ".join(names)).encode()))
        for node in self.tree.body:
            if ast.unparse(node) == "from functools import lru_cache":
                text = f"from {package}.engine._native import lru_cache"
                self.edits.append((self._start(node), self._end(node), text.encode()))
        future = next(
            node
            for node in self.tree.body
            if isinstance(node, ast.ImportFrom) and node.module == "__future__"
        )
        end = self._end(future)
        self.edits.append((end, end, b"; import cython"))
        if self.shows_fields:
            text = f"; from {package}.engine._native import show_fields"
            self.edits.append((end, end, text.encode()))
        text = self._edited(0, len(self.data)).decode("utf-8")
        # A typed class has no ``__dict__`` for slots to replace.
        text = text.replace("@dataclass(slots=True)\n", "@dataclass\n")
        return text + "\n\n" + "\n\n".join(self.lifted) + "\n"

    def _cimported(self) -> set[str]:
        """The modules of this package that the ``.pxd`` takes names from."""
        found = re.findall(r"^from (\.+)(\S+) cimport", self.pxd, re.MULTILINE)
        above = self.name.split(".")
        return {".".join([*above[: -len(dots)], name]) for dots, name in found}

    def _loaded_imports(self) -> list[tuple[ast.ImportFrom, str]]:
        """The relative ``from ... import`` statements that run on import,
        with the name of the module as in :attr:`name`."""
        found = []
        todo = list(self.tree.body)
        while todo:
            node = todo.pop()
            if isinstance(node, ast.Try):
                todo += node.body
            elif isinstance(node, ast.ImportFrom) and node.level and node.module:
                above = self.name.split(".")[: -node.level]
                found.append((node, ".".join([*above, node.module])))
        return found

    def declarations(self) -> str:
        """The completed ``.pxd``."""
        methods = {name: list(lines) for name, lines in self.methods.items()}
        out, owner = [], None
        lines = self.pxd.rstrip().splitlines()
        # A class block ends where the next unindented line starts.
        for number, line in enumerate(lines + [""]):
            following = next((n for n in lines[number:] if n.strip()), "")
            if owner and not line.strip() and not following.startswith(" "):
                out += methods.pop(owner, [])
                owner = None
            out.append(line)
            if match := re.match(r"cdef class (\w+)", line):
                owner = match[1]
        return "\n".join(out + self.functions) + "\n"


def _skipping_calls(trees: list[ast.Module]) -> set[str]:
    """Names of functions that some call gives an optional argument by name
    without giving every one before it, which a C call cannot do."""
    parameters: dict[str, list[list[str]]] = {}
    calls = []
    for tree in trees:
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                a = node.args
                names = [x.arg for x in a.posonlyargs + a.args + a.kwonlyargs]
                parameters.setdefault(node.name, []).append(names)
            elif isinstance(node, ast.Call) and node.keywords:
                calls.append(node)
    found = set()
    for call in calls:
        name = getattr(call.func, "attr", None) or getattr(call.func, "id", None)
        given = {keyword.arg for keyword in call.keywords}
        for names in parameters.get(name, ()):
            if names[:1] == ["self"]:
                names = names[1:]
            last = max((i for i, n in enumerate(names) if n in given), default=-1)
            if any(n not in given for n in names[len(call.args) : last]):
                found.add(name)
    return found


def translate(sources: dict[str, tuple[str, str]]) -> dict[str, Module]:
    """Translate modules, given as ``name -> (source, pxd)``."""
    world = World(modules=set(sources))
    trees = {name: ast.parse(source) for name, (source, _pxd) in sources.items()}
    for name, (_source, pxd) in sources.items():
        world.typed |= typed_classes(pxd)
        for node in trees[name].body:
            if isinstance(node, ast.ClassDef):
                world.classes.add(node.name)
    for name, (_source, pxd) in sources.items():
        world.read(trees[name], pxd)
    world.drop_statics_used_by_class(list(trees.values()))
    python = _skipping_calls(list(trees.values()))
    modules = {}
    for name, (source, pxd) in sources.items():
        modules[name] = Module(name, source, trees[name], pxd, world)
        modules[name].translate(python)
    return modules


def write(root: Path, names: tuple[str, ...], target: Path, package: str) -> None:
    """Write what Cython compiles for the modules ``names`` into ``target``.

    ``names`` are dotted names in ``package``, whose directory is ``root``.
    """
    sources = {}
    for name in names:
        path = root.joinpath(*name.split("."))
        sources[name] = tuple(
            path.with_suffix(suffix).read_text(encoding="utf-8")
            for suffix in (".py", ".pxd")
        )
    modules = translate(sources)
    declarations = {name: module.declarations() for name, module in modules.items()}
    functions = {
        name: {
            function
            for function in _declared(text)
            if "." not in function and not function.startswith("lifted_")
        }
        for name, text in declarations.items()
    }
    for name, module in modules.items():
        path = target.joinpath(*name.split("."))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.with_suffix(".pxd").write_text(declarations[name], encoding="utf-8")
        path.with_suffix(".py").write_text(
            module.python(functions, package), encoding="utf-8"
        )
