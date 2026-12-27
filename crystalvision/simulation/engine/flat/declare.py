"""The C side of the rules on a block (``compiled.NUMERIC``: ``board.py``,
``core.py``, ``damage.py``, ``effects.py``, ``turns.py`` and ``facts.py``) and of the
names in ``schema.py`` (build time only).
"""

from __future__ import annotations

import ast

from .schema import layout

#: Parameters that are C pointers
ARRAYS = {"S", "G", "D", "T", "R", "X", "out", "cp", "who"}
DIRECTIVES = "# cython: wraparound=False, cdivision=True\n"


def constants() -> str:
    """``layout.pxd``: the names of the schema as C constants."""
    rows = "".join(f"    {name} = {value}\n" for name, value in layout().items())
    return f"cdef enum:\n{rows}"


def imports(source: str) -> list[ast.ImportFrom]:
    """What a module takes from the others of this package."""
    nodes = ast.parse(source).body
    return [node for node in nodes if isinstance(node, ast.ImportFrom) and node.level]


def declarations(source: str) -> str:
    """The ``.pxd`` of such a module: every parameter and variable is an ``int``, and
    the arrays are pointers."""
    rows = ["cimport cython\n"]
    for node in imports(source):
        names = [
            name.name + (f" as {name.asname}" if name.asname else "")
            for name in node.names
        ]
        rows.append(f"from .{node.module} cimport {', '.join(names)}")
    rows.append("")
    for function in ast.parse(source).body:
        if not isinstance(function, ast.FunctionDef):
            continue
        parameters = [argument.arg for argument in function.args.args]
        assigned = {
            node.id
            for node in ast.walk(function)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
        }
        variables = sorted(assigned - set(parameters))
        if variables:
            types = ", ".join(f"{name}=int" for name in variables)
            rows.append(f"@cython.locals({types})")
        typed = ", ".join(
            f"int* {name}" if name in ARRAYS else f"int {name}" for name in parameters
        )
        answers = any(
            isinstance(node, ast.Return) and node.value is not None
            for node in ast.walk(function)
        )
        result = "int" if answers else "void"
        rows.append(f"cdef {result} {function.name}({typed}) noexcept\n")
    return "\n".join(rows)


def numeric(source: str) -> str:
    """Such a module for Cython: what it imports comes from its ``.pxd``."""
    lines = source.splitlines(keepends=True)
    for node in imports(source):
        for number in range(node.lineno - 1, node.end_lineno):
            lines[number] = "\n"
    return DIRECTIVES + "".join(lines)
