"""The C side of ``core.py`` and of the names in ``schema.py`` (build time only)."""

from __future__ import annotations

import ast

from .schema import layout

#: Parameters of ``core.py`` that are C pointers
ARRAYS = {"S", "T", "out", "cp", "who"}
DIRECTIVES = "# cython: wraparound=False, cdivision=True\n"


def constants() -> str:
    """``layout.pxd``: the names of the schema as C constants."""
    rows = "".join(f"    {name} = {value}\n" for name, value in layout().items())
    return f"cdef enum:\n{rows}"


def declarations(source: str) -> str:
    """``core.pxd``: every parameter and variable of ``core.py`` is an ``int``,
    and the arrays are pointers."""
    rows = ["cimport cython\n\nfrom .asking cimport ask\nfrom .layout cimport *\n"]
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


def core(source: str) -> str:
    """``core.py`` for Cython: what it imports comes from ``core.pxd``."""
    lines = source.splitlines(keepends=True)
    kept = ["\n" if line.startswith("from .") else line for line in lines]
    return DIRECTIVES + "".join(kept)
