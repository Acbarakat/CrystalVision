"""Compiles ``core.py`` (phase 0: apart from the engine's own build).

    python -m crystalvision.simulation.engine.flat.build

The build is kept next to the engine's (``CRYSTALVISION_ENGINE_CACHE``) under a
digest of its sources, so an old one is never used. ``board()`` returns the
``Board`` class to use: compiled if it was built and ``CRYSTALVISION_ENGINE``
is not ``python``.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import os
import shutil
import sys
import tempfile
from pathlib import Path

from .. import compiled
from ..build import compile_c, to_c
from .schema import layout

HERE = Path(__file__).resolve().parent
PACKAGE = __package__
#: The extension modules; core.py and board.py stay importable next to them
NAMES = ("compiled_core", "compiled_board")
SOURCES = ("core.py", "board.pyx", "schema.py", "build.py")
ARRAYS = {"S", "T", "out", "cp", "who"}
DIRECTIVES = "# cython: wraparound=False, cdivision=True\n"
FLAGS = ("-O2",)


def constants() -> str:
    """``layout.pxd``: the names of the schema as C constants."""
    rows = "".join(f"    {name} = {value}\n" for name, value in layout().items())
    return f"cdef enum:\n{rows}"


def declarations(source: str) -> str:
    """``core.pxd``: every parameter and variable of ``core.py`` is an ``int``,
    and the arrays are pointers."""
    rows = ["cimport cython\n\nfrom .layout cimport *\n"]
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


def directory() -> Path:
    sha = hashlib.sha256(repr((FLAGS, DIRECTIVES, sys.version)).encode())
    for name in SOURCES:
        sha.update((HERE / name).read_bytes())
    return compiled.cache_dir() / f"flat-{sha.hexdigest()[:20]}"


def _extension(folder: Path, name: str) -> Path:
    return compiled._extension(folder, f"flat.{name}")


def is_built() -> bool:
    return all(_extension(directory(), name).exists() for name in NAMES)


def build() -> Path:
    """Compile the core as it is now, unless that was done before."""
    target = directory()
    if is_built():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f"{target.name}.", dir=target.parent))
    try:
        package = work.joinpath("src", *PACKAGE.split("."))
        package.mkdir(parents=True)
        for folder in [package, *package.parents][: len(PACKAGE.split("."))]:
            (folder / "__init__.py").touch()
        source = (HERE / "core.py").read_text(encoding="utf-8")
        # Compiled, the constants come from layout.pxd.
        lines = source.splitlines(keepends=True)
        kept = ["\n" if line.startswith("from .layout") else line for line in lines]
        texts = {
            "layout.pxd": constants(),
            "compiled_core.pxd": declarations(source),
            "compiled_core.py": DIRECTIVES + "".join(kept),
            "compiled_board.pyx": DIRECTIVES + (HERE / "board.pyx").read_text("utf-8"),
        }
        for name, text in texts.items():
            (package / name).write_text(text, encoding="utf-8")
        done = work / "done"
        done.mkdir()
        for name in ("compiled_core.py", "compiled_board.pyx"):
            to_c(package / name, work / "src")
            compile_c(package / name, _extension(done, name.split(".")[0]), FLAGS)
        if not target.exists():
            done.rename(target)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return target


def board():
    """The ``Board`` class to use, and whether it is compiled."""
    if os.environ.get(compiled.SWITCH) == "python" or not is_built():
        from .board import Board

        return Board, False
    for name in NAMES:
        full = f"{PACKAGE}.{name}"
        if full not in sys.modules:
            path = _extension(directory(), name)
            spec = importlib.util.spec_from_file_location(full, path)
            module = sys.modules[full] = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
    return sys.modules[f"{PACKAGE}.{NAMES[-1]}"].Board, True


if __name__ == "__main__":
    print(build())
