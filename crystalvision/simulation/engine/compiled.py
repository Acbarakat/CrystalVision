"""Which rules engine runs: the Python one or its compiled build.

The engine is ordinary Python. Cython can also translate the same ``.py``
files to C, with the C types of the ``.pxd`` files next to them
(``translate.py``). Both play every game identically; the compiled one is
faster (``docs/speed.md``).

    python -m crystalvision.simulation.engine.build
    python -m crystalvision.simulation.engine.build --status

``CRYSTALVISION_ENGINE`` chooses the engine when it is first imported:

* ``auto`` (default): the compiled engine if it was built, else Python;
* ``python``: always the Python engine;
* ``compiled``: the compiled engine, or an error if it was not built.

A build is stored under a digest of its sources, the Python version and the
build options, so a build of other sources is never loaded: after an edit the
engine is Python again until the next build. Checkouts with equal sources
share a build. Building needs Cython (``poetry install --with compiled``) and
a C compiler; running does not.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import os
import platform
import sys
from pathlib import Path

from .sha import sha256

ENGINE_DIR = Path(__file__).resolve().parent
#: ``crystalvision/simulation``: module names below are relative to it
ROOT = ENGINE_DIR.parent
PACKAGE = "crystalvision.simulation"
SWITCH = "CRYSTALVISION_ENGINE"
CACHE_SWITCH = "CRYSTALVISION_ENGINE_CACHE"
#: The Python modules that are compiled
MODULES = (
    "engine.actions",
    "engine.draws",
    "engine.cards",
    "engine.state",
    "engine.clone",
    "engine.abilities",
    "engine.rules",
    "engine.scripting",
    "engine.agents",
    "engine.heuristics",
    "engine.digest",
    "envs.pettingzoo",
    "learning.policies",
    "learning.ismcts",
    "learning.encoder",
    "learning.guided",
    "learning.features",
    "learning.phase1_features",
    "learning.linear_q",
    "engine.flat.messages",
    "engine.flat.waiting",
    "engine.flat.rest",
    "engine.flat.bridge",
    "engine.flat.asking",
    "engine.flat.text",
    "engine.flat.play",
)
#: Modules in which every variable is a C ``int`` (``flat/declare.py``)
NUMERIC = (
    "engine.flat.board",
    "engine.flat.core",
    "engine.flat.damage",
    "engine.flat.effects",
    "engine.flat.turns",
    "engine.flat.facts",
)
#: Modules with a ``.pyx`` of their own, which only exist compiled. ``_forward`` uses
#: instructions of x86 CPUs.
HELPERS = ("engine._native",)
if platform.machine().lower() in ("x86_64", "amd64"):
    HELPERS += ("learning._forward",)
EXTENSIONS = (*MODULES, *NUMERIC, *HELPERS)
#: What else the flat state is compiled from (``schema.py`` becomes C constants)
FLAT_SOURCES = ("schema.py", "declare.py", "arrays.pxd")
#: Change with anything in ``build.py`` that changes the machine code
BUILD_VERSION = "3"
DIRECTIVES = {
    "language_level": "3",
    # ``x: int`` promises less than a C int: Lua hands the rules floats too.
    "annotation_typing": False,
    # None where a card should be is an exception, as in Python, not a crash.
    "nonecheck": True,
}
C_FLAGS = (
    *("-O2", "-fno-strict-aliasing", "-w"),
    # No reference counts for constants, so that forked processes share their pages
    "-DCYTHON_IMMORTAL_CONSTANTS=1",
    # (Cython calls that number by the name it got in Python 3.14)
    "-D_Py_IMMORTAL_INITIAL_REFCNT=_Py_IMMORTAL_REFCNT",
)
#: More of them for single modules, which ``--tune`` then leaves as they are
MODULE_FLAGS = {
    "learning._forward": (
        *("-O3", "-finline-limit=4000", "-mavx2", "-mfma"),
        # Every rounding is written down.
        *("-ffp-contract=off", "-fno-math-errno"),
    )
}
_SUFFIX = importlib.machinery.EXTENSION_SUFFIXES[0]


def _path(name: str, suffix: str) -> Path:
    return ROOT.joinpath(*name.split(".")).with_suffix(suffix)


def source_files() -> list[Path]:
    """Every file the compiled modules are made from."""
    files = [_path(name, suffix) for name in MODULES for suffix in (".py", ".pxd")]
    files += [_path(name, ".py") for name in NUMERIC]
    files += [_path(name, ".pyx") for name in HELPERS]
    flat = [ENGINE_DIR / "flat" / name for name in FLAT_SOURCES]
    return [*files, *flat, ENGINE_DIR / "translate.py"]


def digest() -> str:
    """Identifies a build: sources, options and the Python it is for."""
    flags = C_FLAGS, sorted(MODULE_FLAGS.items())
    sha = sha256(
        repr((BUILD_VERSION, sorted(DIRECTIVES.items()), flags, _SUFFIX)).encode()
    )
    for path in source_files():
        name = path.relative_to(ROOT).as_posix()
        sha.update(name.encode() + b"\0" + path.read_bytes() + b"\0")
    return sha.hexdigest()[:20]


def cache_dir() -> Path:
    """Where builds are kept (``CRYSTALVISION_ENGINE_CACHE`` overrides it)."""
    given = os.environ.get(CACHE_SWITCH)
    if given:
        return Path(given)
    base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "crystalvision" / "engine"


def build_dir() -> Path:
    """The build of the sources as they are now (it may not exist)."""
    return cache_dir() / digest()


def _extension(directory: Path, name: str) -> Path:
    return directory / f"{name}{_SUFFIX}"


def is_built(directory: Path) -> bool:
    return all(_extension(directory, name).exists() for name in EXTENSIONS)


class _CompiledLoader(importlib.machinery.ExtensionFileLoader):
    """Loads a compiled module that knows its source file as ``__file__``,
    where the engine finds its data (the card scripts)."""

    def exec_module(self, module) -> None:
        name = module.__name__.removeprefix(f"{PACKAGE}.")
        if name not in HELPERS:
            module.__file__ = str(_path(name, ".py"))
        super().exec_module(module)


class _CompiledFinder:
    """Finds the engine's compiled modules instead of their sources (an
    ``importlib.abc.MetaPathFinder``, a module that costs 3 MB)."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.names = {f"{PACKAGE}.{name}": name for name in EXTENSIONS}

    def find_spec(self, fullname, path=None, target=None):
        name = self.names.get(fullname)
        if name is None:
            return None
        location = str(_extension(self.directory, name))
        loader = _CompiledLoader(fullname, location)
        return importlib.util.spec_from_file_location(fullname, location, loader=loader)


def active() -> bool:
    """Whether this process runs the compiled engine."""
    return any(isinstance(finder, _CompiledFinder) for finder in sys.meta_path)


def install() -> bool:
    """Choose the engine (see the module docstring); True for the compiled one."""
    wanted = os.environ.get(SWITCH, "auto") or "auto"
    if wanted not in ("auto", "python", "compiled"):
        raise ValueError(f"{SWITCH} must be auto, python or compiled, not {wanted!r}")
    if active():
        return True
    if wanted == "python":
        return False
    directory = build_dir()
    if not is_built(directory):
        if wanted == "compiled":
            raise ImportError(
                f"{SWITCH}=compiled, but these sources have no build. Run: "
                f"python -m {PACKAGE}.engine.build"
            )
        return False
    sys.meta_path.insert(0, _CompiledFinder(directory))
    # rules and abilities use each other's types; this order loads both.
    importlib.import_module(f"{PACKAGE}.engine.rules")
    return True
