"""Builds the compiled rules engine (``compiled.py`` says what that is).

    python -m crystalvision.simulation.engine.build [--jobs N] [--tune]
    python -m crystalvision.simulation.engine.build --status

Needs Cython (``poetry install --with compiled``) and a C compiler.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .compiled import (
    CACHE_SWITCH,
    C_FLAGS,
    DIRECTIVES,
    ENGINE_DIR,
    EXTENSIONS,
    HELPERS,
    MODULES,
    MODULE_FLAGS,
    NUMERIC,
    PACKAGE,
    ROOT,
    SWITCH,
    _extension,
    _path,
    build_dir,
    is_built,
)
from .flat import declare
from .translate import write

#: Marks a build made with ``--tune``
TUNED = "tuned"


def _run(command: list[str], cwd: Path, env: dict | None = None) -> None:
    done = subprocess.run(command, cwd=cwd, env=env, capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(
            f"{' '.join(command)}\nfailed with\n{done.stdout}{done.stderr}"
        )


def _output(command: list[str]) -> str:
    return subprocess.run(command, capture_output=True, text=True).stdout


def prepare(directory: Path) -> dict[str, Path]:
    """Write the translated sources into ``directory``, a package tree of its
    own; returns the file Cython compiles for each module."""
    root = directory.joinpath(*PACKAGE.split("."))
    write(ROOT, MODULES, root, PACKAGE)
    flat = root / "engine" / "flat"
    (flat / "layout.pxd").write_text(declare.constants(), encoding="utf-8")
    shutil.copy(ENGINE_DIR / "flat" / "arrays.pxd", flat)

    def target(name: str, suffix: str) -> Path:
        return root.joinpath(*name.split(".")).with_suffix(suffix)

    for name in NUMERIC:
        source = _path(name, ".py").read_text(encoding="utf-8")
        target(name, ".pxd").write_text(declare.declarations(source), "utf-8")
        target(name, ".py").write_text(declare.numeric(source), encoding="utf-8")
    for name in HELPERS:
        shutil.copy(_path(name, ".pyx"), target(name, ".pyx"))
    folders = {path.parent for path in root.rglob("*.p*")} | {root, root.parent}
    for folder in folders:
        (folder / "__init__.py").touch()
    return {
        name: target(name, ".pyx" if name in HELPERS else ".py") for name in EXTENSIONS
    }


def _compiler() -> list[str]:
    return (sysconfig.get_config_var("CC") or "cc").split()


def to_c(source: Path, top: Path) -> None:
    """Translate one prepared ``source`` to C, next to it."""
    options = [f"-X{name}={value}" for name, value in DIRECTIVES.items()]
    path, c_file = str(source.relative_to(top)), str(source.with_suffix(".c"))
    _run([sys.executable, "-m", "cython", *options, path, "-o", c_file], top)


def compile_c(source: Path, extension: Path, flags: Sequence[str] = ()) -> None:
    """Compile the C file of ``source`` into an extension module."""
    c_file, object_file = source.with_suffix(".c"), source.with_suffix(".o")
    include = f"-I{sysconfig.get_path('include')}"
    command = [*_compiler(), "-fPIC", *C_FLAGS, *flags]
    # In two steps: gcc finds the profile by the name of the object file.
    _run([*command, include, "-c", str(c_file), "-o", str(object_file)], source.parent)
    _run([*command, "-shared", str(object_file), "-o", str(extension)], source.parent)


def _train(directory: Path) -> None:
    """Play a few games of every kind on the instrumented build."""
    root = str(ROOT.parents[len(PACKAGE.split(".")) - 1])
    path = os.pathsep.join(filter(None, (root, os.environ.get("PYTHONPATH"))))
    environment = {
        **os.environ,
        SWITCH: "compiled",
        CACHE_SWITCH: str(directory.parent),
        "PYTHONPATH": path,
    }
    for command in (
        [f"{PACKAGE}.learning.bench", "exercise"],
        # Rare rules on the block, and what goes back to the engine
        [f"{PACKAGE}.engine.flat.shadow", "--games", "1", "--first", "1000"],
    ):
        _run([sys.executable, "-m", *command], ROOT, environment)


def is_tuned(directory: Path) -> bool:
    return is_built(directory) and (directory / TUNED).exists()


def build(jobs: int | None = None, tune: bool = False) -> Path:
    """Build the compiled engine for the sources as they are now.

    ``jobs`` modules are compiled at a time (default: one per CPU). ``tune``
    compiles twice: the first build counts what a few games do, and the
    second is laid out for that. Returns the directory of the build; one that
    exists is left as it is, unless ``tune`` asks for more.
    """
    directory = build_dir()
    if is_tuned(directory) if tune else is_built(directory):
        return directory
    if importlib.util.find_spec("Cython") is None:
        raise RuntimeError(
            "Building the compiled engine needs Cython: poetry install --with compiled"
        )
    if tune and "Free Software Foundation" not in _output([*_compiler(), "--version"]):
        raise RuntimeError("--tune needs gcc")
    directory.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f"{directory.name}.", dir=directory.parent))
    try:
        sources = prepare(work / "src")
        # The largest files first, so that they do not finish last.
        order = sorted(sources, key=lambda name: -sources[name].stat().st_size)

        def for_all(step) -> None:
            with ThreadPoolExecutor(jobs or os.cpu_count() or 1) as pool:
                list(pool.map(step, order))

        def compile_all(folder: str, *flags: str) -> Path:
            target = work / folder / directory.name
            target.mkdir(parents=True)
            for_all(
                lambda name: compile_c(
                    sources[name],
                    _extension(target, name),
                    MODULE_FLAGS.get(name, flags),
                )
            )
            return target

        for_all(lambda name: to_c(sources[name], work / "src"))
        if tune:
            _train(compile_all("counting", "-fprofile-generate"))
            done = compile_all("done", "-fprofile-use", "-fprofile-correction")
            (done / TUNED).touch()
            if directory.exists():
                directory.rename(work / "replaced")
        else:
            done = compile_all("done")
        try:
            done.rename(directory)
        except OSError:  # somebody else built the same sources meanwhile
            if not is_built(directory):
                raise
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return directory


def status() -> str:
    """What the next run uses, in words."""
    directory = build_dir()
    built = is_built(directory)
    wanted = os.environ.get(SWITCH, "auto") or "auto"
    runs = "compiled" if built and wanted != "python" else "Python"
    if wanted == "compiled" and not built:
        runs = "none: it was asked for a build that does not exist"
    tuned = " (tuned)" if is_tuned(directory) else ""
    return (
        f"build of these sources: {directory if built else 'none'}{tuned}\n"
        f"{SWITCH}={wanted}\n"
        f"engine: {runs}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog=f"python -m {PACKAGE}.engine.build",
        description="Build the compiled rules engine for the sources as they are now.",
    )
    parser.add_argument(
        "--jobs", type=int, default=None, help="modules at a time (default: all CPUs)"
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="compile twice, the second time for what games really do (needs gcc)",
    )
    parser.add_argument(
        "--status", action="store_true", help="only say which engine the next run uses"
    )
    options = parser.parse_args(argv)
    if options.status:
        print(status())
        return 0
    start = time.perf_counter()
    directory = build(options.jobs, options.tune)
    print(f"{directory} ({time.perf_counter() - start:.0f} s)")
    # Otherwise the first game with a network player does that.
    subprocess.run([sys.executable, "-m", f"{PACKAGE}.learning.inference"], check=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
