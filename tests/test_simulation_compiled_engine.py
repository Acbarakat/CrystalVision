"""The compiled engine: choosing, translating, and playing like Python (#128)."""

import ast
import importlib
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("pettingzoo")
pytest.importorskip("lupa")

from crystalvision.simulation.engine import build, compiled, translate  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
PXD = """
cdef class Card:
    cdef readonly str code
    cdef readonly object cost


cdef class Game:
    cdef public list cards
    cdef public object chooser
"""
PXD_CLASSES = {"Card", "Game"}


def _translated(source: str) -> tuple[str, str]:
    source = "from __future__ import annotations\n\n\n" + source
    module = translate.translate({"mod": (source, PXD)})["mod"]
    declarations = module.declarations()
    python = module.python({}, "package")
    ast.parse(python)
    # Every line keeps its number, so tracebacks point into the real file.
    for number, line in enumerate(source.splitlines()):
        if line.startswith(("class ", "def ")):
            assert python.splitlines()[number] == line
    return python, declarations


SOURCE = """class Card:
    code: str
    cost: int


class Game:
    cards: list[Card]
    chooser: object

    def __init__(self, cards: list[Card]) -> None:
        self.cards = cards
        self.chooser = self.first

    @property
    def count(self) -> int:
        return len(self.cards)

    def first(self, kind=None) -> Card | None:
        return next((card for card in self.cards if card.cost == kind), None)

    def any_free(self, limit: int = 0, *, strict: bool = False) -> bool:
        card = self.first()
        return any(card.cost <= limit for card in self.cards) and self.count > 1

    def keys(self, extra) -> list:
        return sorted(self.cards, key=lambda card: extra[card.code])


def total(game: Game) -> int:
    return sum(card.cost for card in game.cards) + game.count
"""


def test_translation_types_functions_and_lifts_generators():
    python, pxd = _translated(SOURCE)
    assert set(translate.typed_classes(PXD)) == PXD_CLASSES
    assert "    cpdef Card first(self, object kind=*)" in pxd
    assert "    cpdef object any_free(self, object limit=*, object strict=*)" in pxd
    assert "cpdef object total(Game game)" in pxd
    assert "keys(" not in pxd  # its lambda needs a Python function
    assert "lifted_0_" in python and "any(" not in python


def test_translation_of_properties_and_methods_used_as_values():
    python, _pxd = _translated(SOURCE)
    assert "count = property(_prop_count)" in python
    assert "game._prop_count()" in python
    assert "self.chooser = getattr(self, 'first')" in python
    assert "card = self.first()" in python


def test_translation_knows_annotated_and_tuple_assigned_variables():
    source = """class Card:
    code: str
    cost: int


class Game:
    cards: list[Card]
    chooser: object


_seen: dict[str, Card] = {}


def swap(game: Game, code: str) -> object:
    card = _seen.get(code)
    other: Card | None = game.chooser(card)
    old, game.chooser = game.chooser, None
    return old
"""
    _python, pxd = _translated(source)
    assert "@cython.locals(card=Card, other=Card)\ncpdef object swap(Game game" in pxd


def test_translation_gives_dataclasses_a_repr():
    source = """@dataclass(frozen=True)
class Card:
    code: str
    cost: int = field(default=0, repr=False)


class Game:
    cards: list[Card]
"""
    python, _pxd = _translated(source)
    assert "    def __repr__(self): return show_fields(self, ('code',))" in python
    assert python.count("def __repr__") == 1
    assert "from package.engine._native import show_fields" in python


def test_an_import_that_only_c_has_goes():
    """``pointer`` comes from ``arrays.pxd``; ``cards`` is translated too."""
    modules = {
        "engine.flat.bridge": (
            "from __future__ import annotations\n\nfrom ..cards import Card\n"
            "from .arrays import pointer  # why\n",
            "from ..cards cimport Card\nfrom .arrays cimport pointer\n",
        ),
        "engine.cards": (
            "from __future__ import annotations\n\n\nclass Card:\n    pass\n",
            "cdef class Card:\n    pass\n",
        ),
    }
    bridge = translate.translate(modules)["engine.flat.bridge"]
    python = bridge.python({}, "p")
    assert "from ..cards import Card" in python and "arrays" not in python
    assert python.splitlines()[3].strip() == "# why"


def test_every_engine_module_translates():
    names = compiled.MODULES
    sources = {
        name: tuple(
            compiled._path(name, suffix).read_text(encoding="utf-8")
            for suffix in (".py", ".pxd")
        )
        for name in names
    }
    for name, module in translate.translate(sources).items():
        ast.parse(module.python({}, compiled.PACKAGE))
        assert module.declarations().startswith('"""')


# ----------------------------------------------------------------------
# Choosing an engine
# ----------------------------------------------------------------------
def _run(code: str, tmp_path, **environment) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO,
        capture_output=True,
        text=True,
        env={
            "PYTHONPATH": str(REPO),
            "PATH": "/usr/bin:/bin",
            "SDL_VIDEODRIVER": "dummy",
            "PYTHONHASHSEED": "0",
            compiled.CACHE_SWITCH: str(tmp_path),
            **environment,
        },
    )


def test_without_a_build_python_plays_unless_the_build_was_asked_for(tmp_path):
    code = (
        "from crystalvision.simulation.engine import compiled, rules; "
        "print(compiled.active(), rules.__file__.endswith('.py'))"
    )
    for wanted in ("auto", "python", ""):
        out = _run(code, tmp_path, **{compiled.SWITCH: wanted})
        assert out.stdout.split() == ["False", "True"], out.stderr
    out = _run(code, tmp_path, **{compiled.SWITCH: "compiled"})
    assert out.returncode and "engine.build" in out.stderr
    out = _run(code, tmp_path, **{compiled.SWITCH: "fast"})
    assert out.returncode and "must be auto, python or compiled" in out.stderr


def test_digest_names_the_sources(monkeypatch):
    before = compiled.digest()
    assert before == compiled.digest() and len(before) == 20
    monkeypatch.setattr(compiled, "C_FLAGS", ("-O0",))
    assert compiled.digest() != before
    assert all(path.exists() for path in compiled.source_files())


def test_status_and_missing_cython(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(compiled.CACHE_SWITCH, str(tmp_path / "cache"))
    monkeypatch.setenv(compiled.SWITCH, "auto")
    assert build.main(["--status"]) == 0
    assert "engine: Python" in capsys.readouterr().out
    monkeypatch.setattr(build.importlib.util, "find_spec", lambda _name: None)
    with pytest.raises(RuntimeError, match="needs Cython"):
        build.build()
    assert not (tmp_path / "cache").exists()


def test_tuned_build_replaces_a_plain_one(tmp_path, monkeypatch, capsys):
    """Without a compiler: which steps run, and what is left in the cache."""
    monkeypatch.setenv(compiled.CACHE_SWITCH, str(tmp_path))
    monkeypatch.setenv(compiled.SWITCH, "auto")
    monkeypatch.setattr(build.importlib.util, "find_spec", lambda _name: True)
    steps = []

    def to_c(source, _top):
        source.with_suffix(".c").touch()

    def compile_c(source, extension, flags=()):
        assert source.with_suffix(".c").exists()
        extension.write_text(" ".join(flags))
        steps.append(flags[:1])

    def train(directory):
        assert compiled.is_built(directory) and directory.name == compiled.digest()
        steps.append("train")

    monkeypatch.setattr(build, "to_c", to_c)
    monkeypatch.setattr(build, "compile_c", compile_c)
    monkeypatch.setattr(build, "_train", train)

    def every_module(flags):
        """What compiling all of them adds, in any order; some have their own flags."""
        own = compiled.MODULE_FLAGS
        return sorted(own.get(name, flags)[:1] for name in compiled.EXTENSIONS)

    directory = build.build(jobs=1)
    assert compiled.is_built(directory) and not build.is_tuned(directory)
    assert build.build(jobs=1) == directory and sorted(steps) == every_module(())
    steps.clear()

    monkeypatch.setattr(build, "_output", lambda _command: "clang version 18")
    with pytest.raises(RuntimeError, match="needs gcc"):
        build.build(jobs=1, tune=True)
    monkeypatch.setattr(
        build, "_output", lambda _command: "(C) Free Software Foundation, Inc."
    )
    assert build.build(jobs=1, tune=True) == directory
    middle = steps.index("train")
    assert sorted(steps[:middle]) == every_module(("-fprofile-generate",))
    assert sorted(steps[middle + 1 :]) == every_module(("-fprofile-use",))
    assert build.is_tuned(directory)
    # A plain build is not made again over a tuned one, and nothing is left over.
    steps.clear()
    assert build.build(jobs=1) == build.build(jobs=1, tune=True) == directory
    assert not steps and list(tmp_path.iterdir()) == [directory]
    assert build.main(["--status"]) == 0
    assert "(tuned)" in capsys.readouterr().out


# ----------------------------------------------------------------------
# Same games (only where these sources have been built)
# ----------------------------------------------------------------------
GAMES = """
import importlib
import json
import threading
from crystalvision.simulation.engine import actions, compiled, rules, scripting
from crystalvision.simulation.learning import bench
bench.warm_up()
said = []
thread = threading.Thread(target=lambda: said.append(repr(actions.Attack(1))))
thread.start()
thread.join()
rows = [bench._strip(bench.trace(task)) for name in ("random_heur", "snapshot")
        for task in bench.tasks_for(name, 1)]
modules = [importlib.import_module(f"{compiled.PACKAGE}.{m}") for m in compiled.MODULES]
names = {m.__name__: sorted(n for n in vars(m) if n[0] != "_") for m in modules}
print(json.dumps([compiled.active(), scripting.SCRIPT_DIR.exists(), bench._sha(rows),
                  said, names]))
"""


@pytest.mark.skipif(
    not compiled.is_built(compiled.build_dir()), reason="the engine is not built"
)
def test_compiled_games_equal_python_games():
    cache = compiled.cache_dir()
    results = []
    for engine in ("python", "compiled"):
        out = _run(GAMES, cache, **{compiled.SWITCH: engine})
        assert out.returncode == 0, out.stderr[-2000:]
        results.append(json.loads(out.stdout.splitlines()[-1]))
    assert results[0][:2] == [False, True] and results[1][:2] == [True, True]
    assert results[0][2:4] == results[1][2:4]
    assert results[1][3] == ["Attack(forward_index=1)"]
    # What can be imported from a module does not depend on the engine, but for
    # names that are C constants and functions there.
    in_c = {"annotations"}
    for name in ("layout", "arrays"):
        module = importlib.import_module(f"{compiled.PACKAGE}.engine.flat.{name}")
        in_c.update(vars(module))
    for name in compiled.NUMERIC:
        rules = compiled._path(name, ".py").read_text("utf-8")
        in_c.update(re.findall(r"^def (\w+)", rules, re.MULTILINE))
    for name in compiled.MODULES:
        types = compiled._path(name, ".pxd").read_text("utf-8")
        in_c.update(re.findall(r"^cdef (?!class).*?(\w+)\(", types, re.MULTILINE))
    for name, known in results[0][4].items():
        assert set(known) - set(results[1][4][name]) <= in_c, name
