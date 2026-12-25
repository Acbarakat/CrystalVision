"""The flat game state (#128, phase 0): its layout, its rules, the shadow check."""

import ast
import dataclasses
import importlib.util
import os
import shutil
import subprocess
import sys
from array import array
from pathlib import Path

import pytest

pytest.importorskip("pettingzoo")
pytest.importorskip("lupa")

from crystalvision.simulation.engine import compiled  # noqa: E402
from crystalvision.simulation.engine.cards import load_card_database  # noqa: E402
from crystalvision.simulation.engine.flat import blocks, build  # noqa: E402
from crystalvision.simulation.engine.flat import layout as at  # noqa: E402
from crystalvision.simulation.engine.flat import messages, schema, shadow  # noqa: E402
from crystalvision.simulation.engine.flat.board import Board  # noqa: E402
from crystalvision.simulation.engine.flat.printings import KEYS, Printings  # noqa: E402
from crystalvision.simulation.engine.rules import Game  # noqa: E402
from crystalvision.simulation.engine.scripting import get_registry  # noqa: E402
from crystalvision.simulation.engine.state import Permanent  # noqa: E402
from crystalvision.simulation.learning import bench  # noqa: E402

FLAT = Path(blocks.__file__).parent
REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def printings():
    return Printings(get_registry())


@pytest.fixture
def game():
    """A game in its first turn; both decks are 50 different real cards."""
    cards = [c for c in load_card_database().cards.values() if c.code[:2] == "1-"]
    return Game([cards[:50], cards[50:100]], seed=3)


def test_names_are_used_once_and_records_do_not_overlap():
    names = schema.layout()
    assert all(getattr(at, name) == value for name, value in names.items())
    with pytest.raises(ValueError, match="Used twice"):
        schema._merged({"A": 1}, {"A": 2})
    assert schema._fields("X_", "A", ("B", 3), "C") == {
        "X_A": 0,
        "X_B": 1,
        "X_C": 4,
        "X_SIZE": 5,
    }
    assert names["S_PLAYERS"] + 2 * names["P_SIZE"] == names["S_SIZE"]


def test_every_field_of_a_permanent_has_a_place():
    fields = {field.name for field in dataclasses.fields(Permanent)}
    placed = {*blocks.NUMBERS.values(), *blocks.FLAGS, *blocks.OTHERS}
    assert fields == placed


def test_every_card_has_a_row(printings):
    """Also proves that no script key or handler is unknown to the table."""
    cards = list(load_card_database().cards.values())
    numbers = {printings.number(card) for card in cards}
    assert 0 not in numbers
    for card in cards[:200]:
        row = printings.number(card) * at.Q_SIZE
        assert printings.cards[printings.number(card)] == card
        assert printings.table[row + at.Q_POWER] == (card.power or 0)


def test_an_unknown_script_key_is_an_error(printings, monkeypatch):
    monkeypatch.delitem(KEYS, "must_attack")
    fresh = Printings(get_registry())
    with pytest.raises(KeyError, match="must_attack"):
        for card in load_card_database().cards.values():
            fresh.number(card)


def test_equal_states_have_equal_blocks(game, printings):
    block = blocks.flatten(game, printings)
    assert len(block) == at.S_SIZE
    assert blocks.differences(block, blocks.flatten(game, printings)) == []
    player = game.state.players[1]
    # The deck is stored bottom card first.
    top = at.S_PLAYERS + at.P_SIZE + at.P_DECK + len(player.deck) - 1
    assert block[top] == printings.number(player.deck[0])
    player.reveal("hand", [0], player.hand[:1])
    changed = blocks.differences(block, blocks.flatten(game, printings))
    assert len(changed) == 1 and changed[0].startswith("hand of 1")


def test_uids_do_not_matter_but_what_they_mean_does(game, printings):
    player = game.state.players[0]
    for card in player.deck[:2]:
        game.deploy_card(player, card)
    player.forwards[:] = [Permanent(card) for card in player.deck[:2]]
    game.state.attacker = player.forwards[0]
    ours = blocks.flatten(game, printings)
    game.state.attacker = player.forwards[1]
    assert blocks.differences(ours, blocks.flatten(game, printings)) == [
        "S_ATTACKER: forwards 0 of 0 != forwards 1 of 0"
    ]


def test_what_a_block_cannot_say_is_refused(game, printings):
    game.state.players[0].hand = list(game.state.players[0].deck) * 3
    with pytest.raises(blocks.NotFlat, match="room for"):
        blocks.flatten(game, printings)


def test_an_overflow_is_reported_and_nothing_is_overwritten(game, printings):
    from crystalvision.simulation.engine.flat import core

    block = blocks.flatten(game, printings)
    p = at.S_PLAYERS
    block[p + at.P_NDAMAGE] = at.DAMAGE_MAX
    before = block[:]
    core.put(block, p + at.P_NDAMAGE, p + at.P_DAMAGE, at.DAMAGE_MAX, 1)
    assert block[at.S_OVERFLOW] == 1
    before[at.S_OVERFLOW] = 1
    assert block == before


@pytest.mark.parametrize("workload", ["random", "snapshot"])
def test_the_core_plays_like_the_engine(printings, workload):
    bench.warm_up()
    checked = shadow.Shadow(printings)
    checked.board = Board  # the Python one, whatever was built
    shadow.play(checked, [workload], 1)
    lists = checked.results.pop("legal actions the same")
    assert checked.results["the same"] > 0.4 * checked.results.total()
    assert lists > 100


def test_the_shadow_check_notices_a_wrong_core(printings, monkeypatch):
    from crystalvision.simulation.engine.flat import core

    take = core.take

    def second_card(S, count, cards, index):
        return take(S, count, cards, max(index - 1, 0))

    monkeypatch.setattr(core, "take", second_card)
    bench.warm_up()
    checked = shadow.Shadow(printings)
    checked.board = Board
    with pytest.raises(shadow.Different, match="hand of"):
        shadow.play(checked, ["random"], 1)


def test_an_unknown_log_entry_is_an_error(printings):
    block = array("i", bytes(4 * at.S_SIZE))
    block[at.S_NLOG] = 1
    block[at.S_LOG + at.L_CODE] = 9999
    with pytest.raises(ValueError, match="No words"):
        messages.lines(block, printings, ("A", "B"))


def test_the_core_only_uses_numbers():
    """What ``build.declarations`` relies on: positional parameters, and only
    names of the schema besides its own."""
    source = (FLAT / "core.py").read_text(encoding="utf-8")
    functions = {n.name for n in ast.parse(source).body if hasattr(n, "name")}
    known = {*schema.layout(), *functions, "range"}
    for function in ast.parse(source).body:
        if not isinstance(function, ast.FunctionDef):
            continue
        local = {a.arg for a in function.args.args} | {
            n.id
            for n in ast.walk(function)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
        }
        used = {n.id for n in ast.walk(function) if isinstance(n, ast.Name)}
        assert used <= known | local, function.name
        texts = [
            n
            for n in ast.walk(function)
            if isinstance(n, ast.Constant) and not isinstance(n.value, int)
        ]
        assert len(texts) == (ast.get_docstring(function) is not None)
    declared = build.declarations(source)
    assert "cdef int find(int* S, int uid) noexcept" in declared
    assert "cdef void say(int* S, int code, int a, int b, int c)" in declared


@pytest.mark.skipif(
    importlib.util.find_spec("Cython") is None or shutil.which("gcc") is None,
    reason="needs Cython and gcc",
)
def test_the_compiled_core_plays_like_the_engine(tmp_path):
    code = (
        "from crystalvision.simulation.engine.flat import build, shadow\n"
        "from crystalvision.simulation.engine.flat.printings import Printings\n"
        "from crystalvision.simulation.engine.scripting import get_registry\n"
        "from crystalvision.simulation.learning import bench\n"
        "build.build(); bench.warm_up()\n"
        "checked = shadow.Shadow(Printings(get_registry()))\n"
        "assert checked.compiled\n"
        "shadow.play(checked, ['random', 'snapshot'], 1)\n"
        "print(checked.results['the same'])\n"
    )
    environment = {
        **os.environ,
        compiled.CACHE_SWITCH: str(tmp_path),
        compiled.SWITCH: "auto",
        "SDL_VIDEODRIVER": "dummy",
        "PYTHONPATH": os.pathsep.join(
            filter(None, (str(REPO), os.environ.get("PYTHONPATH")))
        ),
    }
    done = subprocess.run(
        [sys.executable, "-c", code], env=environment, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    assert int(done.stdout) > 250
