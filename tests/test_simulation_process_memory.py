"""What an experiment process loads and shares with its workers (issue #128).

Nothing of it may change a game: each replacement must give what the thing it
replaces gives, to the last bit.
"""

import gc
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pettingzoo")
pytest.importorskip("lupa")

from crystalvision.simulation import learning  # noqa: E402
from crystalvision.simulation.engine import cards, compiled, memory  # noqa: E402
from crystalvision.simulation.engine.scripting import (  # noqa: E402
    get_registry,
    lua_to_python,
)
from crystalvision.simulation.envs import aec, pettingzoo  # noqa: E402
from crystalvision.simulation.learning import (  # noqa: E402
    bench,
    ladder,
    pool,
    scores,
)
from crystalvision.simulation.learning.features import (  # noqa: E402
    decision_features,
    feature_rows,
)
from crystalvision.simulation.learning.phase1_features import (  # noqa: E402
    decision_phis,
    phi_rows,
)

ROOT = Path(__file__).parents[1]
RUNNERS = sorted(
    path.stem
    for path in Path(learning.__file__).parent.glob("*.py")
    if "ArgumentParser" in path.read_text(encoding="utf-8")
    and "__main__" in path.read_text(encoding="utf-8")
)

needs_compiled = pytest.mark.skipif(
    not compiled.active(), reason="only the compiled engine has that"
)


def _run(code: str) -> str:
    """What ``code`` prints in a process of its own, on the engine of this one."""
    done = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout


# ----------------------------------------------------------------------
# What is loaded
# ----------------------------------------------------------------------
@pytest.mark.parametrize("name", RUNNERS)
def test_every_runner_starts(name):
    """In a process of its own: whatever it imports first must choose the engine."""
    _run(
        "import runpy, sys\n"
        "sys.argv = ['runner', '--help']\n"
        "try:\n"
        f"    runpy.run_module('{learning.__name__}.{name}', run_name='__main__')\n"
        "except SystemExit as end:\n"
        "    assert not end.code"
    )


def test_games_without_a_network_load_neither_torch_nor_numpy():
    loaded = _run(
        "import sys\n"
        "from crystalvision.simulation.learning import bench, scores\n"
        "for workload in ('random', 'snapshot', 'ismcts10'):\n"
        "    bench.play(bench.tasks_for(workload, 1)[0])\n"
        "print(*(name for name in ('torch', 'gymnasium', 'pettingzoo', 'pandas')\n"
        "        if name in sys.modules))\n"
        "print('numpy' in sys.modules, scores.without_numpy())"
    ).split("\n")
    assert loaded[0] == ""
    with_numpy, without = loaded[1].split()
    assert with_numpy != without  # it is there where its library cannot be used alone


def test_the_environment_of_pettingzoo_is_still_one():
    from pettingzoo import AECEnv

    deck = learning.decks.starter_decks()
    deck = deck[min(deck)]
    env = pettingzoo.FFTCGAECEnv(deck, deck)
    assert type(env) is aec.FFTCGAECEnv
    assert isinstance(env, AECEnv) and isinstance(env, pettingzoo.GameEnv)
    assert not issubclass(pettingzoo.GameEnv, AECEnv)
    with pytest.raises(AttributeError):
        pettingzoo.no_such_name  # noqa: B018


# ----------------------------------------------------------------------
# Without numpy
# ----------------------------------------------------------------------
def test_scores_are_those_of_numpy():
    rng = random.Random(5)
    for number in range(400):
        count = rng.choice([1, 1, 2, 3, 4, 5, 7, 8, 9, 16, 39, 100])
        size = rng.choice([21, 240, 240, 13, 1, 3])
        rows = scores.zeros(count, size)
        for i in range(count):
            for j in range(size):
                if number % 2 or rng.random() < 0.15:
                    rows[i, j] = rng.choice([rng.gauss(0, 1), 1.0, 0.2, 1 / 3])
        weights = scores.vector(rng.gauss(0, 0.3) for _ in range(size))
        expected = (np.array(rows) @ np.array(weights)).tolist()
        assert scores.scores(rows, weights) == expected
    assert scores.scores(scores.zeros(0, 3), scores.vector([1, 2, 3])) == []


@needs_compiled
def test_scores_refuse_what_does_not_fit():
    if not scores.without_numpy():
        pytest.skip("numpy has another library here")
    for rows, weights in (
        (scores.zeros(2, 3), scores.vector([1, 2])),
        (scores.zeros(2, 3), np.ones(3, dtype=np.float32)),
        (np.ones(3), scores.vector([1, 2, 3])),
    ):
        with pytest.raises(ValueError):
            scores.scores(rows, weights)


def test_feature_rows_are_the_arrays():
    checked = 0

    class Looks(ladder.RandomPolicy):
        def choose_index(self, env, seat):
            nonlocal checked
            for rows, arrays in (
                (feature_rows(env, seat), decision_features(env, seat)),
                (phi_rows(env, seat), decision_phis(env, seat)),
            ):
                assert arrays.dtype == float and np.array_equal(rows, arrays)
            checked += 1
            return super().choose_index(env, seat)

    decks = learning.decks.starter_decks()
    pair = tuple(sorted(decks))[:2]
    learning.harness.play_game(decks, pair, [Looks(1), Looks(2)], 3)
    assert checked > 20


# ----------------------------------------------------------------------
# Smaller tables
# ----------------------------------------------------------------------
def test_packed_cards_are_the_cards(monkeypatch):
    source = cards.default_card_source()
    load = (
        cards.load_cards_from_csv
        if source.suffix == ".csv"
        else cards.load_cards_from_json
    )
    packed = load(source).cards
    monkeypatch.setattr(cards, "PackedCards", dict)
    plain = load(source).cards
    assert type(packed) is not type(plain)
    assert list(packed) == list(plain) and len(packed) == len(plain)
    for card, other in zip(packed.values(), plain.values(), strict=True):
        values, others = cards._card_values(card), cards._card_values(other)
        assert values == others
        assert [type(value) for value in values] == [type(value) for value in others]
    code = next(iter(plain))
    assert packed[code] is packed[code] == plain[code]
    assert code in packed and "no such card" not in packed
    with pytest.raises(KeyError):
        packed["no such card"]


def test_scripts_keep_their_text_and_share_equal_ones():
    registry = get_registry()
    folder = Path(registry.script_dir)
    for code in ("1-014C", "1-041L"):
        script = registry.get(code)
        text = (folder / f"{code}.lua").read_text(encoding="utf-8")
        assert script.source == text
    runtime = registry._runtime
    tables = [
        lua_to_python(runtime.eval("{kind = 'for' .. 'ward', amount = 2, {'x'}}"))
        for _ in range(2)
    ]
    assert tables[0] == tables[1] == {"kind": "forward", "amount": 2, "1": ["x"]}
    assert tables[0]["kind"] is tables[1]["kind"] is sys.intern("forward")


@needs_compiled
def test_kept_results_are_bounded():
    from crystalvision.simulation.engine import _native

    asked = []

    def function(*args):
        """What it does"""
        asked.append(args)
        return [args]

    for kept in (_native.lru_cache(maxsize=None)(function), _native.Kept(function)):
        asked.clear()
        assert kept.__doc__ == function.__doc__ and kept.__wrapped__ is function
        first = kept("a"), kept("a", 1), kept(("a",))
        assert len(asked) == 3
        assert all(
            kept(*args) is found
            for args, found in zip((("a",), ("a", 1), (("a",),)), first, strict=True)
        )
        assert len(asked) == 3
        for number in range(3 * _native.KEEP):
            assert kept(number) == [(number,)]
        assert kept("a") is first[0]  # the first ones stay
        assert len(asked) == 3 + 3 * _native.KEEP
        kept.cache_clear()
        assert kept("a") is not first[0]


# ----------------------------------------------------------------------
# Workers
# ----------------------------------------------------------------------
def _in_child(function) -> dict:
    """What ``function`` returns in a fork of this process."""
    if not hasattr(os, "fork"):
        pytest.skip("processes cannot fork here")
    read, write = os.pipe()
    child = os.fork()
    if not child:
        status = 1
        try:
            os.close(read)
            with os.fdopen(write, "w") as out:
                json.dump(function(), out)
            status = 0
        finally:
            os._exit(status)
    os.close(write)
    with os.fdopen(read) as result:
        text = result.read()
    assert os.waitpid(child, 0)[1] == 0
    return json.loads(text)


def _strip(rows) -> list:
    return json.loads(json.dumps([bench._strip(row) for row in rows]))


def _play_some() -> list:
    workloads = ["random", "snapshot", "snapshot_heur"]
    if compiled.active():  # else that one takes long
        workloads.append("ismcts10")
    tasks = [bench.tasks_for(workload, 1)[0] for workload in workloads]
    return _strip(bench.play(task) for task in tasks)


def test_games_are_the_same_after_sharing():
    def shared():
        pool.share_game_data()
        return [_play_some(), gc.get_freeze_count()]

    rows, frozen = _in_child(shared)
    assert frozen
    assert rows == _play_some()


@needs_compiled
def test_what_modules_hold_is_kept_for_ever():
    """Nobody counts the references to it any more: that would write to its page."""

    def shared():
        text, value = "a text of its own"[:-1], [1.5, {"k" * 20: ("v" * 20,)}]
        memory.KEPT_IN_A_TEST = {text: value}
        held_by_a_function = ["not that"]
        before = sys.getrefcount(text)
        memory.share_loaded_data()
        key = next(iter(value[1]))
        return {
            "before": before,
            "kept": [
                sys.getrefcount(each)
                for each in (
                    text,
                    value,
                    value[1],
                    key,
                    value[1][key],
                    value[1][key][0],
                )
            ],
            "other": sys.getrefcount(held_by_a_function),
        }

    found = _in_child(shared)
    if min(found["kept"]) == found["before"]:
        pytest.skip("this Python counts all references")
    assert found["before"] < 100 and found["other"] < 100
    assert min(found["kept"]) > 1 << 30


def test_sharing_again_and_forgetting_the_start_are_harmless():
    def shared():
        memory.forget_start()
        for _ in range(2):
            memory.share_loaded_data()
            memory.unfreeze_loaded_data()
        memory.forget_start()
        return _strip(bench.play(task) for task in bench.tasks_for("random", 1))

    assert _in_child(shared) == _strip(
        bench.play(task) for task in bench.tasks_for("random", 1)
    )


def test_finished_games_are_freed_where_the_data_is_frozen():
    def shared():
        memory.unfreeze_loaded_data()
        made = []

        class Loop:
            def __init__(self):
                self.me = self
                made.append(1)

            def __del__(self):
                made.pop()

        gc.collect()
        gc.disable()
        Loop()
        memory.free_finished_games()
        left = [len(made)]
        memory.freeze_loaded_data()
        gc.disable()
        Loop()
        memory.free_finished_games()
        return [*left, len(made)]

    assert _in_child(shared) == [1, 0]


def test_ladder_pool_plays_what_one_process_plays(tmp_path):
    """Also with choosers that differ between the two players, which reused copies of
    a game must not mix up."""
    names = ["random", "snapshot_det", "snapshot_heur"]
    if compiled.active():  # else these take long
        names += ["ismcts10", "ismcts50_v2_a3"]
    players = [ladder.REGISTRY[name] for name in names]
    tables = []
    for workers in (0, 2):
        cache = ladder.Cache(tmp_path / str(workers))
        cells = ladder.plan(
            players,
            cache,
            conditions=("starter_mix",),
            block=bench.BENCH_BLOCK,
            games=4,
            search_games=4,
        )
        ladder.run(cells, cache, workers=workers, progress=None)
        table = {}
        for cell in cells:
            rows = cache.load(cell.a, cell.b, cell.condition, bench.BENCH_BLOCK)
            table[cell.a.id, cell.b.id] = _strip(rows[i] for i in sorted(rows))
        tables.append(table)
    assert tables[0] == tables[1]
