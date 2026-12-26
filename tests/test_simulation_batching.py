"""Opt-in batched network inference (issue #128)."""

import dataclasses
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pettingzoo")
pytest.importorskip("lupa")

from crystalvision.simulation.learning import batching, evaluation  # noqa: E402
from crystalvision.simulation.learning import extended as ext
from crystalvision.simulation.learning import ladder  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
WEIGHTS = ladder.WEIGHTS / ladder.REGISTRY["network_heur"].weights
BLOCK = 11


class Doubler:
    """Stands in for a network: answers ``encoding * 2`` and logs batches."""

    def __init__(self):
        self.batches = []

    def evaluate_many(self, encodings):
        self.batches.append(list(encodings))
        return [2 * x for x in encodings]

    def evaluate(self, encoding):
        return self.evaluate_many([encoding])[0]


def _asks(count):
    """A "game" that asks the network ``count`` times."""
    return [evaluation.provided("net").evaluate(count) for _ in range(count)]


# ----------------------------------------------------------------------
# Taking turns
# ----------------------------------------------------------------------
def test_games_share_passes_and_free_places_are_refilled():
    network = Doubler()
    ended = list(batching.LockStep({"net": network}, 2).play(_asks, [3, 1, 0, 2]))
    assert ended == [(1, [2]), (0, []), (3, [6, 6, 6]), (2, [4, 4])]
    assert network.batches == [[3, 1], [3, 2], [3, 2]]
    assert evaluation.provided("net") is None


def test_two_networks_get_a_pass_each():
    first, second = Doubler(), Doubler()

    def play(name):
        return evaluation.provided(name).evaluate(len(name))

    lock_step = batching.LockStep({"a": first, "bb": second}, 3)
    assert dict(lock_step.play(play, ["a", "bb", "bb"])) == {"a": 2, "bb": 4}
    assert (first.batches, second.batches) == ([[1]], [[2, 2]])


@pytest.mark.parametrize("where", ["game", "network"])
def test_a_failure_stops_the_other_games(where):
    cleaned = []

    def play(task):
        try:
            evaluator = evaluation.provided("net")
            evaluator.evaluate(1)
            if where == "game" and task == 1:
                raise KeyError("broken game")
            return evaluator.evaluate("x" if where == "network" else 1)
        except Exception:
            if where == "network":  # must not see that others were stopped
                cleaned.append("wrong")
            raise
        finally:
            cleaned.append(task)

    class Picky(Doubler):
        def evaluate_many(self, encodings):
            if "x" in encodings:
                raise ValueError("bad position")
            return super().evaluate_many(encodings)

    error = KeyError if where == "game" else ValueError
    with pytest.raises(error):
        list(batching.LockStep({"net": Picky()}, 3).play(play, range(3)))
    assert sorted(cleaned) == [0, 1, 2]


def test_closing_early_ends_the_games():
    ended = batching.LockStep({"net": Doubler()}, 2).play(_asks, [1, 5, 5])
    assert next(ended) == (1, [2])
    ended.close()  # joins the threads of the two unfinished games


def test_provided_is_for_the_block_and_ignores_the_suffix():
    with evaluation.provide({"some/net.pt": "mine"}):
        assert evaluation.provided("some/net") == "mine"
        assert evaluation.provided("some/net.json") == "mine"
        assert evaluation.provided("other/net") is None
    assert evaluation.provided("some/net") is None


# ----------------------------------------------------------------------
# Real games
# ----------------------------------------------------------------------
def _play(index):
    a = ladder.REGISTRY["network_heur"]
    return ladder.play_one(a, ladder.REGISTRY["random"], "starter_mix", BLOCK, index)


def _outcome(record):
    return {k: v for k, v in record.items() if k not in ("seconds", "commit")}


def test_batched_games_repeat_and_finish():
    pytest.importorskip("torch")
    runs = []
    for _ in range(2):
        counters = {}
        rows = dict(
            batching.play_batched(
                _play, range(3), [WEIGHTS], device="cpu", counters=counters
            )
        )
        runs.append({index: _outcome(row) for index, row in rows.items()})
    assert runs[0] == runs[1] and sorted(runs[0]) == [0, 1, 2]
    assert not any(row["aborted"] for row in runs[0].values())
    (used,) = counters.values()
    assert used["positions"] == sum(
        row["a_search"]["network_calls"] for row in runs[0].values()
    )
    assert used["passes"] < used["positions"]


def _search(index):
    a = dataclasses.replace(ladder.REGISTRY["guided50_heur"], iterations=3)
    b = ladder.REGISTRY["snapshot_heur"]
    return ladder.play_one(a, b, "starter_mix", BLOCK, index)


def test_searches_of_several_games_share_passes():
    pytest.importorskip("torch")
    counters = {}
    rows = dict(
        batching.play_batched(
            _search, range(2), [WEIGHTS], device="cpu", counters=counters
        )
    )
    assert [rows[index]["crash"] for index in range(2)] == [None, None]
    calls = sum(row["a_search"]["network_calls"] for row in rows.values())
    (used,) = counters.values()
    assert used["passes"] < used["positions"] == calls > 0


def test_batched_logits_are_those_of_the_exact_evaluator_but_for_rounding():
    pytest.importorskip("torch")
    from crystalvision.simulation.learning import network as net

    model, _sidecar = net.load_checkpoint(WEIGHTS)
    exact, seen = net.NetworkEvaluator(model), []

    class Recorder:
        def evaluate(self, encoding):
            seen.append((encoding, exact.evaluate(encoding)))
            return seen[-1][1]

    with evaluation.provide({WEIGHTS: Recorder()}):
        _play(0)
    batched = net.BatchedEvaluator(net.load_checkpoint(WEIGHTS)[0], "cpu", max_batch=8)
    answers = batched.evaluate_many([encoding for encoding, _ in seen])
    assert batched.calls == -(-len(seen) // 8) and batched.evaluated == len(seen) > 8
    for (_, (logits, value)), (logits2, value2) in zip(seen, answers):
        assert np.allclose(logits, logits2, atol=1e-4)
        assert abs(value - value2) < 1e-5


def _play_without_torch(index):
    record = _play(index)
    record["torch"] = "torch" in sys.modules
    return record


def test_workers_share_one_model_and_do_not_load_torch():
    pytest.importorskip("torch")
    code = (
        "import json\n"
        "from tests import test_simulation_batching as t\n"
        "rows = dict(t.batching.play_batched(t._play_without_torch, range(3),"
        " [t.WEIGHTS], workers=1, games=2, device='cpu'))\n"
        "print(json.dumps([rows[i]['torch'] for i in range(3)]))\n"
        "print(sum(rows[i]['a_search']['network_calls'] for i in range(3)) > 0)\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO,
        capture_output=True,
        text=True,
        env={
            "PYTHONPATH": str(REPO),
            "PATH": "/usr/bin:/bin",
            "SDL_VIDEODRIVER": "dummy",
        },
    )
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.split("\n")[:2] == ["[false, false, false]", "True"]


def test_a_missing_checkpoint_is_reported():
    pytest.importorskip("torch")
    with pytest.raises(FileNotFoundError):
        with batching.InferenceServer([REPO / "no_such_network"], "cpu"):
            pass


def _break(index):
    raise LookupError(f"task {index}")


def test_a_failing_worker_is_reported():
    pytest.importorskip("torch")
    with pytest.raises(LookupError):
        list(batching.play_batched(_break, range(4), [WEIGHTS], workers=1))


# ----------------------------------------------------------------------
# Crashes belong to the game that crashed
# ----------------------------------------------------------------------
def test_a_crash_is_not_put_on_a_game_played_in_between(monkeypatch):
    monkeypatch.setattr(ext, "CRASHES", [])
    monkeypatch.setattr(ext, "_play_game", _other_game_crashes)
    player = ladder.REGISTRY["random"]
    record = ladder.play_one(player, player, "starter_mix", BLOCK, 0)
    assert record["aborted"] and record["crash"] is None and len(ext.CRASHES) == 1


def _other_game_crashes(*_args, **_kwargs):
    ext.CRASHES.append({"seed": -1, "error": "of another game"})
    raise ext.ActionOverflow({"actions": 0})
