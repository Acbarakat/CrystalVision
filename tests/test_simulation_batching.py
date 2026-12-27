"""Opt-in batched network inference (issue #128)."""

import ast
import dataclasses
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pettingzoo")
pytest.importorskip("lupa")

from crystalvision.simulation.learning import batching, evaluation  # noqa: E402
from crystalvision.simulation.learning import encoder as enc  # noqa: E402
from crystalvision.simulation.learning import extended as ext
from crystalvision.simulation.learning import inference, ladder  # noqa: E402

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


class Overlapping(Doubler):
    """Its passes run elsewhere: logs when one begins and when it is waited for."""

    overlaps = True

    def __init__(self):
        super().__init__()
        self.log = []

    def start_many(self, encodings):
        number, answer = len(self.batches), self.evaluate_many(encodings)
        self.log.append(("start", number))

        def finish():
            self.log.append(("finish", number))
            return answer

        return finish


KINDS = ["threads", "greenlets"]


@pytest.fixture(params=KINDS)
def kind(request, monkeypatch):
    """What the games of a process are"""
    if request.param == "threads":
        monkeypatch.setattr(batching, "greenlet", None)
    else:
        pytest.importorskip("greenlet")
    return request.param


def _asks(count):
    """A "game" that asks the network ``count`` times."""
    return [evaluation.provided("net").evaluate(count) for _ in range(count)]


# ----------------------------------------------------------------------
# Taking turns
# ----------------------------------------------------------------------
def test_games_share_passes_and_free_places_are_refilled(kind):
    network = Doubler()
    ended = list(batching.LockStep({"net": network}, 2).play(_asks, [3, 1, 0, 2]))
    assert ended == [(1, [2]), (0, []), (3, [6, 6, 6]), (2, [4, 4])]
    assert network.batches == [[3, 1], [3, 2], [3, 2]]
    assert evaluation.provided("net") is None


def test_two_networks_get_a_pass_each(kind):
    first, second = Doubler(), Doubler()

    def play(name):
        return evaluation.provided(name).evaluate(len(name))

    lock_step = batching.LockStep({"a": first, "bb": second}, 3)
    assert dict(lock_step.play(play, ["a", "bb", "bb"])) == {"a": 2, "bb": 4}
    assert (first.batches, second.batches) == ([[1]], [[2, 2]])


@pytest.mark.parametrize("where", ["game", "network"])
def test_a_failure_stops_the_other_games(where, kind):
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


def test_closing_early_ends_the_games(kind):
    ended = batching.LockStep({"net": Doubler()}, 2).play(_asks, [1, 5, 5])
    assert next(ended) == (1, [2])
    ended.close()  # joins the threads of the two unfinished games


def test_one_half_plays_while_the_network_has_the_other(kind):
    network = Overlapping()
    ended = list(batching.LockStep({"net": network}, 4).play(_asks, [3, 1, 2, 2, 1]))
    assert sorted(ended) == [(1, [2]), (1, [2]), (2, [4, 4]), (2, [4, 4]), (3, [6] * 3)]
    # The first two tasks, the other two; and the fifth takes the place of the second.
    assert network.batches == [[3, 1], [2, 2], [3, 1], [2, 2], [3]]
    assert network.log[:4] == [("start", 0), ("start", 1), ("finish", 0), ("start", 2)]
    assert len(network.log) == 2 * len(network.batches)


def test_an_evaluator_can_be_used_after_its_game(kind):
    network, kept = Doubler(), []

    def play(task):
        kept.append(evaluation.provided("net"))
        return kept[-1].evaluate(task)

    assert list(batching.LockStep({"net": network}, 1).play(play, [1])) == [(1, 2)]
    assert kept[0].evaluate(4) == 8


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


def test_batched_games_repeat_and_finish(monkeypatch):
    """Also if they are threads instead of greenlets"""
    pytest.importorskip("torch")
    runs = []
    for run in range(2):
        if run:
            monkeypatch.setattr(batching, "greenlet", None)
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


@pytest.fixture(scope="module")
def seen():
    """``(position, exact answer)`` of a game"""
    pytest.importorskip("torch")
    from crystalvision.simulation.learning import network as net

    exact, found = net.NetworkEvaluator(net.load_checkpoint(WEIGHTS)[0]), []

    class Recorder:
        def evaluate(self, encoding):
            found.append((encoding, exact.evaluate(encoding)))
            return found[-1][1]

    with evaluation.provide({WEIGHTS: Recorder()}):
        _play(0)
    assert len(found) > 12
    return found


def _same_but_for_rounding(answers, seen):
    assert len(answers) == len(seen)
    for (_, (logits, value)), (logits2, value2) in zip(seen, answers):
        assert np.allclose(logits, logits2, atol=1e-4)
        assert abs(value - value2) < 1e-5


def _batched(device, max_batch=512):
    from crystalvision.simulation.learning import network as net

    model = net.load_checkpoint(WEIGHTS)[0]
    return net.BatchedEvaluator(model, device, max_batch)


def test_batched_logits_are_those_of_the_exact_evaluator_but_for_rounding(seen):
    batched = _batched("cpu", max_batch=8)
    answers = batched.evaluate_many([encoding for encoding, _ in seen])
    assert batched.calls == -(-len(seen) // 8) and batched.evaluated == len(seen)
    _same_but_for_rounding(answers, seen)


def test_passes_on_a_gpu_overlap_and_repeat(seen):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    batched, asked = _batched("cuda"), [encoding for encoding, _ in seen]
    ends = [batched.start_many(asked[i::3]) for i in range(3)]
    answers = [None] * len(asked)
    for i in (2, 0, 1):
        answers[i::3] = ends[i]()
    _same_but_for_rounding(answers, seen)
    first, again = batched.evaluate_many(asked), batched.evaluate_many(asked)
    for (logits, value), (logits2, value2) in zip(first, again):
        assert logits.tobytes() == logits2.tobytes() and value == value2


def test_packed_batches_have_what_collate_gives(seen):
    asked, table = [enc.as_position(encoding) for encoding, _ in seen], enc.CardTable()
    rows = [table.rows_of(x) for x in asked]
    whole = evaluation.PackedBatch(evaluation.packed_shape(asked))
    whole.put(asked, rows)
    wanted = evaluation.collate(asked, table)
    masks = {"e": wanted["ent_mask"], "a": wanted["act_mask"], "": slice(None)}
    for name, (_dtype, axis, _rest) in evaluation._PACKED.items():
        mask = slice(None) if name.endswith("mask") else masks[axis]
        assert (whole.arrays[name][mask] == wanted[name][mask]).all(), name

    # Two batches of clients who know the cards by other numbers
    joined = evaluation.PackedBatch(whole.shape)
    for part in (slice(0, 5), slice(5, None)):
        theirs = enc.CardTable()
        numbers = [theirs.rows_of(x) for x in asked[part]]
        batch = evaluation.PackedBatch(evaluation.packed_shape(asked[part]))
        batch.put(asked[part], numbers)
        known = [table.index[code] for code in theirs.codes]
        joined.join(part.start, batch, np.array([*known, 0], np.int32))
    for name, (_dtype, axis, _rest) in evaluation._PACKED.items():
        mask = slice(None) if name.endswith("mask") else masks[axis]
        assert (joined.arrays[name][mask] == wanted[name][mask]).all(), name


def test_a_server_answers_several_clients_with_several_requests_each(seen):
    asked = [encoding for encoding, _ in seen]
    with batching.InferenceServer([WEIGHTS], "cpu", max_batch=7) as server:
        clients = [batching.RemoteEvaluator(server.address, WEIGHTS) for _ in range(2)]
        # The second one meets the cards in another order.
        orders = [range(len(asked)), range(len(asked))[::-1]]
        ends = []
        for start in range(0, len(asked), 5):
            for client, order in zip(clients, orders):
                some = order[start : start + 5]
                ends.append((some, client.start_many([asked[i] for i in some])))
        for some, end in reversed(ends):
            _same_but_for_rounding(end(), [seen[i] for i in some])
        for client in clients:
            client.close()
    (used,) = server.counters.values()
    assert used["positions"] == 2 * len(asked)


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
# Nobody else batches
# ----------------------------------------------------------------------
def test_ladders_training_and_experiments_play_exactly(monkeypatch):
    if not inference.available():
        pytest.importorskip("torch")
    from crystalvision.simulation.learning import distill, network, phase_distill

    monkeypatch.setattr(phase_distill, "_WORKER", {})
    players = [p for p in ladder.REGISTRY.values() if p.kind in ("network", "guided")]
    found = [ladder._evaluator_for(player) for player in players]
    found.append(distill.network_evaluator(str(WEIGHTS)))
    found.append(phase_distill._network_evaluator(str(WEIGHTS))[0])
    found.append(evaluation.NetworkPolicy.from_checkpoint(WEIGHTS).evaluator)
    assert len(found) > 5
    for evaluator in found:
        assert type(evaluator) in (
            inference.CompiledEvaluator,
            network.NetworkEvaluator,
        )


def test_only_the_benchmark_turns_batching_on():
    batch = {"batching", "BatchedEvaluator", "InferenceServer", "play_batched"}
    users = set()
    for path in (REPO / "crystalvision").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = {part for a in node.names for part in a.name.split(".")}
                names |= set((getattr(node, "module", None) or "").split("."))
                if names & batch:
                    users.add(path.name)
    assert users == {"bench.py"}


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
