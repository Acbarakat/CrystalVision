"""The network without torch gives torch's results, bit for bit (#128)."""

import io
import json
import os
import pickle
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pettingzoo")
pytest.importorskip("lupa")

from crystalvision.simulation.engine import compiled  # noqa: E402
from crystalvision.simulation.learning import encoder as enc  # noqa: E402
from crystalvision.simulation.learning import inference, ladder  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
WEIGHTS = ladder.WEIGHTS / ladder.REGISTRY["network_heur"].weights
BLOCK = 97  # no recorded game uses it

compiled_only = pytest.mark.skipif(
    inference._forward is None or not inference._forward.supported(),
    reason="needs the compiled engine and a CPU with AVX2",
)


def _position(entities: int, actions: int) -> dict:
    """Zeros of the right shapes."""
    return {
        "codes": ["1-001H"] * entities,
        "zones": np.zeros(entities, np.int8),
        "dyn": np.zeros((entities, enc.DYN_SIZE), np.float32),
        "pools": np.zeros((enc.POOL_COUNT, enc.POOL_SIZE), np.float32),
        "scalars": np.zeros(enc.SCALAR_SIZE, np.float32),
        "act_type": np.zeros(actions, np.int8),
        "act_src": np.full(actions, -1, np.int16),
        "act_tgt": np.full(actions, -1, np.int16),
        "act_feats": np.zeros((actions, enc.ACTION_SIZE), np.float32),
    }


# ----------------------------------------------------------------------
# Checkpoints
# ----------------------------------------------------------------------
@pytest.mark.parametrize("path", sorted(ladder.WEIGHTS.glob("distill_net*.pt")))
def test_weights_are_read_as_torch_reads_them(path):
    torch = pytest.importorskip("torch")
    wanted = torch.load(path, map_location="cpu", weights_only=True)
    found = inference.read_weights(path)
    assert list(found) == list(wanted)
    for name, value in wanted.items():
        assert found[name].dtype == np.float32
        assert np.array_equal(found[name], value.numpy()), name


def test_a_weights_file_cannot_run_anything(tmp_path):
    class Command:
        def __reduce__(self):
            return os.system, ("true",)

    content = io.BytesIO()
    pickle.dump({"weight": Command()}, content)
    with zipfile.ZipFile(tmp_path / "bad.pt", "w") as archive:
        archive.writestr("bad/data.pkl", content.getvalue())
    with pytest.raises(pickle.UnpicklingError, match="system is not part of weights"):
        inference.read_weights(tmp_path / "bad")


def test_a_changed_checkpoint_is_refused(tmp_path):
    side = json.loads(WEIGHTS.with_suffix(".json").read_text())
    (tmp_path / "net.json").write_text(json.dumps(side))
    (tmp_path / "net.pt").write_bytes(WEIGHTS.read_bytes() + b" ")
    with pytest.raises(ValueError, match="does not match the sha256"):
        inference.exact_evaluator(tmp_path / "net")


# ----------------------------------------------------------------------
# Results
# ----------------------------------------------------------------------
@compiled_only
def test_every_size_gives_the_results_of_torch():
    pytest.importorskip("torch")
    if not inference.proven():
        pytest.skip("another CPU or torch than the compiled network is made for")
    positions, different = inference.compare_with_torch(rounds=2)
    assert positions > 90 and different == 0


@compiled_only
def test_positions_of_a_game_give_the_results_of_torch():
    pytest.importorskip("torch")
    if not inference.proven():
        pytest.skip("another CPU or torch than the compiled network is made for")
    fast = inference.exact_evaluator(WEIGHTS)[0]
    torchs = inference._torch_evaluator(WEIGHTS)
    assert type(fast) is inference.CompiledEvaluator
    seen, positions, answers = [], [], []

    class Both:
        def evaluate(self, encoding):
            logits, value = fast.evaluate(encoding)
            wanted, sure = torchs.evaluate(encoding)
            seen.append(logits.tobytes() == wanted.tobytes() and value == sure)
            positions.append(encoding)
            answers.append((logits.tobytes(), value))
            return logits, value

    from crystalvision.simulation.learning import evaluation

    with evaluation.provide({WEIGHTS: Both()}):
        for index in range(2):
            record = ladder.play_one(
                ladder.REGISTRY["network_heur"],
                ladder.REGISTRY["random"],
                "starter_mix",
                BLOCK,
                index,
            )
            assert record["crash"] is None
    assert len(seen) > 20 and all(seen)
    assert fast.calls == len(seen)
    for many in (2, 3, 8, len(seen)):  # side by side
        found = []
        for first in range(0, len(seen), many):
            found += fast.evaluate_many(positions[first : first + many])
        assert [(logits.tobytes(), value) for logits, value in found] == answers


@compiled_only
def test_a_position_that_does_not_fit_goes_to_torch():
    evaluator = inference.CompiledEvaluator(inference.read_weights(WEIGHTS), WEIGHTS)

    class Large:
        def evaluate(self, encoding):
            return "torch"

    evaluator._torch = Large()
    for entities, actions in ((0, 1), (1, 1), (47, 55)):
        logits, value = evaluator.evaluate(_position(entities, actions))
        assert len(logits) == actions and 0 < value < 1
    for entities, actions in ((48, 1), (1, 56)):
        assert evaluator.evaluate(_position(entities, actions)) == "torch"


@compiled_only
@pytest.mark.parametrize(
    "name, value, error",
    [
        ("dyn", np.zeros((3, enc.DYN_SIZE), np.float32), ValueError),
        ("dyn", np.zeros((2, enc.DYN_SIZE + 1), np.float32), ValueError),
        ("pools", np.zeros((1, enc.POOL_SIZE), np.float32), ValueError),
        ("scalars", np.zeros(3, np.float32), ValueError),
        ("act_tgt", np.zeros(1, np.int16), ValueError),
        ("act_feats", np.zeros((3, 1), np.float32), ValueError),
        ("zones", np.full(2, len(enc.ENTITY_ZONES), np.int8), IndexError),
        ("act_type", np.full(3, -1, np.int8), IndexError),
        ("act_src", np.full(3, 2, np.int16), IndexError),
    ],
)
def test_arrays_that_belong_to_no_position_are_refused(name, value, error):
    evaluator = inference.CompiledEvaluator(inference.read_weights(WEIGHTS))
    with pytest.raises(error):
        evaluator.evaluate(_position(2, 3) | {name: value})


# ----------------------------------------------------------------------
# Which evaluator it is
# ----------------------------------------------------------------------
def test_torch_can_be_asked_for(monkeypatch):
    net = pytest.importorskip("crystalvision.simulation.learning.network")
    if not net.TORCH_AVAILABLE:
        pytest.skip("needs torch")
    monkeypatch.setenv(inference.SWITCH, "torch")
    evaluator, sidecar = inference.exact_evaluator(WEIGHTS)
    assert type(evaluator) is net.NetworkEvaluator
    assert sidecar["parameters"] == 402562
    monkeypatch.setenv(inference.SWITCH, "fast")
    with pytest.raises(ValueError, match="auto, torch or compiled"):
        inference.exact_evaluator(WEIGHTS)


@pytest.mark.parametrize("missing", ["engine", "proof", "size"])
def test_torch_plays_what_the_compiled_network_cannot(monkeypatch, missing):
    net = pytest.importorskip("crystalvision.simulation.learning.network")
    if not net.TORCH_AVAILABLE:
        pytest.skip("needs torch")
    if missing == "engine":
        monkeypatch.setattr(inference, "_forward", None)
    elif inference._forward is None:
        pytest.skip("needs the compiled engine")
    elif missing == "proof":
        monkeypatch.setattr(inference, "proven", lambda: False)
    else:
        monkeypatch.setitem(inference.SIZES, "heads", 8)
    assert type(inference.exact_evaluator(WEIGHTS)[0]) is net.NetworkEvaluator
    monkeypatch.setenv(inference.SWITCH, "compiled")
    with pytest.raises(RuntimeError, match="compiled, but"):
        inference.exact_evaluator(WEIGHTS)


@compiled_only
def test_the_proof_is_kept_and_counts_only_here(monkeypatch, tmp_path):
    kept = tmp_path / "proof.json"
    monkeypatch.setattr(inference, "_torch_version", lambda: "2")
    monkeypatch.setattr(inference, "_proof", lambda: kept)
    for different in (0, 3):
        kept.write_text(json.dumps({"different": different}))
        inference.proven.cache_clear()
        assert inference.proven() is (different == 0)
    inference.proven.cache_clear()
    here = inference._surroundings("2")
    assert inference._surroundings("2") == here != inference._surroundings("3")
    monkeypatch.setenv("MKL_CBWR", "COMPATIBLE")
    assert inference._surroundings("2") != here


@compiled_only
def test_a_network_player_does_not_load_torch():
    code = (
        "import sys\n"
        "from crystalvision.simulation.learning import inference, ladder\n"
        "record = ladder.play_one(ladder.REGISTRY['network_heur'],"
        f" ladder.REGISTRY['random'], 'starter_mix', {BLOCK}, 0)\n"
        "assert record['crash'] is None, record['crash']\n"
        "assert record['a_search']['network_calls'] > 0\n"
        "print(inference.proven(), 'torch' in sys.modules)\n"
    )
    environment = {**os.environ, "PYTHONPATH": str(REPO), compiled.SWITCH: "compiled"}
    out = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO,
        capture_output=True,
        text=True,
        env=environment,
    )
    assert out.returncode == 0, out.stderr[-2000:]
    proven, loaded = out.stdout.split()
    assert loaded == str(proven != "True")
