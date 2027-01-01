"""The distillation network, exact and fast (issue #128).

torch spends more than 90% of a decision on starting small operations. ``_forward.pyx``,
a part of the compiled engine, does the same arithmetic ten times as fast, and every bit
of the result is the same. A process that uses it does not load torch, which would be
nearly all of its memory.

:func:`exact_evaluator` gives a checkpoint's evaluator. It is the fast one if

* the compiled engine runs (``engine/compiled.py``), on a CPU with AVX2 and FMA;
* the network has the size that ``_forward.pyx`` is made for;
* and :func:`proven`: some hundred positions of every size gave exactly the results of the
  torch that is installed here. Another CPU or another torch may add in another order.
  This is found out once, in a process of its own, and kept with the build.

Otherwise it is torch's (``network.NetworkEvaluator``). Without torch there is nothing to
agree with, so then nothing has to be proven. ``CRYSTALVISION_NETWORK=torch`` always
takes torch, and ``compiled`` raises an error where the fast one cannot be used.

    python -m crystalvision.simulation.learning.inference
"""

from __future__ import annotations

import json
import logging
import os
import pickle
import sys
import time
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path

from .lazy import np

from ..engine.sha import sha256
from . import encoder as enc

try:
    from . import _forward
except ImportError:  # the Python engine, or a CPU that it is not made for
    _forward = None

log = logging.getLogger(__name__)

SWITCH = "CRYSTALVISION_NETWORK"
CHECKPOINT_FORMAT = "crystalvision.distill-network"
CHECKPOINT_VERSION = 1
#: The architecture that ``_forward.pyx`` is made for; it can have any number of layers
SIZES = {"d_model": 128, "heads": 4, "ff": 256, "pool_count": 7}


# ----------------------------------------------------------------------
# Checkpoints
# ----------------------------------------------------------------------
def card_table_hash(table: enc.CardTable) -> str:
    """SHA-256 over (code, feature bytes) of every row, sorted by code."""
    digest = sha256()
    for code in sorted(table.codes):
        digest.update(code.encode())
        digest.update(table.rows[table.index[code]].tobytes())
    return digest.hexdigest()


def file_sha256(path) -> str:
    return sha256(Path(path).read_bytes()).hexdigest()


def read_sidecar(path, check_cards: bool = True) -> dict:
    """The ``.json`` file of a checkpoint. Refuses one whose weights hash, encoder spec
    or card features differ from this code."""
    path = Path(path)
    sidecar = json.loads(path.with_suffix(".json").read_text())
    if sidecar.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path} is not a distillation-network checkpoint")
    if sidecar.get("version") != CHECKPOINT_VERSION:
        raise ValueError(
            f"{path}: unsupported checkpoint version {sidecar.get('version')}"
        )
    pt = path.with_suffix(".pt")
    if file_sha256(pt) != sidecar["weights_sha256"]:
        raise ValueError(f"{pt} does not match the sha256 in its sidecar")
    if sidecar["encoder"]["spec_sha256"] != enc.spec_hash():
        raise ValueError(f"{path} was trained with a different encoder spec")
    if check_cards:
        table = enc.CardTable(sidecar["card_vocabulary"])
        if card_table_hash(table) != sidecar["card_table_sha256"]:
            raise ValueError(
                f"{path}: card features of its vocabulary changed (card database "
                "or encoder tags differ from training)"
            )
    return sidecar


class _WeightsReader(pickle.Unpickler):
    """Reads the ``state_dict`` of float tensors that ``torch.save`` wrote, and nothing
    else: any other name in the file is an error."""

    def __init__(self, archive, name: str) -> None:
        super().__init__(archive.open(name))
        self.archive = archive
        self.folder = name.removesuffix("data.pkl") + "data/"

    def find_class(self, module: str, name: str):
        known = {
            ("collections", "OrderedDict"): OrderedDict,
            ("torch", "FloatStorage"): np.dtype("<f4"),
            ("torch._utils", "_rebuild_tensor_v2"): self.tensor,
        }
        if (module, name) not in known:
            raise pickle.UnpicklingError(f"{module}.{name} is not part of weights")
        return known[module, name]

    def persistent_load(self, pid):
        _storage, dtype, key, _device, _count = pid
        return np.frombuffer(self.archive.read(self.folder + key), dtype)

    @staticmethod
    def tensor(storage, offset, size, stride, *_about_gradients) -> np.ndarray:
        steps = [4 * step for step in stride]
        view = np.lib.stride_tricks.as_strided(storage[offset:], size, steps)
        return np.array(view, np.float32)


def read_weights(path) -> dict[str, np.ndarray]:
    """The weights in a ``.pt`` file of ``network.save_checkpoint``, without torch."""
    import zipfile

    with zipfile.ZipFile(Path(path).with_suffix(".pt")) as archive:
        (name,) = [n for n in archive.namelist() if n.endswith("/data.pkl")]
        return dict(_WeightsReader(archive, name).load())


# ----------------------------------------------------------------------
# The proof
# ----------------------------------------------------------------------
def _torch_version() -> str | None:
    for folder in sys.path:  # importlib.metadata costs 2 MB
        for found in Path(folder or ".").glob("torch-*.dist-info"):
            return found.name.removeprefix("torch-").removesuffix(".dist-info")
    import importlib.metadata

    try:
        return importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        return None


def _surroundings(torch_version: str) -> str:
    """Names what decides how torch calculates: its version, the CPU and settings."""
    cpu = ""
    try:
        lines = Path("/proc/cpuinfo").read_text().splitlines()
    except OSError:
        lines = []
    for field in ("vendor_id", "cpu family", "model", "model name", "flags"):
        cpu += next((line for line in lines if line.split("\t")[0] == field), "") + "\n"
    settings = [
        f"{name}={value}"
        for name, value in sorted(os.environ.items())
        if name.startswith(("MKL_", "ONEDNN_", "DNNL_", "ATEN_"))
    ]
    text = "\n".join((torch_version, cpu, *settings))
    return sha256(text.encode()).hexdigest()[:16]


def compare_with_torch(rounds: int = 4) -> tuple[int, int]:
    """``(positions, how many of them differ)``: random numbers of several sizes, for
    every number of entities and of actions that ``_forward`` takes."""
    from . import network as net

    net.require_torch()
    net.cpu_inference_mode(1)
    net.torch.manual_seed(128)
    model = net.DistillNet().eval()
    config, rng = model.config, np.random.default_rng(128)
    weights = {name: value.numpy() for name, value in model.state_dict().items()}
    fast, reference = CompiledEvaluator(weights), net.NetworkEvaluator(model)
    entities = [e for e in range(64) if _forward.fits(e, 1)]
    most = max(a for a in range(64) if _forward.fits(1, a))
    positions = different = 0
    for turn in range(rounds):
        # From next to nothing to where GELU and softmax reach their limits
        scale = (0.1, 1.0, 5.0, 30.0)[turn % 4]

        def numbers(*shape) -> np.ndarray:
            return (scale * rng.standard_normal(shape)).astype(np.float32)

        asked: list[dict] = []
        wanted: list = []
        for e in entities:
            number = positions + len(asked)
            a = 1 + (number * 7) % most
            codes = [f"{number}/{i}" for i in range(e)]
            for code in codes or ["none"]:
                features = numbers(config.card_size)
                fast.table.add_features(code, features)
                reference.table.add_features(code, features)
            position = {
                "codes": codes,
                "zones": rng.integers(0, config.zones, e, np.int8),
                "dyn": numbers(e, config.dyn_size),
                "pools": numbers(config.pool_count, config.pool_size),
                "scalars": numbers(config.scalar_size),
                "act_type": rng.integers(0, config.action_types, a, np.int8),
                "act_src": rng.integers(-1, e, a, np.int16),
                "act_tgt": rng.integers(-1, e, a, np.int16),
                "act_feats": numbers(a, config.action_size),
            }
            asked.append(position)
            wanted.append(reference.evaluate(position))
        # One at a time, and side by side with others
        positions += len(asked)
        for many in range(1, 1 + len(asked), 4):
            found = []
            for first in range(0, len(asked), many):
                found += fast.evaluate_many(asked[first : first + many])
            for (logits, value), (right, sure) in zip(found, wanted):
                different += logits.tobytes() != right.tobytes() or value != sure
    return positions, different


def _proof() -> Path:
    """Where the result of the comparison is kept: with the build."""
    build = Path(_forward.__spec__.origin).parent
    return build / f"network-{_surroundings(_torch_version() or '')}.json"


@lru_cache(maxsize=None)
def proven() -> bool:
    """Whether ``_forward`` gives the results of the installed torch, bit for bit."""
    if _torch_version() is None:
        return True
    path = _proof()
    if not path.exists():
        import subprocess

        done = subprocess.run(
            [sys.executable, "-m", f"{__package__}.inference"],
            capture_output=True,
            text=True,
        )
        if not path.exists():
            log.warning("Network players use torch: %s", done.stderr or done.stdout)
            return False
    return not json.loads(path.read_text())["different"]


def available() -> bool:
    """Whether there is a compiled network that can run here."""
    return _forward is not None and _forward.supported()


def main() -> int:
    """Compare and keep the result."""
    if not available():
        print("Network players use torch: there is no compiled network here.")
        return 0
    version = _torch_version()
    if version is None:
        print("Network players use the compiled network: torch is not installed.")
        return 0
    positions, different = compare_with_torch()
    result = {"torch": version, "positions": positions, "different": different}
    path = _proof()
    unfinished = path.with_suffix(f".{os.getpid()}")
    unfinished.write_text(json.dumps(result) + "\n")
    unfinished.replace(path)
    print(
        f"Network players use torch: {different} of {positions} positions differ."
        if different
        else f"Network players use the compiled network: all {positions} positions are "
        f"exactly as with torch {version}."
    )
    return 0


# ----------------------------------------------------------------------
# Evaluators
# ----------------------------------------------------------------------
class CompiledEvaluator:
    """``network.NetworkEvaluator`` with ``_forward``: the same results. ``path`` has the
    ``weights``."""

    def __init__(self, weights: dict[str, np.ndarray], path=None) -> None:
        self.path = path
        self.network = _forward.Network(weights)
        self.table = enc.CardTable()
        self._features = self.table.matrix()
        self._torch = None
        self.calls = 0
        self.seconds = 0.0

    def evaluate(self, encoding: dict) -> tuple[np.ndarray, float]:
        """``(logits [A] float32, P(win) for the deciding seat)``."""
        return self.evaluate_many([encoding])[0]

    def evaluate_many(self, encodings: list) -> list[tuple[np.ndarray, float]]:
        """The same for each of them: exactly, but faster than one after the other."""
        start = time.perf_counter()
        table, positions = self.table, []
        for encoding in encodings:
            x = enc.as_position(encoding)
            e, a = x.entities, x.actions
            if not _forward.fits(e, a):
                return self._one_by_one(encodings)
            positions.append((table.rows_of(x), e, a, x.values, x.small, x.about))
        if len(self._features) != len(table.rows):
            self._features = table.matrix()
        found = self.network.evaluate_many(self._features, positions)
        self.calls += len(positions)
        self.seconds += time.perf_counter() - start
        return found

    def _one_by_one(self, encodings: list) -> list:
        if len(encodings) > 1:
            return [self.evaluate(encoding) for encoding in encodings]
        return [self._with_torch(encoding) for encoding in encodings]

    def _with_torch(self, encoding: dict) -> tuple[np.ndarray, float]:
        """A position with more than 47 entities or 55 actions"""
        if self._torch is None:
            self._torch = _torch_evaluator(self.path)
        self.calls += 1
        return self._torch.evaluate(encoding)


def _torch_evaluator(path):
    from . import network as net

    net.cpu_inference_mode(1)
    return net.NetworkEvaluator(net.load_checkpoint(path)[0])


def _why_not(sidecar: dict) -> str | None:
    """Why the compiled network cannot be used, or None if it can."""
    if _forward is None:
        return "the compiled engine does not run"
    if not _forward.supported():
        return "the CPU has no AVX2 or FMA"
    if any(sidecar["config"][name] != size for name, size in SIZES.items()):
        return "it is not made for a network of this size"
    if not proven():
        return "its results are not those of the installed torch"
    return None


def exact_evaluator(path) -> tuple:
    """``(evaluator, sidecar)`` of a checkpoint: the fastest one with exactly the results
    of torch on one CPU thread."""
    wanted = os.environ.get(SWITCH, "auto") or "auto"
    if wanted not in ("auto", "torch", "compiled"):
        raise ValueError(f"{SWITCH} must be auto, torch or compiled, not {wanted!r}")
    sidecar = read_sidecar(path)
    reason = "torch was asked for" if wanted == "torch" else _why_not(sidecar)
    if reason is None:
        return CompiledEvaluator(read_weights(path), path), sidecar
    if wanted == "compiled":
        raise RuntimeError(f"{SWITCH}=compiled, but {reason}")
    return _torch_evaluator(path), sidecar


if __name__ == "__main__":
    raise SystemExit(main())
