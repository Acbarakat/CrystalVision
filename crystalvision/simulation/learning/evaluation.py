"""Network players without torch: batches, the policy, shared evaluators.

A network player needs an *evaluator*: something with
``evaluate(encoding) -> (logits, value)``. ``network.py`` has the ones that
run the model and need torch. This module is what a game needs around them,
so a process whose evaluator lives elsewhere (``batching.py``) never loads
torch, which is most of a network player's memory.
"""

from __future__ import annotations

import math
from array import array
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from .lazy import np

from . import encoder as enc


def batch_arrays(b: int, e: int, a: int) -> dict[str, tuple]:
    """``name -> (dtype, shape, padding value)`` of the arrays of a batch of
    ``b`` positions with up to ``e`` entities and ``a`` actions."""
    return {
        "rows": (np.int64, (b, e), 0),
        "zones": (np.int64, (b, e), 0),
        "dyn": (np.float32, (b, e, enc.DYN_SIZE), 0),
        "ent_mask": (np.bool_, (b, e), False),
        "pools": (np.float32, (b, enc.POOL_COUNT, enc.POOL_SIZE), 0),
        "scalars": (np.float32, (b, enc.SCALAR_SIZE), 0),
        "act_type": (np.int64, (b, a), 0),
        "act_src": (np.int64, (b, a), -1),
        "act_tgt": (np.int64, (b, a), -1),
        "act_feats": (np.float32, (b, a, enc.ACTION_SIZE), 0),
        "act_mask": (np.bool_, (b, a), False),
        "group": (np.int64, (b, a), 0),
    }


def batch_shape(encodings) -> tuple[int, int, int]:
    """The smallest ``(b, e, a)`` that holds ``encodings``."""
    return (
        len(encodings),
        max(1, max(len(x["codes"]) for x in encodings)),
        max(1, max(len(x["act_type"]) for x in encodings)),
    )


def collate(encodings, table: enc.CardTable, groups=None, into=None) -> dict:
    """Pad a list of encodings into numpy arrays (one batch).

    ``table`` maps card codes to card-feature rows (it grows for unseen
    codes). ``groups`` optionally gives, per encoding, the action group ids
    used by :func:`policy_loss`. ``into`` gives the arrays to fill, which may
    be larger than the batch.
    """
    arrays = into
    if arrays is None:
        specs = batch_arrays(*batch_shape(encodings))
        arrays = {
            name: np.full(shape, padding, dtype=dtype)
            for name, (dtype, shape, padding) in specs.items()
        }
    else:
        specs = batch_arrays(*arrays["act_mask"].shape[:1], 1, 1)
        for name, target in arrays.items():
            target.fill(specs[name][2])
    for i, x in enumerate(encodings):
        e = len(x["codes"])
        a = len(x["act_type"])
        arrays["rows"][i, :e] = table.rows_for(x["codes"], x.get("cards"))
        arrays["zones"][i, :e] = x["zones"]
        arrays["dyn"][i, :e] = x["dyn"]
        arrays["ent_mask"][i, :e] = True
        arrays["pools"][i] = x["pools"]
        arrays["scalars"][i] = x["scalars"]
        arrays["act_type"][i, :a] = x["act_type"]
        arrays["act_src"][i, :a] = x["act_src"]
        arrays["act_tgt"][i, :a] = x["act_tgt"]
        arrays["act_feats"][i, :a] = x["act_feats"]
        arrays["act_mask"][i, :a] = True
        if groups is not None:
            arrays["group"][i, :a] = groups[i]
    return arrays


#: name -> (type, "e" or "a" if it has a row for each entity or action, the rest of its
#: shape). The types are those of encodings.
_PACKED: dict[str, tuple] = {
    "rows": (np.int32, "e", ()),
    "zones": (np.int8, "e", ()),
    "dyn": (np.float32, "e", (enc.DYN_SIZE,)),
    "ent_mask": (np.bool_, "e", ()),
    "pools": (np.float32, "", (enc.POOL_COUNT, enc.POOL_SIZE)),
    "scalars": (np.float32, "", (enc.SCALAR_SIZE,)),
    "act_type": (np.int8, "a", ()),
    "act_src": (np.int16, "a", ()),
    "act_tgt": (np.int16, "a", ()),
    "act_feats": (np.float32, "a", (enc.ACTION_SIZE,)),
    "act_mask": (np.bool_, "a", ()),
}


_ONES = memoryview(array("b", [1]) * 4096)


def packed_parts(shape: tuple[int, int, int]) -> tuple[dict[str, tuple], int]:
    """``name -> (type, shape, first byte, last byte + 1)`` of the arrays of a
    :class:`PackedBatch`, and how many bytes it has."""
    b, *sizes = shape
    parts, size = {}, 0
    for name, (dtype, axis, rest) in _PACKED.items():
        dims = (b, *(sizes["ea".index(axis) : "ea".index(axis) + 1] if axis else ()))
        length = math.prod(dims + rest) * np.dtype(dtype).itemsize
        parts[name] = (dtype, dims + rest, size, size + length)
        size += -(-length // 64) * 64  # a multiple of the size of any item
    return parts, size


class PackedBatch:
    """A batch in one piece of memory, which goes to another process or to the GPU as it
    is. ``shape`` is ``(b, e, a)`` as for :func:`batch_arrays`, ``memory`` has zeros or an
    earlier batch. Whoever reads it must heed the masks."""

    def __init__(self, shape: tuple[int, int, int], memory=None) -> None:
        self.shape = shape
        parts, size = packed_parts(shape)
        self.memory = bytearray(size) if memory is None else memory
        raw = np.frombuffer(self.memory, dtype=np.uint8)
        self.arrays = {
            name: raw[start:end].view(dtype).reshape(dims)
            for name, (dtype, dims, start, end) in parts.items()
        }

    def clear(self) -> None:
        self.arrays["ent_mask"].fill(False)
        self.arrays["act_mask"].fill(False)

    def put(self, positions: list[enc.Position], rows: list) -> None:
        """Positions, and which rows of the card table their entities have."""
        flat = {
            name: memoryview(
                array.reshape(-1).view(np.int8 if array.dtype == bool else array.dtype)
            )
            for name, array in self.arrays.items()
        }
        _b, most, wide = self.shape
        pools, dyns = enc.POOL_COUNT * enc.POOL_SIZE, enc.DYN_SIZE
        scalars, feats = enc.SCALAR_SIZE, enc.ACTION_SIZE
        for i, (x, its_rows) in enumerate(zip(positions, rows)):
            e, a = x.entities, x.actions
            values, small = memoryview(x.values), memoryview(x.small)
            about = memoryview(x.about)
            at, to = i * most, i * wide
            flat["rows"][at : at + e] = memoryview(its_rows)
            flat["zones"][at : at + e] = small[a:]
            flat["ent_mask"][at : at + e] = _ONES[:e]
            flat["act_type"][to : to + a] = small[:a]
            flat["act_mask"][to : to + a] = _ONES[:a]
            flat["act_src"][to : to + a] = about[:a]
            flat["act_tgt"][to : to + a] = about[a:]
            flat["pools"][i * pools : (i + 1) * pools] = values[:pools]
            first, last = pools, pools + e * dyns
            flat["dyn"][at * dyns : (at + e) * dyns] = values[first:last]
            first, last = last, last + scalars
            flat["scalars"][i * scalars : (i + 1) * scalars] = values[first:last]
            flat["act_feats"][to * feats : (to + a) * feats] = values[last:]

    def join(self, first: int, other: PackedBatch, rows: np.ndarray) -> None:
        """All positions of a batch, from place ``first`` on. ``rows``: the row of this
        card table for each row of the other one."""
        b, e, a = other.shape
        for name, (_dtype, axis, _rest) in _PACKED.items():
            theirs, ours = other.arrays[name], self.arrays[name][first : first + b]
            if name == "rows":
                theirs = rows[theirs]
            if axis:
                ours = ours[:, : e if axis == "e" else a]
            ours[...] = theirs


def packed_shape(positions: list[enc.Position]) -> tuple[int, int, int]:
    """The smallest ``(b, e, a)`` that holds them."""
    return (
        len(positions),
        max(1, max([x.entities for x in positions])),
        max(1, max([x.actions for x in positions])),
    )


def answers_of(block: np.ndarray, positions: list) -> list[tuple[np.ndarray, float]]:
    """``(logits, P(win))`` of each position from ``[logits..., P(win)]`` in its row."""
    sure = block[:, -1].tolist()
    return [(row[: x.actions], value) for row, x, value in zip(block, positions, sure)]


def argmax_first(values) -> int:
    """Index of the largest value; ties go to the lowest index."""
    return int(np.argmax(np.asarray(values)))


class NetworkPolicy:
    """Raw network policy: the highest-scoring legal action (no search).

    Never trains; a decision with one legal action is returned without
    evaluating the network. Deterministic on the CPU (ties go to the lower
    index), so ``seed`` is accepted for the policy interface only.
    """

    name = "network"

    def __init__(self, model, seed: int | None = None, evaluator=None) -> None:
        if evaluator is None:
            from .network import NetworkEvaluator  # needs torch

            evaluator = NetworkEvaluator(model)
        self.evaluator = evaluator
        self.seed = seed
        self.last_logits: np.ndarray | None = None
        self.last_value: float | None = None
        self.stats = {"decisions": 0, "single_action": 0, "network_calls": 0}

    @classmethod
    def from_checkpoint(cls, path, seed: int | None = None) -> NetworkPolicy:
        from .inference import exact_evaluator

        return cls(None, seed, exact_evaluator(path)[0])

    @property
    def training(self) -> bool:
        return False

    @training.setter
    def training(self, value) -> None:
        if value:
            raise ValueError("NetworkPolicy is frozen and never trains")

    def observe_outcome(self, *_args, **_kwargs) -> None:
        return None

    def choose_index(self, env, seat: int) -> int:
        self.stats["decisions"] += 1
        if env.count_actions() == 1:
            self.stats["single_action"] += 1
            self.last_logits = None
            return 0
        encoding = enc.encode_decision(env, seat)
        logits, value = self.evaluator.evaluate(encoding)
        self.stats["network_calls"] += 1
        self.last_logits, self.last_value = logits, value
        return argmax_first(logits)


# ----------------------------------------------------------------------
# Evaluators supplied from outside
# ----------------------------------------------------------------------
_provided: ContextVar[dict] = ContextVar("provided_evaluators", default={})


def _key(checkpoint) -> Path:
    return Path(checkpoint).with_suffix("").resolve()


@contextmanager
def provide(evaluators: dict):
    """Inside the block, players of these checkpoints use these evaluators.

    ``evaluators`` maps a checkpoint path to its evaluator. Only the calling
    thread is affected.
    """
    mine = {_key(path): evaluator for path, evaluator in evaluators.items()}
    token = _provided.set({**_provided.get(), **mine})
    try:
        yield
    finally:
        _provided.reset(token)


def provided(checkpoint):
    """The evaluator :func:`provide` set for ``checkpoint``, or None."""
    evaluators = _provided.get()
    return evaluators.get(_key(checkpoint)) if evaluators else None
