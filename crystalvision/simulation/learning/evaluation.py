"""Network players without torch: batches, the policy, shared evaluators.

A network player needs an *evaluator*: something with
``evaluate(encoding) -> (logits, value)``. ``network.py`` has the ones that
run the model and need torch. This module is what a game needs around them,
so a process whose evaluator lives elsewhere (``batching.py``) never loads
torch, which is most of a network player's memory.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

import numpy as np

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
        for name, array in arrays.items():
            array.fill(specs[name][2])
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
        from .network import load_checkpoint

        model, _sidecar = load_checkpoint(path)
        return cls(model, seed)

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
        actions = env.legal_actions
        self.stats["decisions"] += 1
        if len(actions) == 1:
            self.stats["single_action"] += 1
            self.last_logits = None
            return 0
        encoding = enc.encode_decision(env, seat, actions)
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
