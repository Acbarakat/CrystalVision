"""Policy/value network for search distillation (issue #122). torch is optional.

The network reads :func:`encoder.encode_decision` output and has two heads:

* an **action-scoring head** that scores every legal base action from the
  state embedding and an action embedding (action type, action scalars, and
  the transformer outputs of the entity the action plays, attacks with,
  blocks with or activates, and of its target). Variable legal sets and
  masking come for free; actions that look identical (two copies of one card
  in Hand) score identically, and ties go to the lower index;
* a **value head** that predicts P(win) for the deciding seat.

The trunk is a small pre-norm transformer over one global token (the
scalars), one token per pooled zone and one token per entity, with no
positional encoding, so it is permutation-invariant over the Hand and every
zone.

torch lives in the optional ``torch`` Poetry group. Without it this module
still imports (``TORCH_AVAILABLE`` is False) and everything that needs a
tensor raises :class:`TorchUnavailable`. Inference is done on the CPU with
deterministic settings (:func:`cpu_inference_mode`); training may use a GPU.

Checkpoints are a torch ``state_dict`` (``<stem>.pt``) plus a JSON sidecar
(``<stem>.json``) with the architecture, the encoder spec hash, the card
feature table hash, the dataset hash, the training settings and metrics, the
commit and the SHA-256 of the ``.pt`` file (:func:`save_checkpoint`,
:func:`load_checkpoint`).
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

import numpy as np

from . import encoder as enc
from .evaluation import NetworkPolicy, argmax_first  # noqa: F401
from .evaluation import PackedBatch, answers_of, collate, packed_parts, packed_shape
from .inference import (
    CHECKPOINT_FORMAT,
    CHECKPOINT_VERSION,
    card_table_hash,
    file_sha256,
    read_sidecar,
)

try:  # optional dependency (Poetry group "torch")
    import torch
    from torch import nn
    from torch.nn import functional as F
except ImportError:  # pragma: no cover - exercised by the no-torch test
    torch = None
    nn = None
    F = None

TORCH_AVAILABLE = torch is not None
NEG_INF = -1e9


class TorchUnavailable(RuntimeError):
    """torch (the optional ``torch`` Poetry group) is not installed."""


def require_torch() -> None:
    if not TORCH_AVAILABLE:
        raise TorchUnavailable(
            "the distillation network needs torch (poetry install --with torch)"
        )


@dataclass(frozen=True)
class NetConfig:
    """Architecture hyperparameters (stored in every checkpoint sidecar)."""

    d_model: int = 128
    layers: int = 2
    heads: int = 4
    ff: int = 256
    dropout: float = 0.0
    card_size: int = enc.CARD_SIZE
    dyn_size: int = enc.DYN_SIZE
    zones: int = len(enc.ENTITY_ZONES)
    pool_count: int = enc.POOL_COUNT
    pool_size: int = enc.POOL_SIZE
    scalar_size: int = enc.SCALAR_SIZE
    action_types: int = len(enc.ACTION_TYPES)
    action_size: int = enc.ACTION_SIZE


def cpu_inference_mode(threads: int = 1) -> None:
    """Deterministic CPU inference: one thread, deterministic algorithms."""
    require_torch()
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


# ----------------------------------------------------------------------
# Batching
# ----------------------------------------------------------------------
def to_tensors(batch: dict, device="cpu") -> dict:
    require_torch()
    return {k: torch.as_tensor(v, device=device) for k, v in batch.items()}


# ----------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------
if TORCH_AVAILABLE:

    class _Block(nn.Module):
        """Pre-norm self-attention block with explicit (fast-path-free) maths."""

        def __init__(self, d: int, heads: int, ff: int, dropout: float) -> None:
            super().__init__()
            if d % heads:
                raise ValueError("d_model must be divisible by heads")
            self.heads = heads
            self.ln1 = nn.LayerNorm(d)
            self.qkv = nn.Linear(d, 3 * d)
            self.out = nn.Linear(d, d)
            self.ln2 = nn.LayerNorm(d)
            self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))
            self.drop = nn.Dropout(dropout)

        def forward(self, x, pad):
            b, t, d = x.shape
            h = self.ln1(x)
            q, k, v = self.qkv(h).chunk(3, dim=-1)
            dh = d // self.heads

            def split(z):
                return z.view(b, t, self.heads, dh).transpose(1, 2)

            q, k, v = split(q), split(k), split(v)
            scores = q @ k.transpose(-1, -2) / math.sqrt(dh)
            scores = scores.masked_fill(pad[:, None, None, :], NEG_INF)
            attn = torch.softmax(scores, dim=-1)
            mixed = (attn @ v).transpose(1, 2).reshape(b, t, d)
            x = x + self.drop(self.out(mixed))
            return x + self.drop(self.ff(self.ln2(x)))

    class DistillNet(nn.Module):
        """Entity transformer with an action-scoring head and a value head."""

        def __init__(self, config: NetConfig | None = None) -> None:
            super().__init__()
            self.config = config = config or NetConfig()
            d = config.d_model
            self.card_proj = nn.Linear(config.card_size, d)
            self.zone_emb = nn.Embedding(config.zones, d)
            self.dyn_proj = nn.Linear(config.dyn_size, d)
            self.pool_proj = nn.Linear(config.pool_size, d)
            self.pool_emb = nn.Parameter(torch.zeros(config.pool_count, d))
            self.scalar_proj = nn.Linear(config.scalar_size, d)
            self.blocks = nn.ModuleList(
                _Block(d, config.heads, config.ff, config.dropout)
                for _ in range(config.layers)
            )
            self.ln = nn.LayerNorm(d)
            self.act_type_emb = nn.Embedding(config.action_types, d)
            self.act_proj = nn.Linear(config.action_size, d)
            self.act_head = nn.Sequential(
                nn.Linear(4 * d, d),
                nn.GELU(),
                nn.Linear(d, d),
                nn.GELU(),
                nn.Linear(d, 1),
            )
            self.value_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
            nn.init.normal_(self.pool_emb, std=0.02)

        def encode(self, batch: dict, card_table):
            """Final token states ``[B, 1 + pools + E, d]`` (global token first,
            then the pool tokens, then the entities) and the entity offset."""
            ent = (
                self.card_proj(card_table[batch["rows"]])
                + self.zone_emb(batch["zones"])
                + self.dyn_proj(batch["dyn"])
            )
            b, e, d = ent.shape
            pools = self.pool_proj(batch["pools"]) + self.pool_emb
            glob = self.scalar_proj(batch["scalars"])[:, None, :]
            tokens = torch.cat([glob, pools, ent], dim=1)
            head = 1 + pools.shape[1]
            pad = torch.cat(
                [
                    torch.zeros(b, head, dtype=torch.bool, device=ent.device),
                    ~batch["ent_mask"],
                ],
                dim=1,
            )
            for block in self.blocks:
                tokens = block(tokens, pad)
            return self.ln(tokens), head

        def forward(self, batch: dict, card_table):
            """``(action_logits [B, A], value_logit [B])``; padded actions get
            a large negative logit. ``card_table`` is ``[codes, CARD_SIZE]``."""
            tokens, head = self.encode(batch, card_table)
            b, _t, d = tokens.shape
            e = tokens.shape[1] - head
            state = tokens[:, 0]
            ents = torch.cat(
                [tokens[:, head:], torch.zeros(b, 1, d, device=tokens.device)], dim=1
            )
            none = e  # index of the zero row

            def gather(index):
                index = torch.where(index < 0, torch.full_like(index, none), index)
                return torch.gather(ents, 1, index[..., None].expand(-1, -1, d))

            src = gather(batch["act_src"])
            tgt = gather(batch["act_tgt"])
            act = self.act_type_emb(batch["act_type"]) + self.act_proj(
                batch["act_feats"]
            )
            a = act.shape[1]
            x = torch.cat([state[:, None, :].expand(-1, a, -1), act, src, tgt], dim=-1)
            logits = self.act_head(x).squeeze(-1)
            logits = logits.masked_fill(~batch["act_mask"], NEG_INF)
            value = self.value_head(state).squeeze(-1)
            return logits, value

    def _single_forward(model: DistillNet):
        """``model(batch, card_table)`` for one unpadded decision, faster.

        The same torch operations on tensors of the same shapes in the same
        order, so the outputs are equal bit for bit. Left out is what does
        nothing for a batch of one in eval mode: the module calls around each
        operation, dropout, and masking with an all-false mask.
        """
        config = model.config
        d, heads = config.d_model, config.heads
        dh = d // heads
        scale = math.sqrt(dh)
        shape = (d,)
        linear, gelu, layer_norm = F.linear, F.gelu, torch.layer_norm

        def of(module) -> tuple:
            return module.weight.detach(), module.bias.detach()

        card_proj, dyn_proj = of(model.card_proj), of(model.dyn_proj)
        pool_proj, scalar_proj = of(model.pool_proj), of(model.scalar_proj)
        zone_emb = model.zone_emb.weight.detach()
        pool_emb = model.pool_emb.detach()
        act_emb = model.act_type_emb.weight.detach()
        act_proj = of(model.act_proj)
        blocks = [
            (
                (*of(block.ln1), block.ln1.eps),
                of(block.qkv),
                of(block.out),
                (*of(block.ln2), block.ln2.eps),
                of(block.ff[0]),
                of(block.ff[2]),
            )
            for block in model.blocks
        ]
        last = (*of(model.ln), model.ln.eps)
        act_in, act_mid, act_out = (of(model.act_head[i]) for i in (0, 2, 4))
        value_in, value_out = (of(model.value_head[i]) for i in (0, 2))
        no_entity = torch.zeros(1, 1, d)

        def forward(batch: dict, card_table):
            ent = (
                linear(card_table[batch["rows"]], *card_proj)
                + zone_emb[batch["zones"]]
                + linear(batch["dyn"], *dyn_proj)
            )
            pools = linear(batch["pools"], *pool_proj) + pool_emb
            glob = linear(batch["scalars"], *scalar_proj)[:, None, :]
            x = torch.cat([glob, pools, ent], dim=1)
            head = 1 + pools.shape[1]
            t = x.shape[1]
            for ln1, qkv, out, ln2, wide, narrow in blocks:
                q, k, v = linear(layer_norm(x, shape, *ln1), *qkv).chunk(3, dim=-1)
                q = q.view(1, t, heads, dh).transpose(1, 2)
                k = k.view(1, t, heads, dh).transpose(1, 2)
                v = v.view(1, t, heads, dh).transpose(1, 2)
                attn = torch.softmax(q @ k.transpose(-1, -2) / scale, dim=-1)
                x = x + linear((attn @ v).transpose(1, 2).reshape(1, t, d), *out)
                x = x + linear(gelu(linear(layer_norm(x, shape, *ln2), *wide)), *narrow)
            x = layer_norm(x, shape, *last)
            state = x[:, 0]
            none = t - head  # index of the zero row
            ents = torch.cat([x[:, head:], no_entity], dim=1)[0]
            src, tgt = batch["act_src"][0], batch["act_tgt"][0]
            src = ents[torch.where(src < 0, none, src)][None]
            tgt = ents[torch.where(tgt < 0, none, tgt)][None]
            act = act_emb[batch["act_type"]] + linear(batch["act_feats"], *act_proj)
            y = torch.cat(
                [state[:, None, :].expand(-1, act.shape[1], -1), act, src, tgt],
                dim=-1,
            )
            y = linear(gelu(linear(gelu(linear(y, *act_in)), *act_mid)), *act_out)
            value = linear(gelu(linear(state, *value_in)), *value_out)
            return y.squeeze(-1), value.squeeze(-1)

        return forward

else:  # pragma: no cover - torch absent

    class DistillNet:  # type: ignore[no-redef]
        def __init__(self, *_args, **_kwargs) -> None:
            require_torch()


def group_log_probs(logits, group, act_mask, n_groups: int):
    """log P(group) for each action group: log-sum-exp of its actions' logits
    minus the log-partition over every legal action. ``[B, n_groups]``."""
    log_z = torch.logsumexp(logits, dim=-1, keepdim=True)
    member = (group[..., None] == torch.arange(n_groups, device=group.device)) & (
        act_mask[..., None]
    )
    expanded = logits[..., None].expand(-1, -1, n_groups).masked_fill(~member, NEG_INF)
    return torch.logsumexp(expanded, dim=1) - log_z


# ----------------------------------------------------------------------
# Checkpoints
# ----------------------------------------------------------------------
def save_checkpoint(model, path, table: enc.CardTable, meta: dict | None = None):
    """Write ``<stem>.pt`` (state_dict) and ``<stem>.json`` (sidecar)."""
    require_torch()
    path = Path(path)
    pt = path.with_suffix(".pt")
    pt.parent.mkdir(parents=True, exist_ok=True)
    state = {
        k: v.detach().to("cpu").contiguous() for k, v in model.state_dict().items()
    }
    torch.save(state, pt)
    sidecar = {
        "format": CHECKPOINT_FORMAT,
        "version": CHECKPOINT_VERSION,
        "weights_file": pt.name,
        "weights_sha256": file_sha256(pt),
        "config": asdict(model.config),
        "parameters": int(sum(v.numel() for v in state.values())),
        "encoder": {"version": enc.ENCODER_VERSION, "spec_sha256": enc.spec_hash()},
        "card_vocabulary": sorted(table.codes),
        "card_table_sha256": card_table_hash(table),
        "torch": torch.__version__,
        **(meta or {}),
    }
    path.with_suffix(".json").write_text(
        json.dumps(sidecar, indent=1, sort_keys=True) + "\n"
    )
    return sidecar


def load_checkpoint(path, check_cards: bool = True):
    """``(model, sidecar)`` on the CPU in eval mode; refuses a checkpoint whose
    weights hash, encoder spec or card features differ from this code."""
    require_torch()
    sidecar = read_sidecar(path, check_cards)
    model = DistillNet(NetConfig(**sidecar["config"]))
    pt = Path(path).with_suffix(".pt")
    state = torch.load(pt, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model, sidecar


# ----------------------------------------------------------------------
# Inference and the policy
# ----------------------------------------------------------------------
class NetworkEvaluator:
    """Evaluates encodings with a CPU model, one decision at a time. ``inference.py`` has
    a faster one with the same results."""

    def __init__(self, model) -> None:
        require_torch()
        self.model = model.to("cpu").eval()
        # Only for the plain model: a subclass or stand-in keeps its own call.
        self._single = _single_forward(model) if type(model) is DistillNet else None
        self.table = enc.CardTable()
        self._table_tensor = None
        self._table_rows = -1
        self.calls = 0
        self.seconds = 0.0

    def _card_tensor(self):
        if self._table_rows != len(self.table.codes):
            self._table_tensor = torch.as_tensor(self.table.matrix())
            self._table_rows = len(self.table.codes)
        return self._table_tensor

    def evaluate(self, encoding: dict) -> tuple[np.ndarray, float]:
        """``(logits [A] float32, P(win) for the deciding seat)``."""
        start = time.perf_counter()
        batch = to_tensors(collate([encoding], self.table))
        n = len(encoding["act_type"])
        padded = not n or not len(encoding["codes"])
        forward = self.model if padded or self._single is None else self._single
        with torch.inference_mode():
            logits, value = forward(batch, self._card_tensor())
        self.calls += 1
        self.seconds += time.perf_counter() - start
        return logits[0, :n].numpy().copy(), float(torch.sigmoid(value[0]))


def _forward_packed(model, batch: dict, cards):
    """``[logits..., P(win)]`` of the tensors of a :class:`PackedBatch`."""
    whole = {
        name: value if value.dtype in (torch.float32, torch.bool) else value.long()
        for name, value in batch.items()
    }
    logits, value = model(whole, cards)
    return torch.cat([logits, torch.sigmoid(value)[:, None]], dim=1)


class _Place:
    """What a pass needs on the host: its input, and room for its output."""

    def __init__(self, shape: tuple[int, int, int]) -> None:
        size = packed_parts(shape)[1]
        self.memory = torch.zeros(size, dtype=torch.uint8, pin_memory=True)
        self.batch = PackedBatch(shape, self.memory.numpy())
        self.out = torch.empty((shape[0], shape[2] + 1), pin_memory=True)
        self.done = torch.cuda.Event()


class _RecordedPass:
    """The network on one batch shape, recorded as a CUDA graph.

    Launching the network's hundred or so small kernels takes the CPU far
    longer than the GPU needs to run them. A recorded pass is one launch, and
    its inputs are one upload. While one pass runs, the next one can wait in
    another :class:`_Place`.
    """

    def __init__(self, shape: tuple[int, int, int], model, cards, pool) -> None:
        self.shape = shape
        self._places: list[_Place] = []
        parts, size = packed_parts(shape)
        self._device = torch.zeros(size, dtype=torch.uint8, device=cards.device)
        batch = {
            name: self._device[start:end]
            .view(torch.from_numpy(np.empty(0, dtype)).dtype)
            .reshape(dims)
            for name, (dtype, dims, start, end) in parts.items()
        }
        # Libraries set themselves up on first use, which is not recorded.
        _forward_packed(model, batch, cards)
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph, pool=pool):
            self._out = _forward_packed(model, batch, cards)

    def start(self, count: int, fill) -> _Place:
        """Begin a pass for the first ``count`` rows of what ``fill`` puts in a batch."""
        place = self._places.pop() if self._places else _Place(self.shape)
        place.batch.clear()
        fill(place.batch)
        self._device.copy_(place.memory, non_blocking=True)
        self._graph.replay()
        place.out[:count].copy_(self._out[:count], non_blocking=True)
        place.done.record()
        return place

    def finish(self, place: _Place, count: int) -> np.ndarray:
        """Wait for it: ``[logits..., P(win)]`` of each row."""
        place.done.synchronize()
        found = place.out[:count].numpy().copy()
        self._places.append(place)
        return found


class BatchedEvaluator:
    """Evaluates many encodings in one pass, on the GPU if there is one.

    Batches pad shorter positions and use other matrix kernels than
    :class:`NetworkEvaluator`, so logits differ in their last bits and now
    and then a different move wins. That is why nothing uses it unless asked
    (``batching.py``).
    """

    def __init__(self, model, device: str | None = None, max_batch: int = 512) -> None:
        require_torch()
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        #: Whether the CPU can do something else while a pass runs
        self.overlaps = self.device.type == "cuda"
        self.model = model.to(self.device).eval()
        self.max_batch = int(max_batch)
        self.table = enc.CardTable()
        self._cards = torch.zeros((0, enc.CARD_SIZE), device=self.device)
        self._sent = 0  # rows of the table that ``_cards`` has
        self._recorded: dict[tuple[int, int, int], _RecordedPass] = {}
        self._pool = None
        self.calls = 0
        self.evaluated = 0
        self.seconds = 0.0  # which it took to start passes and to wait for them

    def _card_tensor(self):
        """The card features on the device. Recorded passes read this very
        tensor, so it is replaced only when it is full."""
        rows = self.table.rows
        if len(rows) > len(self._cards):
            room = max(1024, 2 * len(rows))
            self._cards = torch.zeros((room, enc.CARD_SIZE), device=self.device)
            self._sent = 0
            self._recorded.clear()
        if len(rows) > self._sent:
            new = torch.as_tensor(np.stack(rows[self._sent :]).astype(np.float32))
            self._cards[self._sent : len(rows)] = new.to(self.device)
            self._sent = len(rows)
        return self._cards

    def evaluate(self, encoding: dict) -> tuple[np.ndarray, float]:
        return self.evaluate_many([encoding])[0]

    def evaluate_many(self, encodings) -> list[tuple[np.ndarray, float]]:
        """``(logits, P(win))`` of each encoding, in order."""
        return self.start_many(encodings)()

    def start_many(self, encodings) -> Callable[[], list]:
        """Begin :meth:`evaluate_many`. The function returned waits for its result."""
        passes = []
        for start in range(0, len(encodings), self.max_batch):
            chosen = encodings[start : start + self.max_batch]
            some = [enc.as_position(x) for x in chosen]
            rows = [self.table.rows_of(x) for x in some]
            passes.append(
                (some, self.start(packed_shape(some), partial(_put, some, rows)))
            )
        return lambda: [
            answer for some, end in passes for answer in answers_of(end(), some)
        ]

    def start(self, shape: tuple[int, int, int], fill) -> Callable[[], np.ndarray]:
        """Begin a pass for the positions that ``fill`` puts in a :class:`PackedBatch`.
        The function returned waits for ``[logits..., P(win)]`` of each."""
        began = time.perf_counter()
        count, e, a = shape
        cards = self._card_tensor()
        with torch.inference_mode():
            if self.overlaps:
                recorded = self._recorded_pass(shape, cards)
                place = recorded.start(count, fill)
            else:
                batch = PackedBatch(shape)
                fill(batch)
                out = _forward_packed(
                    self.model, to_tensors(batch.arrays), cards
                ).numpy()
        self.calls += 1
        self.evaluated += count
        self.seconds += time.perf_counter() - began
        if not self.overlaps:
            return lambda: out

        def finish() -> np.ndarray:
            began = time.perf_counter()
            found = recorded.finish(place, count)
            self.seconds += time.perf_counter() - began
            return found

        return finish

    def _recorded_pass(self, shape: tuple[int, int, int], cards) -> _RecordedPass:
        # Few different shapes, because recording one takes as long as dozens
        # of passes; the GPU hardly notices the padding.
        b, e, a = shape
        shape = (_room_for(b, 8), _room_for(e, 32), _room_for(a, 16))
        recorded = self._recorded.get(shape)
        if recorded is None:
            if self._pool is None:
                self._pool = torch.cuda.graph_pool_handle()
            recorded = _RecordedPass(shape, self.model, cards, self._pool)
            self._recorded[shape] = recorded
        return recorded


def _put(positions, rows, batch: PackedBatch) -> None:
    batch.put(positions, rows)


def _room_for(count: int, room: int) -> int:
    """The first of ``room``, 4 * ``room``, 16 * ``room``... that is enough."""
    while room < count:
        room *= 4
    return room
