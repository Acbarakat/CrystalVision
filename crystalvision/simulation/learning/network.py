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

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import encoder as enc

try:  # optional dependency (Poetry group "torch")
    import torch
    from torch import nn
    from torch.nn import functional as F
except ImportError:  # pragma: no cover - exercised by the no-torch test
    torch = None
    nn = None
    F = None

TORCH_AVAILABLE = torch is not None
CHECKPOINT_FORMAT = "crystalvision.distill-network"
CHECKPOINT_VERSION = 1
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
def collate(encodings, table: enc.CardTable, groups=None) -> dict:
    """Pad a list of encodings into numpy arrays (one batch).

    ``table`` maps card codes to card-feature rows (it grows for unseen
    codes). ``groups`` optionally gives, per encoding, the action group ids
    used by :func:`policy_loss`.
    """
    b = len(encodings)
    e_max = max(1, max(len(x["codes"]) for x in encodings))
    a_max = max(1, max(len(x["act_type"]) for x in encodings))
    rows = np.zeros((b, e_max), dtype=np.int64)
    zones = np.zeros((b, e_max), dtype=np.int64)
    dyn = np.zeros((b, e_max, enc.DYN_SIZE), dtype=np.float32)
    ent_mask = np.zeros((b, e_max), dtype=bool)
    pools = np.zeros((b, enc.POOL_COUNT, enc.POOL_SIZE), dtype=np.float32)
    scalars = np.zeros((b, enc.SCALAR_SIZE), dtype=np.float32)
    act_type = np.zeros((b, a_max), dtype=np.int64)
    act_src = np.full((b, a_max), -1, dtype=np.int64)
    act_tgt = np.full((b, a_max), -1, dtype=np.int64)
    act_feats = np.zeros((b, a_max, enc.ACTION_SIZE), dtype=np.float32)
    act_mask = np.zeros((b, a_max), dtype=bool)
    group = np.zeros((b, a_max), dtype=np.int64)
    for i, x in enumerate(encodings):
        e = len(x["codes"])
        a = len(x["act_type"])
        rows[i, :e] = table.rows_for(x["codes"], x.get("cards"))
        zones[i, :e] = x["zones"]
        dyn[i, :e] = x["dyn"]
        ent_mask[i, :e] = True
        pools[i] = x["pools"]
        scalars[i] = x["scalars"]
        act_type[i, :a] = x["act_type"]
        act_src[i, :a] = x["act_src"]
        act_tgt[i, :a] = x["act_tgt"]
        act_feats[i, :a] = x["act_feats"]
        act_mask[i, :a] = True
        if groups is not None:
            group[i, :a] = groups[i]
    return {
        "rows": rows,
        "zones": zones,
        "dyn": dyn,
        "ent_mask": ent_mask,
        "pools": pools,
        "scalars": scalars,
        "act_type": act_type,
        "act_src": act_src,
        "act_tgt": act_tgt,
        "act_feats": act_feats,
        "act_mask": act_mask,
        "group": group,
    }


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
def card_table_hash(table: enc.CardTable) -> str:
    """SHA-256 over (code, feature bytes) of every row, sorted by code."""
    digest = hashlib.sha256()
    for code in sorted(table.codes):
        digest.update(code.encode())
        digest.update(table.rows[table.index[code]].tobytes())
    return digest.hexdigest()


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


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
        "weights_sha256": _sha256(pt),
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
    path = Path(path)
    sidecar = json.loads(path.with_suffix(".json").read_text())
    if sidecar.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path} is not a distillation-network checkpoint")
    if sidecar.get("version") != CHECKPOINT_VERSION:
        raise ValueError(
            f"{path}: unsupported checkpoint version {sidecar.get('version')}"
        )
    pt = path.with_suffix(".pt")
    if _sha256(pt) != sidecar["weights_sha256"]:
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
    model = DistillNet(NetConfig(**sidecar["config"]))
    state = torch.load(pt, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model, sidecar


# ----------------------------------------------------------------------
# Inference and the policy
# ----------------------------------------------------------------------
class NetworkEvaluator:
    """Evaluates encodings with a CPU model (one decision at a time)."""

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
        require_torch()
        self.evaluator = evaluator or NetworkEvaluator(model)
        self.seed = seed
        self.last_logits: np.ndarray | None = None
        self.last_value: float | None = None
        self.stats = {"decisions": 0, "single_action": 0, "network_calls": 0}

    @classmethod
    def from_checkpoint(cls, path, seed: int | None = None) -> NetworkPolicy:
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
