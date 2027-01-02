"""Search-distillation data and training (issue #122, Expert Iteration Stage 1).

Three steps, each a pure function of its inputs:

1. **Generate** (:func:`play_task`): one game per task. ISMCTS (the teacher,
   ``ismcts.ISMCTSPolicy`` at the verified settings) plays itself or a ladder
   opponent. For every teacher decision with two or more legal actions the
   record keeps the legal action keys, the root visit counts and the summed
   root rewards per key, and the chosen index. The record also keeps the
   env-level action log (one index per env step) and the final outcome, and a
   ``GameRecorder`` (#118) record of the engine-level game is saved next to
   it, so every game replays.
2. **Encode** (:func:`encode_records`): each game is re-played from its seed
   and action log (no search), every recorded decision is checked against the
   recorded legal keys and encoded with :mod:`encoder`, and the outcome is
   attached. Encoding is decoupled from generation, so a new encoder version
   only needs a re-encode, not new ISMCTS games. The dataset is one ``.npz``
   with a JSON manifest; its SHA-256 versions it.
3. **Train** (:func:`train_network`): the policy head on the visit
   distributions (cross-entropy over action groups, since copies of one card
   share an ISMCTS node) and the value head on the outcomes (binary
   cross-entropy). A GPU is used when available; the checkpoint is evaluated
   on the CPU.

Seeds: the distillation data space starts at :data:`DISTILL_SPACE`
(300,000,000), above every recorded seed space (the ladder's is 200,000,000+).
Block 0 is the exploratory pilot; later blocks are protocol data.

Stage 3 (iteration) adds two options to a task, both absent by default so a
Stage 1 task and its record are unchanged:

* a **guided teacher** (``teacher["kind"] == "guided"``): the Stage 2
  network-guided search (:class:`guided.GuidedISMCTSPolicy`) with the network
  named in the teacher spec (its SHA-256 is checked on load);
* a **roll-in** (``task["rollin"]``): DAgger-style relabelling. The roll-in
  network (raw argmax) plays the teacher seats; at each of its decisions with
  two or more legal actions the teacher searches the same state and its
  choice is recorded as the label (``chosen``) while the network's move is
  played (``played``). The search never changes the live game (``verify``).
"""

from __future__ import annotations

import gzip
import json
import os
import resource
import time
import zlib
from pathlib import Path

import numpy as np

from . import encoder as enc
from . import extended as ext
from . import ismcts
from . import phase2g as g
from .evaluation import NetworkPolicy, provided
from .inference import exact_evaluator

DISTILL_SPACE = 300_000_000
BLOCK_STRIDE = 1_000_000
CONDITION_STRIDE = 100_000
KIND_STRIDE = 50_000
CONDITIONS = ("starter_mix", "random_opus1", "same_FFVII", "same_FFX", "same_FFXIII")
KINDS = ("selfplay", "vs_snapshot")
SUB_DECISIONS = "heuristic"
MAX_STEPS = 5000
DATASET_FORMAT = "crystalvision.distill-dataset"
DATASET_VERSION = 1

# The teacher: ISMCTS at the verified #94 settings, verify on, no early stop
# (early stop would truncate the visit counts used as labels).
TEACHER = {
    "iterations": ismcts.ITERATIONS,
    "exploration": ismcts.EXPLORATION,
    "max_sim_steps": ismcts.MAX_SIM_STEPS,
    "reveal": "forget",
    "verify": True,
    "early_stop": False,
    "rollout": "random",
}


# ----------------------------------------------------------------------
# Schedule
# ----------------------------------------------------------------------
def game_seed(block: int, condition: str, kind: str, k: int) -> int:
    if not 0 <= k < KIND_STRIDE:
        raise ValueError("game index outside the kind's seed range")
    return (
        DISTILL_SPACE
        + block * BLOCK_STRIDE
        + CONDITIONS.index(condition) * CONDITION_STRIDE
        + KINDS.index(kind) * KIND_STRIDE
        + k
    )


def teacher_seed(seed: int, seat: int) -> int:
    """ISMCTS search seed of a teacher seat (fresh per game and seat)."""
    return seed * 31 + 10 + seat


def opponent_seed(seed: int) -> int:
    return seed * 31 + 1


def make_task(
    block: int, condition: str, kind: str, k: int, teacher=None, rollin=None
) -> dict:
    """One generation game. Self-play: both seats are the teacher, first
    player alternates. Against the snapshot: the teacher's seat alternates
    every game and the first player every two, so seat and first player are
    balanced over every four games.

    ``rollin`` (optional, Stage 3): ``{"network": path, "network_sha256": hex}``.
    The teacher seats are then played by that network and only labelled by the
    teacher (see the module docstring)."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    seed = game_seed(block, condition, kind, k)
    if kind == "selfplay":
        first, teachers = k % 2, [0, 1]
    else:
        first, teachers = (k // 2) % 2, [k % 2]
    task = {
        "id": f"b{block}-{condition}-{kind}-{k}",
        "block": block,
        "condition": condition,
        "kind": kind,
        "k": k,
        "game_seed": seed,
        "deck_index": k,
        "first_player": first,
        "teacher_seats": teachers,
        "sub_decisions": SUB_DECISIONS,
        "teacher": dict(teacher or TEACHER),
    }
    if rollin is not None:
        task["rollin"] = dict(rollin)
    return task


def tasks_for(
    block: int, games: dict, conditions=CONDITIONS, teacher=None, rollin=None
) -> list:
    """``games`` maps kind -> games per condition."""
    tasks = []
    for condition in conditions:
        for kind in KINDS:
            for k in range(games.get(kind, 0)):
                tasks.append(make_task(block, condition, kind, k, teacher, rollin))
    return tasks


# ----------------------------------------------------------------------
# Generation
# ----------------------------------------------------------------------
def make_env(task: dict, decks, pair):
    from ..engine.memory import free_finished_games
    from ..envs.pettingzoo import GameEnv, SeededSelectors

    free_finished_games()
    seed = task["game_seed"]
    env = GameEnv(
        [decks[pair[0]], decks[pair[1]]],
        seed=seed,
        reveal_all={0: "forget", 1: "forget"},
        action_mode="base",
        selectors=SeededSelectors.from_spec(seed, task["sub_decisions"]),
        first_player=task["first_player"],
    )
    env.reset(seed=seed)
    return env


# Stage 3: the Stage 2 guided search as the teacher (``network`` and
# ``network_sha256`` are added per run).
GUIDED_TEACHER = {
    "kind": "guided",
    "iterations": 50,
    "c_puct": 1.25,
    "root": "gumbel",
    "gumbel_m": 16,
    "max_sim_steps": ismcts.MAX_SIM_STEPS,
    "reveal": "forget",
    "verify": True,
}

_EVALUATORS: dict = {}


def network_evaluator(path: str, sha256: str | None = None):
    """One CPU evaluator per checkpoint and process (one thread,
    deterministic). Refuses a checkpoint whose weights hash is not
    ``sha256`` (when given). It is exact, except in games that somebody plays
    through ``batching.play_batched``; nothing here does."""
    shared = provided(path)
    if shared is not None:
        sidecar = json.loads(Path(path).with_suffix(".json").read_text())
        _check_weights(path, sidecar, sha256)
        return shared
    if path not in _EVALUATORS:
        _EVALUATORS[path] = exact_evaluator(path)
    evaluator, sidecar = _EVALUATORS[path]
    _check_weights(path, sidecar, sha256)
    return evaluator


def _check_weights(path: str, sidecar: dict, sha256: str | None) -> None:
    if sha256 is not None and sidecar["weights_sha256"] != sha256:
        raise ValueError(f"{path}: weights sha256 is not the registered {sha256}")


def _teacher(task: dict, seat: int):
    t = task["teacher"]
    if t.get("kind", "ismcts") == "guided":
        from . import guided

        return guided.GuidedISMCTSPolicy(
            network_evaluator(t["network"], t.get("network_sha256")),
            iterations=t["iterations"],
            c_puct=t["c_puct"],
            seed=teacher_seed(task["game_seed"], seat),
            reveal_mode="forget",
            verify=t["verify"],
            root=t["root"],
            gumbel_m=t["gumbel_m"],
            max_sim_steps=t["max_sim_steps"],
        )
    return ismcts.ISMCTSPolicy(
        iterations=t["iterations"],
        exploration=t["exploration"],
        seed=teacher_seed(task["game_seed"], seat),
        reveal_mode="forget",
        max_sim_steps=t["max_sim_steps"],
        verify=t["verify"],
        early_stop=t["early_stop"],
    )


def _student(task: dict):
    """The roll-in policy of a DAgger task: the network's raw argmax."""
    r = task["rollin"]
    evaluator = network_evaluator(r["network"], r.get("network_sha256"))
    return NetworkPolicy(None, evaluator=evaluator)


def _key_reprs(env, actions) -> list[str]:
    return [repr(ismcts.action_key(env, action)) for action in actions]


def play_task(task: dict, snapshot_w=None, games_dir=None) -> dict:
    """Play one generation game; returns its JSON-able record.

    ``games_dir`` (optional) receives ``<id>.record.json.gz``, the
    ``GameRecorder`` record of the game.
    """
    from ..engine.replay import GameRecorder

    ext._setup()
    crashes_before = len(ext.CRASHES)
    decks, pair, label = ext.game_decks(
        task["condition"], task["game_seed"], task["deck_index"]
    )
    start = time.perf_counter()
    env = make_env(task, decks, pair)
    recorder = GameRecorder.attach(env.game, meta={"task": task["id"]})
    rollin = task.get("rollin")
    policies = [None, None]
    teachers = {}
    for seat in (0, 1):
        if seat in task["teacher_seats"]:
            teachers[seat] = _teacher(task, seat)
            policies[seat] = _student(task) if rollin else teachers[seat]
        elif task["kind"] == "vs_snapshot":
            policies[seat] = g.make_opponent(
                "snapshot", opponent_seed(task["game_seed"]), snapshot_w
            )
        else:
            raise ValueError(f"no policy for seat {seat}")
    log: list[int] = []
    decisions: list[dict] = []
    error = None
    try:
        while not env.game.over and len(log) < MAX_STEPS:
            actions = env.legal_actions
            if not actions:
                break
            seat = env.possible_agents.index(env.agent_selection)
            policy = policies[seat]
            record_it = seat in task["teacher_seats"] and len(actions) >= 2
            keys = _key_reprs(env, actions) if record_it else None
            if rollin and record_it:
                # DAgger: the teacher labels the state the network reached
                # (verify: the search leaves the live game unchanged), then
                # the network's own move is played.
                teacher = teachers[seat]
                label = teacher.choose_index(env, seat)
                index = policy.choose_index(env, seat)
            else:
                teacher = policy
                index = label = policy.choose_index(env, seat)
            if record_it:
                root = teacher.last_root or {}
                decision = {
                    "step": len(log),
                    "seat": seat,
                    "keys": keys,
                    "visits": [int(root.get(key, (0, 0.0))[0]) for key in keys],
                    "rewards": [float(root.get(key, (0, 0.0))[1]) for key in keys],
                    "chosen": label,
                }
                if rollin:
                    decision["played"] = index
                decisions.append(decision)
            log.append(index)
            env.step(index)
    except Exception:  # noqa: BLE001 - recorded, the game is aborted
        import traceback

        error = traceback.format_exc(-6)
    seconds = time.perf_counter() - start
    game = env.game
    winner = None if error else game.state.winner
    record = {
        **task,
        "label": label,
        "pair": list(pair),
        "aborted": error is not None,
        "crash": error,
        "engine_crashes": len(ext.CRASHES) - crashes_before,
        "winner": winner,
        "draw": error is None and winner is None,
        "truncated": error is None and not game.over,
        "steps": len(log),
        "turns": game.state.turn,
        "actions": log,
        "decisions": decisions,
        "search": {
            str(seat): dict(teachers[seat].stats) for seat in task["teacher_seats"]
        },
        "seconds": seconds,
        "maxrss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
        "pid": os.getpid(),
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
    }
    if rollin:
        record["rollin_stats"] = {
            str(seat): dict(policies[seat].stats) for seat in task["teacher_seats"]
        }
    game_record = recorder.record()
    recorder.detach()
    record["record_steps"] = len(game_record.steps)
    record["record_digest"] = (
        game_record.steps[-1]["digest"]
        if game_record.steps
        else game_record.initial_digest
    )
    if games_dir is not None:
        path = Path(games_dir) / f"{task['id']}.record.json.gz"
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, "wt", encoding="utf-8") as handle:
            handle.write(game_record.dumps())
    env.close()
    return record


def load_jsonl(path: Path) -> list[dict]:
    records = []
    if not Path(path).exists():
        return records
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # a write cut off by an interruption: replayed on resume
    return records


def append_jsonl(path: Path, record: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(record) + "\n"
    with path.open("a+") as handle:
        end = handle.seek(0, os.SEEK_END)
        if end:
            handle.seek(end - 1)
            if handle.read(1) != "\n":
                text = "\n" + text
        handle.write(text)


def verify_game_record(record: dict, games_dir) -> bool:
    """Replay the saved ``GameRecorder`` file; True when its final digest is
    the one the generation run recorded."""
    from ..engine.replay import GameRecord, Replay, state_digest

    path = Path(games_dir) / f"{record['id']}.record.json.gz"
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        game_record = GameRecord.loads(handle.read(), source=str(path))
    game = Replay(game_record).run()
    return state_digest(game) == record["record_digest"]


# ----------------------------------------------------------------------
# Encoding
# ----------------------------------------------------------------------
def outcome_for(record: dict, seat: int) -> float:
    if record["winner"] is None:
        return 0.5
    return 1.0 if record["winner"] == seat else 0.0


def replay_encode(record: dict) -> list[dict]:
    """Re-play one generation game from its action log and encode every
    recorded decision. Raises if a recorded decision's legal keys differ."""
    ext._setup()
    decks, pair, _label = ext.game_decks(
        record["condition"], record["game_seed"], record["deck_index"]
    )
    env = make_env(record, decks, pair)
    wanted = {d["step"]: d for d in record["decisions"]}
    out = []
    for step, index in enumerate(record["actions"]):
        if step in wanted:
            d = wanted[step]
            seat = env.possible_agents.index(env.agent_selection)
            actions = env.legal_actions
            if seat != d["seat"] or _key_reprs(env, actions) != d["keys"]:
                raise RuntimeError(f"{record['id']} step {step}: replay diverged")
            encoding = enc.encode_decision(env, seat, actions)
            groups: dict[str, int] = {}
            group = [groups.setdefault(key, len(groups)) for key in d["keys"]]
            out.append(
                {
                    "encoding": encoding,
                    "group": np.asarray(group, dtype=np.int16),
                    "visits": np.asarray(d["visits"], dtype=np.float32),
                    "rewards": np.asarray(d["rewards"], dtype=np.float32),
                    "outcome": outcome_for(record, seat),
                    "seat": seat,
                    "step": step,
                    "chosen": d["chosen"],
                }
            )
        env.step(index)
    if record["winner"] != env.game.state.winner or len(out) != len(wanted):
        raise RuntimeError(f"{record['id']}: replayed outcome differs")
    env.close()
    return out


def is_validation(game_id: str, fraction: float = 0.1) -> bool:
    """Deterministic game-level train/validation split (crc32 of the id)."""
    return zlib.crc32(game_id.encode()) % 1000 < int(round(fraction * 1000))


def build_dataset(records: list[dict], workers: int = 0) -> dict:
    """Encode every non-aborted record into one ragged-array dataset."""
    usable = [r for r in records if not r["aborted"] and r["decisions"]]
    usable.sort(key=lambda r: r["id"])
    if workers > 0:
        from .pool import game_pool

        with game_pool(workers) as pool:
            encoded = list(pool.map(replay_encode, usable, chunksize=4))
    else:
        encoded = [replay_encode(r) for r in usable]
    table = enc.CardTable()
    cols: dict[str, list] = {
        k: []
        for k in (
            "ent_rows",
            "ent_zones",
            "ent_dyn",
            "pools",
            "scalars",
            "act_type",
            "act_src",
            "act_tgt",
            "act_feats",
            "act_group",
            "act_visits",
            "act_reward",
            "outcome",
            "seat",
            "game",
            "step",
            "chosen",
        )
    }
    ent_offsets, act_offsets = [0], [0]
    for game_index, items in enumerate(encoded):
        for item in items:
            x = item["encoding"]
            cols["ent_rows"].append(table.rows_for(x["codes"], x["cards"]))
            cols["ent_zones"].append(x["zones"])
            cols["ent_dyn"].append(x["dyn"])
            cols["pools"].append(x["pools"][None])
            cols["scalars"].append(x["scalars"][None])
            for key in ("act_type", "act_src", "act_tgt", "act_feats"):
                cols[key].append(x[key])
            cols["act_group"].append(item["group"])
            cols["act_visits"].append(item["visits"])
            cols["act_reward"].append(item["rewards"])
            cols["outcome"].append(np.float32(item["outcome"]))
            cols["seat"].append(np.int8(item["seat"]))
            cols["game"].append(np.int32(game_index))
            cols["step"].append(np.int32(item["step"]))
            cols["chosen"].append(np.int16(item["chosen"]))
            ent_offsets.append(ent_offsets[-1] + len(x["codes"]))
            act_offsets.append(act_offsets[-1] + len(x["act_type"]))
    data = {}
    for key, parts in cols.items():
        if key in ("outcome", "seat", "game", "step", "chosen"):
            data[key] = np.asarray(parts)
        elif parts:
            data[key] = np.concatenate(parts)
        else:
            data[key] = np.zeros(0)
    if not cols["ent_dyn"]:
        data["ent_dyn"] = np.zeros((0, enc.DYN_SIZE), dtype=np.float32)
    data["ent_offsets"] = np.asarray(ent_offsets, dtype=np.int64)
    data["act_offsets"] = np.asarray(act_offsets, dtype=np.int64)
    data["codes"] = np.asarray(table.codes)
    data["card_table"] = table.matrix()
    data["games"] = np.asarray([r["id"] for r in usable])
    data["game_condition"] = np.asarray([r["condition"] for r in usable])
    data["game_kind"] = np.asarray([r["kind"] for r in usable])
    return data


def save_dataset(data: dict, path, meta: dict | None = None) -> dict:
    """Write ``<stem>.npz`` and ``<stem>.manifest.json``; returns the manifest."""
    path = Path(path).with_suffix(".npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data)
    import hashlib  # much data: OpenSSL is faster than engine/sha.py

    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {
        "format": DATASET_FORMAT,
        "version": DATASET_VERSION,
        "file": path.name,
        "sha256": digest,
        "decisions": int(len(data["outcome"])),
        "games": int(len(data["games"])),
        "encoder": {"version": enc.ENCODER_VERSION, "spec_sha256": enc.spec_hash()},
        **(meta or {}),
    }
    path.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=1, sort_keys=True) + "\n"
    )
    return manifest


def load_dataset(path) -> tuple[dict, dict]:
    path = Path(path).with_suffix(".npz")
    manifest = json.loads(path.with_suffix(".manifest.json").read_text())
    import hashlib

    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["sha256"]:
        raise ValueError(f"{path} does not match its manifest sha256")
    if manifest["encoder"]["spec_sha256"] != enc.spec_hash():
        raise ValueError(f"{path} was encoded with a different encoder spec")
    with np.load(path, allow_pickle=False) as npz:
        data = {key: npz[key] for key in npz.files}
    return data, manifest


# ----------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------
def dense(data: dict, indices: np.ndarray) -> dict:
    """Padded numpy arrays for the decisions ``indices`` (the training
    tensors), with per-group visit targets."""
    e_off, a_off = data["ent_offsets"], data["act_offsets"]
    n = len(indices)
    e_len = e_off[indices + 1] - e_off[indices]
    a_len = a_off[indices + 1] - a_off[indices]
    e_max = max(1, int(e_len.max(initial=0)))
    a_max = max(1, int(a_len.max(initial=0)))
    out = {
        "rows": np.zeros((n, e_max), dtype=np.int64),
        "zones": np.zeros((n, e_max), dtype=np.int64),
        "dyn": np.zeros((n, e_max, enc.DYN_SIZE), dtype=np.float32),
        "ent_mask": np.zeros((n, e_max), dtype=bool),
        "pools": data["pools"][indices].astype(np.float32),
        "scalars": data["scalars"][indices].astype(np.float32),
        "act_type": np.zeros((n, a_max), dtype=np.int64),
        "act_src": np.full((n, a_max), -1, dtype=np.int64),
        "act_tgt": np.full((n, a_max), -1, dtype=np.int64),
        "act_feats": np.zeros((n, a_max, enc.ACTION_SIZE), dtype=np.float32),
        "act_mask": np.zeros((n, a_max), dtype=bool),
        "group": np.zeros((n, a_max), dtype=np.int64),
        "target": np.zeros((n, a_max), dtype=np.float32),
        "visit_best": np.zeros(n, dtype=np.int64),
        "outcome": data["outcome"][indices].astype(np.float32),
        "root_value": np.zeros(n, dtype=np.float32),
        "chosen_value": np.zeros(n, dtype=np.float32),
    }
    for row, i in enumerate(indices):
        es, ee = e_off[i], e_off[i + 1]
        as_, ae = a_off[i], a_off[i + 1]
        e, a = ee - es, ae - as_
        out["rows"][row, :e] = data["ent_rows"][es:ee]
        out["zones"][row, :e] = data["ent_zones"][es:ee]
        out["dyn"][row, :e] = data["ent_dyn"][es:ee]
        out["ent_mask"][row, :e] = True
        out["act_type"][row, :a] = data["act_type"][as_:ae]
        out["act_src"][row, :a] = data["act_src"][as_:ae]
        out["act_tgt"][row, :a] = data["act_tgt"][as_:ae]
        out["act_feats"][row, :a] = data["act_feats"][as_:ae]
        out["act_mask"][row, :a] = True
        group = data["act_group"][as_:ae].astype(np.int64)
        out["group"][row, :a] = group
        visits = data["act_visits"][as_:ae]
        # Per-group visit share; each group's share sits at its group index.
        firsts = {}
        for j, gid in enumerate(group):
            firsts.setdefault(int(gid), j)
        total = float(sum(visits[j] for j in firsts.values())) or 1.0
        for gid, j in firsts.items():
            out["target"][row, gid] = visits[j] / total
        # The search's root value for the deciding seat: summed rollout
        # rewards over root visits (copies of a card share one node).
        rewards = data["act_reward"][as_:ae]
        out["root_value"][row] = sum(rewards[j] for j in firsts.values()) / total
        # The teacher's move: most visits, then higher mean reward, then the
        # lower index (ISMCTSPolicy's rule) - here the chosen index's group.
        chosen = int(data["chosen"][i])
        out["visit_best"][row] = group[chosen]
        # The search's value of its chosen move (Stage 3): mean reward of the
        # chosen key's root child, or the root value if it was never visited.
        out["chosen_value"][row] = (
            rewards[chosen] / visits[chosen]
            if visits[chosen] > 0
            else out["root_value"][row]
        )
    return out


VALUE_TARGETS = ("outcome", "root", "mix", "chosen_q")


def value_targets(batch: dict, mode: str) -> np.ndarray:
    """The value target of :func:`train_network` (see there)."""
    if mode == "outcome":
        return batch["outcome"]
    if mode == "root":
        return batch["root_value"]
    if mode == "chosen_q":
        return batch["chosen_value"]
    if mode == "mix":
        return (0.5 * (batch["outcome"] + batch["root_value"])).astype(np.float32)
    raise ValueError(f"unknown value target {mode!r}: {VALUE_TARGETS}")


def policy_target(visit_share: np.ndarray, chosen_group: np.ndarray, mode: str):
    """The per-group policy target of :func:`train_network` (see there)."""
    if mode == "visits":
        return visit_share
    if mode == "chosen":
        out = np.zeros_like(visit_share)
        out[np.arange(len(chosen_group)), chosen_group] = 1.0
        return out
    if mode.startswith("sharpen"):
        tau = float(mode[len("sharpen") :])
        if not tau > 0:
            raise ValueError(f"sharpening temperature must be > 0: {mode!r}")
        out = np.power(visit_share, 1.0 / tau, dtype=np.float64)
        total = out.sum(axis=1, keepdims=True)
        return (out / np.where(total > 0, total, 1.0)).astype(np.float32)
    raise ValueError(f"unknown policy target {mode!r}")


def train_network(
    data: dict,
    seed: int,
    config=None,
    epochs: int = 40,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    value_weight: float = 1.0,
    val_fraction: float = 0.1,
    patience: int = 6,
    select: str = "val_loss",
    target: str = "visits",
    value_target: str = "outcome",
    value_refit: bool = False,
    value_epochs: int = 60,
    device: str | None = None,
    log=print,
):
    """Behaviour cloning: returns ``(model on CPU, metrics)``.

    Validation games are chosen by :func:`is_validation` (whole games). The
    kept weights are those of the epoch with the lowest validation ``select``
    metric (``val_loss``: policy CE + value_weight * value BCE, or
    ``val_policy_ce``), and early stopping watches the same metric.

    ``target`` is the policy target per action group: ``visits`` (root visit
    shares), ``sharpen<tau>`` (visit shares to the power 1/tau, renormalised;
    e.g. ``sharpen0.25``) or ``chosen`` (one-hot on the teacher's move).

    ``value_target`` is the value head's target: ``outcome`` (the deciding
    seat's game result, draws 0.5), ``root`` (the teacher's root value: mean
    rollout reward over the root's visits), ``mix`` (their average) or
    ``chosen_q`` (the mean reward of the teacher's chosen move). The
    validation metrics report the value BCE against this target
    (``value_bce``) and against the outcome (``outcome_bce``, ``value_acc``).

    ``value_refit``: after selection, freeze everything but the value head,
    re-initialise it and train it alone on the frozen state features (up to
    ``value_epochs``, early stopping on the validation value BCE with the same
    patience). The head with the lowest validation BCE is kept, the jointly
    trained one included, so the policy is unchanged and the value head is the
    best-validating one for that trunk. Outcomes are shared by every decision
    of a game, so a jointly trained value head overfits long before the policy
    stops improving.
    """
    import torch

    from . import network as net

    net.require_torch()
    if select not in ("val_loss", "val_policy_ce"):
        raise ValueError(f"unknown selection metric {select!r}")
    policy_target(np.ones((1, 1), dtype=np.float32), np.zeros(1, np.int64), target)
    if value_target not in VALUE_TARGETS:
        raise ValueError(f"unknown value target {value_target!r}: {VALUE_TARGETS}")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    games = data["games"]
    val_game = np.asarray([is_validation(str(gid), val_fraction) for gid in games])
    is_val = val_game[data["game"]]
    train_idx = np.flatnonzero(~is_val)
    val_idx = np.flatnonzero(is_val)
    config = config or net.NetConfig()
    model = net.DistillNet(config).to(device)
    table = torch.as_tensor(data["card_table"], device=device)

    def tensors(indices):
        batch = dense(data, indices)
        batch["target"] = policy_target(batch["target"], batch["visit_best"], target)
        batch["value_target"] = value_targets(batch, value_target)
        return {k: torch.as_tensor(v, device=device) for k, v in batch.items()}

    train_t = tensors(train_idx)
    val_t = tensors(val_idx) if len(val_idx) else None
    a_max = max(
        train_t["act_mask"].shape[1], val_t["act_mask"].shape[1] if val_t else 1
    )

    def losses(batch):
        logits, value = model(batch, table)
        n_groups = batch["act_mask"].shape[1]
        logp = net.group_log_probs(logits, batch["group"], batch["act_mask"], n_groups)
        target = batch["target"][:, :n_groups]
        policy = -(target * logp.clamp(min=net.NEG_INF)).sum(-1)
        entropy = -(target * torch.log(target.clamp(min=1e-12))).sum(-1)
        value_loss = torch.nn.functional.binary_cross_entropy_with_logits(
            value, batch["value_target"], reduction="none"
        )
        outcome_loss = torch.nn.functional.binary_cross_entropy_with_logits(
            value, batch["outcome"], reduction="none"
        )
        top1 = (logp.argmax(-1) == batch["visit_best"]).float()
        value_acc = ((value > 0).float() == (batch["outcome"] > 0.5).float()).float()
        return policy, policy - entropy, value_loss, top1, value_acc, outcome_loss

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_epoch = max(1, (len(train_idx) + batch_size - 1) // batch_size)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, total_steps=epochs * steps_per_epoch
    )
    generator = torch.Generator(device="cpu").manual_seed(seed)
    best = None
    history = []
    stale = 0
    start = time.perf_counter()

    def subset(t, idx):
        return {k: v[idx] for k, v in t.items()}

    def evaluate(t):
        model.eval()
        sums = np.zeros(6)
        n = t["outcome"].shape[0]
        with torch.no_grad():
            for s in range(0, n, 1024):
                idx = torch.arange(s, min(n, s + 1024), device=device)
                parts = losses(subset(t, idx))
                sums += [float(p.sum()) for p in parts]
        model.train()
        return dict(
            zip(
                (
                    "policy_ce",
                    "policy_kl",
                    "value_bce",
                    "top1",
                    "value_acc",
                    "outcome_bce",
                ),
                sums / max(1, n),
            )
        )

    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(train_idx), generator=generator).to(device)
        total = 0.0
        for s in range(0, len(train_idx), batch_size):
            batch = subset(train_t, order[s : s + batch_size])
            policy, _kl, value_loss, *_rest = losses(batch)
            loss = policy.mean() + value_weight * value_loss.mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total += float(loss.detach()) * len(batch["outcome"])
        row = {"epoch": epoch + 1, "train_loss": total / max(1, len(train_idx))}
        if val_t is not None:
            val = evaluate(val_t)
            row.update({f"val_{k}": v for k, v in val.items()})
            row["val_loss"] = val["policy_ce"] + value_weight * val["value_bce"]
        history.append(row)
        if log:
            log(
                json.dumps(
                    {
                        k: round(v, 5) if isinstance(v, float) else v
                        for k, v in row.items()
                    }
                )
            )
        score = row.get(select, row["train_loss"])
        if best is None or score < best[0] - 1e-5:
            best = (
                score,
                epoch + 1,
                {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            )
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best[2])
    refit = None
    if value_refit and val_t is not None:
        refit = _refit_value_head(
            model,
            table,
            train_t,
            val_t,
            seed,
            value_epochs,
            batch_size,
            lr,
            weight_decay,
            patience,
            log,
        )
    model = model.to("cpu").eval()
    metrics = {
        "seed": seed,
        "device": device,
        "epochs_run": len(history),
        "best_epoch": best[1],
        "best_score": best[0],
        "history": history,
        "train_decisions": int(len(train_idx)),
        "val_decisions": int(len(val_idx)),
        "val_games": int(val_game.sum()),
        "train_games": int((~val_game).sum()),
        "seconds": time.perf_counter() - start,
        "settings": {
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "weight_decay": weight_decay,
            "value_weight": value_weight,
            "val_fraction": val_fraction,
            "patience": patience,
            "select": select,
            "target": target,
            "value_target": value_target,
            "value_refit": value_refit,
            "value_epochs": value_epochs,
            "optimizer": "AdamW + OneCycleLR, grad clip 1.0",
            "max_actions": int(a_max),
        },
        "value_refit": refit,
    }
    best_row = history[best[1] - 1]
    metrics["best"] = best_row
    return model, metrics


def _refit_value_head(
    model,
    table,
    train_t,
    val_t,
    seed,
    epochs,
    batch_size,
    lr,
    weight_decay,
    patience,
    log,
):
    """See ``value_refit`` in :func:`train_network`. Returns its record."""
    import torch

    model.eval()

    def states(t):
        n = t["outcome"].shape[0]
        out = []
        with torch.no_grad():
            for s in range(0, n, 1024):
                idx = torch.arange(s, min(n, s + 1024), device=t["outcome"].device)
                tokens, _head = model.encode({k: v[idx] for k, v in t.items()}, table)
                out.append(tokens[:, 0])
        return torch.cat(out)

    x_train, x_val = states(train_t), states(val_t)
    y_train, y_val = train_t["value_target"], val_t["value_target"]
    head = model.value_head
    bce = torch.nn.functional.binary_cross_entropy_with_logits

    def val_bce():
        with torch.no_grad():
            return float(bce(head(x_val).squeeze(-1), y_val))

    def snapshot():
        return {k: v.detach().clone() for k, v in head.state_dict().items()}

    joint = val_bce()
    best = (joint, 0, snapshot())
    torch.manual_seed(seed + 1)
    for layer in head.modules():
        if isinstance(layer, torch.nn.Linear):
            layer.reset_parameters()
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    generator = torch.Generator(device="cpu").manual_seed(seed + 1)
    history, stale = [], 0
    for epoch in range(epochs):
        order = torch.randperm(len(y_train), generator=generator).to(y_train.device)
        for s in range(0, len(y_train), batch_size):
            idx = order[s : s + batch_size]
            loss = bce(head(x_train[idx]).squeeze(-1), y_train[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        score = val_bce()
        history.append({"epoch": epoch + 1, "val_value_bce": score})
        if log:
            log(json.dumps({"value_refit_epoch": epoch + 1, "val_value_bce": score}))
        if score < best[0] - 1e-5:
            best, stale = (score, epoch + 1, snapshot()), 0
        else:
            stale += 1
            if stale >= patience:
                break
    head.load_state_dict(best[2])
    with torch.no_grad():
        logits = head(x_val).squeeze(-1)
        outcome_bce = float(bce(logits, val_t["outcome"]))
        outcome_acc = float(((logits > 0) == (val_t["outcome"] > 0.5)).float().mean())
    return {
        "joint_val_value_bce": joint,
        "best_val_value_bce": best[0],
        "best_val_outcome_bce": outcome_bce,
        "best_val_value_acc": outcome_acc,
        "best_epoch": best[1],  # 0: the jointly trained head was kept
        "history": history,
    }
