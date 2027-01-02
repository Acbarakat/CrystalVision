"""Search distillation Stage 3 (Expert Iteration + DAgger) runner: issue #122.

    PYTHONPATH=. SDL_VIDEODRIVER=dummy PYTHONHASHSEED=0 \\
        python -m crystalvision.simulation.learning.phase_distill3 \\
        --out /tmp/opencode/distill-runs/stage3 --iteration 1 \\
        --net0-dir /tmp/opencode/distill-runs/protocol/networks

The protocol is pre-registered in ``docs/phase-distill3-protocol.md``. It
iterates the Stage 1 recipe with the Stage 2 search as the expert:

* **Expert.** ``guided.GuidedISMCTSPolicy`` at 50 iterations (Gumbel root,
  ``verify``) guided by the previous iteration's first network: the committed
  Stage 1 network (seed 25) for iteration 1.
* **Data** (:mod:`distill`, heuristic sub-decisions for both seats). Two fresh
  blocks per iteration: an **ExIt** block where the expert plays and labels its
  own moves (self-play and against the snapshot), and a **DAgger** block where
  the previous network (raw argmax) plays and the expert labels every state it
  reaches. Iteration 2 trains on the aggregate of every Stage 3 block.
* **Training.** From scratch on the iteration's data, fresh seeds (28-30, then
  31-33), with the registered Stage 1 settings and the value target fixed by
  the pilot.
* **Evaluation.** A fresh held-out block (:data:`STAGE3_SPACE`): every network
  of this and the previous iteration against the committed snapshot on the same
  games, plus the snapshot mirror; the expert and the new expert (guided search
  with the new network) on a subset of them.

Stages (``--stages``, default all, in this order; each one resumes):
``data``, ``encode``, ``train``, ``eval``, ``search``, ``replay``, ``analyze``.
``--pilot`` runs the registered dev-block pilot instead (data on blocks
:data:`PILOT_BLOCKS`, encoding, and the value-target comparison), which never
touches a held-out game.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import sys
import time
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np

from ..engine.sha import sha256
from . import distill as d
from . import phase2g as g
from . import phase_distill as pd
from .harness import sub_decisions_record
from .pool import game_pool

TRACK = "search_distillation_stage3"
STAGES = ("data", "encode", "train", "eval", "search", "replay", "analyze")
CONDITIONS = d.CONDITIONS
MIRRORS = pd.MIRRORS
SUB_DECISIONS = d.SUB_DECISIONS

# Fresh held-out games: game seed STAGE3_SPACE + opp * 1,000,003 + g. Above the
# distillation data space (300,000,000 + block * 1,000,000, blocks < 100) and
# every other recorded space; a test asserts it.
STAGE3_SPACE = 400_000_000

# The Stage 1 networks (docs/phase-distill-results.md), checked on install.
NET0 = {
    25: "2c1ec5d241b73aaed1fb4084d7b7c2d956381cd4cc759b39f65db07e954ad2d7",
    26: "7f2b5312f63ae4eadc14818c22eb022327f825dfdc8a29b5faf3d5260c8bfc80",
    27: "d18c62433b823b75aa9736c4056e68da944712cd17a0e7d86fedb443a7a908d1",
}
COMMITTED_NET0 = Path(__file__).parent / "weights" / "distill_net_seed25.pt"

# Iteration i: its two fresh data blocks, the blocks it trains on, its seeds
# and the networks it is compared with (the previous iteration's, paired by
# index). The expert (labeler and DAgger roll-in) is ``previous[0]``.
ITERATIONS = {
    1: {
        "exit_block": 10,
        "dagger_block": 11,
        "train_blocks": (10, 11),
        "seeds": (28, 29, 30),
        "previous": (25, 26, 27),
    },
    2: {
        "exit_block": 12,
        "dagger_block": 13,
        "train_blocks": (10, 11, 12, 13),
        "seeds": (31, 32, 33),
        "previous": (28, 29, 30),
    },
}
PILOT_BLOCKS = (20, 21)  # dev: ExIt, DAgger
PILOT_SEED = 0
PILOT_VALUE_TARGETS = ("root", "chosen_q")
PILOT_TIE = 0.002  # |BCE difference| below this keeps the Stage 1 target

# Fixed by docs/phase-distill3-protocol.md (games per condition and block).
PROTOCOL = {
    "sub_decisions": SUB_DECISIONS,
    "reveal": "forget",
    "expert": {k: v for k, v in d.GUIDED_TEACHER.items()},
    "selfplay_games": 96,
    "snapshot_games": 96,
    "pilot_games": 16,
    "opponent_seeds": 5,
    "games_per_order": 50,
    "search_games_per_order": 10,
    "eval_chunk": 25,
}
# Chosen by the registered pilot rule (docs/phase-distill3-protocol.md §10):
# validation outcome BCE 0.4445 against 0.4537 for the Stage 1 "root".
VALUE_TARGET: str | None = "chosen_q"
SEARCH_SEED = 28  # search RNG of both guided arms: they differ only in network
MIRROR_SEED = 28


def training_settings() -> dict:
    if VALUE_TARGET is None:
        raise RuntimeError("the Stage 3 value target is fixed by the pilot first")
    return {**pd.TRAINING, "value_target": VALUE_TARGET}


# ----------------------------------------------------------------------
# Networks
# ----------------------------------------------------------------------
def network_path(out: Path, seed: int) -> Path:
    return pd.network_path(out, seed)


def _sha256(path: Path) -> str:
    return sha256(Path(path).read_bytes()).hexdigest()


def install_net0(out: Path, net0_dir: Path | None) -> None:
    """Copy the Stage 1 networks into ``<out>/networks`` (seed 25 also from
    the committed checkpoint) and check every weights hash."""
    for seed, sha in NET0.items():
        dest = network_path(out, seed)
        if not dest.exists():
            sources = []
            if net0_dir is not None:
                sources.append(Path(net0_dir) / f"net-seed{seed}.pt")
            if seed == 25:
                sources.append(COMMITTED_NET0)
            source = next((s for s in sources if s.exists()), None)
            if source is None:
                raise FileNotFoundError(f"Stage 1 network seed {seed} not found")
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, dest)
            shutil.copyfile(source.with_suffix(".json"), dest.with_suffix(".json"))
        sidecar = json.loads(dest.with_suffix(".json").read_text())
        if _sha256(dest) != sha or sidecar["weights_sha256"] != sha:
            raise ValueError(f"{dest} is not the registered Stage 1 network {seed}")


def network_spec(out: Path, seed: int) -> dict:
    """``{"network", "network_sha256"}`` of a network seed in this run."""
    path = network_path(out, seed)
    sidecar = json.loads(path.with_suffix(".json").read_text())
    sha = sidecar["weights_sha256"]
    if seed in NET0 and sha != NET0[seed]:
        raise ValueError(f"{path} is not the registered Stage 1 network {seed}")
    return {"network": str(path), "network_sha256": sha}


# ----------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------
def block_plan(block: int) -> dict:
    """``{"expert_seed", "dagger"}`` of a Stage 3 or pilot data block."""
    for spec in ITERATIONS.values():
        if block == spec["exit_block"]:
            return {"expert_seed": spec["previous"][0], "dagger": False}
        if block == spec["dagger_block"]:
            return {"expert_seed": spec["previous"][0], "dagger": True}
    if block in PILOT_BLOCKS:
        return {"expert_seed": 25, "dagger": block == PILOT_BLOCKS[1]}
    raise ValueError(f"block {block} is not a Stage 3 data block")


def block_tasks(args, block: int) -> list[dict]:
    plan = block_plan(block)
    expert = network_spec(args.out, plan["expert_seed"])
    teacher = {**d.GUIDED_TEACHER, **expert}
    games = (
        {"selfplay": args.pilot_games, "vs_snapshot": args.pilot_games}
        if block in PILOT_BLOCKS
        else {"selfplay": args.selfplay_games, "vs_snapshot": args.snapshot_games}
    )
    return d.tasks_for(
        block,
        games,
        conditions=args.conditions,
        teacher=teacher,
        rollin=expert if plan["dagger"] else None,
    )


def new_blocks(args) -> tuple[int, ...]:
    if args.pilot:
        return PILOT_BLOCKS
    spec = ITERATIONS[args.iteration]
    return (spec["exit_block"], spec["dagger_block"])


def train_blocks(args) -> tuple[int, ...]:
    return PILOT_BLOCKS if args.pilot else ITERATIONS[args.iteration]["train_blocks"]


def run_data(args, snapshot_w) -> None:
    tasks = [t for block in new_blocks(args) for t in block_tasks(args, block)]
    # Self-play games cost about twice as much: start them first.
    tasks.sort(key=lambda t: (t["kind"] != "selfplay", t["block"], t["id"]))
    pd._run_tasks(
        tasks,
        pd._play_data_task,
        lambda t: pd.data_path(args.out, t["block"]),
        args.workers,
        snapshot_w,
        "data",
        {"records_dir": str(args.out / "data" / "records")},
    )


def load_records(args, blocks) -> list[dict]:
    """The recorded games of ``blocks``; raises if one is missing."""
    records = []
    for block in blocks:
        wanted = {t["id"] for t in block_tasks(args, block)}
        got = [
            r for r in d.load_jsonl(pd.data_path(args.out, block)) if r["id"] in wanted
        ]
        if len({r["id"] for r in got}) != len(wanted):
            raise RuntimeError(
                f"block {block}: {len(got)} of {len(wanted)} data games recorded"
            )
        records.extend(got)
    return records


# ----------------------------------------------------------------------
# Encode and train
# ----------------------------------------------------------------------
def dataset_path(args) -> Path:
    name = "pilot" if args.pilot else f"iter{args.iteration}"
    return args.out / "dataset" / f"{name}.npz"


def run_encode(args) -> dict:
    path = dataset_path(args)
    if path.with_suffix(".manifest.json").exists():
        manifest = json.loads(path.with_suffix(".manifest.json").read_text())
        print(f"encode: {path} exists ({manifest['decisions']} decisions)", flush=True)
        return manifest
    blocks = train_blocks(args)
    records = load_records(args, blocks)
    games_dir = str(args.out / "data" / "records")
    start = time.perf_counter()
    usable = [r for r in records if not r["aborted"]]
    with game_pool(args.workers) as pool:
        futures = [pool.submit(pd._verify_record, (r, games_dir)) for r in usable]
        checks = dict(f.result() for f in futures)
    failed = {k: v for k, v in checks.items() if v is not True}
    data = d.build_dataset(records, workers=args.workers)
    sources = {}
    for block in blocks:
        raw = pd.data_path(args.out, block).read_bytes()
        sources[f"b{block}"] = {
            "file": pd.data_path(args.out, block).name,
            "sha256": sha256(raw).hexdigest(),
            "games": sum(1 for r in records if r["block"] == block),
            "dagger": block_plan(block)["dagger"],
            "expert_seed": block_plan(block)["expert_seed"],
        }
    block_of = {r["id"]: r["block"] for r in records}
    manifest = d.save_dataset(
        data,
        path,
        meta={
            "track": TRACK,
            "sources": sources,
            "games_recorded": len(records),
            "games_aborted": sum(r["aborted"] for r in records),
            "record_replays_checked": len(checks),
            "record_replays_failed": failed,
            "by_kind": dict(Counter(str(k) for k in data["game_kind"])),
            "decisions_by_block": dict(
                Counter(f"b{block_of[str(data['games'][gi])]}" for gi in data["game"])
            ),
            "sub_decisions": SUB_DECISIONS,
            "seconds": time.perf_counter() - start,
            "commit": args.commit,
        },
    )
    print(
        f"encode: {manifest['decisions']} decisions from {manifest['games']} games, "
        f"{len(failed)} record replay failures, sha256 {manifest['sha256'][:12]}",
        flush=True,
    )
    return manifest


def _train_one(args, data, manifest, seed, path, training, extra) -> dict:
    import torch

    from . import encoder as enc
    from . import network as net

    model, metrics = d.train_network(data, seed, net.NetConfig(), **training)
    table = enc.CardTable()
    for code in data["codes"]:
        table.add_code(str(code))
    return net.save_checkpoint(
        model,
        path,
        table,
        meta={
            "track": TRACK,
            "seed": seed,
            **extra,
            "dataset": {
                k: manifest[k] for k in ("file", "sha256", "decisions", "games")
            },
            "training": metrics,
            "sub_decisions": SUB_DECISIONS,
            "commit": args.commit,
            "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
            "device_name": (
                torch.cuda.get_device_name(0)
                if metrics["device"] == "cuda"
                else platform.processor()
            ),
        },
    )


def run_train(args) -> None:
    training = training_settings()
    data, manifest = d.load_dataset(dataset_path(args))
    for seed in ITERATIONS[args.iteration]["seeds"]:
        path = network_path(args.out, seed)
        if path.with_suffix(".json").exists():
            print(f"train: {path.name} exists", flush=True)
            continue
        sidecar = _train_one(
            args, data, manifest, seed, path, training, {"iteration": args.iteration}
        )
        best = sidecar["training"]["best"]
        print(
            f"train: seed {seed} best epoch {sidecar['training']['best_epoch']} "
            f"val policy CE {best.get('val_policy_ce', float('nan')):.4f} "
            f"top1 {best.get('val_top1', float('nan')):.3f} "
            f"({sidecar['training']['seconds']:.0f}s)",
            flush=True,
        )


# ----------------------------------------------------------------------
# Held-out games
# ----------------------------------------------------------------------
def eval_seeds(args) -> tuple[int, ...]:
    spec = ITERATIONS[args.iteration]
    return (*spec["previous"], *spec["seeds"])


def eval_tasks(args) -> list[dict]:
    """Every network of this and the previous iteration, and the snapshot
    mirror, on every fresh held-out game against the snapshot."""
    tasks = []
    policies = [("network", seed) for seed in eval_seeds(args)]
    policies.append(("snapshot_mirror", MIRROR_SEED))
    for policy, seed in policies:
        for condition in args.conditions:
            games = pd.holdout_games(
                condition,
                "snapshot",
                args.opponent_seeds,
                args.games_per_order,
                space=STAGE3_SPACE,
            )
            for c, chunk in enumerate(pd._chunks(games, PROTOCOL["eval_chunk"])):
                task = {
                    "id": f"{policy}-seed{seed}-{condition}-snapshot-{c}",
                    "policy": policy,
                    "seed": seed,
                    "condition": condition,
                    "opponent": "snapshot",
                    "games": chunk,
                    "sub_decisions": SUB_DECISIONS,
                }
                if policy == "network":
                    task.update(network_spec(args.out, seed))
                tasks.append(task)
    return tasks


def run_eval(args, snapshot_w) -> None:
    pd._run_tasks(
        eval_tasks(args),
        pd.run_eval_task,
        lambda t: pd.eval_path(args.out, t["policy"]),
        args.workers,
        snapshot_w,
        "eval",
    )


def search_arms(args) -> tuple[int, int]:
    """Network seeds of the guided arms: the expert, and the new expert."""
    spec = ITERATIONS[args.iteration]
    return spec["previous"][0], spec["seeds"][0]


def search_tasks(args) -> list[dict]:
    tasks = []
    for seed in search_arms(args):
        policy = f"guided-net{seed}"
        spec = network_spec(args.out, seed)
        for condition in args.conditions:
            games = pd.holdout_games(
                condition,
                "snapshot",
                args.opponent_seeds,
                args.search_games_per_order,
                space=STAGE3_SPACE,
            )
            for game in games:
                key = f"{game['opp']}-{game['order']}-{game['g']}"
                tasks.append(
                    {
                        "id": f"{policy}-{condition}-{key}",
                        "policy": policy,
                        "kind": "guided",
                        "seed": SEARCH_SEED,
                        "network_seed": seed,
                        "condition": condition,
                        "opponent": "snapshot",
                        "games": [game],
                        "sub_decisions": SUB_DECISIONS,
                        "iterations": d.GUIDED_TEACHER["iterations"],
                        "root": d.GUIDED_TEACHER["root"],
                        **spec,
                    }
                )
    return tasks


def search_path(out: Path, policy: str) -> Path:
    return out / "search" / f"{policy}.jsonl"


def run_search(args, snapshot_w) -> None:
    pd._run_tasks(
        search_tasks(args),
        pd.run_eval_task,
        lambda t: search_path(args.out, t["policy"]),
        args.workers,
        snapshot_w,
        "search",
    )


# ----------------------------------------------------------------------
# Replay
# ----------------------------------------------------------------------
def _strip(task: dict) -> dict:
    return {k: v for k, v in task.items() if k != "games"}


def replay_picks(args) -> tuple[list, list]:
    """``(game picks, data records)``: the first game of every evaluation and
    search job of this iteration, and the first game of every (new block,
    kind)."""
    picks = []
    by_id = {t["id"]: t for t in (*eval_tasks(args), *search_tasks(args))}
    seeds = set(eval_seeds(args))
    for policy in ("network", "snapshot_mirror"):
        for rec in d.load_jsonl(pd.eval_path(args.out, policy)):
            if rec["id"].endswith("-snapshot-0") and (
                policy != "network" or rec["seed"] in seeds
            ):
                picks.append(("eval", _strip(by_id[rec["id"]]), rec["games"][0]))
    for seed in search_arms(args):
        firsts: dict = {}
        for rec in d.load_jsonl(search_path(args.out, f"guided-net{seed}")):
            current = firsts.get(rec["condition"])
            if current is None or rec["id"] < current["id"]:
                firsts[rec["condition"]] = rec
        for condition in sorted(firsts):
            rec = firsts[condition]
            picks.append(("search", _strip(by_id[rec["id"]]), rec["games"][0]))
    data = []
    for block in new_blocks(args):
        records = d.load_jsonl(pd.data_path(args.out, block))
        for kind in d.KINDS:
            mine = [r for r in records if r["kind"] == kind]
            mine.sort(key=lambda r: (CONDITIONS.index(r["condition"]), r["k"]))
            data.extend(mine[:1])
    return picks, data


def run_replay(args, snapshot_w) -> dict:
    from . import network as net

    picks, data_picks = ([], []) if args.pilot else replay_picks(args)
    if args.pilot:
        for block in new_blocks(args):
            records = d.load_jsonl(pd.data_path(args.out, block))
            for kind in d.KINDS:
                data_picks.extend(
                    sorted(
                        (r for r in records if r["kind"] == kind),
                        key=lambda r: (CONDITIONS.index(r["condition"]), r["k"]),
                    )[:1]
                )
    eval_checks, search_checks = [], []
    with game_pool(args.workers, pd._init_worker, (snapshot_w, None)) as pool:
        futures = [
            (kind, pool.submit(pd._replay_eval_game, (task, record)))
            for kind, task, record in picks
        ]
        data_futures = [pool.submit(pd._replay_data, r) for r in data_picks]
        for kind, future in futures:
            (eval_checks if kind == "eval" else search_checks).append(future.result())
        data_checks = [f.result() for f in data_futures]
    checkpoints = []
    if not args.pilot:
        for seed in eval_seeds(args):
            try:
                net.load_checkpoint(network_path(args.out, seed))
                checkpoints.append({"seed": seed, "match": True})
            except (ValueError, FileNotFoundError) as error:
                checkpoints.append({"seed": seed, "match": False, "error": str(error)})
    groups = ("data_games",) if args.pilot else REPLAY_GROUPS
    seed_value = os.environ.get("PYTHONHASHSEED")
    out = {
        "pythonhashseed": seed_value,
        "eval_games": eval_checks,
        "search_games": search_checks,
        "data_games": data_checks,
        "checkpoints": checkpoints,
    }
    for group in groups:
        out[f"{group}_all_match"] = bool(out[group]) and all(
            c["match"] for c in out[group]
        )
    out["all_match"] = all(out[f"{group}_all_match"] for group in groups)
    path = args.out / f"replay-{run_name(args)}-pythonhashseed{seed_value}.json"
    path.write_text(json.dumps(out, indent=1))
    print(
        f"replay PYTHONHASHSEED={seed_value}: "
        + ", ".join(f"{group} {out[f'{group}_all_match']}" for group in groups),
        flush=True,
    )
    return out


REPLAY_GROUPS = ("eval_games", "search_games", "data_games", "checkpoints")


def run_name(args) -> str:
    return "pilot" if args.pilot else f"iter{args.iteration}"


def replay_evidence(out: Path, name: str) -> dict:
    replays = [
        json.loads(f.read_text()) for f in sorted(out.glob(f"replay-{name}-*.json"))
    ]
    seeds = sorted({str(r["pythonhashseed"]) for r in replays})
    all_match = bool(replays) and all(r["all_match"] for r in replays)
    return {
        "pythonhashseeds": seeds,
        "files": len(replays),
        "all_match": all_match,
        "checked": {
            group: sum(len(r[group]) for r in replays) for group in REPLAY_GROUPS
        },
        "pass": all_match and len(seeds) >= 2,
    }


# ----------------------------------------------------------------------
# Analysis
# ----------------------------------------------------------------------
def dagger_agreement(records) -> dict:
    """How often the roll-in network's move is the expert's label (same key)."""
    same = total = 0
    for record in records:
        for decision in record["decisions"]:
            if "played" not in decision:
                continue
            keys = decision["keys"]
            total += 1
            same += keys[decision["played"]] == keys[decision["chosen"]]
    return {"decisions": total, "agree": same, "rate": same / total if total else None}


def data_summary(records) -> dict:
    """Costs and safety counts of generation records."""
    search = Counter()
    for r in records:
        for stats in r["search"].values():
            search.update(
                {k: v for k, v in stats.items() if isinstance(v, (int, float))}
            )
    by_kind = {}
    for r in records:
        key = ("dagger_" if "rollin" in r else "exit_") + r["kind"]
        cell = by_kind.setdefault(key, Counter())
        cell.update(
            {"games": 1, "decisions": len(r["decisions"]), "seconds": r["seconds"]}
        )
    return {
        "games": len(records),
        "aborted": sum(r["aborted"] for r in records),
        "engine_crashes": sum(r.get("engine_crashes", 0) for r in records),
        "draws": sum(r["draw"] for r in records),
        "truncated": sum(r["truncated"] for r in records),
        "decisions": sum(len(r["decisions"]) for r in records),
        "searches": search["searches"],
        "verified_searches": search["verified_searches"],
        "contamination": search["contamination"],
        "known_opponent_cards_kept": search["known_opponent_cards_kept"],
        "network_calls": search["network_calls"],
        "seconds_per_search": search["search_seconds"] / max(1, search["searches"]),
        "by_kind": {
            k: {
                "games": v["games"],
                "decisions_per_game": v["decisions"] / max(1, v["games"]),
                "seconds_per_game": v["seconds"] / max(1, v["games"]),
            }
            for k, v in sorted(by_kind.items())
        },
        "dagger_agreement": dagger_agreement(records),
    }


def _games(cells, seed=None, condition=None) -> list[dict]:
    return [
        r
        for (s, c, o), games in cells.items()
        if o == "snapshot"
        and (seed is None or s == seed)
        and (condition is None or c == condition)
        for r in games
    ]


def expert_gate(paired: dict, min_conditions: int = 3) -> dict:
    ahead = sum(1 for v in paired["per_condition"].values() if v["mean_diff"] > 0)
    out = {
        "ci95_low_gt_0": paired["games"] > 0 and paired["paired_ci95"][0] > 0,
        "conditions_positive": ahead,
        "min_conditions": min_conditions,
    }
    out["pass"] = out["ci95_low_gt_0"] and ahead >= min_conditions
    return out


def analyze(args) -> dict:
    spec = ITERATIONS[args.iteration]
    networks = pd.load_eval(args.out, "network")
    mirror = pd.load_eval(args.out, "snapshot_mirror")

    def pairs_for(conditions):
        pairs = []
        for condition in conditions:
            for new, old in zip(spec["seeds"], spec["previous"]):
                pairs.append(
                    {
                        "condition": condition,
                        "seed": f"{new}-{old}",
                        "a": pd.summarize(_games(networks, new, condition)),
                        "b": pd.summarize(_games(networks, old, condition)),
                    }
                )
        return pairs

    primary = g.paired_analysis(pairs_for(args.conditions))
    mirror_only = g.paired_analysis(
        pairs_for([c for c in args.conditions if c in MIRRORS])
    )
    game_level = {
        f"{new}-{old}": pd.game_paired(_games(networks, new), _games(networks, old))
        for new, old in zip(spec["seeds"], spec["previous"])
    }
    absolute = {
        "new": pd.summarize([r for s in spec["seeds"] for r in _games(networks, s)]),
        "previous": pd.summarize(
            [r for s in spec["previous"] for r in _games(networks, s)]
        ),
        "per_seed": {
            str(s): pd.summarize(_games(networks, s))
            for s in (*spec["previous"], *spec["seeds"])
        },
        "per_condition": {
            c: {
                "new": pd.summarize(
                    [r for s in spec["seeds"] for r in _games(networks, s, c)]
                ),
                "previous": pd.summarize(
                    [r for s in spec["previous"] for r in _games(networks, s, c)]
                ),
            }
            for c in args.conditions
        },
    }
    control = pd.summarize(_games(mirror))

    expert_seed, new_expert_seed = search_arms(args)
    arms = {}
    for seed in (expert_seed, new_expert_seed):
        cells = pd.load_eval(args.out, f"guided-net{seed}", folder="search")
        arms[seed] = [r for v in cells.values() for r in v]
    expert = pd.game_paired(arms[new_expert_seed], arms[expert_seed])
    expert["seconds_per_search"] = {
        str(s): pd.summarize(arms[s])["stats"].get("seconds_per_search") for s in arms
    }
    student_vs_expert = {
        str(s): pd.game_paired(_games(networks, s), arms[expert_seed])
        for s in spec["seeds"]
    }

    # Safety.
    data = data_summary(load_records(args, new_blocks(args)))
    manifest_path = dataset_path(args).with_suffix(".manifest.json")
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    eval_games = [r for cells in (networks, mirror) for v in cells.values() for r in v]
    eval_games = [
        r
        for r in eval_games
        if r["game_seed"] >= STAGE3_SPACE  # this protocol's games only
    ]
    per_network = len(args.conditions) * 2 * args.opponent_seeds * args.games_per_order
    expected_eval = per_network * (len(eval_seeds(args)) + 1)
    counted_eval = sum(len(_games(networks, s)) for s in eval_seeds(args)) + len(
        _games(mirror)
    )
    search_games = [r for v in arms.values() for r in v]
    search_stats = Counter()
    for r in search_games:
        search_stats.update(r.get("stats") or {})
    expected_search = (
        2 * len(args.conditions) * 2 * args.opponent_seeds * args.search_games_per_order
    )
    safety = {
        "data": data,
        "record_replays_failed": (
            len(manifest.get("record_replays_failed", {})) if manifest else None
        ),
        "eval_games": counted_eval,
        "expected_eval_games": expected_eval,
        "eval_aborted": sum(r["aborted"] for r in eval_games),
        "eval_draws": sum(r["draw"] for r in eval_games),
        "eval_truncated": sum(r["truncated"] for r in eval_games),
        "search_games": len(search_games),
        "expected_search_games": expected_search,
        "search_aborted": sum(r["aborted"] for r in search_games),
        "search_draws": sum(r["draw"] for r in search_games),
        "search_truncated": sum(r["truncated"] for r in search_games),
        "search_searches": search_stats["searches"],
        "search_verified": search_stats["verified_searches"],
        "search_contamination": search_stats["contamination"],
    }
    safety_ok = (
        data["aborted"] == 0
        and data["verified_searches"] == data["searches"] > 0
        and data["contamination"] == 0
        and data["known_opponent_cards_kept"] == 0
        and safety["record_replays_failed"] == 0
        and counted_eval == expected_eval
        and safety["eval_aborted"] == 0
        and safety["eval_draws"] == 0
        and safety["eval_truncated"] == 0
        and len(search_games) == expected_search
        and safety["search_aborted"] == 0
        and safety["search_verified"] == safety["search_searches"]
        and safety["search_contamination"] == 0
    )
    safety["pass"] = bool(safety_ok)
    evidence = replay_evidence(args.out, run_name(args))
    verdict = pd.gate(primary, safety_ok, evidence["pass"])
    sidecars = {}
    for seed in eval_seeds(args):
        path = network_path(args.out, seed).with_suffix(".json")
        if path.exists():
            side = json.loads(path.read_text())
            training = side.get("training") or {}
            sidecars[str(seed)] = {
                "weights_sha256": side["weights_sha256"],
                "iteration": side.get("iteration"),
                "dataset_sha256": (side.get("dataset") or {}).get("sha256"),
                "best_epoch": training.get("best_epoch"),
                "best": training.get("best"),
                "value_refit": {
                    k: (training.get("value_refit") or {}).get(k)
                    for k in (
                        "best_val_outcome_bce",
                        "best_val_value_acc",
                        "best_epoch",
                    )
                },
                "settings": training.get("settings"),
                "seconds": training.get("seconds"),
            }
    analysis = {
        "track": TRACK,
        "iteration": args.iteration,
        "sub_decisions": sub_decisions_record(SUB_DECISIONS),
        "seeds": list(spec["seeds"]),
        "previous": list(spec["previous"]),
        "primary": primary,
        "gate": verdict,
        "secondary": {
            "expert_improvement": {**expert, "gate": expert_gate(expert)},
            "mirror_only": mirror_only,
            "absolute_vs_snapshot": absolute,
            "game_level_pairs": game_level,
            "student_vs_expert": student_vs_expert,
            "snapshot_mirror_control": control,
        },
        "safety": safety,
        "replay": evidence,
        "dataset": {
            k: manifest.get(k)
            for k in ("sha256", "decisions", "games", "by_kind", "sources")
        }
        | {"decisions_by_block": manifest.get("decisions_by_block")},
        "networks": sidecars,
        "value_target": VALUE_TARGET,
        "commit": args.commit,
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
    }
    (args.out / f"analysis-{run_name(args)}.json").write_text(
        json.dumps(analysis, indent=1)
    )
    return analysis


def iteration_allowed(out: Path, iteration: int) -> bool:
    """The stop rule: iteration 2 runs only if iteration 1's primary passed."""
    if iteration == 1:
        return True
    path = out / f"analysis-iter{iteration - 1}.json"
    return path.exists() and bool(json.loads(path.read_text())["gate"]["pass"])


def ladder_gain(table: dict, a: str, b: str) -> dict:
    """``a``'s head-to-head score against ``b`` in a ladder table; the
    registered ladder gain is a Wilson CI95 low above 0.5."""
    for entry in table["matrix"]:
        if (entry["a"], entry["b"]) == (a, b):
            rate, ci, games = entry["win_rate"], list(entry["ci95"]), entry["games"]
            break
        if (entry["a"], entry["b"]) == (b, a):
            rate = 1 - entry["win_rate"]
            ci = [1 - entry["ci95"][1], 1 - entry["ci95"][0]]
            games = entry["games"]
            break
    else:
        raise KeyError(f"no {a} v {b} pairing in the table")
    return {
        "a": a,
        "b": b,
        "games": games,
        "score": rate,
        "ci95": ci,
        "block": table.get("block"),
        "pass": ci[0] > 0.5,
    }


# ----------------------------------------------------------------------
# Pilot (dev blocks only)
# ----------------------------------------------------------------------
def _bce(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return float(np.mean(-(y * np.log(p) + (1 - y) * np.log(1 - p))))


def run_pilot(args) -> dict:
    """The registered pilot: timing, the DAgger path, and the value target
    (the lower validation outcome BCE of the refit value head, each target
    trained once with the pilot seed; within :data:`PILOT_TIE` the Stage 1
    target ``root`` is kept)."""
    path = args.out / "pilot.json"
    data, manifest = d.load_dataset(dataset_path(args))
    labels = d.dense(data, np.arange(len(data["outcome"])))
    trained = {}
    for target in PILOT_VALUE_TARGETS:
        net_path = args.out / "pilot" / f"net-{target}.pt"
        if not net_path.with_suffix(".json").exists():
            _train_one(
                args,
                data,
                manifest,
                PILOT_SEED,
                net_path,
                {**pd.TRAINING, "value_target": target},
                {"pilot": True},
            )
        side = json.loads(net_path.with_suffix(".json").read_text())
        refit = side["training"]["value_refit"] or {}
        trained[target] = {
            "val_outcome_bce": refit.get("best_val_outcome_bce"),
            "val_value_acc": refit.get("best_val_value_acc"),
            "val_policy_ce": side["training"]["best"].get("val_policy_ce"),
            "val_top1": side["training"]["best"].get("val_top1"),
            "label_outcome_bce": _bce(
                d.value_targets(labels, target), labels["outcome"]
            ),
            "label_mean": float(np.mean(d.value_targets(labels, target))),
        }
    root, chosen = (trained[t]["val_outcome_bce"] for t in PILOT_VALUE_TARGETS)
    # No validation games (a tiny run): no evidence, the Stage 1 target stays.
    better = root is not None and chosen is not None and chosen < root - PILOT_TIE
    choice = "chosen_q" if better else "root"
    records = load_records(args, PILOT_BLOCKS)
    out = {
        "track": TRACK,
        "pilot_blocks": list(PILOT_BLOCKS),
        "games_per_kind_per_condition": args.pilot_games,
        "data": data_summary(records),
        "dataset": {
            k: manifest.get(k)
            for k in ("sha256", "decisions", "games", "record_replays_failed")
        },
        "outcome_mean": float(np.mean(labels["outcome"])),
        "value_targets": trained,
        "rule": f"lower val outcome BCE; within {PILOT_TIE} keep root",
        "value_target": choice,
        "replay": replay_evidence(args.out, "pilot"),
        "commit": args.commit,
        "workers": args.workers,
    }
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("value_targets", "value_target")}, indent=1))
    return out


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def build_parser() -> ArgumentParser:
    p = ArgumentParser("Search distillation Stage 3 (iteration / DAgger), #122")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--iteration", type=int, default=1, choices=sorted(ITERATIONS))
    p.add_argument("--pilot", action="store_true", help="the dev-block pilot only")
    p.add_argument("--stages", nargs="+", default=list(STAGES), choices=STAGES)
    p.add_argument("--snapshot", type=Path, default=g.DEFAULT_SNAPSHOT)
    p.add_argument("--net0-dir", type=Path, default=None)
    p.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    p.add_argument("--selfplay-games", type=int, default=PROTOCOL["selfplay_games"])
    p.add_argument("--snapshot-games", type=int, default=PROTOCOL["snapshot_games"])
    p.add_argument("--pilot-games", type=int, default=PROTOCOL["pilot_games"])
    p.add_argument("--opponent-seeds", type=int, default=PROTOCOL["opponent_seeds"])
    p.add_argument("--games-per-order", type=int, default=PROTOCOL["games_per_order"])
    p.add_argument(
        "--search-games-per-order",
        type=int,
        default=PROTOCOL["search_games_per_order"],
    )
    p.add_argument("--workers", type=int, default=12)
    return p


def check_settings(args) -> None:
    for count in (args.selfplay_games, args.snapshot_games, args.pilot_games):
        if not 0 <= count < d.KIND_STRIDE:
            raise ValueError("data game counts must fit the seed layout")
    for condition in args.conditions:
        if condition not in CONDITIONS:
            raise ValueError(f"condition must be one of {CONDITIONS}")
    if args.games_per_order > 1_000_003 or args.opponent_seeds > 99:
        raise ValueError("held-out games must fit the Stage 3 seed layout")


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    check_settings(args)
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.pilot and not iteration_allowed(args.out, args.iteration):
        raise SystemExit(
            f"iteration {args.iteration} runs only if iteration "
            f"{args.iteration - 1}'s primary passed (the registered stop rule)"
        )
    install_net0(args.out, args.net0_dir)
    snapshot_w, snapshot_provenance = g.load_snapshot(
        args.snapshot, "weights_avg", arm=g.SNAPSHOT_ARM
    )
    args.commit = g._git_commit()
    meta_path = args.out / "run_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"runs": []}
    run = {
        "args": {
            k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
        },
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "commit": args.commit,
        "machine": {
            "cpu_count": os.cpu_count(),
            "platform": platform.platform(),
            "python": sys.version.split()[0],
        },
        "spec": {
            "track": TRACK,
            "protocol": PROTOCOL,
            "iterations": {str(k): v for k, v in ITERATIONS.items()},
            "value_target": VALUE_TARGET,
            "training": {**pd.TRAINING, "value_target": VALUE_TARGET},
            "sub_decisions": sub_decisions_record(SUB_DECISIONS),
            "snapshot": snapshot_provenance,
            "holdout_space": STAGE3_SPACE,
            "game_seed": "STAGE3_SPACE + opp*1_000_003 + g",
            "data_game_seed": "DISTILL_SPACE + block*1e6 + condition*1e5 + kind*5e4 + k",
            "net0": {str(k): v for k, v in NET0.items()},
        },
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    meta["runs"].append(run)
    meta_path.write_text(json.dumps(meta, indent=1))
    stages = args.stages
    if "data" in stages:
        run_data(args, snapshot_w)
    if "encode" in stages:
        run_encode(args)
    if args.pilot:
        if "replay" in stages:
            run_replay(args, snapshot_w)
        if "analyze" in stages:
            run_pilot(args)
    else:
        if "train" in stages:
            run_train(args)
        if "eval" in stages:
            run_eval(args, snapshot_w)
        if "search" in stages:
            run_search(args, snapshot_w)
        if "replay" in stages:
            run_replay(args, snapshot_w)
        if "analyze" in stages:
            analysis = analyze(args)
            print(
                json.dumps(
                    {
                        "primary": {
                            k: analysis["primary"][k]
                            for k in (
                                "a_win_rate",
                                "b_win_rate",
                                "pooled_diff",
                                "paired_ci95",
                                "conditions_a_ahead_2_of_3",
                            )
                        },
                        "gate": analysis["gate"],
                        "expert": analysis["secondary"]["expert_improvement"]["gate"],
                    },
                    indent=1,
                ),
                flush=True,
            )
    run["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    meta_path.write_text(json.dumps(meta, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
