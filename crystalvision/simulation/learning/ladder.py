"""Benchmark ladder: a rated, paired evaluation pool for FFTCG players (#120).

    PYTHONHASHSEED=0 PYTHONPATH=. SDL_VIDEODRIVER=dummy \\
        python -m crystalvision.simulation.learning.ladder --out runs/ladder

One command plays every pairing that is not cached yet and rebuilds the table
(``ladder.json`` and ``ladder.md`` in ``--out``). Docs: ``docs/benchmark-ladder.md``.

* A **player** is a frozen policy plus its sub-decision mode (:class:`Player`,
  :data:`REGISTRY`). Its version hash covers every field that can change its
  play, including the SHA-256 of its weights file.
* A **pairing** is two players on one condition and seed block. Every pairing
  of a block plays the same schedule (:func:`schedule`): game seeds, decks,
  seats and first player depend on the block, condition and game index only,
  so a player sees identical games whoever it faces. Games come in
  seat-swapped duplicates (same seed and decks, the two players swap seats).
* The **cache** (:class:`Cache`) keeps one JSONL file per (player version,
  opponent version, condition, block) with one line per game index, so a new
  player plays only its new pairings and a larger ``--games`` plays only the
  extra games.
* The **table** (:func:`build_table`) is the pairwise matrix (Wilson CIs), a
  Bradley-Terry / Elo fit with bootstrap CIs, seat splits, per-condition
  breakdowns, three-player cycles, and the calibration and order checks.

Players only ever act through ``choose_index(env, seat)`` on a live env of
their own seat's view. ISMCTS rows run with ``verify=True`` (every search
checks that the live game is unchanged) and ``reveal=forget``.
"""

from __future__ import annotations

import json
import math
import os
import platform
import time
from argparse import ArgumentParser
from array import array
from concurrent.futures import as_completed
from dataclasses import asdict, dataclass
from functools import lru_cache, partial
from pathlib import Path

from .lazy import np

from ..engine.sha import sha256
from ..envs.pettingzoo import SUB_DECISION_SPECS
from . import extended as ext
from . import ismcts
from . import ladder_ratings as lr
from . import phase2g as g
from .policies import RandomPolicy
from .pool import game_pool

# Bump when a change makes cached games no longer comparable (a rules or
# engine change, a new schedule): every cached game is then ignored.
LADDER_SCHEMA = 1

WEIGHTS = Path(__file__).parent / "weights"
BD_INIT = "phase0_linear_q_select.json"
SNAPSHOT = "phase1_cards_random_opus1_select.json"
DISTILL_NET = "distill_net_seed25.pt"  # #122 Stage 1 network, seed 25
DISTILL_NET3 = "distill_net_stage3_seed28.pt"  # #122 Stage 3 iteration 1, seed 28
DISTILL_NET3_IT2 = "distill_net_stage3_seed31.pt"  # Stage 3 iteration 2, seed 31

# Seed spaces. The ladder's lies far above every recorded one: training 0,
# checkpoint 7,000,000, held-out 9,000,000, the ISMCTS dress rehearsal
# 41,000,000+, ISMCTS speed pilots 31-64,000,000 and the sub-decision A/B
# 94,000,000-95,000,000 (+ 5 conditions x 100,000). Tests assert it.
LADDER_SPACE = 200_000_000
RECORDED_SPACES = (
    (0, 7_000_000),  # training: seed * 100003 + g (+ block), seeds below ~60
    (7_000_000, 7_100_000),
    (9_000_000, 9_000_000 + 5 * 1_000_003),
    (31_000_000, 65_000_000),
    (90_000_000, 96_000_000),
)
BLOCK_STRIDE = 1_000_000
CONDITION_STRIDE = 20_000  # [0, 10,000) pairings, [10,000, 20,000) mirrors
PAIRING_GAMES = CONDITION_STRIDE // 4  # seeds used by a pairing's duplicates
MIRROR_OFFSET = CONDITION_STRIDE // 2
# Fixed order: a condition keeps its seed range whatever subset is played.
CONDITIONS = (
    "starter_mix",
    "random_opus1",
    "same_FFVII",
    "same_FFX",
    "same_FFXIII",
)
# Block name -> block id. ``dev`` is for development, selection and smoke
# runs; ``heldout`` is reserved for claims (docs/benchmark-ladder.md).
BLOCKS = {"dev": 0, "heldout": 1}
MAX_GAMES_PER_CONDITION = 2 * PAIRING_GAMES
# Games per cell are a multiple of this: seat-swapped duplicates over both
# first-player choices (seat x going-first fully balanced).
GAME_QUANTUM = 4
CHUNK_GAMES = 20  # games per task for a pairing with no costly player

DEFAULT_GAMES = 100
DEFAULT_SEARCH_GAMES = 8

# Measured seconds per game (one seat), docs/phase-ismcts-speed-results.md:
# ~60 s at 50 iterations with early stop, search time scaling with iterations;
# linear-Q and RandomPolicy games take a few hundredths of a second. The
# network-guided search (#122 Stage 2) took ~26 s per game at 50 iterations.
SECONDS_PER_GAME_CHEAP = 0.05
SECONDS_PER_ITERATION = 1.2
GUIDED_SECONDS_PER_ITERATION = 0.5
SEARCH_KINDS = ("ismcts", "guided", "ismcts_v2")


@dataclass(frozen=True)
class Player:
    """One frozen ladder entry: a policy and its sub-decision mode."""

    id: str
    kind: str  # key of POLICY_KINDS
    sub_decisions: str = "deterministic"  # key of SUB_DECISION_SPECS
    weights: str | None = None  # file under learning/weights/ (network: .pt)
    # linear-Q feature arm ("cards" / "base21"), or the #121 protocol arm of
    # an ``ismcts_v2`` player ("A1", "A2", "A3", ...)
    arm: str | None = None
    iterations: int | None = None  # search iterations per decision
    exploration: float = ismcts.EXPLORATION
    max_sim_steps: int = ismcts.MAX_SIM_STEPS
    mirror: bool = False  # also play the player against itself (calibration)
    note: str = ""
    # Estimated seconds per game for a kind with no built-in estimate (an
    # LLM probe, a network on CPU). A player over a second per game is
    # "costly": its pairings use --search-games and run one game per task.
    seconds: float | None = None

    def __post_init__(self) -> None:
        if self.sub_decisions not in SUB_DECISION_SPECS:
            raise ValueError(
                f"{self.id}: sub_decisions must be one of {tuple(SUB_DECISION_SPECS)}"
            )
        if "@" in self.id or "/" in self.id or not self.id:
            raise ValueError(f"{self.id!r} is not a usable player id")
        if self.kind == "ismcts" and not self.iterations:
            raise ValueError(f"{self.id}: an ISMCTS player needs iterations")
        if self.kind == "linear_q" and not (self.weights and self.arm):
            raise ValueError(f"{self.id}: a linear-Q player needs weights and arm")
        if self.kind == "network" and not self.weights:
            raise ValueError(f"{self.id}: a network player needs a checkpoint (.pt)")
        if self.kind == "guided" and not (self.weights and self.iterations):
            raise ValueError(
                f"{self.id}: a guided-search player needs a checkpoint and iterations"
            )
        if self.kind == "ismcts_v2" and not (
            self.iterations
            and self.arm in _v2_arms()
            and self.sub_decisions == "heuristic"
        ):
            raise ValueError(
                f"{self.id}: an ismcts_v2 player needs iterations, a #121 arm "
                "and heuristic sub-decisions"
            )

    @property
    def searching(self) -> bool:
        return self.kind in SEARCH_KINDS

    @property
    def costly(self) -> bool:
        return self.searching or (self.seconds or 0.0) > 1.0

    @property
    def weights_sha256(self) -> str | None:
        return weights_sha256(self.weights) if self.weights else None

    @property
    def version(self) -> str:
        """Hash of everything that can change how this player plays."""
        body = {
            "schema": LADDER_SCHEMA,
            "player": {k: v for k, v in asdict(self).items() if k not in IGNORED},
            "weights_sha256": self.weights_sha256,
        }
        if self.kind == "ismcts":
            body["search"] = {"verify": True, "early_stop": True, "reveal": "forget"}
        elif self.kind == "guided":
            body["search"] = _guided_search_settings()
        elif self.kind == "ismcts_v2":
            body["search"] = _v2_search_settings(self.arm)
        raw = json.dumps(body, sort_keys=True).encode()
        return sha256(raw).hexdigest()[:12]

    @property
    def key(self) -> str:
        return f"{self.id}@{self.version}"

    @property
    def seconds_per_game(self) -> float:
        """Estimated wall time this player adds to a game (one seat)."""
        if self.seconds is not None:
            return self.seconds
        if self.kind == "guided":
            return GUIDED_SECONDS_PER_ITERATION * self.iterations
        if self.searching:
            return SECONDS_PER_ITERATION * (self.iterations or ismcts.ITERATIONS)
        return SECONDS_PER_GAME_CHEAP

    def describe(self) -> dict:
        targets, payments = SUB_DECISION_SPECS[self.sub_decisions]
        out = asdict(self)
        out.update(
            {
                "version": self.version,
                "weights_sha256": self.weights_sha256,
                "targets": targets,
                "payments": payments,
            }
        )
        return out


# Fields that do not change play (labels, calibration flag).
IGNORED = ("id", "mirror", "note", "seconds")


def _guided_search_settings() -> dict:
    """The guided search's constants (they enter a guided player's version)."""
    from . import guided

    return {
        "verify": True,
        "reveal": "forget",
        "root": "gumbel",
        "c_puct": guided.C_PUCT,
        "gumbel_m": guided.GUMBEL_M,
        "c_visit": guided.C_VISIT,
        "c_scale": guided.C_SCALE,
    }


def _v2_arms() -> tuple:
    """The #121 arms an ``ismcts_v2`` player can take: those with heuristic
    sub-decisions (A0 and the A4 budgets are plain ``ismcts`` players)."""
    from . import phase_ismcts_v2 as pv2

    return tuple(
        arm for arm in pv2.ARMS if pv2.ARMS[arm]["sub_decisions"] == "heuristic"
    )


def _v2_search_settings(arm: str) -> dict:
    """An ``ismcts_v2`` player's search settings (they enter its version):
    the #121 arm's settings without its iteration count (the player's own
    field), plus the SHA-256 of every file the search reads."""
    from . import ismcts_v2 as v2
    from . import phase_ismcts_v2 as pv2

    settings = {
        k: v
        for k, v in pv2.arm_settings(arm).items()
        if k not in ("iterations", "schedule", "searcher_sub_decisions")
    }
    if settings["horizon"] is not None:
        settings["leaf_evaluator_sha256"] = v2.leaf_value_sha256()
    if settings["rollout"] == "snapshot":
        settings["rollout_weights_sha256"] = weights_sha256(SNAPSHOT)
    return settings


@lru_cache(maxsize=None)
def weights_sha256(name: str) -> str:
    return sha256((WEIGHTS / name).read_bytes()).hexdigest()


@lru_cache(maxsize=None)
def _load_weights(name: str, arm: str) -> array:
    weights, _provenance = g.load_weights(WEIGHTS / name, "weights_avg", arm=arm)
    return weights


# ----------------------------------------------------------------------
# Players and policy kinds
# ----------------------------------------------------------------------
POLICY_KINDS: dict = {}


def register_kind(name: str):
    """Register ``factory(player, seed) -> policy`` for a new player kind.

    A policy implements ``choose_index(env, seat)`` and
    ``observe_outcome(reward)`` like every policy in this package; it must
    not train (the ladder plays frozen players).
    """

    def decorator(factory):
        POLICY_KINDS[name] = factory
        return factory

    return decorator


@register_kind("random")
def _random_policy(player: Player, seed: int):
    return RandomPolicy(seed)


@register_kind("linear_q")
def _linear_q_policy(player: Player, seed: int):
    return g.FrozenSnapshotPolicy(
        _load_weights(player.weights, player.arm), seed, arm=player.arm
    )


@register_kind("ismcts")
def _ismcts_policy(player: Player, seed: int):
    return ismcts.ISMCTSPolicy(
        iterations=player.iterations,
        exploration=player.exploration,
        seed=seed,
        reveal_mode="forget",
        max_sim_steps=player.max_sim_steps,
        verify=True,  # the live game is checked unchanged after every search
        early_stop=True,  # same moves, fewer simulated steps
    )


@lru_cache(maxsize=None)
def _network_evaluator(name: str):
    """One CPU evaluator per checkpoint and process (deterministic)."""
    from .inference import exact_evaluator

    return exact_evaluator(WEIGHTS / name)[0]


def _evaluator_for(player: Player):
    """The player's evaluator. It is exact, except in games that somebody plays through
    ``batching.play_batched``; the ladder does not."""
    from .evaluation import provided

    return provided(WEIGHTS / player.weights) or _network_evaluator(player.weights)


@register_kind("network")
def _network_policy(player: Player, seed: int):
    """#122 distillation network, raw policy (argmax, no search). It needs the
    compiled engine or torch (``inference.py``)."""
    from .evaluation import NetworkPolicy

    return NetworkPolicy(None, seed, evaluator=_evaluator_for(player))


@register_kind("guided")
def _guided_policy(player: Player, seed: int):
    """#122 Stage 2 network-guided SO-ISMCTS (Gumbel root, ``verify=True``;
    compiled engine or torch). ``exploration`` is unused: below the root it is PUCT."""
    from . import guided

    return guided.GuidedISMCTSPolicy(
        _evaluator_for(player),
        iterations=player.iterations,
        seed=seed,
        reveal_mode="forget",
        verify=True,  # the live game is checked unchanged after every search
        root="gumbel",
        max_sim_steps=player.max_sim_steps,
    )


@register_kind("ismcts_v2")
def _ismcts_v2_policy(player: Player, seed: int):
    """#121 SO-ISMCTS v2 at one protocol arm's settings (heuristic
    simulations for both seats, informed or truncated rollouts; ``verify``
    and the exact early stop on). The player's ``sub_decisions`` set its real
    moves, as for every player."""
    from . import ismcts_v2 as v2
    from . import phase_ismcts_v2 as pv2

    settings = dict(pv2.arm_settings(player.arm))
    settings["iterations"] = player.iterations
    evaluator = (
        v2.load_leaf_evaluator(sha256=pv2.LEAF_SHA256)
        if settings["horizon"] is not None
        else None
    )
    snapshot_w = (
        _load_weights(SNAPSHOT, "cards") if settings["rollout"] == "snapshot" else None
    )
    return pv2.make_arm_policy(settings, seed, snapshot_w, evaluator)


def make_policy(player: Player, seed: int):
    if player.kind not in POLICY_KINDS:
        raise ValueError(f"unknown player kind {player.kind!r}: {tuple(POLICY_KINDS)}")
    return POLICY_KINDS[player.kind](player, seed)


def _registry(*players: Player) -> dict:
    return {p.id: p for p in players}


REGISTRY: dict[str, Player] = _registry(
    Player("random", "random", mirror=True, note="RandomPolicy"),
    Player(
        "bd_init",
        "linear_q",
        weights=BD_INIT,
        arm="base21",
        mirror=True,
        note="Phase 0 BD init (weights_avg), 21 features",
    ),
    Player(
        "snapshot_det",
        "linear_q",
        weights=SNAPSHOT,
        arm="cards",
        mirror=True,
        note="committed snapshot, deterministic sub-decisions",
    ),
    Player(
        "snapshot_heur",
        "linear_q",
        sub_decisions="heuristic",
        weights=SNAPSHOT,
        arm="cards",
        mirror=True,
        note="committed snapshot, heuristic sub-decisions (#119)",
    ),
    Player("ismcts10", "ismcts", iterations=10, note="SO-ISMCTS, 10 iterations"),
    Player("ismcts25", "ismcts", iterations=25, note="SO-ISMCTS, 25 iterations"),
    Player("ismcts50", "ismcts", iterations=50, note="SO-ISMCTS, 50 iterations"),
    # Registered, not in the default pool:
    Player("random_heur", "random", sub_decisions="heuristic", note="#119 on random"),
    Player(
        "bd_init_heur",
        "linear_q",
        sub_decisions="heuristic",
        weights=BD_INIT,
        arm="base21",
        note="BD init, heuristic sub-decisions",
    ),
    Player("ismcts100", "ismcts", iterations=100, note="SO-ISMCTS, 100 iterations"),
    Player(
        "ismcts50_heur",
        "ismcts",
        sub_decisions="heuristic",
        iterations=50,
        note="SO-ISMCTS, 50 iterations, heuristic sub-decisions",
    ),
    Player(
        "network_heur",
        "network",
        sub_decisions="heuristic",
        weights=DISTILL_NET,
        note="#122 distilled network (seed 25), raw argmax, heuristic sub-decisions",
    ),
    Player(
        "network3_heur",
        "network",
        sub_decisions="heuristic",
        weights=DISTILL_NET3,
        note="#122 Stage 3 iteration-1 network (seed 28), raw argmax, heuristic "
        "sub-decisions",
    ),
    Player(
        "network3_it2_heur",
        "network",
        sub_decisions="heuristic",
        weights=DISTILL_NET3_IT2,
        note="#122 Stage 3 iteration-2 network (seed 31), raw argmax, heuristic "
        "sub-decisions",
    ),
    Player(
        "guided50_heur",
        "guided",
        sub_decisions="heuristic",
        weights=DISTILL_NET,
        iterations=50,
        note="#122 Stage 2 guided search with network seed 25, 50 iterations, "
        "heuristic sub-decisions",
    ),
    Player(
        "ismcts50_v2_a1",
        "ismcts_v2",
        sub_decisions="heuristic",
        arm="A1",
        iterations=50,
        note="#121 arm A1: SO-ISMCTS 50 it, heuristic sub-decisions in play and "
        "in both seats' simulations, random rollouts",
    ),
    Player(
        "ismcts50_v2_a2",
        "ismcts_v2",
        sub_decisions="heuristic",
        arm="A2",
        iterations=50,
        note="#121 arm A2: A1 with snapshot epsilon-greedy (0.1) rollouts",
    ),
    Player(
        "ismcts50_v2_a3",
        "ismcts_v2",
        sub_decisions="heuristic",
        arm="A3",
        iterations=50,
        note="#121 arm A3: A1 with rollouts cut at 20 steps and the leaf evaluator",
    ),
)
DEFAULT_PLAYERS = (
    "random",
    "bd_init",
    "snapshot_det",
    "snapshot_heur",
    "ismcts10",
    "ismcts25",
    "ismcts50",
)
# The verified order the table must reproduce (#94), strongest first.
EXPECTED_ORDER = ("ismcts50", "snapshot_det", "bd_init", "random")
# Mirrors that must land at 0.5 for the table to count as calibrated.
CALIBRATION_REQUIRED = ("random", "snapshot_det")


# ----------------------------------------------------------------------
# Schedule
# ----------------------------------------------------------------------
def block_id(block) -> int:
    if isinstance(block, str):
        if block in BLOCKS:
            return BLOCKS[block]
        if block.isdigit():
            return int(block)
        raise ValueError(f"block must be one of {tuple(BLOCKS)} or an integer")
    return int(block)


def block_name(block) -> str:
    ident = block_id(block)
    for name, value in BLOCKS.items():
        if value == ident:
            return name
    return f"block{ident}"


def seed_base(condition: str, block) -> int:
    """First game seed of a (condition, block) cell."""
    index = CONDITIONS.index(condition)
    return LADDER_SPACE + block_id(block) * BLOCK_STRIDE + index * CONDITION_STRIDE


def schedule(condition: str, block, index: int, mirror: bool = False) -> dict:
    """Game ``index`` of a cell: identical for every pairing of the block.

    Games ``2k`` and ``2k + 1`` are a duplicate: the same seed and decks, the
    first player kept, the two players swapped seats. ``a_seat`` is the seat
    of the pairing's first (canonical) player. A mirror (a player against
    itself) would replay the same game in both halves of a duplicate, so its
    games use their own seeds (``MIRROR_OFFSET + index``); that makes its
    0.5 a measurement, not an identity.
    """
    if not 0 <= index < MAX_GAMES_PER_CONDITION:
        raise ValueError(f"game index {index} outside the cell")
    offset = MIRROR_OFFSET + index if mirror else index // 2
    return {
        "index": index,
        "seed": seed_base(condition, block) + offset,
        "a_seat": index % 2,
        "first_player": (index // 2) % 2,
        "deck_index": index // 2,
    }


def policy_seed(game_seed: int, side: int) -> int:
    """RNG seed of a pairing's player ``side`` (0: the first, canonical
    player): a function of the game and side, not of the seat, so the two
    halves of a duplicate differ in what they play, not only in who sits
    where."""
    return game_seed * 31 + side


def check_games(games: int) -> int:
    if games % GAME_QUANTUM or not 0 <= games <= MAX_GAMES_PER_CONDITION:
        raise ValueError(
            f"games per condition must be a multiple of {GAME_QUANTUM} "
            f"in [0, {MAX_GAMES_PER_CONDITION}]"
        )
    return games


# ----------------------------------------------------------------------
# Cache
# ----------------------------------------------------------------------
def canonical(a: Player, b: Player) -> tuple[Player, Player]:
    """The pairing's order: ``a`` is the player with the smaller key."""
    return (a, b) if a.key <= b.key else (b, a)


class Cache:
    """Per-game results, one JSONL file per (player, opponent, condition,
    block); a line per game index."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def path(self, a: Player, b: Player, condition: str, block) -> Path:
        a, b = canonical(a, b)
        name = f"{a.key}__{b.key}.jsonl"
        return self.root / block_name(block) / condition / name

    def load(self, a: Player, b: Player, condition: str, block) -> dict[int, dict]:
        path = self.path(a, b, condition, block)
        records: dict[int, dict] = {}
        if not path.exists():
            return records
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue  # a write cut off by an interruption: replayed
            records.setdefault(int(record["index"]), record)
        return records

    def append(self, a: Player, b: Player, condition: str, block, rows) -> None:
        path = self.path(a, b, condition, block)
        path.parent.mkdir(parents=True, exist_ok=True)
        text = "".join(json.dumps(r) + "\n" for r in rows)
        with path.open("a+") as handle:
            end = handle.seek(0, os.SEEK_END)
            if end:
                handle.seek(end - 1)
                if handle.read(1) != "\n":
                    text = "\n" + text
            handle.write(text)


# ----------------------------------------------------------------------
# Playing
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class Pairing:
    a: Player
    b: Player
    condition: str
    block: int
    games: int  # wanted per cell
    missing: tuple[int, ...] = ()

    @property
    def costly(self) -> bool:
        return self.a.costly or self.b.costly

    @property
    def cost_seconds(self) -> float:
        """Estimated seconds to play the missing games."""
        per_game = self.a.seconds_per_game + self.b.seconds_per_game
        return len(self.missing) * per_game


def games_for(a: Player, b: Player, games: int, search_games: int) -> int:
    return search_games if a.costly or b.costly else games


def pairing_list(players) -> list[tuple[Player, Player]]:
    """Every unordered pair, plus mirrors of players flagged ``mirror``."""
    pairs = []
    for i, a in enumerate(players):
        for b in players[i:]:
            if a is b and not a.mirror:
                continue
            pairs.append(canonical(a, b))
    return pairs


def plan(
    players,
    cache: Cache,
    conditions=CONDITIONS,
    block="dev",
    games: int = DEFAULT_GAMES,
    search_games: int = DEFAULT_SEARCH_GAMES,
) -> list[Pairing]:
    """Every (pair, condition) cell with the game indices still to play."""
    check_games(games)
    check_games(search_games)
    cells = []
    for a, b in pairing_list(list(players)):
        wanted = games_for(a, b, games, search_games)
        for condition in conditions:
            have = cache.load(a, b, condition, block)
            missing = tuple(i for i in range(wanted) if i not in have)
            cells.append(Pairing(a, b, condition, block_id(block), wanted, missing))
    return cells


def _record_stats(policy) -> dict | None:
    stats = getattr(policy, "stats", None)
    if not isinstance(stats, dict):
        return None
    keep = (
        "decisions",
        "searches",
        "iterations",
        "sim_steps",
        "verified_searches",
        "contamination",
        "rollout_truncations",
        "search_seconds",
    )
    out = {k: stats.get(k, 0) for k in keep}
    if "network_calls" in stats:  # network and guided-search players
        out["network_calls"] = stats["network_calls"]
    return out


def play_one(a: Player, b: Player, condition: str, block, index: int) -> dict:
    """Play game ``index`` of a cell; returns its cache record (oriented to
    ``a``, the pairing's first player)."""
    ext._setup()
    plan_ = schedule(condition, block, index, mirror=a.key == b.key)
    seats = [None, None]
    seats[plan_["a_seat"]] = a
    seats[1 - plan_["a_seat"]] = b
    sides = {plan_["a_seat"]: 0, 1 - plan_["a_seat"]: 1}
    policies = [
        make_policy(p, policy_seed(plan_["seed"], sides[s]))
        for s, p in enumerate(seats)
    ]
    modes = [p.sub_decisions for p in seats]
    sub = (
        None if modes == ["deterministic", "deterministic"] else dict(enumerate(modes))
    )
    decks, pair, label = ext.game_decks(condition, plan_["seed"], plan_["deck_index"])
    crashes = len(ext.CRASHES)
    overflows = len(ext.OVERFLOWS)
    start = time.perf_counter()
    result = ext.play_game(
        decks,
        pair,
        policies,
        seed=plan_["seed"],
        label=label,
        first_player=plan_["first_player"],
        reveal_mode="forget",
        sub_decisions=sub,
    )
    seconds = time.perf_counter() - start
    # By seed: other games may take turns with this one (batching.py).
    crash = [c for c in ext.CRASHES[crashes:] if c["seed"] == plan_["seed"]]
    overflow = [o for o in ext.OVERFLOWS[overflows:] if o["seed"] == plan_["seed"]]
    record = {
        "index": index,
        "seed": plan_["seed"],
        "a_seat": plan_["a_seat"],
        "first_player": plan_["first_player"],
        "label": label,
        "aborted": result is None,
        "crash": crash[-1]["error"] if crash else None,
        "overflow": overflow[-1] if overflow else None,
        "seconds": seconds,
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "commit": _commit_cached(),
    }
    if result is not None:
        a_seat = plan_["a_seat"]
        record.update(
            {
                "a_won": result.winner == a_seat,
                "b_won": result.winner == 1 - a_seat,
                "draw": result.draw,
                "truncated": result.truncated,
                "steps": result.steps,
                "turns": result.turns,
                "sub_decisions": result.sub_decisions,
            }
        )
    for name, seat in (("a", plan_["a_seat"]), ("b", 1 - plan_["a_seat"])):
        stats = _record_stats(policies[seat])
        if stats is not None:
            record[f"{name}_search"] = stats
    return record


@lru_cache(maxsize=1)
def _commit_cached() -> str | None:
    return ext._git_commit()["commit"]


def play_chunk(task: dict) -> dict:
    rows = [
        play_one(task["a"], task["b"], task["condition"], task["block"], i)
        for i in task["indices"]
    ]
    return {**task, "rows": rows}


def _preloads(tasks) -> list:
    """Loaders for the weights these tasks play with (shared by the pool)."""
    players = [player for task in tasks for player in (task["a"], task["b"])]
    networks = {p.weights for p in players if p.kind in ("network", "guided")}
    linear = {(p.weights, p.arm) for p in players if p.kind == "linear_q"}
    return [
        *(partial(_network_evaluator, name) for name in sorted(networks)),
        *(partial(_load_weights, *each) for each in sorted(linear)),
    ]


def tasks_for(cells) -> list[dict]:
    """Work units for the missing games, most expensive first."""
    tasks = []
    for cell in cells:
        if not cell.missing:
            continue
        size = 1 if cell.costly else CHUNK_GAMES
        for start in range(0, len(cell.missing), size):
            indices = cell.missing[start : start + size]
            tasks.append(
                {
                    "a": cell.a,
                    "b": cell.b,
                    "condition": cell.condition,
                    "block": cell.block,
                    "indices": indices,
                    "cost": cell.cost_seconds * len(indices) / len(cell.missing),
                }
            )
    tasks.sort(key=lambda t: -t["cost"])
    return tasks


def run(
    cells,
    cache: Cache,
    workers: int = 1,
    progress=lambda message: print(message, flush=True),
) -> int:
    """Play every missing game of ``cells`` into ``cache``; returns the
    number of games played."""
    tasks = tasks_for(cells)
    total = sum(len(t["indices"]) for t in tasks)
    if progress:
        progress(f"ladder: {total} games to play in {len(tasks)} tasks")
    played = 0
    last = 0.0
    start = time.perf_counter()
    with game_pool(workers, preload=[_commit_cached, *_preloads(tasks)]) as pool:
        # Nobody keeps the futures: each would keep its games.
        for fut in as_completed([pool.submit(play_chunk, t) for t in tasks]):
            done = fut.result()
            cache.append(
                done["a"], done["b"], done["condition"], done["block"], done["rows"]
            )
            played += len(done["rows"])
            elapsed = time.perf_counter() - start
            if progress and (played == total or elapsed - last >= 30):
                last = elapsed
                progress(f"ladder: {played}/{total} games ({elapsed:.0f}s)")
    return played


# ----------------------------------------------------------------------
# Table
# ----------------------------------------------------------------------
def _score(records) -> tuple[float, int, int, int, int]:
    """(a's score, scored games, a wins, draws, b wins) of valid records."""
    done = [r for r in records if not r["aborted"]]
    wins = sum(r["a_won"] for r in done)
    draws = sum(r["draw"] for r in done)
    losses = sum(r["b_won"] for r in done)
    return wins + draws / 2, len(done), wins, draws, losses


def _stat(score: float, n: int) -> dict:
    rate, low, high = lr.wilson_score(score, n)
    return {"score": score, "games": n, "win_rate": rate, "ci95": [low, high]}


def collect(players, cache: Cache, conditions, block, games, search_games) -> dict:
    """Cached records of every (pair, condition) cell, limited to the wanted
    game indices: ``{(a_id, b_id, condition): [record, ...]}``."""
    cells = {}
    for a, b in pairing_list(list(players)):
        wanted = games_for(a, b, games, search_games)
        for condition in conditions:
            have = cache.load(a, b, condition, block)
            rows = [have[i] for i in range(wanted) if i in have]
            if rows:
                cells[(a.id, b.id, condition)] = rows
    return cells


def build_table(
    players,
    cells: dict,
    block="dev",
    resamples: int = 1000,
    bootstrap_seed: int = 0,
    meta: dict | None = None,
) -> dict:
    """The ladder table from played cells (see the module docstring)."""
    ids = [p.id for p in players]
    index = {pid: i for i, pid in enumerate(ids)}
    n = len(ids)
    conditions = sorted({c for (_a, _b, c) in cells}, key=CONDITIONS.index)

    # --- pairings, matrix, bootstrap cells -------------------------------
    pairings = []
    pooled: dict[tuple[int, int], list] = {}
    boot_cells: dict = {}
    per_condition_scores: dict[str, dict] = {c: {} for c in conditions}
    seat_split = {pid: {"first": [0.0, 0], "second": [0.0, 0]} for pid in ids}
    seat_index = {pid: {"0": [0.0, 0], "1": [0.0, 0]} for pid in ids}
    safety = {
        "aborted": 0,
        "crashes": 0,
        "overflows": 0,
        "truncated": 0,
        "searches": 0,
        "verified_searches": 0,
        "contamination": 0,
    }
    commits, hashseeds = set(), set()
    seconds_by_pair: dict = {}
    for (aid, bid, condition), records in sorted(cells.items()):
        score, games, wins, draws, losses = _score(records)
        i, j = sorted((index[aid], index[bid]))
        if index[aid] > index[bid]:  # orient to the table's player order
            score, wins, losses = games - score, losses, wins
        entry = pooled.setdefault((i, j), [0.0, 0])
        entry[0] += score
        entry[1] += games
        per_cond = per_condition_scores[condition].setdefault((i, j), [0.0, 0])
        per_cond[0] += score
        per_cond[1] += games
        boot_cells[(i, j, condition)] = (wins, draws, losses)
        seconds = sum(r["seconds"] for r in records)
        seconds_by_pair[(i, j)] = seconds_by_pair.get((i, j), 0.0) + seconds
        pairings.append(
            {
                "a": ids[i],
                "b": ids[j],
                "condition": condition,
                "games": games,
                "a_score": score,
                "a_wins": wins,
                "draws": draws,
                "b_wins": losses,
                "seconds": seconds,
                "indices": [
                    min(r["index"] for r in records),
                    max(r["index"] for r in records),
                ],
            }
        )
        for r in records:
            commits.add(r.get("commit"))
            hashseeds.add(r.get("pythonhashseed"))
            if r["aborted"]:
                safety["aborted"] += 1
                safety["crashes"] += bool(r.get("crash"))
                safety["overflows"] += bool(r.get("overflow"))
                continue
            safety["truncated"] += bool(r["truncated"])
            for side in ("a", "b"):
                stats = r.get(f"{side}_search")
                if stats:
                    safety["searches"] += stats["searches"]
                    safety["verified_searches"] += stats["verified_searches"]
                    safety["contamination"] += stats["contamination"]
            if aid == bid:
                continue  # a mirror is not a seat measurement of anyone
            a_seat = r["a_seat"]
            for pid, won, seat in (
                (aid, r["a_won"], a_seat),
                (bid, r["b_won"], 1 - a_seat),
            ):
                value = float(won) + (0.5 if r["draw"] else 0.0)
                key = "first" if r["first_player"] == seat else "second"
                seat_split[pid][key][0] += value
                seat_split[pid][key][1] += 1
                seat_index[pid][str(seat)][0] += value
                seat_index[pid][str(seat)][1] += 1

    matrix = {pair: tuple(v) for pair, v in pooled.items()}

    # --- ratings ----------------------------------------------------------
    anchor = index.get("random")
    ratings = lr.rate(matrix, n, anchor)
    samples = lr.bootstrap_ratings(boot_cells, n, anchor, resamples, bootstrap_seed)
    intervals = lr.rating_intervals(samples) if resamples else np.full((n, 2), np.nan)
    rated = [ids[i] for i in range(n) if not math.isnan(ratings[i])]
    rating_rows = []
    for i, pid in enumerate(ids):
        if math.isnan(ratings[i]):
            continue
        games_played = sum(
            v[1] for (a, b), v in pooled.items() if i in (a, b) and a != b
        )
        rating_rows.append(
            {
                "player": pid,
                "rating": float(ratings[i]),
                "ci95": [float(intervals[i, 0]), float(intervals[i, 1])],
                "games": games_played,
            }
        )
    rating_rows.sort(key=lambda r: -r["rating"])

    per_condition = {}
    for condition in conditions:
        m = {k: tuple(v) for k, v in per_condition_scores[condition].items()}
        cond_ratings = lr.rate(m, n, anchor)
        per_condition[condition] = {
            "ratings": {
                ids[i]: float(cond_ratings[i])
                for i in range(n)
                if not math.isnan(cond_ratings[i])
            },
            "matrix": _matrix_json(m, ids),
        }

    # --- checks ----------------------------------------------------------
    calibration = _calibration(matrix, ids)
    order = _order_check(ratings, matrix, ids, samples)
    cycles = [[ids[i] for i in cycle] for cycle in lr.find_cycles(matrix, n)]
    table = {
        "ladder_schema": LADDER_SCHEMA,
        "block": block_name(block),
        "block_id": block_id(block),
        "players": {p.id: p.describe() for p in players},
        "ratings": rating_rows,
        "anchor": ids[anchor] if anchor is not None else None,
        "matrix": _matrix_json(matrix, ids),
        "per_condition": per_condition,
        "seat_split": {
            pid: {
                "went_first": _stat(*seat_split[pid]["first"]),
                "went_second": _stat(*seat_split[pid]["second"]),
                "seat0": _stat(*seat_index[pid]["0"]),
                "seat1": _stat(*seat_index[pid]["1"]),
            }
            for pid in ids
            if seat_split[pid]["first"][1] + seat_split[pid]["second"][1]
        },
        "pairings": pairings,
        "calibration": calibration,
        "order_check": order,
        "cycles": cycles,
        "safety": safety,
        "seconds_per_game": {
            f"{ids[i]} v {ids[j]}": seconds_by_pair[(i, j)] / max(1, v[1])
            for (i, j), v in sorted(pooled.items())
        },
        "provenance": {
            "commits": sorted(c for c in commits if c),
            "pythonhashseeds": sorted(h for h in hashseeds if h is not None),
            "unset_pythonhashseed": None in hashseeds,
            "bootstrap": {"resamples": resamples, "seed": bootstrap_seed},
            "rated_players": rated,
        },
    }
    table["provenance"].update(meta or {})
    return table


def _matrix_json(matrix: dict, ids) -> list[dict]:
    rows = []
    for (i, j), (score, n) in sorted(matrix.items()):
        stat = _stat(score, n)
        rows.append({"a": ids[i], "b": ids[j], **stat})
    return rows


def _lookup(matrix: dict, i: int, j: int):
    """(score of i against j, games) or None."""
    if (i, j) in matrix:
        return matrix[(i, j)]
    if (j, i) in matrix:
        score, n = matrix[(j, i)]
        return n - score, n
    return None


def _calibration(matrix: dict, ids) -> dict:
    """Mirrors land at 0.5 within their Wilson CI."""
    mirrors = {}
    for (i, j), (score, n) in matrix.items():
        if i == j and n:
            stat = _stat(score, n)
            stat["within_ci"] = stat["ci95"][0] <= 0.5 <= stat["ci95"][1]
            mirrors[ids[i]] = stat
    missing = [pid for pid in CALIBRATION_REQUIRED if pid not in mirrors]
    if missing:
        status = "incomplete"
    elif all(mirrors[pid]["within_ci"] for pid in CALIBRATION_REQUIRED):
        status = "pass"
    else:
        status = "fail"
    return {
        "required": list(CALIBRATION_REQUIRED),
        "mirrors": mirrors,
        "missing": missing,
        "status": status,
        "pass": status == "pass",
    }


def _order_check(ratings: np.ndarray, matrix: dict, ids, samples=None) -> dict:
    """The verified order (:data:`EXPECTED_ORDER`) holds in the ratings."""
    present = [pid for pid in EXPECTED_ORDER if pid in ids]
    steps = []
    for hi, lo in zip(present, present[1:]):
        i, j = ids.index(hi), ids.index(lo)
        stat = _lookup(matrix, i, j)
        direct = _stat(*stat) if stat else None
        ordered = bool(ratings[i] > ratings[j])  # False when either is unrated
        gap_ci, p_ordered = [None, None], None
        if samples is not None and len(samples) and ordered:
            gaps = samples[:, i] - samples[:, j]
            gap_ci = [float(x) for x in np.nanpercentile(gaps, [2.5, 97.5])]
            p_ordered = float(np.mean(gaps > 0))
        steps.append(
            {
                "higher": hi,
                "lower": lo,
                "rating_gap": float(ratings[i] - ratings[j]),
                "gap_ci95": gap_ci,
                "p_ordered": p_ordered,
                "ordered": ordered,
                "direct": direct,
                "direct_significant": bool(direct and direct["ci95"][0] > 0.5),
            }
        )
    complete = len(present) == len(EXPECTED_ORDER) and not any(
        math.isnan(ratings[ids.index(pid)]) for pid in present
    )
    if not complete:
        status = "incomplete"
    else:
        status = "pass" if all(s["ordered"] for s in steps) else "fail"
    return {
        "expected": list(EXPECTED_ORDER),
        "steps": steps,
        "complete": complete,
        "status": status,
        "pass": status == "pass",
        "all_direct_significant": complete
        and all(s["direct_significant"] for s in steps),
    }


# ----------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------
def _pct(value: float) -> str:
    return f"{value:.3f}"


def markdown(table: dict) -> str:
    out = []
    block = table["block"]
    role = (
        "HELD-OUT (claim-eligible)"
        if block == "heldout"
        else "development (not claim-eligible)"
    )
    prov = table["provenance"]
    out.append(f"# Benchmark ladder: block `{block}` ({role})\n")
    out.append(
        f"- Commit(s) that played the cached games: {', '.join(prov['commits']) or 'unknown'}"
        f"; table built at `{prov.get('table_commit')}`"
        f"{' (dirty tree)' if prov.get('table_dirty') else ''}."
    )
    out.append(
        f"- `PYTHONHASHSEED`: {', '.join(prov['pythonhashseeds']) or 'unset'}"
        f"{' (some games ran with it unset)' if prov['unset_pythonhashseed'] else ''}."
    )
    out.append(
        f"- Seed block: `{block}` id {table['block_id']}; ladder seeds "
        f"{LADDER_SPACE + table['block_id'] * BLOCK_STRIDE:,} + condition x "
        f"{CONDITION_STRIDE:,} + game // 2 (seat-swapped duplicates; mirrors "
        f"+ {MIRROR_OFFSET:,} + game). Every pairing of the block plays the "
        "same seeds, decks, seats and first player."
    )
    out.append(
        f"- Bootstrap: {prov['bootstrap']['resamples']} resamples, seed "
        f"{prov['bootstrap']['seed']}. Rating anchor: `{table['anchor']}` = 0.\n"
    )

    out.append("## Players\n")
    out.append("| Player | Policy | Targets | Payments | Version | Note |")
    out.append("| --- | --- | --- | --- | --- | --- |")
    for pid, p in table["players"].items():
        detail = p["kind"]
        if p["iterations"]:
            detail += f" ({p['iterations']} it, verify on, early stop on)"
        if p["weights"]:
            detail += f" `{p['weights']}`"
        out.append(
            f"| `{pid}` | {detail} | {p['targets']} | {p['payments']} "
            f"| `{p['version']}` | {p['note']} |"
        )

    out.append("\n## Ratings (Bradley-Terry, Elo scale)\n")
    out.append("| Rank | Player | Rating | CI95 | Games |")
    out.append("| --- | --- | --- | --- | --- |")
    for rank, row in enumerate(table["ratings"], 1):
        lo, hi = row["ci95"]
        out.append(
            f"| {rank} | `{row['player']}` | {row['rating']:+.0f} "
            f"| [{lo:+.0f}, {hi:+.0f}] | {row['games']} |"
        )

    out.append("\n## Checks\n")
    cal = table["calibration"]
    out.append(
        f"**Calibration (mirrors at 0.5 within Wilson CI): {cal['status'].upper()}**\n"
    )
    out.append("| Mirror | Score | CI95 | Within |")
    out.append("| --- | --- | --- | --- |")
    for pid, m in cal["mirrors"].items():
        required = " (required)" if pid in cal["required"] else ""
        out.append(
            f"| `{pid}`{required} | {m['score']:g}/{m['games']} = {_pct(m['win_rate'])} "
            f"| [{_pct(m['ci95'][0])}, {_pct(m['ci95'][1])}] | {'yes' if m['within_ci'] else 'NO'} |"
        )
    order = table["order_check"]
    chain = " > ".join(f"`{p}`" for p in order["expected"])
    out.append(f"\n**Order {chain}: {order['status'].upper()}**")
    if not order["complete"]:
        out.append("(some of these players were not rated in this table)")
    out.append(
        "\n| Higher | Lower | Rating gap | Bootstrap CI95 | P(ordered) | Direct score "
        "| Direct CI95 | Direct CI above 0.5 |"
    )
    out.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for s in order["steps"]:
        d = s["direct"]
        direct = (
            f"{d['score']:g}/{d['games']} = {_pct(d['win_rate'])}"
            f" | [{_pct(d['ci95'][0])}, {_pct(d['ci95'][1])}]"
            if d
            else "n/a | n/a"
        )
        gap = (
            f"[{s['gap_ci95'][0]:+.0f}, {s['gap_ci95'][1]:+.0f}] | {s['p_ordered']:.3f}"
            if s["p_ordered"] is not None
            else "n/a | n/a"
        )
        out.append(
            f"| `{s['higher']}` | `{s['lower']}` | {s['rating_gap']:+.0f} | {gap} "
            f"| {direct} | {'yes' if s['direct_significant'] else 'no'} |"
        )
    cycles = table["cycles"]
    out.append(
        "\n**Significant 3-cycles (non-transitivity): "
        + (", ".join("/".join(c) for c in cycles) if cycles else "none")
        + "**"
    )
    safety = table["safety"]
    out.append(
        f"\nSafety: {safety['aborted']} aborted games ({safety['crashes']} crashes, "
        f"{safety['overflows']} action-space overflows), {safety['truncated']} truncated, "
        f"{safety['verified_searches']}/{safety['searches']} ISMCTS searches verified, "
        f"{safety['contamination']} contaminated.\n"
    )

    ids = list(table["players"])
    out.append("## Pairwise score matrix (row player's score against the column)\n")
    out.append("Each cell: score, then Wilson CI95 and games.\n")
    out.append("| | " + " | ".join(f"`{p}`" for p in ids) + " |")
    out.append("| --- |" + " --- |" * len(ids))
    lookup = {}
    for e in table["matrix"]:
        lookup[(e["a"], e["b"])] = e
    for row in ids:
        cells = []
        for col in ids:
            if (row, col) in lookup:
                e = lookup[(row, col)]
            elif (col, row) in lookup:
                e = lookup[(col, row)]
                e = {
                    "win_rate": 1 - e["win_rate"],
                    "ci95": [1 - e["ci95"][1], 1 - e["ci95"][0]],
                    "games": e["games"],
                }
            else:
                cells.append("")
                continue
            cells.append(
                f"{_pct(e['win_rate'])} [{_pct(e['ci95'][0])}, {_pct(e['ci95'][1])}] n={e['games']}"
            )
        out.append(f"| `{row}` | " + " | ".join(cells) + " |")

    out.append("\n## Seat split (wins by going first or second, non-mirror games)\n")
    out.append("| Player | Went first | Went second | Seat 0 | Seat 1 |")
    out.append("| --- | --- | --- | --- | --- |")
    for pid, s in table["seat_split"].items():
        out.append(
            f"| `{pid}` | "
            + " | ".join(
                f"{_pct(s[k]['win_rate'])} (n={s[k]['games']})"
                for k in ("went_first", "went_second", "seat0", "seat1")
            )
            + " |"
        )

    out.append("\n## Per-condition ratings (Bradley-Terry fit on that condition)\n")
    conds = list(table["per_condition"])
    out.append("| Player | " + " | ".join(f"`{c}`" for c in conds) + " |")
    out.append("| --- |" + " --- |" * len(conds))
    for row in table["ratings"]:
        pid = row["player"]
        vals = [
            (
                f"{table['per_condition'][c]['ratings'][pid]:+.0f}"
                if pid in table["per_condition"][c]["ratings"]
                else ""
            )
            for c in conds
        ]
        out.append(f"| `{pid}` | " + " | ".join(vals) + " |")

    out.append("\n## Per-pairing counts\n")
    out.append(
        "| Pairing | Condition | Games | A wins | Draws | B wins | Seconds/game |"
    )
    out.append("| --- | --- | --- | --- | --- | --- | --- |")
    for p in table["pairings"]:
        per = p["seconds"] / max(1, p["games"])
        out.append(
            f"| `{p['a']}` v `{p['b']}` | {p['condition']} | {p['games']} "
            f"| {p['a_wins']} | {p['draws']} | {p['b_wins']} | {per:.2f} |"
        )
    return "\n".join(out) + "\n"


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def resolve_players(names) -> list[Player]:
    unknown = [n for n in names if n not in REGISTRY]
    if unknown:
        raise SystemExit(f"unknown players {unknown}; registered: {sorted(REGISTRY)}")
    return [REGISTRY[n] for n in names]


def format_plan(cells) -> str:
    """One line per pairing: games to play and estimated CPU time."""
    rows: dict = {}
    for cell in cells:
        entry = rows.setdefault((cell.a.id, cell.b.id), [0, 0, 0.0])
        entry[0] += cell.games
        entry[1] += len(cell.missing)
        entry[2] += cell.cost_seconds
    lines = ["pairing                         wanted  missing  est. CPU-seconds"]
    for (a, b), (wanted, missing, cost) in rows.items():
        lines.append(f"{a + ' v ' + b:<30}{wanted:>8}{missing:>9}{cost:>18.0f}")
    total = sum(r[2] for r in rows.values())
    lines.append(f"total estimated CPU time: {total / 3600:.2f} h")
    return "\n".join(lines)


def build_parser() -> ArgumentParser:
    p = ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cache", type=Path, default=None, help="default: <out>/cache")
    p.add_argument("--block", default="dev", help=f"{tuple(BLOCKS)} or an integer id")
    p.add_argument("--players", nargs="+", default=list(DEFAULT_PLAYERS))
    p.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    p.add_argument(
        "--games",
        type=int,
        default=DEFAULT_GAMES,
        help="games per condition for pairings with no costly player",
    )
    p.add_argument(
        "--search-games",
        type=int,
        default=DEFAULT_SEARCH_GAMES,
        help="games per condition for pairings with a costly (ISMCTS) player",
    )
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    p.add_argument("--resamples", type=int, default=1000)
    p.add_argument("--plan", action="store_true", help="print the plan, play nothing")
    p.add_argument(
        "--report-only", action="store_true", help="rebuild the table from the cache"
    )
    p.add_argument(
        "--any-hashseed",
        action="store_true",
        help="allow PYTHONHASHSEED other than 0 (recorded per game)",
    )
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    players = resolve_players(args.players)
    for condition in args.conditions:
        if condition not in CONDITIONS:
            raise SystemExit(f"condition must be one of {CONDITIONS}")
    cache = Cache(args.cache or args.out / "cache")
    cells = plan(
        players, cache, args.conditions, args.block, args.games, args.search_games
    )
    if args.plan:
        print(format_plan(cells))
        return 0
    if not args.report_only:
        if os.environ.get("PYTHONHASHSEED") != "0" and not args.any_hashseed:
            raise SystemExit("run with PYTHONHASHSEED=0 (or pass --any-hashseed)")
        print(format_plan(cells), flush=True)
        run(cells, cache, args.workers)
    played = collect(
        players, cache, args.conditions, args.block, args.games, args.search_games
    )
    commit = ext._git_commit()
    table = build_table(
        players,
        played,
        args.block,
        args.resamples,
        meta={
            "table_commit": commit["commit"],
            "table_dirty": commit["dirty"],
            "python": platform.python_version(),
            "numpy": np.__version__,
            "games_per_condition": args.games,
            "search_games_per_condition": args.search_games,
            "conditions": list(args.conditions),
            "seed_space": LADDER_SPACE,
        },
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "ladder.json").write_text(json.dumps(table, indent=1))
    (args.out / "ladder.md").write_text(markdown(table))
    print(markdown(table))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
