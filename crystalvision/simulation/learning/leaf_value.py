"""Fit and calibrate the ISMCTS v2 leaf evaluator (issue #121, arm A3).

    PYTHONHASHSEED=0 PYTHONPATH=. SDL_VIDEODRIVER=dummy \\
        python -m crystalvision.simulation.learning.leaf_value \\
        --out /tmp/cv121/leaf --workers 12 --write

The evaluator (:class:`ismcts_v2.LeafEvaluator`) is a logistic model of
P(win) over public state features. It is fitted on logged game outcomes from
its own seed space (:data:`LEAF_SPACE`), disjoint from every protocol, ladder
and pilot space:

* **Games.** Per condition, ``games`` self-play games of the committed
  snapshot's epsilon-greedy linear policy (epsilon 0.1, the A2 rollout
  policy), both seats on the heuristic sub-decisions of #119 (as in every
  A1-A3 simulation). Game ``k`` of a condition has seed
  ``LEAF_SPACE + condition_index * 100,000 + k``, first player ``k mod 2``,
  decks ``extended.game_decks(condition, seed, k)``.
* **Rows.** Before every env step, the candidate features of the state from
  each seat's view, labelled 1 if that seat won the game. Games without a
  winner are dropped (counted).
* **Splits by game.** ``k mod 5`` 0-2 train, 3 validation, 4 test.
* **Fit.** Newton-IRLS logistic regression (L2 ``1e-4`` on the weights, not
  the bias) for both feature sets of ``ismcts_v2.LEAF_FEATURES``. The
  ``extended`` set is kept only if it lowers the *validation* log-loss of the
  symmetrised value by at least ``0.005``; otherwise ``base`` (the default
  named in the issue).
* **Report** (on the test split only, for the symmetrised value that the
  search uses): log-loss, Brier score, accuracy, a 10-bin reliability table
  and the expected calibration error, against a constant (base-rate)
  predictor.

``--write`` stores the evaluator with its fit report as
``learning/weights/ismcts_v2_leaf_value.json``.
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import extended as ext
from . import ismcts_v2 as v2
from . import phase2g as g

LEAF_SPACE = 520_000_000
CONDITION_STRIDE = 100_000
CONDITIONS = (
    "starter_mix",
    "random_opus1",
    "same_FFVII",
    "same_FFX",
    "same_FFXIII",
)
EPSILON = 0.1
L2 = 1e-4
EXTENDED_MIN_GAIN = 0.005
DEFAULT_GAMES = 2000
SPLITS = {0: "train", 1: "train", 2: "train", 3: "val", 4: "test"}


def game_seed(condition: str, k: int) -> int:
    return LEAF_SPACE + CONDITIONS.index(condition) * CONDITION_STRIDE + k


def split_of(k: int) -> str:
    return SPLITS[k % 5]


class _Recorder:
    """Delegates to ``policy`` and logs every state it is asked about."""

    def __init__(self, policy, rows: list) -> None:
        self.policy = policy
        self.rows = rows
        self.name = policy.name

    @property
    def training(self) -> bool:
        return False

    def choose_index(self, env, seat: int) -> int:
        game = env.game
        self.rows.append(
            (
                [v2.leaf_features(game, 0)[f] for f in v2.ALL_LEAF_FEATURES],
                [v2.leaf_features(game, 1)[f] for f in v2.ALL_LEAF_FEATURES],
            )
        )
        return self.policy.choose_index(env, seat)

    def observe_outcome(self, *_args, **_kwargs) -> None:
        return None


def play_logged_game(condition: str, k: int, snapshot_w) -> dict:
    """One epsilon-greedy snapshot self-play game with its logged states."""
    ext._setup()
    seed = game_seed(condition, k)
    weights = np.asarray(snapshot_w, dtype=np.float64)
    rows: list = []
    policies = [
        _Recorder(v2.EpsilonGreedyLinearPolicy(weights, EPSILON, seed * 31 + s), rows)
        for s in (0, 1)
    ]
    decks, pair, label = ext.game_decks(condition, seed, k)
    result = ext.play_game(
        decks,
        pair,
        policies,
        seed=seed,
        label=label,
        first_player=k % 2,
        reveal_mode="forget",
        sub_decisions="heuristic",
    )
    return {
        "condition": condition,
        "k": k,
        "seed": seed,
        "split": split_of(k),
        "aborted": result is None,
        "winner": None if result is None else result.winner,
        "steps": None if result is None else result.steps,
        "rows": rows,
    }


def _play_batch(args) -> list[dict]:
    condition, ks, snapshot_w = args
    return [play_logged_game(condition, k, snapshot_w) for k in ks]


def generate(games: int, snapshot_w, workers: int) -> list[dict]:
    tasks = []
    for condition in CONDITIONS:
        for start in range(0, games, 50):
            ks = list(range(start, min(games, start + 50)))
            tasks.append((condition, ks, list(map(float, snapshot_w))))
    if workers <= 0:
        batches = [_play_batch(t) for t in tasks]
    else:
        with ProcessPoolExecutor(workers) as pool:
            batches = list(pool.map(_play_batch, tasks))
    return [game for batch in batches for game in batch]


def dataset(records: list[dict]) -> dict:
    """Per split: ``x0``/``x1`` (each seat's view of every state, all
    candidate features) and ``y`` (1 if seat 0 won)."""
    out = {}
    for split in ("train", "val", "test"):
        x0, x1, y = [], [], []
        for r in records:
            if r["split"] != split or r["aborted"] or r["winner"] is None:
                continue
            for a, b in r["rows"]:
                x0.append(a)
                x1.append(b)
                y.append(1.0 if r["winner"] == 0 else 0.0)
        out[split] = {
            "x0": np.asarray(x0, dtype=np.float64).reshape(
                -1, len(v2.ALL_LEAF_FEATURES)
            ),
            "x1": np.asarray(x1, dtype=np.float64).reshape(
                -1, len(v2.ALL_LEAF_FEATURES)
            ),
            "y": np.asarray(y, dtype=np.float64),
        }
    return out


def _columns(features) -> list[int]:
    return [v2.ALL_LEAF_FEATURES.index(f) for f in features]


def fit_logistic(x: np.ndarray, y: np.ndarray, l2: float = L2, iters: int = 50):
    """Newton-IRLS logistic regression; returns ``(weights, bias)``."""
    n, d = x.shape
    a = np.hstack([np.ones((n, 1)), x])
    theta = np.zeros(d + 1)
    reg = np.full(d + 1, l2 * n)
    reg[0] = 0.0
    for _ in range(iters):
        z = a @ theta
        p = 1.0 / (1.0 + np.exp(-z))
        grad = a.T @ (p - y) + reg * theta
        hess = (a * (p * (1 - p))[:, None]).T @ a + np.diag(reg)
        step = np.linalg.solve(hess, grad)
        theta -= step
        if np.max(np.abs(step)) < 1e-10:
            break
    return theta[1:], float(theta[0])


def symmetric_value(evaluator: v2.LeafEvaluator, x0, x1) -> np.ndarray:
    """P(seat 0 wins) of the symmetrised evaluator on feature rows."""
    cols = _columns(evaluator.features)
    p0 = 1.0 / (1.0 + np.exp(-(x0[:, cols] @ evaluator.weights + evaluator.bias)))
    p1 = 1.0 / (1.0 + np.exp(-(x1[:, cols] @ evaluator.weights + evaluator.bias)))
    return 0.5 * (p0 + 1.0 - p1)


def metrics(p: np.ndarray, y: np.ndarray, bins: int = 10) -> dict:
    """Log-loss, Brier, accuracy, reliability table and ECE of P(win)."""
    eps = 1e-12
    q = np.clip(p, eps, 1 - eps)
    n = len(y)
    out = {
        "rows": int(n),
        "log_loss": float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))),
        "brier": float(np.mean((p - y) ** 2)),
        "accuracy": float(np.mean((p >= 0.5) == (y == 1.0))),
        "base_rate": float(np.mean(y)),
    }
    table, ece = [], 0.0
    index = np.minimum((p * bins).astype(int), bins - 1)
    for b in range(bins):
        mask = index == b
        count = int(mask.sum())
        if count == 0:
            table.append({"bin": [b / bins, (b + 1) / bins], "rows": 0})
            continue
        pred = float(p[mask].mean())
        obs = float(y[mask].mean())
        ece += count / n * abs(obs - pred)
        table.append(
            {
                "bin": [b / bins, (b + 1) / bins],
                "rows": count,
                "mean_predicted": pred,
                "observed": obs,
            }
        )
    out["ece"] = float(ece)
    out["reliability"] = table
    return out


def _both_views(split: dict):
    """Rows from both seats' views (labels flipped for seat 1)."""
    x = np.vstack([split["x0"], split["x1"]])
    y = np.concatenate([split["y"], 1.0 - split["y"]])
    return x, y


def fit(data: dict) -> dict:
    """Fit both feature sets, pick one on validation, report on test."""
    x_train, y_train = _both_views(data["train"])
    candidates = {}
    for name, features in v2.LEAF_FEATURES.items():
        weights, bias = fit_logistic(x_train[:, _columns(features)], y_train)
        evaluator = v2.LeafEvaluator(features, weights, bias)
        val = data["val"]
        candidates[name] = {
            "evaluator": evaluator,
            "val": metrics(symmetric_value(evaluator, val["x0"], val["x1"]), val["y"]),
        }
    gain = (
        candidates["base"]["val"]["log_loss"]
        - candidates["extended"]["val"]["log_loss"]
    )
    chosen = "extended" if gain >= EXTENDED_MIN_GAIN else "base"
    evaluator = candidates[chosen]["evaluator"]
    report = {"feature_set": chosen, "extended_val_gain": float(gain)}
    for split in ("train", "val", "test"):
        part = data[split]
        report[split] = metrics(
            symmetric_value(evaluator, part["x0"], part["x1"]), part["y"]
        )
    test = data["test"]
    rate = float(np.mean(y_train))  # 0.5 by construction (both views)
    report["test_constant"] = metrics(np.full(len(test["y"]), rate), test["y"])
    report["candidates_val"] = {k: v["val"] for k, v in candidates.items()}
    report["candidate_weights"] = {
        k: {
            "features": list(v["evaluator"].features),
            "weights": [float(w) for w in v["evaluator"].weights],
            "bias": v["evaluator"].bias,
        }
        for k, v in candidates.items()
    }
    return {"evaluator": evaluator, "report": report}


def build_parser() -> ArgumentParser:
    p = ArgumentParser("Fit the ISMCTS v2 leaf evaluator (issue #121)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--games", type=int, default=DEFAULT_GAMES, help="per condition")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--snapshot", type=Path, default=g.DEFAULT_SNAPSHOT)
    p.add_argument(
        "--write",
        action="store_true",
        help=f"store the evaluator as learning/weights/{v2.LEAF_VALUE_FILE}",
    )
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    snapshot_w, provenance = g.load_snapshot(
        args.snapshot, "weights_avg", arm=g.SNAPSHOT_ARM
    )
    start = time.perf_counter()
    records = generate(args.games, snapshot_w, args.workers)
    seconds = time.perf_counter() - start
    data = dataset(records)
    result = fit(data)
    evaluator = result["evaluator"]
    report = result["report"]
    games = {
        "played": len(records),
        "aborted": sum(r["aborted"] for r in records),
        "no_winner": sum(
            1 for r in records if not r["aborted"] and r["winner"] is None
        ),
        "rows_per_split": {k: int(len(v["y"])) for k, v in data.items()},
        "mean_steps": float(np.mean([r["steps"] for r in records if r["steps"]])),
        "seconds": seconds,
    }
    evaluator.meta = {
        "issue": 121,
        "fit": {
            "data": {
                "space": LEAF_SPACE,
                "game_seed": "LEAF_SPACE + condition_index*100_000 + k",
                "conditions": list(CONDITIONS),
                "games_per_condition": args.games,
                "first_player": "k mod 2",
                "policy": f"committed snapshot weights_avg, epsilon-greedy ({EPSILON}), "
                "both seats, policy seed game_seed*31 + seat",
                "sub_decisions": "heuristic (both seats)",
                "rows": "every env step, both seats' views, label = that seat won",
                "splits": "k mod 5: 0-2 train, 3 validation, 4 test",
                "snapshot": provenance,
            },
            "method": f"Newton-IRLS logistic regression, L2 {L2} (weights only); "
            f"extended set kept if validation log-loss gain >= {EXTENDED_MIN_GAIN}",
            "value": "P(seat 0 wins) = (p(seat 0) + 1 - p(seat 1)) / 2",
            "games": games,
            **report,
        },
        "commit": ext._git_commit(),
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    text = json.dumps(evaluator.to_json(), indent=1, sort_keys=True) + "\n"
    (args.out / v2.LEAF_VALUE_FILE).write_text(text)
    if args.write:
        (v2.WEIGHTS / v2.LEAF_VALUE_FILE).write_text(text)
    summary = {
        "feature_set": report["feature_set"],
        "extended_val_gain": report["extended_val_gain"],
        "test_log_loss": report["test"]["log_loss"],
        "test_constant_log_loss": report["test_constant"]["log_loss"],
        "test_brier": report["test"]["brier"],
        "test_ece": report["test"]["ece"],
        "games": games,
    }
    print(json.dumps(summary, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
