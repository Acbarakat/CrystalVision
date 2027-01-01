"""Rating maths of the benchmark ladder (issue #120): no engine, no I/O.

``scores`` is a mapping ``(i, j) -> (score_i, n)`` over player indices with
``i < j``: ``score_i`` is player ``i``'s wins plus half its draws in ``n``
games against ``j`` (so ``j`` scored ``n - score_i``). Mirrors (``i == j``)
carry no rating information and are ignored by the fit.

* :func:`bradley_terry` fits strengths by the MM algorithm (Hunter 2004) with
  a small symmetric prior so unbeaten players stay finite, and
  :func:`elo_scale` puts them on the usual 400 / log10 scale.
* :func:`bootstrap_ratings` resamples every (pairing, condition) cell's games
  (win / draw / loss multinomial) and refits.
* :func:`find_cycles` lists significant three-player cycles, the simplest
  non-transitivity an Elo number would hide.
"""

from __future__ import annotations

import itertools
import math

from .lazy import np

ELO_SCALE = 400.0 / math.log(10.0)
# Virtual games per observed pairing, split evenly (one half win each side
# for a single game): keeps the fit finite for a player that never lost.
PRIOR_GAMES = 0.5


def wilson_score(
    score: float, n: float, z: float = 1.959964
) -> tuple[float, float, float]:
    """(rate, low, high): Wilson interval for ``score`` / ``n`` (draws as
    half a win, so ``score`` may be a half-integer)."""
    if n <= 0:
        return 0.0, 0.0, 1.0
    p = score / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(max(p * (1 - p) / n + z * z / (4 * n * n), 0.0)) / denom
    return p, max(0.0, centre - half), min(1.0, centre + half)


def bradley_terry(
    scores: dict, players: int, prior: float = PRIOR_GAMES, tol: float = 1e-12
) -> np.ndarray:
    """Bradley-Terry strengths ``pi`` (geometric mean 1) of ``players``.

    ``P(i beats j) = pi_i / (pi_i + pi_j)``. A player with no games against
    anyone else is unrated (``nan``); the observed games must connect every
    rated player, otherwise their relative strength is undefined.
    """
    wins = np.zeros(players)
    games = np.zeros((players, players))
    for (i, j), (score, n) in scores.items():
        if i == j or n <= 0:
            continue
        wins[i] += score
        wins[j] += n - score
        games[i, j] += n
        games[j, i] += n
    rated = games.sum(axis=1) > 0
    if prior:
        observed = games > 0
        games = games + prior * observed
        wins = wins + (prior / 2) * observed.sum(axis=1)
    pi = np.ones(players)
    for _ in range(100_000):
        denom = games / (pi[:, None] + pi[None, :])
        new = np.where(rated, wins / np.maximum(denom.sum(axis=1), 1e-300), 1.0)
        new[rated] /= math.exp(np.log(new[rated]).mean())
        if np.max(np.abs(np.log(new[rated]) - np.log(pi[rated]))) < tol:
            pi = new
            break
        pi = new
    out = np.where(rated, pi, np.nan)
    return out


def elo_scale(pi: np.ndarray, anchor: int | None = None) -> np.ndarray:
    """Elo-style ratings of strengths ``pi``; ``anchor`` (a player index) is
    0, otherwise the mean of the rated players is."""
    ratings = ELO_SCALE * np.log(pi)
    if anchor is not None and not math.isnan(ratings[anchor]):
        return ratings - ratings[anchor]
    return ratings - np.nanmean(ratings)


def rate(scores: dict, players: int, anchor: int | None = None) -> np.ndarray:
    return elo_scale(bradley_terry(scores, players), anchor)


def bootstrap_ratings(
    cells: dict,
    players: int,
    anchor: int | None = None,
    resamples: int = 1000,
    seed: int = 0,
) -> np.ndarray:
    """``(resamples, players)`` ratings refit on resampled games.

    ``cells`` maps ``(i, j, condition) -> (wins_i, draws, losses_i)``; each
    cell's games are redrawn as a multinomial of its own size and rates, so
    a pairing with more conditions or games is resampled as such.
    """
    rng = np.random.default_rng(seed)
    keys = [k for k in sorted(cells, key=str) if k[0] != k[1]]
    counts = np.array([cells[k] for k in keys], dtype=float)
    totals = counts.sum(axis=1)
    out = np.full((resamples, players), np.nan)
    for r in range(resamples):
        scores: dict = {}
        for k, row, n in zip(keys, counts, totals):
            if n <= 0:
                continue
            draw = rng.multinomial(int(n), row / n)
            score, total = scores.get((k[0], k[1]), (0.0, 0))
            scores[(k[0], k[1])] = (score + draw[0] + draw[1] / 2, total + int(n))
        out[r] = rate(scores, players, anchor)
    return out


def rating_intervals(samples: np.ndarray, level: float = 0.95) -> np.ndarray:
    """``(players, 2)`` percentile interval of bootstrap ``samples``."""
    tail = (1 - level) / 2 * 100
    return np.stack(
        [
            np.nanpercentile(samples, tail, axis=0),
            np.nanpercentile(samples, 100 - tail, axis=0),
        ],
        axis=1,
    )


def find_cycles(matrix: dict, players: int) -> list[tuple[int, int, int]]:
    """Three-player cycles ``i > j > k > i`` whose three edges all exclude
    0.5 (Wilson 95%). ``matrix`` maps ``(i, j) -> (score_i, n)`` for either
    orientation; each cycle is listed once, starting at its lowest index."""

    def beats(i: int, j: int) -> bool:
        if (i, j) in matrix:
            score, n = matrix[(i, j)]
        elif (j, i) in matrix:
            other, n = matrix[(j, i)]
            score = n - other
        else:
            return False
        return n > 0 and wilson_score(score, n)[1] > 0.5

    cycles = []
    for i, j, k in itertools.combinations(range(players), 3):
        for a, b, c in ((i, j, k), (i, k, j)):
            if beats(a, b) and beats(b, c) and beats(c, a):
                cycles.append((a, b, c))
    return cycles
