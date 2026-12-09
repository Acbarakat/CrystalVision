"""extended.blocks (running totals) matches the original prefix rescans."""

import random

import pytest

pytest.importorskip("pettingzoo")

from crystalvision.simulation.learning.extended import blocks
from crystalvision.simulation.learning.harness import wilson


def _reference_blocks(results, size):
    out = []
    for start in range(0, len(results), size):
        chunk = results[start : start + size]
        done = [r for r in chunk if not r.get("aborted")]
        w = sum(r["won"] for r in done)
        rate, lo, hi = wilson(w, len(done))
        cum = [r for r in results[: start + len(chunk)] if not r.get("aborted")]
        cw = sum(r["won"] for r in cum)
        crate, clo, chi = wilson(cw, len(cum))
        out.append(
            {
                "games": f"{start + 1}-{start + len(chunk)}",
                "completed": len(done),
                "wins": w,
                "win_rate": rate,
                "ci95": [lo, hi],
                "cumulative_win_rate": crate,
                "cumulative_ci95": [clo, chi],
            }
        )
    return out


def test_blocks_match_the_prefix_rescan_reference():
    rng = random.Random(11)
    for _ in range(200):
        results = []
        for _ in range(rng.randrange(0, 120)):
            row = {"won": rng.random() < 0.55}
            if rng.random() < 0.1:
                row = {"won": False, "aborted": True}
            results.append(row)
        size = rng.choice((1, 2, 7, 50, 200))
        assert blocks(results, size) == _reference_blocks(results, size)
