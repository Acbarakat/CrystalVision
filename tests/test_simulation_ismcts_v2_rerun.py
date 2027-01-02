"""The rerun of ISMCTS v2 (issue #121): its registration and the ladder check."""

import json

import pytest

pytest.importorskip("lupa")

from crystalvision.simulation.learning import ladder  # noqa: E402
from crystalvision.simulation.learning import phase_ismcts_v2 as pv2  # noqa: E402
from crystalvision.simulation.learning import (  # noqa: E402
    phase_ismcts_v2_rerun as rerun,
)


def test_rerun_registration():
    assert rerun.SEEDS == (37, 38, 39)
    assert rerun.REGISTRATION.seeds == rerun.SEEDS
    assert rerun.REGISTRATION.time_iterations == {"A2_time": 32, "A3_time": 60}
    args = pv2.build_parser(rerun.REGISTRATION).parse_args(["--out", "x"])
    assert args.seeds == [37, 38, 39] and args.games_per_order == 50
    # Fresh games: above every game of the #121 registration, and fresh pilots.
    old_top = pv2.holdout_seed(
        max(pv2.SEEDS), pv2.OPPONENT_SEEDS - 1, pv2.GAMES_PER_ORDER - 1
    )
    assert pv2.holdout_seed(min(rerun.SEEDS), 0, 0) > old_top
    assert rerun.PILOT_OFFSET > 100_000 + 40  # #121 used offsets 0 and 100,000
    assert len(rerun.LADDER_PLAYERS) == 15
    assert len(ladder.resolve_players(rerun.LADDER_PLAYERS)) == 15


def test_games_are_refused_until_the_equal_time_counts_are_fixed(tmp_path):
    unfixed = pv2.Registration(rerun.SEEDS, {"A2_time": None, "A3_time": None})
    with pytest.raises(SystemExit):
        pv2.main(["--out", str(tmp_path), "--stages", "games"], unfixed)
    assert not (tmp_path / "games").exists()


def test_the_registered_counts_and_seeds_are_played(tmp_path, monkeypatch):
    monkeypatch.setattr(pv2, "OPPONENT_SEEDS", 1)
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    registration = pv2.Registration((37,), {"A2_time": 2, "A3_time": 3})
    out = tmp_path / "run"
    argv = ["--out", str(out), "--conditions", "same_FFVII", "--games-per-order"]
    argv += ["1", "--arms", "A3_time", "--workers", "0"]
    argv += ["--stages", "games", "replay", "analyze"]
    assert pv2.main(argv, registration) == 0
    analysis = json.loads((out / "analysis.json").read_text())
    assert analysis["arms"]["A3_time"]["iterations"] == 3
    assert analysis["eval_spec"]["time_iterations"] == {"A2_time": 2, "A3_time": 3}
    path = out / "games" / "A3_time" / "same_FFVII-seed37.games.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["game_seed"] for r in records] == [637_000_000, 637_000_000]
    for r in records:
        search = r["search"]
        done = search["iterations"] + search.get("iterations_skipped", 0)
        assert done == 3 * search["searches"]


def test_ladder_check_replays_cached_games_and_finds_a_changed_one(tmp_path):
    players = ladder.resolve_players(["random", "bd_init"])
    cache = ladder.Cache(tmp_path / "cache")
    cells = ladder.plan(players, cache, ["same_FFVII"], "heldout", 4, 4)
    ladder.run(cells, cache, workers=0, progress=None)
    result = rerun.ladder_check(cache.root, players, ["same_FFVII"], workers=0)
    assert result["checked"] == 3 and result["all_match"]  # two mirrors and a pair
    only = rerun.ladder_check(
        cache.root, players, ["same_FFVII"], only=("bd_init",), workers=0
    )
    assert only["checked"] == 2

    path = cache.path(players[0], players[1], "same_FFVII", "heldout")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["steps"] += 1
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    changed = rerun.ladder_check(cache.root, players, ["same_FFVII"], workers=0)
    assert changed["matched"] == 2 and not changed["all_match"]
    assert [list(c["differs"]) for c in changed["games"] if not c["match"]] == [
        ["steps"]
    ]
