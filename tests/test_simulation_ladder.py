"""Benchmark ladder (#120): schedule, cache, ratings, table checks."""

import json
import math
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("pettingzoo")
pytest.importorskip("lupa")

from crystalvision.simulation.learning import ladder as L  # noqa: E402
from crystalvision.simulation.learning import ladder_ratings as lr  # noqa: E402

R = L.REGISTRY


def _players(*names):
    return [R[n] for n in names]


# ----------------------------------------------------------------------
# Ratings maths
# ----------------------------------------------------------------------
def _expected_scores(strengths, n):
    """Exact expected scores of a Bradley-Terry world."""
    scores = {}
    for i in range(len(strengths)):
        for j in range(i + 1, len(strengths)):
            p = strengths[i] / (strengths[i] + strengths[j])
            scores[(i, j)] = (p * n, n)
    return scores


def test_bradley_terry_recovers_strengths():
    true = np.array([1.0, 2.0, 4.0, 8.0])
    pi = lr.bradley_terry(_expected_scores(true, 100_000), 4, prior=0.0)
    assert np.allclose(pi / pi[0], true / true[0], rtol=1e-6)
    ratings = lr.rate(_expected_scores(true, 100_000), 4, anchor=0)
    assert ratings[0] == pytest.approx(0.0)
    assert ratings[1] == pytest.approx(400 * math.log10(2), abs=0.01)


def test_bradley_terry_unbeaten_player_stays_finite():
    scores = {(0, 1): (0.0, 40), (0, 2): (0.0, 40), (1, 2): (20.0, 40)}
    ratings = lr.rate(scores, 3, anchor=0)
    assert np.all(np.isfinite(ratings))
    assert ratings[1] > 0 and ratings[2] > 0


def test_unrated_player_and_mirror_are_ignored():
    scores = {(0, 1): (30.0, 40), (0, 0): (20.0, 40)}
    ratings = lr.rate(scores, 3, anchor=0)
    assert math.isnan(ratings[2])
    assert ratings[1] < 0  # player 0 won 30 of 40


def test_bootstrap_interval_covers_estimate_and_shrinks_with_games():
    def interval(n):
        scores = {(0, 1): (0.7 * n, n), (1, 2): (0.7 * n, n), (0, 2): (0.9 * n, n)}
        cells = {k + ("c",): (v[0], 0, v[1] - v[0]) for k, v in scores.items()}
        samples = lr.bootstrap_ratings(cells, 3, anchor=2, resamples=200, seed=1)
        low, high = lr.rating_intervals(samples)[0]
        point = lr.rate(scores, 3, anchor=2)[0]
        assert low < point < high
        return high - low

    assert interval(400) < interval(40)


def test_find_cycles_flags_only_significant_cycles():
    rps = {(0, 1): (180, 200), (1, 2): (180, 200), (2, 0): (180, 200)}
    assert lr.find_cycles(rps, 3) == [(0, 1, 2)]
    chain = {(0, 1): (180, 200), (1, 2): (180, 200), (0, 2): (190, 200)}
    assert lr.find_cycles(chain, 3) == []
    noisy = {(0, 1): (11, 20), (1, 2): (11, 20), (2, 0): (11, 20)}
    assert lr.find_cycles(noisy, 3) == []  # edges inside the CI of 0.5


# ----------------------------------------------------------------------
# Schedule and seed spaces
# ----------------------------------------------------------------------
def test_ladder_space_is_disjoint_from_recorded_spaces():
    seeds = []
    for block in L.BLOCKS:
        for condition in L.CONDITIONS:
            low = L.seed_base(condition, block)
            seeds.append((low, low + L.CONDITION_STRIDE))
    assert min(low for low, _ in seeds) == L.LADDER_SPACE
    for low, high in seeds:
        for rec_low, rec_high in L.RECORDED_SPACES:
            assert high <= rec_low or low >= rec_high
    # Cells never overlap each other.
    seeds.sort()
    assert all(a[1] <= b[0] for a, b in zip(seeds, seeds[1:]))
    # Disjoint from the spaces the learning modules actually use.
    from crystalvision.simulation.learning import phase_subdecisions as sd

    assert all(L.LADDER_SPACE > s + 5 * sd.CONDITION_STRIDE for s in sd.SPACES.values())


def test_schedule_balances_seat_and_first_player_in_duplicates():
    games = [L.schedule("starter_mix", "dev", i) for i in range(8)]
    for k in range(0, 8, 2):
        first, second = games[k], games[k + 1]
        assert first["seed"] == second["seed"]
        assert first["deck_index"] == second["deck_index"]
        assert first["first_player"] == second["first_player"]
        assert {first["a_seat"], second["a_seat"]} == {0, 1}
    for k in range(0, 8, 4):
        combos = {(g["a_seat"], g["first_player"]) for g in games[k : k + 4]}
        assert combos == {(0, 0), (0, 1), (1, 0), (1, 1)}


def test_schedule_is_pairing_independent_and_mirrors_get_own_seeds():
    plain = [L.schedule("same_FFX", "dev", i) for i in range(40)]
    assert plain == [L.schedule("same_FFX", "dev", i) for i in range(40)]
    mirror = [L.schedule("same_FFX", "dev", i, mirror=True) for i in range(40)]
    assert len({g["seed"] for g in mirror}) == 40
    assert not {g["seed"] for g in mirror} & {g["seed"] for g in plain}
    assert L.schedule("same_FFX", "heldout", 0)["seed"] != plain[0]["seed"]


def test_games_must_be_a_balanced_multiple():
    assert L.check_games(8) == 8
    for bad in (3, 6, -4, L.MAX_GAMES_PER_CONDITION + 4):
        with pytest.raises(ValueError):
            L.check_games(bad)


# ----------------------------------------------------------------------
# Players
# ----------------------------------------------------------------------
def test_version_hash_tracks_play_not_labels():
    snap = R["snapshot_det"]
    assert replace(snap, id="other", note="x", mirror=False).version == snap.version
    assert replace(snap, sub_decisions="heuristic").version != snap.version
    assert R["snapshot_heur"].version != snap.version
    assert R["ismcts10"].version != R["ismcts25"].version
    assert len({p.key for p in R.values()}) == len(R)


def test_version_hash_covers_weights_file(monkeypatch):
    before = R["snapshot_det"].version
    monkeypatch.setattr(L, "weights_sha256", lambda name: "0" * 64)
    assert R["snapshot_det"].version != before


def test_every_default_player_is_registered_and_buildable():
    assert set(L.DEFAULT_PLAYERS) <= set(R)
    assert set(L.EXPECTED_ORDER) <= set(L.DEFAULT_PLAYERS)
    for name in L.DEFAULT_PLAYERS:
        policy = L.make_policy(R[name], 7)
        assert hasattr(policy, "choose_index") and hasattr(policy, "observe_outcome")
    with pytest.raises(ValueError):
        L.make_policy(replace(R["random"], kind="nonsense"), 0)


def test_ismcts_rows_keep_verify_and_reveal_forget():
    for name in ("ismcts10", "ismcts25", "ismcts50", "ismcts50_heur", "ismcts100"):
        policy = L.make_policy(R[name], 3)
        assert policy.verify is True
        assert policy.early_stop is True
        assert policy.reveal_mode == "forget"
        assert policy.iterations == R[name].iterations
        assert not policy.training


def test_invalid_players_are_rejected():
    with pytest.raises(ValueError):
        L.Player("x", "random", sub_decisions="nonsense")
    with pytest.raises(ValueError):
        L.Player("a@b", "random")
    with pytest.raises(ValueError):
        L.Player("x", "ismcts")
    with pytest.raises(ValueError):
        L.Player("x", "linear_q")


def test_new_policy_kind_can_be_registered(monkeypatch):
    monkeypatch.setitem(L.POLICY_KINDS, "always_first", lambda player, seed: seed)
    custom = L.Player("custom", "always_first")
    assert L.make_policy(custom, 5) == 5


# ----------------------------------------------------------------------
# Cache: a new player plays only its new pairings
# ----------------------------------------------------------------------
class _Counter:
    """Wraps ladder.play_one to record every game played."""

    def __init__(self, monkeypatch):
        self.calls = []
        real = L.play_one

        def counted(a, b, condition, block, index):
            self.calls.append((a.id, b.id, condition, index))
            return real(a, b, condition, block, index)

        monkeypatch.setattr(L, "play_one", counted)


def _play(players, cache, conditions=("same_FFVII",), games=4, search_games=4):
    cells = L.plan(players, cache, conditions, "dev", games, search_games)
    L.run(cells, cache, workers=0, progress=None)
    return cells


def test_adding_a_player_plays_only_its_new_pairings(tmp_path, monkeypatch):
    cache = L.Cache(tmp_path)
    counter = _Counter(monkeypatch)
    old = _players("random", "bd_init")
    _play(old, cache)
    pairs_old = {frozenset((a, b)) for a, b, _c, _i in counter.calls}
    assert pairs_old == {
        frozenset(("random",)),
        frozenset(("bd_init",)),
        frozenset(("random", "bd_init")),
    }
    assert len(counter.calls) == 3 * 4

    counter.calls.clear()
    new = old + _players("snapshot_det")
    cells = L.plan(new, cache, ("same_FFVII",), "dev", 4, 4)
    assert {(c.a.id, c.b.id) for c in cells if c.missing} == {
        ("snapshot_det", "snapshot_det"),
        ("bd_init", "snapshot_det"),
        ("random", "snapshot_det"),
    } or {frozenset((c.a.id, c.b.id)) for c in cells if c.missing} == {
        frozenset(("snapshot_det",)),
        frozenset(("bd_init", "snapshot_det")),
        frozenset(("random", "snapshot_det")),
    }
    _play(new, cache)
    assert len(counter.calls) == 3 * 4
    assert all("snapshot_det" in (a, b) for a, b, _c, _i in counter.calls)

    counter.calls.clear()
    _play(new, cache)  # nothing left to play
    assert counter.calls == []


def test_more_games_play_only_the_extra_indices(tmp_path, monkeypatch):
    cache = L.Cache(tmp_path)
    counter = _Counter(monkeypatch)
    players = _players("random", "bd_init")
    _play(players, cache, games=4)
    counter.calls.clear()
    _play(players, cache, games=8)
    assert {i for *_rest, i in counter.calls} == {4, 5, 6, 7}


def test_new_version_of_a_player_replays_its_pairings(tmp_path, monkeypatch):
    cache = L.Cache(tmp_path)
    counter = _Counter(monkeypatch)
    base = _players("random", "bd_init")
    _play(base, cache)
    counter.calls.clear()
    changed = [base[0], replace(base[1], sub_decisions="heuristic")]
    _play(changed, cache)
    # Both pairings of the changed player: against random, and its mirror.
    assert len(counter.calls) == 2 * 4


def test_cut_off_line_is_played_again(tmp_path, monkeypatch):
    cache = L.Cache(tmp_path)
    counter = _Counter(monkeypatch)
    players = _players("random")
    _play(players, cache)
    path = cache.path(players[0], players[0], "same_FFVII", "dev")
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:-1]) + "\n" + lines[-1][:20])
    counter.calls.clear()
    _play(players, cache)
    assert [i for *_rest, i in counter.calls] == [3]
    assert sorted(cache.load(players[0], players[0], "same_FFVII", "dev")) == [
        0,
        1,
        2,
        3,
    ]


def test_pairing_is_cached_once_for_either_order(tmp_path):
    cache = L.Cache(tmp_path)
    a, b = R["random"], R["bd_init"]
    assert cache.path(a, b, "same_FFX", "dev") == cache.path(b, a, "same_FFX", "dev")
    assert cache.path(a, b, "same_FFX", "dev") != cache.path(
        a, b, "same_FFX", "heldout"
    )
    assert cache.path(a, b, "same_FFX", "dev") != cache.path(a, b, "same_FFVII", "dev")


def test_search_pairings_use_search_game_count():
    cells = L.plan(
        _players("random", "ismcts10"),
        L.Cache("/nonexistent"),
        ("same_FFX",),
        "dev",
        8,
        4,
    )
    wanted = {(c.a.id, c.b.id): c.games for c in cells}
    assert wanted[("random", "random")] == 8
    assert wanted[("ismcts10", "random")] == 4
    assert ("ismcts10", "ismcts10") not in wanted  # search rows have no mirror


def test_a_slow_player_of_any_kind_uses_the_search_game_count():
    slow = L.Player("slow_probe", "random", seconds=30.0)
    assert slow.costly and not slow.searching
    assert slow.version == L.Player("slow_probe", "random").version  # label only
    cells = L.plan(
        [R["random"], slow], L.Cache("/nonexistent"), ("same_FFX",), "dev", 8, 4
    )
    wanted = {(c.a.id, c.b.id): c.games for c in cells}
    assert wanted[("random", "slow_probe")] == 4
    assert wanted[("random", "random")] == 8
    assert cells[0].cost_seconds >= 0


# ----------------------------------------------------------------------
# Games
# ----------------------------------------------------------------------
def test_game_record_is_deterministic_and_oriented(tmp_path):
    a, b = L.canonical(R["random"], R["bd_init"])
    first = L.play_one(a, b, "same_FFVII", "dev", 1)
    again = L.play_one(a, b, "same_FFVII", "dev", 1)
    for key in ("a_won", "b_won", "draw", "steps", "turns", "seed", "a_seat"):
        assert first[key] == again[key]
    assert first["a_won"] != first["b_won"] or first["draw"]
    assert first["pythonhashseed"] is None or isinstance(first["pythonhashseed"], str)
    swapped = L.play_one(a, b, "same_FFVII", "dev", 0)
    assert swapped["seed"] == first["seed"]  # duplicate: same game seed
    assert swapped["a_seat"] != first["a_seat"]


def test_sub_decision_modes_reach_the_game():
    det, heur = R["snapshot_det"], R["snapshot_heur"]
    a, b = L.canonical(det, heur)
    record = L.play_one(a, b, "same_FFVII", "dev", 0)
    seats = record["sub_decisions"]
    assert seats["targets"][record["a_seat"]] == a.describe()["targets"]
    assert seats["targets"][1 - record["a_seat"]] == b.describe()["targets"]
    assert seats["payments"][record["a_seat"]] == a.describe()["payments"]


def test_ismcts_games_verify_every_search(monkeypatch):
    tiny = L.Player("ismcts_tiny", "ismcts", iterations=2)
    a, b = L.canonical(tiny, R["random"])
    record = L.play_one(a, b, "same_FFVII", "dev", 0)
    stats = record["a_search"] if a is tiny else record["b_search"]
    assert stats["searches"] > 0
    assert stats["verified_searches"] == stats["searches"]
    assert stats["contamination"] == 0


# ----------------------------------------------------------------------
# Table: ratings, calibration and order checks on synthetic games
# ----------------------------------------------------------------------
def _rec(index, a_won, draw=False, a_seat=None, first=None):
    a_seat = index % 2 if a_seat is None else a_seat
    first = (index // 2) % 2 if first is None else first
    return {
        "index": index,
        "aborted": False,
        "a_won": a_won,
        "b_won": not a_won and not draw,
        "draw": draw,
        "truncated": False,
        "a_seat": a_seat,
        "first_player": first,
        "seconds": 1.0,
        "commit": "abc",
        "pythonhashseed": "0",
    }


def _cells(players, rates, games=200, conditions=("same_FFX", "same_FFVII")):
    """``rates[(a, b)]`` is a's score against b; mirrors default to 0.5."""
    cells = {}
    for a, b in L.pairing_list(players):
        rate = 0.5 if a.id == b.id else rates[(a.id, b.id)]
        for condition in conditions:
            wins = round(rate * games)
            rows = [_rec(i, i < wins) for i in range(games)]
            cells[(a.id, b.id, condition)] = rows
    return cells


def _world(order_ok=True, mirror=0.5):
    players = _players("random", "bd_init", "snapshot_det", "ismcts50")
    strength = {"random": 1, "bd_init": 8, "snapshot_det": 20, "ismcts50": 40}
    if not order_ok:
        strength["ismcts50"] = 10
    rates = {}
    for a, b in L.pairing_list(players):
        if a.id != b.id:
            for x, y in ((a, b), (b, a)):
                rates[(x.id, y.id)] = strength[x.id] / (strength[x.id] + strength[y.id])
    # pairing_list orders by key; supply the rate for whichever side is a
    cells = _cells(players, rates)
    if mirror != 0.5:
        for (a, b, c), rows in cells.items():
            if a == b == "snapshot_det":
                wins = round(mirror * len(rows))
                cells[(a, b, c)] = [_rec(i, i < wins) for i in range(len(rows))]
    return players, cells


def test_table_reproduces_order_and_calibration():
    players, cells = _world()
    table = L.build_table(players, cells, "dev", resamples=100)
    assert table["order_check"]["status"] == "pass"
    assert table["order_check"]["all_direct_significant"]
    for step in table["order_check"]["steps"]:
        assert step["p_ordered"] > 0.95
        assert step["gap_ci95"][0] < step["rating_gap"] < step["gap_ci95"][1]
    assert table["calibration"]["status"] == "pass"
    assert [r["player"] for r in table["ratings"]] == [
        "ismcts50",
        "snapshot_det",
        "bd_init",
        "random",
    ]
    anchor = next(r for r in table["ratings"] if r["player"] == "random")
    assert anchor["rating"] == 0
    assert table["cycles"] == []
    json.dumps(table)  # the table is plain JSON
    text = L.markdown(table)
    assert "Order `ismcts50` > `snapshot_det`" in text and "PASS" in text


def test_table_flags_a_broken_order():
    players, cells = _world(order_ok=False)
    table = L.build_table(players, cells, "dev", resamples=50)
    assert table["order_check"]["status"] == "fail"
    assert not table["order_check"]["pass"]


def test_table_flags_a_biased_mirror():
    players, cells = _world(mirror=0.65)
    table = L.build_table(players, cells, "dev", resamples=50)
    assert table["calibration"]["status"] == "fail"
    assert table["calibration"]["mirrors"]["snapshot_det"]["within_ci"] is False


def test_checks_are_incomplete_without_their_players():
    players = _players("random", "bd_init")
    rates = {("random", "bd_init"): 0.1, ("bd_init", "random"): 0.9}
    cells = _cells(players, rates)
    # canonical order decides which side is "a"; use the pairing's own key
    a, b = L.canonical(*players)
    cells = {
        k: v for k, v in cells.items() if k[0] == k[1] or (k[0], k[1]) == (a.id, b.id)
    }
    table = L.build_table(players, cells, "dev", resamples=20)
    assert table["order_check"]["status"] == "incomplete"
    assert table["calibration"]["status"] == "incomplete"
    assert table["calibration"]["missing"] == ["snapshot_det"]


def test_table_reports_non_transitivity():
    players = _players("random", "bd_init", "snapshot_det")
    ids = [p.id for p in players]
    rates = {}
    cycle = {ids[0]: ids[1], ids[1]: ids[2], ids[2]: ids[0]}  # x beats cycle[x]
    for x, y in cycle.items():
        rates[(x, y)] = 0.8
        rates[(y, x)] = 0.2
    table = L.build_table(players, _cells(players, rates), "dev", resamples=20)
    assert len(table["cycles"]) == 1
    assert sorted(table["cycles"][0]) == sorted(ids)


def test_table_records_seat_split_safety_and_provenance():
    players, cells = _world()
    cells[("random", "random", "same_FFX")][0]["truncated"] = True
    table = L.build_table(
        players, cells, "heldout", resamples=20, meta={"table_commit": "deadbeef"}
    )
    assert table["block"] == "heldout"
    assert table["safety"]["truncated"] == 1
    assert table["provenance"]["commits"] == ["abc"]
    assert table["provenance"]["pythonhashseeds"] == ["0"]
    assert table["provenance"]["table_commit"] == "deadbeef"
    split = table["seat_split"]["random"]
    assert {"went_first", "went_second", "seat0", "seat1"} <= set(split)
    assert split["went_first"]["games"] + split["went_second"]["games"] > 0
    assert "HELD-OUT" in L.markdown(table)
    counts = [p for p in table["pairings"] if p["a"] == "bd_init"]
    assert all(p["a_wins"] + p["draws"] + p["b_wins"] == p["games"] for p in counts)


def test_main_plans_without_playing(tmp_path, capsys):
    code = L.main(
        [
            "--out",
            str(tmp_path),
            "--plan",
            "--players",
            "random",
            "ismcts10",
            "--games",
            "8",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "random v random" in out and "ismcts10 v random" in out
    assert not (tmp_path / "ladder.json").exists()


def test_main_builds_the_table_from_the_cache(tmp_path, capsys):
    argv = [
        "--out",
        str(tmp_path),
        "--players",
        "random",
        "bd_init",
        "--conditions",
        "same_FFVII",
        "--games",
        "4",
        "--workers",
        "0",
        "--resamples",
        "20",
        "--any-hashseed",
    ]
    assert L.main(argv) == 0
    table = json.loads((tmp_path / "ladder.json").read_text())
    assert {r["player"] for r in table["ratings"]} == {"random", "bd_init"}
    assert (tmp_path / "ladder.md").read_text().startswith("# Benchmark ladder")
    # Rebuilding plays nothing new.
    before = sorted(p.stat().st_mtime_ns for p in (tmp_path / "cache").rglob("*.jsonl"))
    assert L.main(argv + ["--report-only"]) == 0
    after = sorted(p.stat().st_mtime_ns for p in (tmp_path / "cache").rglob("*.jsonl"))
    assert before == after
