"""CLI seed semantics and the VS Code play tasks (PR #73 owner decision).

An explicit ``--seed`` is fully reproducible; an omitted seed is a fresh
random seed each run. Non-showdown play tasks pin ``--seed 42``; the
showdown task leaves the seed unset so every run differs.
"""

import json
import re
from pathlib import Path

import pytest

import crystalvision.simulate as simulate

TASKS = Path(__file__).resolve().parents[1] / ".vscode" / "tasks.json"
DECKS = ["2016_FFVII", "2016_FFX"]


def load_tasks() -> list[dict]:
    # tasks.json is JSONC: drop full-line // comments before parsing.
    text = re.sub(r"^\s*//.*$", "", TASKS.read_text(), flags=re.M)
    return json.loads(text)["tasks"]


def play_tasks() -> list[dict]:
    return [
        task
        for task in load_tasks()
        if "crystalvision.simulate" in [task.get("command"), *task.get("args", [])]
    ]


def test_play_tasks_pin_seed_42_except_showdown():
    tasks = play_tasks()
    assert len(tasks) == 4  # + Human vs Claude
    showdown = [task for task in tasks if "--showdown" in task["args"]]
    normal = [task for task in tasks if "--showdown" not in task["args"]]
    assert [task["label"] for task in showdown] == [
        "Play: 2016_FF7 vs 2016_FF10 (Showdown)"
    ]
    for task in showdown:
        assert not any(arg.startswith("--seed") for arg in task["args"]), task
    for task in normal:
        args = task["args"]
        assert sum(arg.startswith("--seed") for arg in args) == 1, task["label"]
        assert args[args.index("--seed") + 1] == "42", task["label"]


@pytest.fixture
def recorded_games(monkeypatch):
    """Record each ``Game`` the CLI builds (its seed and final log)."""
    games = []

    class RecordingGame(simulate.Game):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            games.append(self)

    monkeypatch.setattr(simulate, "Game", RecordingGame)
    return games


def test_explicit_seed_is_reproducible(recorded_games, capsys):
    for _ in range(2):
        simulate.main([*DECKS, "--seed", "42", "--max-turns", "6"])
    output = capsys.readouterr().out
    assert "Seed:" not in output  # nothing random to report
    first, second = recorded_games
    assert first.rng.random() == second.rng.random()  # same seeded RNG state
    assert first.state.log == second.state.log  # identical game trace
    assert first.state.log


def test_omitted_seed_is_fresh_each_run_and_printed(recorded_games, capsys):
    seeds = [simulate.resolve_seed(None) for _ in range(5)]
    assert len(set(seeds)) > 1
    assert simulate.resolve_seed(42) == 42
    assert simulate.build_parser().parse_args(DECKS).seed is None

    printed = []
    for _ in range(3):
        simulate.main([*DECKS, "--showdown"])
        match = re.search(
            r"Seed: (\d+) \(pass --seed \1 to replay\)", capsys.readouterr().out
        )
        assert match
        printed.append(int(match.group(1)))
    assert len(set(printed)) > 1  # showdown differs between runs

    # The printed seed replays the run exactly.
    replay_seed = printed[-1]
    original = recorded_games[-1]
    simulate.main([*DECKS, "--showdown", "--seed", str(replay_seed)])
    assert recorded_games[-1].state.log == original.state.log
