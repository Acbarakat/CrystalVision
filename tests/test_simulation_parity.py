"""Smoke tests comparing the engine AEC wrapper and legacy rlcard wrapper.

New consumers should use ``crystalvision.simulation.envs.pettingzoo``. The
legacy ``crystalvision.simulation.env`` wrapper is kept for compatibility and
still runs on the stub game. It has no legal actions, so only the engine can
be advanced through a legal action until the legacy game is implemented.
"""

import ast
from pathlib import Path

import numpy as np
import pytest

from crystalvision.simulation.decks import load_deck

DECK_NAMES = ("2016_FFVII", "2016_FFX")
RENDER_SHAPE = (1200, 2160, 3)


@pytest.fixture(scope="module")
def decks():
    return [load_deck(name) for name in DECK_NAMES]


@pytest.fixture
def engine_env(decks):
    pytest.importorskip("pettingzoo")
    from crystalvision.simulation.engine.cards import deck_cards
    from crystalvision.simulation.envs.pettingzoo import env

    cards = [deck_cards(deck["code"].tolist()) for deck in decks]
    aec = env(cards, render_mode="rgb_array", seed=5)
    aec.reset(seed=5)
    yield aec
    aec.close()


@pytest.fixture
def legacy_env(decks, monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pytest.importorskip("rlcard")
    pytest.importorskip("pygame")
    from crystalvision.simulation.env import fftcg_1v1

    game_env = fftcg_1v1.env(decks=decks, render_mode="rgb_array")
    game_env.reset(seed=5)
    yield game_env
    game_env.close()


def test_both_wrappers_accept_the_same_decks(engine_env, legacy_env):
    assert engine_env.agents == ["player_0", "player_1"]
    assert legacy_env.agents == ["player_0", "player_1"]


def test_observation_and_action_mask_shapes(engine_env, legacy_env):
    engine_obs = engine_env.observe(engine_env.agent_selection)
    assert engine_obs["observation"].shape == (12,)
    assert engine_obs["action_mask"].shape == (1024,)
    assert engine_env.action_space(engine_env.agent_selection).n == 1024
    assert engine_obs["action_mask"].sum() > 0

    legacy_obs = legacy_env.observe(legacy_env.agent_selection)
    assert legacy_obs["observation"].shape == (4, 4, 15)
    assert legacy_obs["action_mask"].shape == (61,)
    assert legacy_env.action_space(legacy_env.agent_selection).n == 61
    # Documented difference: the legacy round stub exposes no legal actions.
    assert legacy_obs["action_mask"].sum() == 0


def test_both_render_rgb_frames(engine_env, legacy_env):
    engine_frame = engine_env.render()
    legacy_frame = legacy_env.render()

    for frame in (engine_frame, legacy_frame):
        assert frame.shape == RENDER_SHAPE
        assert frame.dtype == np.uint8
        # RGB channel order: corner is the green table.
        assert tuple(frame[0, 0]) == (7, 99, 36)


def test_documented_turn_progression_difference(engine_env, legacy_env):
    engine_mask = engine_env.observe(engine_env.agent_selection)["action_mask"]
    engine_env.step(int(np.flatnonzero(engine_mask)[0]))
    assert not engine_env.game.over, "engine keeps playing after one action"

    # Documented difference: the legacy round stub has no legal actions, so
    # it cannot progress at all.
    legacy_mask = legacy_env.observe(legacy_env.agent_selection)["action_mask"]
    assert np.flatnonzero(legacy_mask).size == 0


def test_engine_modules_do_not_import_legacy_environment():
    """Keep engine and AEC imports independent of the rlcard compatibility API."""
    engine_dir = Path(__file__).parents[1] / "crystalvision" / "simulation" / "engine"

    for source_path in engine_dir.rglob("*.py"):
        tree = ast.parse(
            source_path.read_text(encoding="utf-8"), filename=str(source_path)
        )
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported = [alias.name for alias in node.names]
                assert not any(
                    name == "crystalvision.simulation.env"
                    or name.startswith("crystalvision.simulation.env.")
                    for name in imported
                ), source_path
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                names = [alias.name for alias in node.names]
                assert not (
                    node.level
                    and (
                        module == "env"
                        or module.startswith("env.")
                        or (not module and "env" in names)
                    )
                ), source_path
                assert not (
                    module == "crystalvision.simulation.env"
                    or module.startswith("crystalvision.simulation.env.")
                ), source_path
