"""Errors while targets are declared (#151).

``Game.declare_targets`` leaves a choice to resolution when the effect fails on
the copy of the game. A failed choice of a model or a human is not such a case:
it is shown, and nobody is quietly asked again.
"""

from __future__ import annotations

import pytest

from crystalvision.simulation.engine.abilities import TargetDeclaration
from crystalvision.simulation.engine.actions import PlayCard
from crystalvision.simulation.engine.scripting import get_registry
from crystalvision.simulation.llm import LLMAgent, LLMChoiceError
from crystalvision.simulation.llm.backends import BackendError, ScriptedChatModel

from .test_simulation_stack_targets import CARDS, IFRIT, pay, settle, setup

#: Hades chooses a Forward and a Backup, so it is declared on a copy of the
#: game; Ifrit's only choice is made on the real one.
HADES = CARDS.get("1-052R")
PATHS = pytest.mark.parametrize(
    "summon", [IFRIT, HADES], ids=["one choice", "on a copy"]
)
GARBAGE = "the Victim, please"


def declare(game, summon):
    """Declare ``summon``'s targets as a cast by player 0 does."""
    handler = get_registry().handler(summon.code, "play")
    game._in_apply = True
    return game.declare_targets(handler, 0, summon)


def model(game, reply, **options):
    """Player 0 is an ``LLMAgent`` that always answers ``reply``; its calls."""
    calls = []

    def answer(messages, _schema):
        calls.append(messages[-1]["content"])
        if isinstance(reply, Exception):
            raise reply
        return reply

    agent = LLMAgent(ScriptedChatModel(answer), seed=1, tracer=False, **options)
    agent.attach(game, 0)
    return agent, calls


# ------------------------------------------------------------------ the model
@PATHS
@pytest.mark.parametrize(
    "reply, why",
    [
        (GARBAGE, "unusable reply"),
        ('{"choice": 99}', "unusable reply"),
        (BackendError("server down"), "server down"),
    ],
    ids=["text", "out of range", "backend"],
)
def test_a_failed_model_choice_while_declaring_is_an_error(summon, reply, why):
    game = setup()[0]
    agent, calls = model(game, reply)
    with pytest.raises(LLMChoiceError, match=why):
        declare(game, summon)
    assert len(calls) == 2  # the usual one retry, and never asked again
    assert agent.stats["failed"] == 1


def test_a_failed_model_choice_stops_the_cast():
    game, me, _them, victim, decoy = setup()
    _agent, calls = model(game, GARBAGE)
    with pytest.raises(LLMChoiceError):
        game.apply(pay(game, PlayCard(0)))
    assert len(calls) == 2 and not game.state.stack
    assert victim.damage == decoy.damage == me.forwards[0].damage == 0


@PATHS
def test_a_spent_budget_while_declaring_is_an_error(summon):
    game = setup()[0]
    _agent, calls = model(game, GARBAGE, max_calls=0)
    with pytest.raises(LLMChoiceError, match="budget exhausted"):
        declare(game, summon)
    assert calls == []


@PATHS
def test_a_crash_while_asking_the_model_is_an_error(monkeypatch, summon):
    game = setup()[0]
    agent, _calls = model(game, GARBAGE)
    asked = []

    def broken(*_args, **_kwargs):
        asked.append(1)
        raise KeyError("template")

    monkeypatch.setattr(agent, "_decide", broken)
    with pytest.raises(LLMChoiceError, match="choice failed: KeyError"):
        declare(game, summon)
    assert asked == [1]


@PATHS
def test_an_opt_in_fallback_still_declares_with_the_default(summon):
    game = setup()[0]
    agent, _calls = model(game, GARBAGE, fallback=True)
    declaration = declare(game, summon)
    assert isinstance(declaration, TargetDeclaration) and declaration.targets
    assert agent.stats["fallback"] > 0 and agent.stats["failed"] == 0


# ------------------------------------------------------- heuristics and scripts
@PATHS
def test_other_players_errors_still_leave_the_choice_to_resolution(summon):
    game = setup()[0]
    calls = []

    def broken(*_args):
        calls.append(1)
        raise RuntimeError("scripted player failed")

    game.ability_resolver.target_selector = broken
    assert declare(game, summon) is None
    assert calls == [1]


def test_a_scripted_player_is_asked_again_on_resolution():
    game, _me, them, victim, _decoy = setup()
    calls = []

    def once(game_, _controller, _source, refs):
        calls.append(len(game_.state.stack))
        if len(calls) == 1:
            raise RuntimeError("not yet")
        return next(r for r in refs if game_.resolve_permanent(r).card == victim.card)

    game.ability_resolver.target_selector = once
    game.apply(pay(game, PlayCard(0)))
    settle(game)
    assert len(calls) == 2 and victim.card in them.break_zone


# ------------------------------------------------------------------- the human
@pytest.fixture
def pygame_ui(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pytest.importorskip("pygame")
    from crystalvision.simulation.engine import ui

    return ui


def fail(*_args, **_kwargs):
    raise KeyError("boom")


@PATHS
def test_a_failed_human_choice_while_declaring_is_an_error(
    pygame_ui, monkeypatch, summon
):
    game = setup()[0]
    ui = pygame_ui.PygameUI(game, human_player=0)
    asked = []

    def panel(*args, **kwargs):
        asked.append(1)
        fail()

    monkeypatch.setattr(ui, "_choose_permanent", panel)
    try:
        message = f"Your choice for {summon.code} {summon.name} failed: KeyError"
        with pytest.raises(pygame_ui.HumanChoiceError, match=message):
            declare(game, summon)
        assert asked == [1]
    finally:
        ui.renderer.pygame.quit()


@pytest.mark.parametrize(
    "panel, ask",
    [
        (
            "_choose_permanents",
            lambda g: g.ability_resolver.multi_target_selector(g, 0, IFRIT, (), 0, 1),
        ),
        (
            "_choose_card",
            lambda g: g.search_choice_selector(g, 0, IFRIT, (IFRIT,), "card", True),
        ),
    ],
    ids=["several targets", "card"],
)
def test_every_declaring_panel_reports_its_errors(pygame_ui, monkeypatch, panel, ask):
    game = setup()[0]
    ui = pygame_ui.PygameUI(game, human_player=0)
    monkeypatch.setattr(ui, panel, fail)
    try:
        with pytest.raises(pygame_ui.HumanChoiceError, match="KeyError: 'boom'"):
            ask(game)
    finally:
        ui.renderer.pygame.quit()


def test_the_window_says_why_the_game_stopped(pygame_ui, monkeypatch):
    game = setup()[0]
    ui = pygame_ui.PygameUI(game, human_player=0)
    pygame = ui.renderer.pygame
    written = []
    blit = ui.renderer.inner.blit_text

    def record(text, *args, **kwargs):
        written.append(text)
        return blit(text, *args, **kwargs)

    monkeypatch.setattr(ui.renderer.inner, "blit_text", record)
    monkeypatch.setattr(ui, "_choose", lambda _actions: pay(game, PlayCard(0)))
    monkeypatch.setattr(ui, "_choose_permanent", fail)
    monkeypatch.setattr(pygame.event, "wait", lambda: pygame.event.Event(pygame.QUIT))
    with pytest.raises(pygame_ui.HumanChoiceError):
        ui.play()
    shown = " ".join(written[written.index("The game cannot go on") :])
    assert "Your choice for 1-004C Ifrit failed: KeyError: 'boom'" in shown


def test_a_window_closed_while_declaring_is_not_swallowed(pygame_ui):
    game = setup()[0]
    calls = []

    def closed(*_args):
        calls.append(1)
        raise pygame_ui.WindowClosed

    game.ability_resolver.target_selector = closed
    with pytest.raises(pygame_ui.WindowClosed):
        game.apply(pay(game, PlayCard(0)))
    assert calls == [1]


def test_simulate_reports_a_failed_human_choice(pygame_ui, monkeypatch, capsys):
    from crystalvision import simulate

    def play(self):
        raise pygame_ui.HumanChoiceError("Your choice for 1-004C Ifrit failed: boom")

    monkeypatch.setattr(pygame_ui.PygameUI, "start_with_mulligan", lambda self: None)
    monkeypatch.setattr(pygame_ui.PygameUI, "play", play)
    argv = ["2016_FFVII", "2016_FFX", "--seed", "3", "--human", "--pygame"]
    assert simulate.main(argv) == 2
    assert "Your choice for 1-004C Ifrit failed: boom" in capsys.readouterr().out
