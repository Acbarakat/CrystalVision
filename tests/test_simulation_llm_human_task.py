"""The Human vs Claude play task: tracing on, mulligan (turn 0) is the root.

Everything runs offline: a fake Ollama transport stands in for the model, a
fake Langfuse client records the traces and a fake ``PygameUI`` replays what
the real one does around the LLM seat (turn-0 mulligans, then ``game.start``).
"""

import json

import pytest

import crystalvision.simulate as simulate
from crystalvision.simulation.engine.agents import RandomAgent
from crystalvision.simulation.llm import LangfuseTracer

from .test_simulation_cli_seed import load_tasks
from .test_simulation_llm_agent import fake_ollama
from .test_simulation_llm_tracing import (  # noqa: F401 - the autouse fakes
    FakeClient,
    clean_env,
    fake_callbacks,
    fake_propagation,
)

TASK = "Play: Human vs Claude (2016_FF7 vs 2016_FF10)"
DECKS = ["2016_FFVII", "2016_FFX"]


def human_vs_claude_args() -> list[str]:
    (task,) = [task for task in load_tasks() if task["label"] == TASK]
    return task["args"]


def test_the_task_traces_in_langfuse_with_the_default_max_history():
    args = human_vs_claude_args()
    assert "--langfuse" in args and "--no-langfuse" not in args
    assert not any(arg.startswith("--llm-history") for arg in args)  # max history
    parsed = simulate.build_parser().parse_args(
        args[args.index("crystalvision.simulate") + 1 :]
    )
    assert parsed.langfuse is True and parsed.llm == 2 and parsed.human
    assert parsed.llm_history is None  # every game turn so far, mulligan included


@pytest.fixture
def client(monkeypatch):
    """A recording Langfuse client behind the tracer ``--langfuse`` asks for."""
    client = FakeClient()
    monkeypatch.setattr(
        "crystalvision.simulation.llm.default_tracer",
        lambda *a, **k: LangfuseTracer(client),
    )
    return client


@pytest.fixture
def fake_ui(monkeypatch):
    """A ``PygameUI`` double: turn-0 mulligans (first player first), start, play."""
    import crystalvision.simulation.engine.ui as engine_ui

    class FakeUI:
        def __init__(self, game, ai_agent=None, **_kwargs):
            self.game, self.ai = game, ai_agent

        def start_with_mulligan(self):
            first = self.game.state.turn_player
            for seat in (first, 1 - first):
                agent = self.ai if seat == 1 else RandomAgent(seed=0)
                if agent.choose_mulligan(self.game, seat):
                    self.game.mulligan(seat)
            self.game.start()

        def play(self):  # the human seat passes along until the LLM must act
            human = RandomAgent(seed=1)
            for _ in range(200):
                actions = self.game.legal_actions()
                seat = self.game.decision_player
                agent = self.ai if seat == 1 else human
                self.game.apply(agent.choose(self.game, actions), player_index=seat)
                if self.ai.stats["llm"] >= 1 or self.ai.stats["mulligan_llm"] > 1:
                    return

    monkeypatch.setattr(engine_ui, "PygameUI", FakeUI)


def run_task(capsys):
    return simulate.main([*DECKS, "--human", "--pygame", "--llm", "2", "--seed", "42"])


def test_the_game_is_one_root_trace_with_the_mulligan_first_and_decisions_nested(
    client, fake_ui, monkeypatch, capsys
):
    sent = fake_ollama(monkeypatch)
    assert run_task(capsys) in (0, 1)
    out = capsys.readouterr().out
    assert "Langfuse session: fftcg-" in out
    (root,) = client.kinds("span")  # one root trace for the whole game
    assert root["name"] == "fftcg-game" and root["parent"] is None
    traces = client.kinds("agent")
    assert traces[0]["name"] == "fftcg-mulligan"
    assert traces[0]["metadata"]["turn"] == "0"
    assert all(t["name"] != "fftcg-mulligan" for t in traces[1:])  # no second root
    assert len(traces) > 1 and traces[1]["metadata"]["turn"] != "0"
    # every decision (the mulligan first, then the later ones) nests under it
    assert all(t["parent"] is root for t in traces)
    assert root["ended"]  # closed when the game's traces were flushed
    # ... and shares the one session, started before the mulligan
    assert len({p["session_id"] for p in client.propagated}) == 1
    assert {p["trace_name"] for p in client.propagated} == {"fftcg-game"}
    # chat history: the mulligan is the root of the conversation of the next call
    messages = sent[1]["messages"]
    assert [m["role"] for m in messages[:3]] == ["system", "user", "assistant"]
    assert messages[1]["content"].startswith("[Earlier decision, before turn 1")
    assert json.loads(messages[2]["content"]) == {"mulligan": 0}


def test_traces_are_flushed_when_the_pygame_game_ends(
    client, fake_ui, monkeypatch, capsys
):
    fake_ollama(monkeypatch)
    run_task(capsys)
    assert client.flushed >= 1


def test_a_failed_llm_mulligan_in_the_pygame_game_stops_and_flushes(
    client, fake_ui, monkeypatch, capsys
):
    fake_ollama(monkeypatch, reply=lambda _messages, _schema: "no idea")
    assert run_task(capsys) == 2
    out = capsys.readouterr().out
    assert "LLM decision failed" in out and "(turn 0;" in out
    assert client.flushed >= 1
