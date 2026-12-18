"""Langfuse tracing + prompt management for the LLM player: all offline fakes.

No test imports ``langfuse`` or opens a socket: the SDK is replaced by the
small recording fakes below.
"""

import json
import os
from contextlib import contextmanager

from langfuse import Langfuse
from langfuse import propagate_attributes as real_propagate
from crystalvision.simulation.llm.tracing import (
    LangfuseUsageHandler as RealUsageHandler,
)
from langfuse.api import NotFoundError
from langchain_core.callbacks import BaseCallbackHandler

import pytest

from crystalvision.simulation.engine.actions import PlayCard
from crystalvision.simulation.llm import (
    NULL_TRACER,
    LangfuseTracer,
    LLMAgent,
    LLMChoiceError,
    ScriptedChatModel,
    Tracer,
    default_tracer,
)
from crystalvision.simulation.llm import tracing
from crystalvision.simulation.llm.backends import as_dicts
from crystalvision.simulation.llm.observation import SYSTEM_PROMPT
from crystalvision.simulation.llm.prompts import local_template

from .test_simulation_llm_agent import (
    first_index,
    payment_game,
    real_game,
)

LANGFUSE_ENV = (
    "LANGFUSE_PUBLIC_KEY",
    "LANGFUSE_SECRET_KEY",
    "LANGFUSE_HOST",
    "LANGFUSE_BASE_URL",
    "LANGFUSE_TRACING_ENABLED",
    "LANGFUSE_TRACING_ENVIRONMENT",
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in LANGFUSE_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(tracing, "_default", None)


@pytest.fixture(autouse=True)
def fake_propagation(monkeypatch):
    """Route ``propagate_attributes`` to the newest FakeClient (no OTel context)."""
    monkeypatch.setattr(
        tracing, "propagate_attributes", lambda **kw: FakeClient.current.propagate(**kw)
    )


class RecordingHandler(BaseCallbackHandler):
    """Stands in for Langfuse's LangChain handler: records model runs on the client."""

    def __init__(self):
        self.client = FakeClient.current
        self.linked = {}  # parent run id -> Langfuse prompt (as the real handler)
        self.runs = {}

    def on_chain_start(
        self, serialized, inputs, *, run_id, parent_run_id=None, metadata=None, **kwargs
    ):
        if metadata and metadata.get("langfuse_prompt") is not None:
            self.linked[parent_run_id] = metadata["langfuse_prompt"]

    def on_chat_model_start(
        self,
        serialized,
        messages,
        *,
        run_id,
        parent_run_id=None,
        metadata=None,
        **kwargs,
    ):
        record = {
            "input": as_dicts(messages[0]),
            "prompt": self.linked.get(parent_run_id),
            "metadata": metadata or {},
            "output": None,
            "error": None,
        }
        self.runs[run_id] = record
        self.client.generations.append(record)

    def on_llm_end(self, response, *, run_id, **kwargs):
        self.runs[run_id]["output"] = response.generations[0][0].text

    def on_llm_error(self, error, *, run_id, **kwargs):
        self.runs[run_id]["error"] = repr(error)


@pytest.fixture(autouse=True)
def fake_callbacks(monkeypatch):
    monkeypatch.setattr(tracing, "LangfuseUsageHandler", RecordingHandler)


class FakeObservation:
    def __init__(self, record, client=None):
        self.record = record
        self.client = client

    def update(self, **fields):
        self.record["updates"].append(fields)
        for key, value in fields.items():
            self.record[key] = value

    def end(self):
        self.record["ended"] = True

    def start_as_current_observation(self, **fields):
        """A child observation (the real SDK nests it under this one)."""
        return self.client.observe(parent=self.record, **fields)


class FakePrompt:
    def __init__(self, prompt, is_fallback=False, version=1):
        self.prompt = prompt
        self.is_fallback = is_fallback
        self.version = version


class FakeClient:
    """Records observations, propagated attributes and prompt traffic."""

    current = None

    def __init__(self, prompts=None, fail_on=None):
        self.observations = []
        self.propagated = []
        self.prompts = dict(prompts or {})
        self.created = []
        self.flushed = 0
        self.fail_on = fail_on  # method name that raises
        self.generations = []  # model runs seen by the LangChain handler
        FakeClient.current = self

    def start_observation(self, **fields):
        """A root observation that stays open until ``end`` (not current)."""
        if self.fail_on == "observe":
            raise RuntimeError("langfuse is down")
        record = {"updates": [], "depth": 0, "parent": None, "ended": False, **fields}
        self.observations.append(record)
        return FakeObservation(record, self)

    def start_as_current_observation(self, **fields):
        """A root observation of its own (what the tracer must never use for
        decisions: they nest under the game root)."""
        return self.observe(parent=None, **fields)

    @contextmanager
    def observe(self, parent, **fields):
        if self.fail_on == "observe":
            raise RuntimeError("langfuse is down")
        depth = 0 if parent is None else parent["depth"] + 1
        record = {"updates": [], "depth": depth, "parent": parent, **fields}
        self.observations.append(record)
        yield FakeObservation(record, self)

    def propagate(self, **attributes):
        @contextmanager
        def scope():
            if self.fail_on == "propagate":
                raise RuntimeError("langfuse is down")
            self.propagated.append(attributes)
            yield

        return scope()

    def get_prompt(self, name, *, fallback=None, **_kwargs):
        if self.fail_on == "get_prompt":
            raise RuntimeError("no route to host")
        if name in self.prompts:
            return FakePrompt(self.prompts[name])
        if fallback is not None:
            return FakePrompt(fallback, is_fallback=True)
        raise NotFoundError(body={"message": f"Prompt {name} not found"})

    def create_prompt(self, *, name, prompt, labels, type, tags=None, config=None):
        self.created.append(
            {
                "name": name,
                "prompt": prompt,
                "labels": labels,
                "type": type,
                "tags": tags,
                "config": config,
            }
        )
        self.prompts[name] = prompt
        return FakePrompt(prompt)

    def flush(self):
        self.flushed += 1

    def kinds(self, as_type):
        if as_type == "generation":
            return self.generations
        return [o for o in self.observations if o["as_type"] == as_type]


def traced(client=None, **agent_args):
    client = client or FakeClient()
    tracer = LangfuseTracer(client)
    agent_args.setdefault("seed", 1)
    return LLMAgent(ScriptedChatModel(first_index), tracer=tracer, **agent_args), (
        client,
        tracer,
    )


# ------------------------------------------------------------ disabled path
def test_tracing_is_off_by_default_and_changes_nothing():
    llm = LLMAgent(ScriptedChatModel(first_index), seed=1)
    assert llm.tracer is NULL_TRACER and not llm.tracer.enabled
    assert llm.system_prompt == SYSTEM_PROMPT
    game = real_game()
    assert llm.pick_index(game, game.legal_actions()) == 0
    assert llm.stats["llm"] == 1


def test_disabled_tracer_methods_are_noops():
    tracer = Tracer()
    with tracer.decision("x", input=[], metadata={}) as handle:
        handle.update(output=1)
    assert tracer.callbacks() == []
    assert tracer.start_session(seed=1) is None
    assert tracer.get_prompt("system", "local").text == "local"
    assert tracer.seed_prompts({"system": "x"}) == []
    tracer.flush()


def forbid_client(monkeypatch):
    def refuse(**_kwargs):
        pytest.fail("no Langfuse client may be built when tracing is not configured")

    monkeypatch.setattr(tracing, "Langfuse", refuse)


def test_default_tracer_is_disabled_without_keys(monkeypatch):
    forbid_client(monkeypatch)
    assert default_tracer(refresh=True) is NULL_TRACER


def test_default_tracer_needs_both_keys(monkeypatch):
    forbid_client(monkeypatch)
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    assert default_tracer(refresh=True) is NULL_TRACER


def test_default_tracer_respects_tracing_enabled_false(monkeypatch):
    forbid_client(monkeypatch)
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    monkeypatch.setenv("LANGFUSE_TRACING_ENABLED", "false")
    assert default_tracer(refresh=True) is NULL_TRACER


def fake_langfuse(monkeypatch, auth=True, boom=False):
    """Replace the ``Langfuse`` class used by ``default_tracer``; returns its kwargs."""
    created = []

    class FakeLangfuse(FakeClient):
        def __init__(self, **kwargs):
            if boom:
                raise RuntimeError("connection refused")
            super().__init__()
            created.append(kwargs)

        def auth_check(self):
            return auth

    monkeypatch.setattr(tracing, "Langfuse", FakeLangfuse)
    return created


def test_default_tracer_enabled_with_keys_uses_default_host(monkeypatch):
    created = fake_langfuse(monkeypatch)
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    tracer = default_tracer(refresh=True)
    assert tracer.enabled and isinstance(tracer, LangfuseTracer)
    assert created == [{"base_url": "http://localhost:3000"}]  # keys: env only
    assert default_tracer() is tracer  # cached


@pytest.mark.parametrize("variable", ["LANGFUSE_HOST", "LANGFUSE_BASE_URL"])
def test_default_tracer_honours_host_variables(monkeypatch, variable):
    created = fake_langfuse(monkeypatch)
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    monkeypatch.setenv(variable, "http://langfuse.example:3000")
    assert default_tracer(refresh=True).enabled
    assert created == [{"base_url": "http://langfuse.example:3000"}]


@pytest.mark.parametrize("auth, boom", [(False, False), (True, True)])
def test_default_tracer_disabled_when_server_unusable(monkeypatch, caplog, auth, boom):
    fake_langfuse(monkeypatch, auth=auth, boom=boom)
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    assert default_tracer(refresh=True) is NULL_TRACER
    assert "tracing disabled" in caplog.text


def test_main_reports_when_langfuse_is_not_configured(capsys):
    assert tracing.main(["--seed-prompts"]) == 1
    assert "LANGFUSE_PUBLIC_KEY" in capsys.readouterr().out


# ------------------------------------------------------------------ tracing
def test_action_decision_is_nested_under_the_game_root_with_a_generation():
    llm, (client, tracer) = traced()
    tracer.start_session(session_id="game-1", seed=3, decks="2016_FFVII vs 2016_FFX")
    game = real_game()
    actions = game.legal_actions()
    index = llm.pick_index(game, actions)

    assert client.propagated[0]["session_id"] == "game-1"
    assert client.propagated[0]["trace_name"] == tracing.GAME_TRACE_NAME
    assert {"crystalvision", "fftcg", "seed:3", "kind:action"} <= set(
        client.propagated[-1]["tags"]
    )
    assert client.propagated[-1]["metadata"]["decks"] == "2016_FFVII vs 2016_FFX"

    (root,) = client.kinds("span")
    (agent,) = client.kinds("agent")
    (generation,) = client.kinds("generation")
    assert root["name"] == "fftcg-game" and root["depth"] == 0 and not root["ended"]
    assert root["metadata"]["decks"] == "2016_FFVII vs 2016_FFX"
    assert agent["name"] == "fftcg-action" and agent["parent"] is root
    assert set(agent["input"]) == {"state", "actions", "last_index"}
    assert (
        generation["metadata"]["attempt"] == 0
        and generation["metadata"]["kind"] == "action"
    )
    assert generation["input"][0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert "Legal actions:" in generation["input"][-1]["content"]
    assert generation["output"] == '{"action": 0}'
    assert agent["metadata"]["model"] == "scripted"
    assert agent["metadata"]["turn"] == "1" and agent["metadata"]["seat"] == "0"
    assert agent["metadata"]["kind"] == "action"
    assert agent["output"]["action"] == 0 and agent["output"]["label"]
    assert index == 0


def test_hidden_information_is_not_in_the_trace():
    """The trace holds exactly what the model saw: no opponent hand."""
    llm, (client, _) = traced()
    game = real_game()
    llm.pick_index(game, game.legal_actions())
    opponent_hand = [card.name for card in game.state.players[1].hand]
    traced_text = json.dumps(client.kinds("generation")[0]["input"])
    assert opponent_hand and not any(
        f"Hand: {name}" in traced_text for name in opponent_hand
    )


def test_payment_decision_is_traced_with_option_labels():
    llm, (client, _) = traced()
    game, action = payment_game()
    paid = llm.choose_payment(game, action)

    (agent,) = client.kinds("agent")
    assert agent["name"] == "fftcg-payment"
    assert agent["metadata"]["kind"] == "payment"
    assert agent["metadata"]["action"].startswith("Play TARGET")
    assert agent["output"]["payment"] == 0 and "Backup" in agent["output"]["label"]
    assert paid.payment is not None
    assert "kind:payment" in client.propagated[-1]["tags"]


def test_engine_choice_is_traced_with_header_and_source():
    llm, (client, _) = traced()
    game = real_game()
    index = llm.ask_choice(game, 0, "Choose a target", ["Cloud", "Sephiroth"], "Fire")

    assert index == 0
    (agent,) = client.kinds("agent")
    assert agent["name"] == "fftcg-choice"
    assert agent["metadata"]["header"] == "Choose a target"
    assert agent["metadata"]["source"] == "Fire"
    assert agent["output"] == {"choice": 0, "label": "Cloud"}


def test_retry_after_an_invalid_reply_records_two_generations():
    client = FakeClient()
    tracer = LangfuseTracer(client)
    llm = LLMAgent(
        ScriptedChatModel(["nonsense", '{"action": 1}']), seed=1, tracer=tracer
    )
    game = real_game()
    llm.pick_index(game, game.legal_actions())

    first, second = client.kinds("generation")
    assert [first["metadata"]["attempt"], second["metadata"]["attempt"]] == [0, 1]
    assert first["output"] == "nonsense"
    assert second["input"][-1]["content"].startswith("That was not a valid choice")
    assert client.kinds("agent")[0]["output"]["action"] == 1


def test_failed_decision_is_marked_error_and_still_raises():
    client = FakeClient()
    tracer = LangfuseTracer(client)
    llm = LLMAgent(ScriptedChatModel(["nope", "still nope"]), seed=1, tracer=tracer)
    game = real_game()
    with pytest.raises(LLMChoiceError):
        llm.pick_index(game, game.legal_actions())

    (agent,) = client.kinds("agent")
    assert agent["level"] == "ERROR" and "LLMChoiceError" in agent["status_message"]
    (root,) = client.kinds("span")  # the game root shows the failure too
    assert root["level"] == "ERROR" and "fftcg-action" in root["status_message"]
    assert len(client.kinds("generation")) == 2


def test_backend_error_is_recorded_on_the_generation():
    def boom(_messages, _schema):
        raise RuntimeError("ollama down")

    client = FakeClient()
    tracer = LangfuseTracer(client)
    llm = LLMAgent(ScriptedChatModel(boom), seed=1, tracer=tracer, max_retries=0)
    game = real_game()
    with pytest.raises(LLMChoiceError):
        llm.pick_index(game, game.legal_actions())
    (generation,) = client.kinds("generation")
    assert "ollama down" in generation["error"]


def test_forced_single_action_makes_no_trace():
    llm, (client, _) = traced()
    game = real_game()
    llm.pick_index(game, [game.legal_actions()[0]])
    assert client.observations == [] and llm.stats["forced"] == 1


def test_metadata_values_are_short_strings():
    client = FakeClient()
    tracer = LangfuseTracer(client)
    tracer.start_session(seed=7, long="x" * 1000, none=None)
    with tracer.decision("d", metadata={"n": 3}):
        pass
    metadata = client.propagated[-1]["metadata"]
    assert metadata["seed"] == "7" and metadata["n"] == "3"
    # the SDK JSON-encodes values (+ quotes) and drops those over 200 characters
    assert len(json.dumps(metadata["long"])) == tracing.MAX_METADATA_CHARS
    assert "none" not in metadata


def test_metadata_stays_within_the_limit_once_json_encoded():
    for text in ("x" * 500, 'say "hi"\n' * 60, "é" * 300):
        short = tracing._short(text)
        assert len(json.dumps(short, ensure_ascii=False)) <= 200
        assert text.startswith(short) and len(short) > 90
    assert tracing._short("Fire") == "Fire" and tracing._short(7) == "7"


# ------------------------------------------------------- failures are swallowed
@pytest.mark.parametrize("fail_on", ["observe", "propagate"])
def test_langfuse_errors_never_break_the_game(fail_on, caplog):
    client = FakeClient(fail_on=fail_on)
    llm, _ = traced(client)
    game = real_game()
    assert llm.pick_index(game, game.legal_actions()) == 0
    assert llm.stats["llm"] == 1
    assert not llm.tracer.enabled  # switched off after the first failure
    assert "tracing disabled" in caplog.text
    # later decisions run untraced, without further warnings or errors
    llm.pick_index(game, game.legal_actions())
    assert llm.stats["llm"] == 2


def test_flush_failure_is_swallowed():
    client = FakeClient()
    client.flush = lambda: (_ for _ in ()).throw(RuntimeError("x"))
    tracer = LangfuseTracer(client)
    tracer.flush()
    assert not tracer.enabled


def test_flush_reaches_the_client():
    client = FakeClient()
    LangfuseTracer(client).flush()
    assert client.flushed == 1


# ----------------------------------------------- one root trace per game
def test_a_game_is_one_root_trace_with_the_mulligan_first_and_decisions_nested():
    client = FakeClient()
    tracer = LangfuseTracer(client)
    session = tracer.start_session(seed=3, decks="A vs B")
    assert client.observations == []  # the root opens with the first decision
    for name, turn in (
        ("fftcg-mulligan", 0),
        ("fftcg-action", 1),
        ("fftcg-payment", 1),
        ("fftcg-action", 8),
        ("fftcg-choice", 8),
    ):
        with tracer.decision(name, metadata={"turn": turn}):
            pass

    (root,) = client.kinds("span")  # the only root observation of the game
    assert root["name"] == tracing.GAME_TRACE_NAME and root["parent"] is None
    assert [o["name"] for o in client.observations] == [
        "fftcg-game",
        "fftcg-mulligan",
        "fftcg-action",
        "fftcg-payment",
        "fftcg-action",
        "fftcg-choice",
    ]
    assert [o["metadata"]["turn"] for o in client.kinds("agent")] == list("01188")
    assert all(o["parent"] is root and o["depth"] == 1 for o in client.kinds("agent"))
    assert not root["ended"]  # open for the whole game ...
    tracer.flush()
    assert root["ended"] and client.flushed == 1  # ... closed when it is flushed
    # every decision carries the one session and the one trace name
    assert {p["session_id"] for p in client.propagated} == {session}
    assert {p["trace_name"] for p in client.propagated} == {"fftcg-game"}
    root_scope = client.propagated[0]  # the root's own scope: no decision's tags
    assert {"crystalvision", "fftcg", "seed:3"} <= set(root_scope["tags"])
    assert not any(tag.startswith("kind:") for tag in root_scope["tags"])
    assert root_scope["metadata"]["decks"] == "A vs B"


def test_the_next_session_gets_its_own_root():
    client = FakeClient()
    tracer = LangfuseTracer(client)
    tracer.start_session(session_id="one")
    with tracer.decision("fftcg-mulligan"):
        pass
    first = client.kinds("span")[0]
    tracer.start_session(session_id="two")
    assert first["ended"]
    with tracer.decision("fftcg-mulligan"):
        pass
    second = client.kinds("span")[1]
    assert second is not first and not second["ended"]
    assert client.kinds("agent")[1]["parent"] is second
    tracer.end_session()
    tracer.end_session()  # idempotent
    assert second["ended"]


def test_ending_a_session_without_a_root_does_nothing():
    tracer = Tracer()
    tracer.start_session(seed=1)
    tracer.end_session()
    client = FakeClient()
    LangfuseTracer(client).end_session()
    assert client.observations == []


def test_a_failing_root_end_is_swallowed(caplog):
    client = FakeClient()
    tracer = LangfuseTracer(client)
    with tracer.decision("fftcg-mulligan"):
        pass
    tracer._root.end = lambda: (_ for _ in ()).throw(RuntimeError("down"))
    tracer.flush()
    assert not tracer.enabled and "tracing disabled" in caplog.text


# --------------------------------------------------------------- prompts
REMOTE = {
    "crystalvision/history/system": "REMOTE SYSTEM",
    "crystalvision/history/state": "REMOTE STATE T{{turn}} {{you_summary}}",
    "crystalvision/history/action": "REMOTE {{state}} | {{actions}} | max {{last_index}}",
    "crystalvision/history/payment": "REMOTE PAY {{action}} {{options}} {{last_index}}",
    "crystalvision/history/choice": "REMOTE {{header}}{% if source %} by {{source}}{% endif %}: {{options}}",
    "crystalvision/history/mulligan": "REMOTE MULL {{going}} {{options}} {{last_index}}",
    "crystalvision/history/retry": "REMOTE RETRY {{key}} {{last_index}}",
}
# the single-turn prompts live in their own folder with their own texts
REMOTE_SINGLE = {
    name.replace("/history/", "/single/"): text.replace("REMOTE", "SINGLE")
    for name, text in REMOTE.items()
}


def test_prompts_come_from_langfuse_when_they_exist():
    client = FakeClient(prompts=REMOTE)
    llm, _ = traced(client)
    game = real_game()
    llm.pick_index(game, game.legal_actions())

    assert llm.system_prompt == "REMOTE SYSTEM"
    assert llm.prompts.ref("action").name == "crystalvision/history/action"
    (generation,) = client.kinds("generation")
    system, user = generation["input"]
    assert system["content"] == "REMOTE SYSTEM"
    assert user["content"].startswith("REMOTE REMOTE STATE T1")  # state filled in
    assert "| max " in user["content"] and "[0] " in user["content"]
    # linked to the user template's version
    assert generation["prompt"] is llm.prompts.ref("action").linked
    metadata = client.kinds("agent")[0]["metadata"]
    assert metadata["prompt"] == "crystalvision/history/action"
    assert metadata["prompt_mode"] == "history"
    assert metadata["prompt_source"] == "langfuse"
    assert (
        metadata["prompt_version"] == "1" and metadata["system_prompt_version"] == "1"
    )


def test_every_decision_kind_renders_its_langfuse_template():
    client = FakeClient(prompts=REMOTE)
    llm, _ = traced(client)
    game, action = payment_game()
    llm.choose_payment(game, action)
    llm.ask_choice(game, 0, "Pick one", ["a", "b"], "Card X")

    payment, choice = (g["input"][-1]["content"] for g in client.kinds("generation"))
    assert payment.startswith("REMOTE PAY Play TARGET") and "[0] " in payment
    assert choice.endswith("REMOTE Pick one by Card X: [0] a\n[1] b")


def test_langfuse_retry_template_is_used_for_the_corrective_message():
    client = FakeClient(prompts=REMOTE)
    tracer = LangfuseTracer(client)
    llm = LLMAgent(ScriptedChatModel(["nonsense", '{"action": 0}']), tracer=tracer)
    game = real_game()
    actions = game.legal_actions()
    llm.pick_index(game, actions)
    second = client.kinds("generation")[1]
    last = min(len(actions), llm.max_actions) - 1
    assert second["input"][-1]["content"] == f"REMOTE RETRY action {last}"


def test_missing_prompts_fall_back_to_the_local_templates():
    llm, (client, _) = traced()
    assert llm.system_prompt == SYSTEM_PROMPT
    assert {ref.source for ref in llm.prompts.refs.values()} == {"local"}
    game = real_game()
    llm.pick_index(game, game.legal_actions())
    assert client.kinds("generation")[0]["prompt"] is None
    metadata = client.kinds("agent")[0]["metadata"]
    assert metadata["prompt_source"] == "local"
    assert metadata["prompt"] == "crystalvision/history/action"


def test_prompt_fetch_error_falls_back_and_disables_tracing():
    client = FakeClient(fail_on="get_prompt")
    llm, _ = traced(client)
    assert llm.system_prompt == SYSTEM_PROMPT and not llm.tracer.enabled
    assert {ref.source for ref in llm.prompts.refs.values()} == {"local"}


def test_blank_remote_prompt_is_ignored():
    client = FakeClient(prompts={"crystalvision/history/system": "   "})
    llm, _ = traced(client)
    assert llm.system_prompt == SYSTEM_PROMPT


def test_unusable_remote_template_is_skipped_with_a_warning(caplog):
    client = FakeClient(
        prompts={
            "crystalvision/history/action": "{{unknown_variable}} {{state}}",
            "crystalvision/history/payment": "{% if %}",
            "crystalvision/history/system": "REMOTE SYSTEM",
        }
    )
    llm, _ = traced(client)
    game = real_game()
    llm.pick_index(game, game.legal_actions())

    assert llm.prompts.ref("action").source == "local"
    assert llm.prompts.ref("payment").source == "local"
    assert llm.system_prompt == "REMOTE SYSTEM"  # the valid one still applies
    assert "unknown variables" in caplog.text and "does not parse" in caplog.text
    assert "Legal actions:" in client.kinds("generation")[0]["input"][-1]["content"]


def test_explicit_system_prompt_beats_langfuse():
    client = FakeClient(prompts=REMOTE)
    llm, _ = traced(client, system_prompt="MINE")
    assert llm.system_prompt == "MINE" and llm.prompts.ref("system").source == "local"
    assert llm.prompts.ref("action").source == "langfuse"  # others still managed


def test_prompt_names_live_in_crystalvision_mode_folders():
    assert tracing.prompt_name("history/system") == "crystalvision/history/system"
    assert tracing.prompt_name("crystalvision/single/action") == (
        "crystalvision/single/action"
    )
    assert tracing.SYSTEM_PROMPT_NAME == "crystalvision/history/system"
    assert tracing.PROMPT_LABEL == "production"


def test_history_and_single_turn_agents_fetch_their_own_prompt_folders():
    client = FakeClient(prompts={**REMOTE, **REMOTE_SINGLE})
    history, _ = traced(client)
    single, _ = traced(client, history_turns=0)
    assert history.prompt_mode == "history" and single.prompt_mode == "single"
    assert history.system_prompt == "REMOTE SYSTEM"
    assert single.system_prompt == "SINGLE SYSTEM"
    assert single.prompts.ref("action").name == "crystalvision/single/action"
    assert history.prompts.ref("mulligan").name == "crystalvision/history/mulligan"

    game = real_game()
    single.pick_index(game, game.legal_actions())
    (generation,) = client.kinds("generation")
    assert generation["input"][0]["content"] == "SINGLE SYSTEM"
    assert generation["input"][-1]["content"].startswith("SINGLE SINGLE STATE")
    assert client.kinds("agent")[0]["metadata"]["prompt_mode"] == "single"


def test_a_prompt_missing_from_one_folder_does_not_borrow_the_other():
    client = FakeClient(prompts=REMOTE)  # only the history folder is managed
    single, _ = traced(client, history_turns=0)
    assert {ref.source for ref in single.prompts.refs.values()} == {"local"}
    assert single.system_prompt == local_template("single/system")


def test_prompt_is_fetched_by_label():
    seen = []

    class Client(FakeClient):
        def get_prompt(self, name, **kwargs):
            seen.append((name, kwargs))
            return super().get_prompt(name, **kwargs)

    client = Client()
    LangfuseTracer(client).get_prompt("history/system", "local")
    ((name, kwargs),) = seen
    assert name == "crystalvision/history/system"
    assert kwargs["label"] == "production" and kwargs["fallback"] == "local"
    assert kwargs["type"] == "text"


def test_seed_prompts_creates_only_the_missing_ones_with_tags_and_variables():
    client = FakeClient(prompts={"crystalvision/history/existing": "edited in the UI"})
    tracer = LangfuseTracer(client)
    created = tracer.seed_prompts(
        {"history/existing": "default", "single/action": "A {{state}}"}
    )

    assert created == ["crystalvision/single/action"]
    (call,) = client.created
    assert call["name"] == "crystalvision/single/action"
    assert call["prompt"] == "A {{state}}"
    assert call["labels"] == ["production"] and call["type"] == "text"
    assert call["tags"] == [
        "crystalvision",
        "fftcg",
        "llm-player",
        "mode:single",
        "kind:action",
    ]
    assert call["config"] == {
        "mode": "single",
        "kind": "action",
        "variables": ["state", "actions", "last_index"],
    }
    assert client.prompts["crystalvision/history/existing"] == "edited in the UI"
    assert tracer.seed_prompts({"single/action": "A"}) == []  # idempotent


def test_update_prompts_publishes_a_new_version_only_when_the_text_differs():
    client = FakeClient(
        prompts={
            "crystalvision/history/action": "old text",
            "crystalvision/history/state": "same",
        }
    )
    tracer = LangfuseTracer(client)
    wanted = {"history/action": "new", "history/state": "same", "history/news": "N"}
    assert tracer.seed_prompts(wanted) == ["crystalvision/history/news"]  # create only
    assert client.prompts["crystalvision/history/action"] == "old text"
    updated = tracer.seed_prompts(wanted, update=True)
    assert updated == ["crystalvision/history/action"]  # news is now up to date
    assert client.prompts["crystalvision/history/action"] == "new"
    assert tracer.seed_prompts(wanted, update=True) == []  # idempotent


def test_main_update_prompts_flag(monkeypatch, capsys):
    client = FakeClient(prompts={"crystalvision/history/system": "stale"})
    tracer = LangfuseTracer(client)
    monkeypatch.setattr(tracing, "default_tracer", lambda refresh=False: tracer)
    assert tracing.main(["--seed-prompts"]) == 0
    assert client.prompts["crystalvision/history/system"] == "stale"  # left alone
    assert tracing.main(["--update-prompts"]) == 0
    assert client.prompts["crystalvision/history/system"] == SYSTEM_PROMPT
    assert "Created or updated prompts" in capsys.readouterr().out


def test_seed_prompts_does_not_create_on_other_errors():
    client = FakeClient(fail_on="get_prompt")
    tracer = LangfuseTracer(client)
    assert tracer.seed_prompts({"system": "S"}) == [] and client.created == []


def test_default_prompts_are_all_local_templates():
    prompts = tracing.default_prompts()
    kinds = ["system", "state", "action", "payment", "choice", "mulligan", "retry"]
    assert list(prompts) == [
        *(f"history/{kind}" for kind in [*kinds, "news"]),
        *(f"single/{kind}" for kind in kinds),
    ]
    assert prompts["history/system"] == SYSTEM_PROMPT
    assert prompts["single/system"] == local_template("single/system")
    assert prompts["history/mulligan"] != prompts["single/mulligan"]


def test_main_seeds_all_prompts_into_both_folders(monkeypatch, capsys):
    client = FakeClient()
    tracer = LangfuseTracer(client)
    monkeypatch.setattr(tracing, "default_tracer", lambda refresh=False: tracer)
    assert tracing.main(["--seed-prompts"]) == 0
    out = capsys.readouterr().out
    assert all(f"crystalvision/{name}" in out for name in tracing.default_prompts())
    assert len(client.created) == 15 and client.flushed == 1
    names = {call["name"] for call in client.created}
    assert {n.split("/")[1] for n in names} == {"history", "single"}
    assert all(call["labels"] == ["production"] for call in client.created)


# ------------------------------------------------------------ simulate CLI
def run_cli(*flags):
    from crystalvision import simulate

    return simulate.main(
        ["2016_FFVII", "2016_FFX", "--seed", "1", "--max-turns", "2", "--llm", "1",
         "--llm-fallback", "--llm-max-calls", "0", *flags]
    )  # fmt: skip


def test_simulate_cli_traces_by_default_and_runs_untraced_without_langfuse(capsys):
    from crystalvision import simulate

    assert simulate.build_parser().parse_args(["a", "b"]).langfuse is True
    assert run_cli() in (0, 1)  # no --langfuse flag: tracing is still attempted
    out = capsys.readouterr().out
    assert "Langfuse tracing is not available" in out
    assert "--no-langfuse" in out
    assert run_cli("--langfuse") in (0, 1)  # the old explicit flag still works
    assert "Langfuse tracing is not available" in capsys.readouterr().out


def test_simulate_cli_traces_a_game_when_langfuse_is_configured(monkeypatch, capsys):
    created = fake_langfuse(monkeypatch)
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    assert run_cli() in (0, 1)
    assert created == [{"base_url": "http://localhost:3000"}]
    out = capsys.readouterr().out
    assert "Langfuse tracing is not available" not in out
    assert "Langfuse session: fftcg-" in out  # where to find the game in Langfuse


def test_simulate_cli_no_langfuse_opts_out_even_when_configured(monkeypatch, capsys):
    forbid_client(monkeypatch)
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    assert run_cli("--no-langfuse") in (0, 1)
    assert "Langfuse" not in capsys.readouterr().out


def test_play_card_payment_unaffected_by_tracer_choice():
    """Same model replies give the same moves with and without tracing."""
    game, action = payment_game()
    plain = LLMAgent(ScriptedChatModel(first_index), seed=1).choose_payment(
        game, action
    )
    llm, _ = traced()
    assert llm.choose_payment(game, action) == plain
    assert isinstance(action, PlayCard)


def test_agent_traces_by_default_and_can_opt_out(monkeypatch):
    model = ScriptedChatModel(first_index)
    assert LLMAgent(model).tracer is NULL_TRACER  # no keys: graceful, untraced

    created = fake_langfuse(monkeypatch)
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    tracing._default = None
    agent = LLMAgent(model)
    assert agent.tracer.enabled and created  # configured: on without any argument
    assert LLMAgent(model, tracer=False).tracer is NULL_TRACER
    assert LLMAgent(model, tracer=NULL_TRACER).tracer is NULL_TRACER


# ------------------------------------------------------ the real SDK, offline
def test_real_sdk_client_accepts_every_call_the_tracer_makes(monkeypatch):
    """A real ``Langfuse`` client with tracing off: same code path, no network.

    Guards the SDK call signatures (``start_as_current_observation``,
    ``propagate_attributes``, ``update``, the LangChain ``CallbackHandler``) that the fakes above cannot check.
    """
    monkeypatch.setattr(tracing, "propagate_attributes", real_propagate)
    monkeypatch.setattr(tracing, "LangfuseUsageHandler", RealUsageHandler)
    client = Langfuse(
        public_key="pk-test",
        secret_key="sk-test",
        base_url="http://localhost:1",
        tracing_enabled=False,
    )
    tracer = LangfuseTracer(client)
    tracer.start_session(seed=3, decks="A vs B")
    model = ScriptedChatModel(
        first_index,
        model="claude-haiku-5-5",
        usage={
            "input_tokens": 50,
            "output_tokens": 3,
            "input_token_details": {"cache_read": 30},
        },
        cost=0.0002,
    )
    llm = LLMAgent(model, seed=1, tracer=tracer)
    game = real_game()

    assert llm.pick_index(game, game.legal_actions()) == 0
    assert llm.ask_choice(game, 0, "Pick", ["a", "b"], "src") == 0
    pay_game, action = payment_game()
    assert llm.choose_payment(pay_game, action).payment is not None
    tracer.flush()
    assert tracer.enabled  # no call was rejected by the SDK
    assert llm.usage.summary()["cache_read_input_tokens"] == 90  # 3 calls x 30


def test_package_main_runs_the_langfuse_check(capsys):
    import runpy
    import sys

    sys.argv, saved = ["llm"], sys.argv
    try:
        with pytest.raises(SystemExit) as exit_info:
            runpy.run_module("crystalvision.simulation.llm", run_name="__main__")
    finally:
        sys.argv = saved
    assert exit_info.value.code == 1  # not configured in the test environment
    assert "LANGFUSE_PUBLIC_KEY" in capsys.readouterr().out


def test_langfuse_state_prompt_is_rendered_once_and_passed_to_the_others():
    client = FakeClient(prompts=REMOTE)
    tracer = LangfuseTracer(client)
    llm = LLMAgent(ScriptedChatModel(["nonsense", '{"action": 0}']), tracer=tracer)
    game = real_game()
    llm.pick_index(game, game.legal_actions())

    first, second = client.generations
    assert first["input"][1]["content"].startswith("REMOTE REMOTE STATE T1 YOU (")
    assert "| max " in first["input"][1]["content"]
    # the retry shows the same rendered state in the kind prompt's history
    assert second["input"][1] == first["input"][1]
    agent = client.kinds("agent")[0]
    assert agent["metadata"]["state_prompt_version"] == "1"
    assert set(agent["input"]["state"]) == set(tracing_state_variables())


def tracing_state_variables():
    from crystalvision.simulation.llm.prompts import STATE_VARIABLES

    return STATE_VARIABLES


def test_unusable_state_template_falls_back_to_the_local_one(caplog):
    client = FakeClient(
        prompts={"crystalvision/history/state": "{{not_a_state_variable}}"}
    )
    llm, _ = traced(client)
    assert llm.prompts.ref("state").source == "local"
    game = real_game()
    llm.pick_index(game, game.legal_actions())
    assert "Turn 1; it is your turn." in client.generations[0]["input"][1]["content"]
    assert "unknown variables" in caplog.text


def test_history_is_visible_to_langfuse_as_the_conversation():
    client = FakeClient()
    llm = LLMAgent(
        ScriptedChatModel(first_index),
        seed=1,
        history_turns=2,
        tracer=LangfuseTracer(client),
    )
    game = real_game()
    llm.pick_index(game, game.legal_actions())
    llm.pick_index(game, game.legal_actions())

    first, second = client.generations
    assert [m["role"] for m in first["input"]] == ["system", "user"]
    assert [m["role"] for m in second["input"]] == [
        "system",
        "user",
        "assistant",
        "user",
    ]
    agents = client.kinds("agent")
    assert [a["metadata"]["history_messages"] for a in agents] == ["0", "2"]


# ------------------------------------------------------------ .env loading
@pytest.fixture
def dotenv_cleanup():
    """``load_dotenv`` writes ``os.environ`` directly: undo it after the test."""
    yield
    for name in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"):
        os.environ.pop(name, None)


def test_load_env_reads_the_nearest_dotenv_without_overriding(
    monkeypatch, tmp_path, capsys, dotenv_cleanup
):
    from crystalvision.simulation.llm.env import load_env

    (tmp_path / ".env").write_text(
        "LANGFUSE_PUBLIC_KEY=pk-from-file\nLANGFUSE_SECRET_KEY=sk-from-file\n"
        "LANGFUSE_HOST=http://file.example:3000\n"
    )
    nested = tmp_path / "a" / "b"
    nested.mkdir(parents=True)
    monkeypatch.chdir(nested)
    monkeypatch.delenv("CRYSTALVISION_LOAD_DOTENV")
    monkeypatch.setenv("LANGFUSE_HOST", "http://shell.example:3000")  # already set

    assert load_env() == str(tmp_path / ".env")
    assert os.environ["LANGFUSE_PUBLIC_KEY"] == "pk-from-file"
    assert os.environ["LANGFUSE_SECRET_KEY"] == "sk-from-file"
    assert os.environ["LANGFUSE_HOST"] == "http://shell.example:3000"  # not overridden
    assert "pk-from-file" not in capsys.readouterr().out  # values are never printed


def test_load_env_is_a_noop_without_a_file(monkeypatch, tmp_path):
    from crystalvision.simulation.llm.env import load_env

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CRYSTALVISION_LOAD_DOTENV")
    monkeypatch.setattr("crystalvision.simulation.llm.env.find_dotenv", lambda **_: "")
    assert load_env() is None


def test_load_env_can_be_switched_off(monkeypatch, tmp_path, dotenv_cleanup):
    from crystalvision.simulation.llm.env import load_env

    (tmp_path / ".env").write_text("LANGFUSE_PUBLIC_KEY=pk-x\n")
    monkeypatch.chdir(tmp_path)
    for value in ("0", "false", "no"):
        monkeypatch.setenv("CRYSTALVISION_LOAD_DOTENV", value)
        assert load_env() is None
    assert "LANGFUSE_PUBLIC_KEY" not in os.environ


def test_simulate_cli_picks_up_langfuse_keys_from_a_dotenv(
    monkeypatch, tmp_path, capsys, dotenv_cleanup
):
    created = fake_langfuse(monkeypatch)
    (tmp_path / ".env").write_text(
        "LANGFUSE_PUBLIC_KEY=pk-file\nLANGFUSE_SECRET_KEY=sk-file\n"
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CRYSTALVISION_LOAD_DOTENV")
    assert run_cli() in (0, 1)
    assert created == [{"base_url": "http://localhost:3000"}]  # traced, from the file
    assert "Langfuse tracing is not available" not in capsys.readouterr().out
