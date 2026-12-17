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
    def __init__(self, record):
        self.record = record

    def update(self, **fields):
        self.record["updates"].append(fields)
        for key, value in fields.items():
            self.record[key] = value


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
        self.depth = 0
        FakeClient.current = self

    @contextmanager
    def start_as_current_observation(self, **fields):
        if self.fail_on == "observe":
            raise RuntimeError("langfuse is down")
        record = {"updates": [], "depth": self.depth, **fields}
        self.observations.append(record)
        self.depth += 1
        try:
            yield FakeObservation(record)
        finally:
            self.depth -= 1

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
    ref = tracer.get_prompt("chat/system", "local")
    assert ref.text == "local" and ref.name == "crystalvision/chat/system"
    assert tracer.seed_prompts({"chat/system": "x"}) == []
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
def test_action_decision_is_one_trace_with_a_generation():
    llm, (client, tracer) = traced()
    tracer.start_session(session_id="game-1", seed=3, decks="2016_FFVII vs 2016_FFX")
    game = real_game()
    actions = game.legal_actions()
    index = llm.pick_index(game, actions)

    assert client.propagated[0]["session_id"] == "game-1"
    assert client.propagated[0]["trace_name"] == "fftcg-action"
    assert {"crystalvision", "fftcg", "seed:3", "kind:action"} <= set(
        client.propagated[0]["tags"]
    )
    assert client.propagated[0]["metadata"]["decks"] == "2016_FFVII vs 2016_FFX"

    (agent,) = client.kinds("agent")
    (generation,) = client.kinds("generation")
    assert agent["name"] == "fftcg-action" and agent["depth"] == 0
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
    assert "kind:payment" in client.propagated[0]["tags"]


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
    metadata = client.propagated[0]["metadata"]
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


# --------------------------------------------------------------- prompts
REMOTE = {
    "crystalvision/chat/system": "REMOTE SYSTEM",
    "crystalvision/shared/state": "REMOTE STATE T{{turn}} {{you_summary}}",
    "crystalvision/chat/action": "REMOTE {{state}} | {{actions}} | max {{last_index}}",
    "crystalvision/chat/payment": "REMOTE PAY {{action}} {{options}} {{last_index}}",
    "crystalvision/chat/choice": "REMOTE {{header}}{% if source %} by {{source}}{% endif %}: {{options}}",
    "crystalvision/shared/retry": "REMOTE RETRY {{key}} {{last_index}}",
    "crystalvision/chat/mulligan": "REMOTE MULLIGAN {{turn_order}} {{hand}} {{last_index}}",
}


def test_prompts_come_from_langfuse_when_they_exist():
    client = FakeClient(prompts=REMOTE)
    llm, _ = traced(client)
    game = real_game()
    llm.pick_index(game, game.legal_actions())

    assert llm.system_prompt == "REMOTE SYSTEM"
    assert llm.prompts.ref("action").name == "crystalvision/chat/action"
    (generation,) = client.kinds("generation")
    system, user = generation["input"]
    assert system["content"] == "REMOTE SYSTEM"
    assert user["content"].startswith("REMOTE REMOTE STATE T1")  # state filled in
    assert "| max " in user["content"] and "[0] " in user["content"]
    # linked to the user template's version
    assert generation["prompt"] is llm.prompts.ref("action").linked
    metadata = client.kinds("agent")[0]["metadata"]
    assert metadata["prompt"] == "crystalvision/chat/action"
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


def test_mulligan_is_traced_as_a_turn_zero_decision_with_its_own_prompt():
    from .test_simulation_llm_agent import mulligan_game

    client = FakeClient(prompts=REMOTE)
    llm, (_, tracer) = traced(client)
    llm.model = ScriptedChatModel(['{"mulligan": 1}'])
    assert llm.choose_mulligan(mulligan_game(), 0) is True

    (agent,) = client.kinds("agent")
    assert agent["name"] == "fftcg-mulligan"
    assert set(agent["input"]) == {
        "turn_order",
        "hand",
        "card_text",
        "opponent_decision",
        "hand_size",
        "deck_size",
        "last_index",
    }  # no game state at turn 0
    metadata = agent["metadata"]
    assert metadata["kind"] == "mulligan" and metadata["turn"] == "0"
    assert metadata["phase"] == "MULLIGAN" and metadata["seat"] == "0"
    assert metadata["prompt"] == "crystalvision/chat/mulligan"
    assert metadata["prompt_source"] == "langfuse"
    assert agent["output"] == {"mulligan": 1, "label": "mulligan"}
    (generation,) = client.kinds("generation")
    assert generation["input"][-1]["content"].startswith("REMOTE MULLIGAN you go first")
    assert generation["prompt"] is llm.prompts.ref("mulligan").linked


def test_single_turn_mode_uses_the_single_prompt_folder():
    single_remote = {
        "crystalvision/single/system": "SINGLE SYSTEM",
        "crystalvision/single/action": "SINGLE {{state}} | {{actions}}",
        "crystalvision/chat/system": "CHAT SYSTEM",
        "crystalvision/shared/state": "SHARED STATE {{turn}}",
    }
    client = FakeClient(prompts=single_remote)
    llm, _ = traced(client, history_turns=0)
    assert llm.prompts.mode == "single" and llm.system_prompt == "SINGLE SYSTEM"
    assert llm.prompts.ref("action").name == "crystalvision/single/action"
    assert llm.prompts.ref("payment").name == "crystalvision/single/payment"
    assert llm.prompts.ref("payment").source == "local"  # not in Langfuse
    assert llm.prompts.ref("state").name == "crystalvision/shared/state"
    game = real_game()
    llm.pick_index(game, game.legal_actions())
    (generation,) = client.kinds("generation")
    assert generation["input"][-1]["content"].startswith("SINGLE SHARED STATE 1 | [0] ")
    metadata = client.kinds("agent")[0]["metadata"]
    assert metadata["prompt"] == "crystalvision/single/action"
    assert metadata["prompt_mode"] == "single"

    chat, _ = traced(FakeClient(prompts=single_remote))  # the default: chat folder
    assert chat.prompts.mode == "chat" and chat.system_prompt == "CHAT SYSTEM"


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
    assert metadata["prompt"] == "crystalvision/chat/action"


def test_prompt_fetch_error_falls_back_and_disables_tracing():
    client = FakeClient(fail_on="get_prompt")
    llm, _ = traced(client)
    assert llm.system_prompt == SYSTEM_PROMPT and not llm.tracer.enabled
    assert {ref.source for ref in llm.prompts.refs.values()} == {"local"}


def test_blank_remote_prompt_is_ignored():
    client = FakeClient(prompts={"crystalvision/chat/system": "   "})
    llm, _ = traced(client)
    assert llm.system_prompt == SYSTEM_PROMPT


def test_unusable_remote_template_is_skipped_with_a_warning(caplog):
    client = FakeClient(
        prompts={
            "crystalvision/chat/action": "{{unknown_variable}} {{state}}",
            "crystalvision/chat/payment": "{% if %}",
            "crystalvision/chat/system": "REMOTE SYSTEM",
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


def test_prompt_names_are_prefixed_once():
    assert tracing.prompt_name("system") == "crystalvision/chat/system"
    assert (
        tracing.prompt_name("crystalvision/chat/system") == "crystalvision/chat/system"
    )
    assert tracing.SYSTEM_PROMPT_NAME == "crystalvision/chat/system"
    assert tracing.PROMPT_LABEL == "production"


def test_prompt_is_fetched_by_label():
    seen = []

    class Client(FakeClient):
        def get_prompt(self, name, **kwargs):
            seen.append((name, kwargs))
            return super().get_prompt(name, **kwargs)

    client = Client()
    LangfuseTracer(client).get_prompt("single/system", "local")
    ((name, kwargs),) = seen
    assert name == "crystalvision/single/system"
    assert kwargs["label"] == "production" and kwargs["fallback"] == "local"
    assert kwargs["type"] == "text"


def test_seed_prompts_creates_only_the_missing_ones_with_tags_and_variables():
    client = FakeClient(prompts={"crystalvision/chat/system": "edited in the UI"})
    tracer = LangfuseTracer(client)
    created = tracer.seed_prompts(
        {"chat/system": "default", "single/action": "A {{state}}"}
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
    assert call["config"] == {"variables": ["state", "actions", "last_index"]}
    assert client.prompts["crystalvision/chat/system"] == "edited in the UI"
    assert tracer.seed_prompts({"single/action": "A"}) == []  # idempotent


def test_seed_prompts_does_not_create_on_other_errors():
    client = FakeClient(fail_on="get_prompt")
    tracer = LangfuseTracer(client)
    assert tracer.seed_prompts({"chat/system": "S"}) == [] and client.created == []


def test_default_prompts_are_all_local_templates():
    prompts = tracing.default_prompts()
    assert list(prompts) == [
        f"{folder}/{name}"
        for folder in ("chat", "single")
        for name in ("system", "action", "payment", "choice", "mulligan")
    ] + ["shared/state", "shared/retry"]
    assert prompts["chat/system"] == SYSTEM_PROMPT
    assert prompts["chat/system"] != prompts["single/system"]


def test_main_seeds_all_prompts(monkeypatch, capsys):
    client = FakeClient()
    tracer = LangfuseTracer(client)
    monkeypatch.setattr(tracing, "default_tracer", lambda refresh=False: tracer)
    assert tracing.main(["--seed-prompts"]) == 0
    out = capsys.readouterr().out
    assert all(f"crystalvision/{key}" in out for key in tracing.default_prompts())
    assert len(client.created) == 12 and client.flushed == 1
    assert {call["name"].split("/")[1] for call in client.created} == {
        "chat",
        "single",
        "shared",
    }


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
    assert "Langfuse tracing is not available" not in capsys.readouterr().out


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
        prompts={"crystalvision/shared/state": "{{not_a_state_variable}}"}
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
