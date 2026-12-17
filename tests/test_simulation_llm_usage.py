"""Token and cost reporting of the LLM player (offline: fakes, no network)."""

import importlib
import json
import subprocess

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from crystalvision.simulation.llm import ChatClaudeCLI, LLMAgent, ScriptedChatModel
from crystalvision.simulation.llm.tracing import UsageReporting, _WithCost
from crystalvision.simulation.llm.usage import (
    COST_KEY,
    UsageTotals,
    normalize_usage,
    result_usage,
    without_usage,
)

from .test_simulation_llm_agent import first_index, real_game


def buckets_without_total(usage):
    return {key: value for key, value in usage.items() if key != "total"}


# ------------------------------------------------------------ normalization
def test_claude_cache_counts_become_exclusive_buckets():
    usage = {
        "input_tokens": 600,  # LangChain: the whole prompt, cache included
        "output_tokens": 40,
        "total_tokens": 640,
        "input_token_details": {"cache_read": 400, "cache_creation": 150},
    }
    got = normalize_usage(usage, "claude-haiku-5-5")
    assert got == {
        "input": 50,
        "cache_read_input_tokens": 400,
        "cache_creation_input_tokens": 150,
        "output": 40,
        "total": 640,
    }
    assert sum(buckets_without_total(got).values()) == got["total"] == 640  # no overlap


def test_openai_style_inclusive_counts_follow_the_langfuse_example():
    """The worked example of Langfuse's token tracking docs."""
    usage = {
        "input_tokens": 17903,
        "output_tokens": 188,
        "total_tokens": 18091,
        "input_token_details": {"cache_read": 17817},
    }
    assert normalize_usage(usage, "gpt-4o") == {
        "input_cached_tokens": 17817,
        "input": 86,
        "output": 188,
        "total": 18091,
    }


def test_reasoning_tokens_are_split_out_of_output():
    usage = {
        "input_tokens": 10,
        "output_tokens": 30,
        "output_token_details": {"reasoning": 20},
    }
    got = normalize_usage(usage, "o3")
    assert got == {
        "output_reasoning_tokens": 20,
        "input": 10,
        "output": 10,
        "total": 40,
    }


def test_plain_counts_and_missing_usage():
    assert normalize_usage({"input_tokens": 7, "output_tokens": 3}, "qwen") == {
        "input": 7,
        "output": 3,
        "total": 10,
    }
    assert normalize_usage({}, "x") is None
    assert normalize_usage(None, "x") is None
    assert normalize_usage({"input_tokens": 0, "output_tokens": 0}, "x") is None
    # zero cache buckets are not reported, and counts never go negative
    zero = {
        "input_tokens": 5,
        "output_tokens": 1,
        "input_token_details": {"cache_read": 0},
    }
    assert normalize_usage(zero, "claude-x") == {"input": 5, "output": 1, "total": 6}
    over = {
        "input_tokens": 5,
        "output_tokens": 1,
        "input_token_details": {"cache_read": 9},
    }
    assert normalize_usage(over, "claude-x")["input"] == 0


def result(message):
    return LLMResult(generations=[[ChatGeneration(message=message)]])


def test_result_usage_reads_message_model_and_reported_cost():
    message = AIMessage(
        content="x",
        usage_metadata={"input_tokens": 9, "output_tokens": 1, "total_tokens": 10},
        response_metadata={"model_name": "claude-haiku-5-5", COST_KEY: 0.002},
    )
    usage, cost, model = result_usage(result(message))
    assert usage == {"input": 9, "output": 1, "total": 10}
    assert (cost, model) == (0.002, "claude-haiku-5-5")
    assert result_usage(result(AIMessage(content="x"))) == (None, None, None)


def test_without_usage_strips_every_usage_field_but_keeps_the_reply():
    message = AIMessage(
        content="reply",
        usage_metadata={"input_tokens": 9, "output_tokens": 1, "total_tokens": 10},
        response_metadata={
            "usage": {"input_tokens": 9},
            "model_name": "m",
            COST_KEY: 1.0,
        },
    )
    original = LLMResult(
        generations=[
            [
                ChatGeneration(
                    message=message, generation_info={"usage_metadata": {"x": 1}}
                )
            ]
        ],
        llm_output={"token_usage": {"prompt_tokens": 3}, "model_name": "m"},
    )
    clean = without_usage(original)
    kept = clean.generations[0][0].message
    assert kept.content == "reply" and kept.usage_metadata is None
    assert kept.response_metadata == {"model_name": "m"}
    assert clean.generations[0][0].generation_info is None
    assert clean.llm_output == {"model_name": "m"}
    assert original.generations[0][
        0
    ].message.usage_metadata  # the original is untouched


# ------------------------------------------------- the handler Langfuse uses
def test_langfuse_parser_reads_our_buckets_unchanged_and_would_misname_raw_ones():
    """Through the SDK's own parser: no double counting, Langfuse key names."""
    handler = importlib.import_module("langfuse.langchain.CallbackHandler")
    message = AIMessage(
        content="x",
        usage_metadata={
            "input_tokens": 600,
            "output_tokens": 40,
            "total_tokens": 640,
            "input_token_details": {"cache_read": 400, "cache_creation": 150},
        },
        response_metadata={"model_name": "claude-haiku-5-5"},
    )
    raw = handler._parse_usage(result(message))
    assert "input_cache_read" in raw  # the SDK default naming: not a priced key

    usage, _cost, _model = result_usage(result(message))
    patched = without_usage(result(message))
    patched.llm_output = {"usage": usage}
    assert handler._parse_usage(patched) == usage
    assert usage["cache_read_input_tokens"] == 400 and usage["input"] == 50


class Recorder:
    """Stands in for the SDK handler underneath ``UsageReporting``."""

    def __init__(self):
        self.ended = []
        self.observations = {}

    def on_llm_end(self, response, *, run_id, parent_run_id=None, **kwargs):
        self.ended.append((run_id, response))

    def _detach_observation(self, run_id):
        return self.observations.get(run_id)


class Reporting(UsageReporting, Recorder):
    pass


class Observation:
    def __init__(self):
        self.updates = []

    def update(self, **fields):
        self.updates.append(fields)
        return self


def test_reporting_hands_normalized_usage_to_the_handler_and_ingests_cost():
    handler = Reporting()
    message = AIMessage(
        content="x",
        usage_metadata={
            "input_tokens": 100,
            "output_tokens": 10,
            "total_tokens": 110,
            "input_token_details": {"cache_read": 60},
        },
        response_metadata={"model_name": "claude-haiku-5-5", COST_KEY: 0.0004},
    )
    handler.on_llm_end(result(message), run_id="r1")
    _, seen = handler.ended[0]
    assert seen.llm_output["usage"] == {
        "cache_read_input_tokens": 60,
        "input": 40,
        "output": 10,
        "total": 110,
    }
    assert seen.generations[0][0].message.usage_metadata is None  # nothing re-read

    observation = Observation()
    handler.observations["r1"] = observation
    ending = handler._detach_observation("r1")
    assert isinstance(ending, _WithCost)
    ending.update(output="x", model="m")
    assert observation.updates == [
        {"output": "x", "model": "m", "cost_details": {"total": 0.0004}}
    ]
    assert handler._detach_observation("r1") is observation  # the cost was consumed


def test_reporting_without_usage_or_cost_changes_nothing():
    handler = Reporting()
    plain = result(AIMessage(content="x"))
    handler.on_llm_end(plain, run_id="r")
    assert handler.ended[0][1] is plain
    handler.observations["r"] = Observation()
    assert handler._detach_observation("r") is handler.observations["r"]


def test_reporting_survives_unexpected_results():
    handler = Reporting()
    broken = object()  # not an LLMResult at all
    handler.on_llm_end(broken, run_id="r")
    assert handler.ended[0][1] is broken


def test_usage_without_cost_leaves_pricing_to_langfuse():
    handler = Reporting()
    message = AIMessage(
        content="x",
        usage_metadata={"input_tokens": 3, "output_tokens": 1, "total_tokens": 4},
        response_metadata={"model_name": "qwen"},
    )
    handler.on_llm_end(result(message), run_id="r")
    handler.observations["r"] = Observation()
    assert not isinstance(
        handler._detach_observation("r"), _WithCost
    )  # no cost_details


# ----------------------------------------------------- what the models report
def test_agent_adds_up_usage_and_cost_across_calls_and_retries():
    model = ScriptedChatModel(
        ["nonsense", '{"action": 0}'],
        model="claude-haiku-5-5",
        usage=[
            {
                "input_tokens": 100,
                "output_tokens": 5,
                "input_token_details": {"cache_read": 80},
            },
            {
                "input_tokens": 120,
                "output_tokens": 6,
                "input_token_details": {"cache_read": 90},
            },
        ],
        cost=0.001,
    )
    llm = LLMAgent(model, seed=1)
    game = real_game()
    llm.pick_index(game, game.legal_actions())

    assert llm.usage.summary() == {
        "model_calls": 2,
        "input": 20 + 30,
        "cache_read_input_tokens": 80 + 90,
        "output": 11,
        "total": 100 + 5 + 120 + 6,
        "cost_usd": 0.002,
    }


def test_agent_without_reported_usage_only_counts_calls():
    llm = LLMAgent(ScriptedChatModel(first_index), seed=1)
    game = real_game()
    llm.pick_index(game, game.legal_actions())
    assert llm.usage.summary() == {"model_calls": 1}
    assert isinstance(llm.usage, UsageTotals)


def test_claude_cli_reports_usage_and_cost_from_its_json(monkeypatch):
    data = {
        "is_error": False,
        "result": '{"action": 1}',
        "structured_output": {"action": 1},
        "total_cost_usd": 0.0001233,
        "usage": {
            "input_tokens": 2,
            "cache_creation_input_tokens": 593,
            "cache_read_input_tokens": 0,
            "output_tokens": 9,
        },
        "modelUsage": {"claude-haiku-5-5": {"costUSD": 0.0001233}},
    }
    monkeypatch.setattr(
        "subprocess.run",
        lambda *a, **k: subprocess.CompletedProcess([], 0, json.dumps(data), ""),
    )
    reply = ChatClaudeCLI().invoke(
        [HumanMessage(content="x")], format={"type": "object"}
    )
    assert reply.usage_metadata["input_tokens"] == 2 + 0 + 593  # LangChain: inclusive
    assert reply.usage_metadata["input_token_details"] == {
        "cache_read": 0,
        "cache_creation": 593,
    }
    assert reply.response_metadata == {
        "model_name": "claude-haiku-5-5",
        COST_KEY: 0.0001233,
    }

    llm = LLMAgent(ChatClaudeCLI(), seed=1)
    game = real_game()
    llm.pick_index(game, game.legal_actions())
    assert llm.usage.summary() == {
        "model_calls": 1,
        "input": 2,
        "cache_creation_input_tokens": 593,
        "output": 9,
        "total": 604,
        "cost_usd": 0.000123,
    }


def test_ollama_token_counts_become_input_and_output(monkeypatch):
    import ollama

    from crystalvision.simulation.llm import make_ollama

    def chat(self, **params):
        yield ollama.ChatResponse(
            model=params["model"],
            message=ollama.Message(role="assistant", content='{"action": 0}'),
            done=True,
            done_reason="stop",
            prompt_eval_count=1234,
            eval_count=7,
        )

    monkeypatch.setattr(ollama.Client, "chat", chat)
    llm = LLMAgent(make_ollama(), seed=1)
    game = real_game()
    llm.pick_index(game, game.legal_actions())
    assert llm.usage.summary() == {
        "model_calls": 1,
        "input": 1234,
        "output": 7,
        "total": 1241,
    }  # local model: no cost reported, none invented


def test_simulate_cli_prints_the_usage_line(monkeypatch, capsys):
    from crystalvision import simulate

    def run(argv, input, **_kwargs):
        schema = json.loads(argv[argv.index("--json-schema") + 1])
        data = {
            "structured_output": json.loads(first_index([], schema)),
            "total_cost_usd": 0.01,
            "usage": {"input_tokens": 4, "output_tokens": 2},
        }
        return subprocess.CompletedProcess([], 0, json.dumps(data), "")

    monkeypatch.setattr("subprocess.run", run)
    code = simulate.main(
        ["2016_FFVII", "2016_FFX", "--seed", "3", "--llm", "1", "--llm-backend",
         "claude", "--max-turns", "5"]
    )  # fmt: skip
    out = capsys.readouterr().out
    assert code == 0 and "LLM usage: {'model_calls'" in out and "'cost_usd'" in out


@pytest.mark.parametrize("model", ["qwen", "gpt-4o", "claude-haiku-5-5"])
def test_buckets_never_overlap(model):
    usage = {
        "input_tokens": 500,
        "output_tokens": 80,
        "total_tokens": 580,
        "input_token_details": {"cache_read": 300},
        "output_token_details": {"reasoning": 30},
    }
    got = normalize_usage(usage, model)
    assert sum(buckets_without_total(got).values()) == got["total"] == 580
