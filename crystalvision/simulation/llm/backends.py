"""LangChain chat models for :class:`~crystalvision.simulation.llm.LLMAgent`.

The agent talks to any LangChain ``BaseChatModel``; this module provides the
ones the project uses:

* :func:`make_ollama` builds a :class:`langchain_ollama.ChatOllama` (the same
  integration as ``crystalvision/lang``) configured for deterministic,
  short, schema-bounded replies, including the per-request ``num_gpu`` /
  ``num_ctx`` options.
* :class:`ChatClaudeCLI` is a small ``BaseChatModel`` around the logged-in
  ``claude`` CLI (``claude -p``): no API key, no tools, no project context.
  Use :class:`langchain_anthropic.ChatAnthropic` instead if you have an API
  key; the agent accepts any chat model.
* :class:`ScriptedChatModel` is the offline fake the tests use.

The agent asks for JSON-schema-bounded replies by binding ``format=<schema>``
(:func:`structured_kwargs`), which ``ChatOllama`` and the two classes here
understand; for other models the reply is only prompt-constrained and parsed
strictly.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from typing import Any, Callable, Sequence

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_ollama import ChatOllama
from pydantic import ConfigDict, Field, PrivateAttr

from .usage import COST_KEY

# The owner's "qwen xs one" in the local ``ollama list``: the IQ4_XS quant of
# Qwen4-35B-A3B (the other qwen entries are Q4_K_M / IQ3_S / Q2_K builds).
DEFAULT_OLLAMA_MODEL = "smtek/Qwen4-35B-A3B:IQ4_XS"
DEFAULT_OLLAMA_HOST = "http://localhost:11434"
DEFAULT_CLAUDE_MODEL = "claude-haiku-5-5"

_ROLES = {"human": "user", "ai": "assistant", "system": "system"}


def _env_int(name: str, default: int | None = None) -> int | None:
    """Integer value of environment variable ``name``, else ``default``."""
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from None


class BackendError(RuntimeError):
    """A chat backend could not produce a reply (CLI exit, bad payload)."""


def as_dicts(messages: Sequence[BaseMessage]) -> list[dict]:
    """LangChain messages as ``{"role", "content"}`` dicts."""
    return [
        {"role": _ROLES.get(message.type, message.type), "content": message.text}
        for message in messages
    ]


def make_ollama(
    model: str | None = None,
    host: str | None = None,
    *,
    temperature: float = 0.0,
    seed: int | None = 0,
    max_tokens: int = 64,
    timeout: float = 120.0,
    think: bool | None = False,
    num_ctx: int | None = 8192,
    keep_alive: str | None = "30m",
    num_gpu: int | None = None,
) -> ChatOllama:
    """A :class:`~langchain_ollama.ChatOllama` for the LLM player.

    Deterministic by default (``temperature=0``, fixed ``seed``). ``model``
    falls back to ``OLLAMA_MODEL`` then the project's Qwen4 IQ4_XS build, the
    server to ``OLLAMA_HOST`` then ``http://localhost:11434``. ``max_tokens``
    bounds the reply (``num_predict``), ``timeout`` each HTTP request and
    ``think=False`` keeps reasoning models from spending that budget on a
    hidden chain of thought. ``num_gpu`` (or ``OLLAMA_NUM_GPU``) caps the GPU
    layers for models too big for the card and ``num_ctx`` (``OLLAMA_NUM_CTX``
    when ``num_ctx=None``) sizes the context window; both travel as per-request
    ``options`` and are omitted when unset. No network is touched here.
    """
    host = host or os.environ.get("OLLAMA_HOST") or DEFAULT_OLLAMA_HOST
    if "://" not in host:
        host = f"http://{host}"
    return ChatOllama(
        model=model or os.environ.get("OLLAMA_MODEL") or DEFAULT_OLLAMA_MODEL,
        base_url=host.rstrip("/"),
        temperature=temperature,
        seed=seed,
        num_predict=max_tokens,
        num_ctx=_env_int("OLLAMA_NUM_CTX", num_ctx) if num_ctx is None else num_ctx,
        num_gpu=_env_int("OLLAMA_NUM_GPU") if num_gpu is None else num_gpu,
        reasoning=think,
        keep_alive=keep_alive,
        client_kwargs={"timeout": timeout},
    )


def structured_kwargs(model: Any, schema: dict) -> dict:
    """``bind`` kwargs that make ``model`` answer in ``schema`` (empty if unsupported)."""
    if isinstance(model, (ChatOllama, ChatClaudeCLI, ScriptedChatModel)):
        return {"format": schema}
    return {}


class ChatClaudeCLI(BaseChatModel):
    """Claude through the local ``claude`` CLI (``claude -p``, one call per reply).

    Uses the logged-in Claude Code install, so it needs no API key or SDK. The
    call is isolated from any project: no tools, no session saved, no settings,
    memory or skills loaded (it runs in an empty temporary directory) and the
    system prompt is exactly the one the agent sends. A ``format=<schema>``
    argument becomes ``--json-schema``; the structured answer is returned as
    JSON text. Any non-zero exit, error result, timeout or missing binary
    raises :class:`BackendError`.
    """

    model: str = Field(
        default_factory=lambda: os.environ.get("CLAUDE_MODEL") or DEFAULT_CLAUDE_MODEL
    )
    binary: str = Field(
        default_factory=lambda: os.environ.get("CLAUDE_BIN") or "claude"
    )
    timeout: float = 120.0
    effort: str | None = None

    @property
    def _llm_type(self) -> str:
        return "claude-cli"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"model": self.model, "effort": self.effort}

    def command(self, system: str, schema: dict | None = None) -> list[str]:
        """The CLI argv for one call (the prompt itself goes on stdin)."""
        argv = [
            self.binary,
            "-p",
            "--model",
            self.model,
            "--tools",
            "",
            "--no-session-persistence",
            "--disable-slash-commands",
            "--setting-sources",
            "",
            "--output-format",
            "json",
            "--system-prompt",
            system,
        ]
        if schema is not None:
            argv += ["--json-schema", json.dumps(schema)]
        if self.effort is not None:
            argv += ["--effort", self.effort]
        return argv

    @staticmethod
    def render_prompt(messages: Sequence[BaseMessage]) -> tuple[str, str]:
        """``(system prompt, transcript)`` for the CLI's single-prompt input."""
        parts = as_dicts(messages)
        system = "\n\n".join(m["content"] for m in parts if m["role"] == "system")
        turns = [m for m in parts if m["role"] != "system"]
        if len(turns) == 1:
            return system, turns[0]["content"]
        labels = {"user": "User", "assistant": "Assistant"}
        return system, "\n\n".join(
            f"{labels.get(m['role'], m['role'])}: {m['content']}" for m in turns
        )

    def complete(
        self, messages: Sequence[BaseMessage], schema: dict | None = None
    ) -> str:
        """Run the CLI once and return the reply text."""
        return self.call(messages, schema)[0]

    def call(
        self, messages: Sequence[BaseMessage], schema: dict | None = None
    ) -> tuple[str, dict]:
        """Run the CLI once: ``(reply text, the CLI's JSON result)``."""
        system, prompt = self.render_prompt(messages)
        try:
            with tempfile.TemporaryDirectory() as workdir:
                done = subprocess.run(
                    self.command(system, schema),
                    input=prompt,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout,
                    cwd=workdir,
                )
        except (OSError, subprocess.SubprocessError) as err:
            raise BackendError(f"claude CLI failed: {err}") from err
        if done.returncode != 0:
            detail = (done.stderr or done.stdout).strip()[:300]
            raise BackendError(f"claude CLI exited {done.returncode}: {detail}")
        try:
            data = json.loads(done.stdout)
        except ValueError as err:
            raise BackendError(
                f"claude CLI gave non-JSON: {done.stdout[:200]!r}"
            ) from err
        if not isinstance(data, dict) or data.get("is_error"):
            raise BackendError(f"claude CLI error: {str(data)[:300]}")
        if data.get("structured_output") is not None:
            return json.dumps(data["structured_output"]), data
        if "result" not in data:
            raise BackendError(f"Unexpected claude CLI reply: {str(data)[:200]}")
        return str(data["result"]), data

    def _message(self, text: str, data: dict) -> AIMessage:
        """The reply with the CLI's usage and cost (when it reports them).

        Usage follows the LangChain convention: ``input_tokens`` counts the
        whole prompt, the cache reads/writes are broken out in
        ``input_token_details`` (the CLI's own ``input_tokens`` excludes them).
        """
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        fresh = int(usage.get("input_tokens") or 0)
        read = int(usage.get("cache_read_input_tokens") or 0)
        written = int(usage.get("cache_creation_input_tokens") or 0)
        output = int(usage.get("output_tokens") or 0)
        metadata: dict[str, Any] = {
            "model_name": next(iter(data.get("modelUsage") or {}), self.model)
        }
        cost = data.get("total_cost_usd")
        if isinstance(cost, (int, float)):
            metadata[COST_KEY] = float(cost)
        kwargs: dict[str, Any] = {}
        if usage:
            kwargs["usage_metadata"] = {
                "input_tokens": fresh + read + written,
                "output_tokens": output,
                "total_tokens": fresh + read + written + output,
                "input_token_details": {"cache_read": read, "cache_creation": written},
            }
        return AIMessage(content=text, response_metadata=metadata, **kwargs)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        text, data = self.call(messages, kwargs.get("format"))
        message = self._message(text, data)
        return ChatResult(generations=[ChatGeneration(message=message)])


class ScriptedChatModel(BaseChatModel):
    """Offline fake chat model: replies come from a script or a callable.

    ``replies`` is a sequence of reply strings (or exceptions to raise),
    consumed in order; once exhausted the last one repeats. Alternatively pass a
    callable ``reply(messages, schema) -> str`` where ``messages`` are
    ``{"role", "content"}`` dicts. Every call is recorded in ``calls`` as
    ``(messages, schema)``. ``usage`` (a LangChain ``usage_metadata`` mapping,
    or a list of them per call, the last repeating) and ``cost`` (USD per call)
    are attached to the replies to exercise token/cost reporting.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    model: str = "scripted"
    calls: list = Field(default_factory=list)
    usage: Any = None
    cost: float | None = None
    _script: Any = PrivateAttr(default=None)

    def __init__(
        self,
        replies: Sequence[str | BaseException] | Callable[..., str] = (
            '{"action": 0}',
        ),
        **kwargs: Any,
    ) -> None:
        if isinstance(replies, str):
            raise TypeError("replies must be a list of strings, not one string")
        super().__init__(**kwargs)
        self._script = replies if callable(replies) else list(replies)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        schema = kwargs.get("format")
        dicts = as_dicts(messages)
        self.calls.append((dicts, schema))
        if callable(self._script):
            reply = self._script(dicts, schema)
        else:
            reply = self._script[min(len(self.calls) - 1, len(self._script) - 1)]
            if isinstance(reply, BaseException):
                raise reply
        extra: dict[str, Any] = {}
        usage = self.usage
        if isinstance(usage, (list, tuple)):
            usage = usage[min(len(self.calls) - 1, len(usage) - 1)]
        if usage:
            usage = dict(usage)
            usage.setdefault(
                "total_tokens",
                usage.get("input_tokens", 0) + usage.get("output_tokens", 0),
            )
            extra["usage_metadata"] = usage
        metadata = {"model_name": self.model}
        if self.cost is not None:
            metadata[COST_KEY] = self.cost
        message = AIMessage(content=reply, response_metadata=metadata, **extra)
        return ChatResult(generations=[ChatGeneration(message=message)])
