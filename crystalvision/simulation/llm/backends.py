"""Chat-model backends for :class:`~crystalvision.simulation.llm.LLMAgent`.

A backend is anything with ``complete(messages, *, schema=None) -> str``:
``messages`` is a list of ``{"role", "content"}`` dicts and ``schema`` an
optional JSON schema the reply should follow. It returns the raw reply text
and may raise on any failure; the agent turns every failure into a safe
fallback, so a backend never has to be defensive.

:class:`OllamaChatModel` talks to a local Ollama daemon over its HTTP API
with only the standard library (no langchain import, no network at import
time). :class:`ScriptedChatModel` is the offline fake the tests use.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import urllib.error
import urllib.request
from typing import Callable, Protocol, Sequence

# The owner's "qwen xs one" in the local ``ollama list``: the IQ4_XS quant of
# Qwen4-35B-A3B (the other qwen entries are Q4_K_M / IQ3_S / Q2_K builds).
DEFAULT_OLLAMA_MODEL = "smtek/Qwen4-35B-A3B:IQ4_XS"
DEFAULT_OLLAMA_HOST = "http://localhost:11434"


def _env_int(name: str, default: int | None = None) -> int | None:
    """Integer value of environment variable ``name``, else ``default``."""
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from None


class ChatModel(Protocol):
    """Anything that can answer a chat (see the module docstring)."""

    def complete(self, messages: Sequence[dict], *, schema: dict | None = None) -> str:
        """Return the model's reply text for ``messages``."""


class BackendError(RuntimeError):
    """The backend could not produce a reply (network, HTTP, bad payload)."""


class OllamaChatModel:
    """Local Ollama ``/api/chat`` backend.

    Deterministic by default: ``temperature=0`` and a fixed ``seed``. The
    ``schema`` the agent passes is sent as Ollama's structured-output
    ``format`` so the reply is valid JSON. ``max_tokens`` bounds the reply
    (``num_predict``) and ``timeout`` bounds each HTTP request, which is the
    per-call token/time budget; ``think=False`` keeps reasoning models from
    spending that budget on a hidden chain of thought. ``num_gpu`` (or the
    ``OLLAMA_NUM_GPU`` variable) caps the GPU layers for models too big for
    the card's memory and ``num_ctx`` (default 8192; ``OLLAMA_NUM_CTX`` when
    ``num_ctx=None``) sizes the context window. Both are sent per request as
    ``options.num_gpu`` / ``options.num_ctx`` and are omitted when unset.
    """

    def __init__(
        self,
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
    ) -> None:
        self.model = model or os.environ.get("OLLAMA_MODEL") or DEFAULT_OLLAMA_MODEL
        host = host or os.environ.get("OLLAMA_HOST") or DEFAULT_OLLAMA_HOST
        if "://" not in host:
            host = f"http://{host}"
        self.host = host.rstrip("/")
        self.temperature = temperature
        self.seed = seed
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.think = think
        self.num_ctx = (
            _env_int("OLLAMA_NUM_CTX", num_ctx) if num_ctx is None else num_ctx
        )
        self.keep_alive = keep_alive
        self.num_gpu = _env_int("OLLAMA_NUM_GPU") if num_gpu is None else num_gpu

    def request_payload(
        self, messages: Sequence[dict], schema: dict | None = None
    ) -> dict:
        """The JSON body sent to ``/api/chat`` (public for tests/debugging)."""
        options: dict = {
            "temperature": self.temperature,
            "num_predict": self.max_tokens,
        }
        if self.seed is not None:
            options["seed"] = self.seed
        if self.num_ctx is not None:
            options["num_ctx"] = self.num_ctx
        if self.num_gpu is not None:
            options["num_gpu"] = self.num_gpu  # GPU layers; lower it on CUDA OOM
        payload: dict = {
            "model": self.model,
            "messages": [dict(message) for message in messages],
            "stream": False,
            "options": options,
        }
        if schema is not None:
            payload["format"] = schema
        if self.think is not None:
            payload["think"] = self.think
        if self.keep_alive is not None:
            payload["keep_alive"] = self.keep_alive
        return payload

    def complete(self, messages: Sequence[dict], *, schema: dict | None = None) -> str:
        body = json.dumps(self.request_payload(messages, schema)).encode()
        request = urllib.request.Request(
            f"{self.host}/api/chat",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.load(response)
        except urllib.error.HTTPError as err:
            detail = err.read().decode(errors="replace")[:300]
            raise BackendError(f"Ollama HTTP {err.code}: {detail}") from err
        except (urllib.error.URLError, OSError, ValueError) as err:
            raise BackendError(f"Ollama request failed: {err}") from err
        try:
            return str(data["message"]["content"])
        except (KeyError, TypeError) as err:
            raise BackendError(f"Unexpected Ollama reply: {data!r:.200}") from err


DEFAULT_CLAUDE_MODEL = "claude-haiku-5-5"


class ClaudeCLIChatModel:
    """Claude through the local ``claude`` CLI (``claude -p``, one call per reply).

    Uses the logged-in Claude Code install, so it needs no API key or SDK. The
    call is isolated from any project: no tools, no session saved, no settings,
    memory or skills loaded (it runs in an empty temporary directory) and the
    system prompt is exactly the one the agent sends. ``schema`` becomes
    ``--json-schema``; the structured answer is returned as JSON text. Any
    non-zero exit, error result, timeout or missing binary raises
    :class:`BackendError`.
    """

    def __init__(
        self,
        model: str | None = None,
        *,
        binary: str | None = None,
        timeout: float = 120.0,
        effort: str | None = None,
    ) -> None:
        self.model = model or os.environ.get("CLAUDE_MODEL") or DEFAULT_CLAUDE_MODEL
        self.binary = binary or os.environ.get("CLAUDE_BIN") or "claude"
        self.timeout = timeout
        self.effort = effort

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
    def render_prompt(messages: Sequence[dict]) -> tuple[str, str]:
        """``(system prompt, transcript)`` for the CLI's single-prompt input."""
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        turns = [m for m in messages if m["role"] != "system"]
        if len(turns) == 1:
            return system, turns[0]["content"]
        labels = {"user": "User", "assistant": "Assistant"}
        return system, "\n\n".join(
            f"{labels.get(m['role'], m['role'])}: {m['content']}" for m in turns
        )

    def complete(self, messages: Sequence[dict], *, schema: dict | None = None) -> str:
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
            return json.dumps(data["structured_output"])
        if "result" not in data:
            raise BackendError(f"Unexpected claude CLI reply: {str(data)[:200]}")
        return str(data["result"])


class ScriptedChatModel:
    """Offline fake chat model: replies come from a script or a callable.

    ``replies`` is a sequence of reply strings (or exceptions to raise),
    consumed in order; once exhausted the last one repeats. Alternatively pass a callable
    ``reply(messages, schema) -> str``. Every call is recorded in ``calls``.
    """

    def __init__(
        self,
        replies: Sequence[str | BaseException] | Callable[..., str] = (
            '{"action": 0}',
        ),
    ) -> None:
        if isinstance(replies, str):
            raise TypeError("replies must be a list of strings, not one string")
        self._callable = replies if callable(replies) else None
        self._replies = [] if callable(replies) else list(replies)
        self.calls: list[tuple[list[dict], dict | None]] = []

    def complete(self, messages: Sequence[dict], *, schema: dict | None = None) -> str:
        self.calls.append(([dict(message) for message in messages], schema))
        if self._callable is not None:
            return self._callable(messages, schema)
        index = min(len(self.calls) - 1, len(self._replies) - 1)
        reply = self._replies[index]
        if isinstance(reply, BaseException):
            raise reply
        return reply
