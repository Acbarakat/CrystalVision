"""Langfuse tracing and prompt management for the LLM player.

``langfuse`` is a regular dependency (Poetry group ``simulation``, written
against 5.x) and is used directly. What is optional is the *configuration*:
:func:`default_tracer` returns a live :class:`LangfuseTracer` only when
``LANGFUSE_PUBLIC_KEY`` and ``LANGFUSE_SECRET_KEY`` are set, tracing is not
switched off with ``LANGFUSE_TRACING_ENABLED=false`` and the server accepts
the keys (``LANGFUSE_BASE_URL`` or ``LANGFUSE_HOST``, default
``http://localhost:3000``; ``LANGFUSE_TRACING_ENVIRONMENT`` is read by the
SDK). Otherwise it returns the no-op :data:`NULL_TRACER`, and an agent simply
runs with the local prompt. A Langfuse call that fails mid-game (server down,
...) logs one warning and disables tracing for the rest of the run: telemetry
never ends a game.

What is recorded: one Langfuse trace per game (:meth:`Tracer.start_session`
starts it; its name is ``fftcg-game`` and its ``session_id`` the game's
session). The game root observation is opened by the game's first decision,
normally the turn-0 mulligan, and stays open until the game ends
(:meth:`Tracer.end_session`, also done by :meth:`Tracer.flush` and by the
next ``start_session``). Every model decision (``kind`` is ``mulligan``, the
turn-0 keep-or-mulligan decision, ``action``, ``payment`` or ``choice``) is an
``agent`` observation (name ``fftcg-<kind>``) *nested under that one root*,
with the messages and game context as input/metadata and the chosen index and
label as output; none is a root of its own. The model calls are LangChain runs
reported by Langfuse's LangChain callback handler (:meth:`Tracer.callbacks`): a
chain observation per attempt with a ``generation`` inside (model, parameters,
messages, reply, token usage when the provider reports it and the linked
Langfuse prompt version).
"""

from __future__ import annotations

import json
import logging
import os
import time
from contextlib import ExitStack, contextmanager
from typing import Any, Iterator, Sequence

from langfuse import Langfuse, propagate_attributes
from langfuse.api import NotFoundError
from langfuse.langchain import CallbackHandler

from .env import load_env
from .usage import result_usage, without_usage
from .prompts import (
    PROMPT_LABEL,
    PROMPT_PREFIX,
    PromptRef,
    default_prompts,
    prompt_config,
    prompt_name,
    prompt_tags,
)

logger = logging.getLogger(__name__)

DEFAULT_HOST = "http://localhost:3000"
DEFAULT_TAGS = ("crystalvision", "fftcg")
# Langfuse propagated metadata values: at most this many characters *after* the
# SDK JSON-encodes them (quotes and escapes count), else it drops the value
MAX_METADATA_CHARS = 200
GAME_TRACE_NAME = "fftcg-game"  # the one trace (and its root) of a game
SYSTEM_PROMPT_NAME = prompt_name("history/system")
PROMPT_FETCH_TIMEOUT = 3  # seconds; a slow server must not stall a game


def _short(value: Any) -> str:
    """``str(value)`` cut so its JSON encoding stays within the metadata limit."""
    text = str(value)[:MAX_METADATA_CHARS]
    while len(json.dumps(text, ensure_ascii=False)) > MAX_METADATA_CHARS:
        excess = len(json.dumps(text, ensure_ascii=False)) - MAX_METADATA_CHARS
        text = text[:-excess]
    return text


class _WithCost:
    """A Langfuse observation whose next ``update`` also carries ``cost_details``."""

    def __init__(self, observation, cost: float) -> None:
        self._observation = observation
        self._cost = cost

    def update(self, **fields):
        return self._observation.update(**fields, cost_details={"total": self._cost})

    def __getattr__(self, name):
        return getattr(self._observation, name)


class UsageReporting:
    """Mixin for Langfuse's LangChain handler: report usage the way Langfuse wants.

    On every model run it turns LangChain's ``usage_metadata`` into Langfuse
    ``usage_details`` with mutually exclusive buckets and matching key names
    (:func:`~crystalvision.simulation.llm.usage.normalize_usage`) and hands
    them to the handler as ``llm_output["usage"]`` (all other usage fields are
    stripped from the copy it sees, so nothing is counted twice). A cost the
    chat model reports (``response_metadata["cost_usd"]``, e.g. the ``claude``
    CLI's ``total_cost_usd``) is ingested as ``cost_details``; without one
    Langfuse infers cost from the model name and a matching model definition.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._reported_costs: dict = {}

    def on_llm_end(self, response, *, run_id, parent_run_id=None, **kwargs):
        patched = response
        try:
            usage, cost, _model = result_usage(response)
            if usage is not None or cost is not None:
                patched = without_usage(response)
                if usage is not None:
                    patched.llm_output = {**(patched.llm_output or {}), "usage": usage}
                if cost is not None:
                    self._reported_costs[run_id] = cost
        except Exception as err:  # noqa: BLE001 - usage is decoration only
            logger.warning("Could not normalize LLM usage for Langfuse: %r", err)
            patched = response
        return super().on_llm_end(
            patched, run_id=run_id, parent_run_id=parent_run_id, **kwargs
        )

    def _detach_observation(self, run_id):
        observation = super()._detach_observation(run_id)
        cost = self._reported_costs.pop(run_id, None)
        if observation is None or cost is None:
            return observation
        return _WithCost(observation, cost)


class LangfuseUsageHandler(UsageReporting, CallbackHandler):
    """Langfuse's LangChain callback handler with :class:`UsageReporting`."""


class _NullHandle:
    """Stands in for a decision/generation when tracing is off."""

    def update(self, **_fields) -> None:
        return None

    def finish(self, **_fields) -> None:
        return None


@contextmanager
def _null_context(handle) -> Iterator[Any]:
    yield handle


NULL_HANDLE = _NullHandle()


class Tracer:
    """Disabled tracer: every method is a no-op (the default)."""

    enabled = False
    client = None

    def decision(self, name: str, **_fields):
        return _null_context(NULL_HANDLE)

    def start_session(self, session_id: str | None = None, **_metadata) -> str | None:
        return None

    def end_session(self) -> None:
        return None

    def callbacks(self) -> list:
        """LangChain callbacks to pass in a run config (none when disabled)."""
        return []

    def get_prompt(self, name: str, fallback: str) -> PromptRef:
        """The ``production`` prompt ``name`` (``<mode>/<kind>``, in the
        ``crystalvision/`` folder) from Langfuse, else ``fallback``."""
        return PromptRef(fallback, name=prompt_name(name))

    def seed_prompts(self, defaults: dict[str, str], update: bool = False) -> list[str]:
        """Create (or with ``update`` revise) prompts in Langfuse (nothing when
        disabled)."""
        return []

    def flush(self) -> None:
        return None


NULL_TRACER = Tracer()


class _Observation:
    """A live Langfuse observation behind a failure-proof wrapper."""

    def __init__(self, tracer: LangfuseTracer, observation, ctx) -> None:
        self.tracer = tracer
        self.observation = observation
        self.ctx = ctx

    def update(self, **fields) -> None:
        self.tracer._guard(lambda: self.observation.update(**fields))

    finish = update


class LangfuseTracer(Tracer):
    """Tracer backed by a :class:`langfuse.Langfuse` client."""

    enabled = True

    def __init__(self, client: Langfuse, *, tags: Sequence[str] = DEFAULT_TAGS) -> None:
        self.client = client
        self.tags = list(tags)
        self.session_id: str | None = None
        self.context: dict[str, Any] = {}
        self.enabled = True
        self._root = None  # the open game root observation, if any

    # -- failure policy ---------------------------------------------------
    def _guard(self, call):
        """Run a Langfuse call; on failure warn once and disable tracing."""
        if not self.enabled:
            return None
        try:
            return call()
        except Exception as err:  # noqa: BLE001 - tracing must never break a game
            self.enabled = False
            logger.warning("Langfuse call failed, tracing disabled: %r", err)
            return None

    # -- session ------------------------------------------------------------
    def start_session(self, session_id: str | None = None, **metadata) -> str:
        """Start a game: one Langfuse session and one trace for it.

        The trace's root observation is opened lazily by the first decision
        (the turn-0 mulligan) and every later decision nests under it.
        ``metadata`` (e.g. ``seed``, ``decks``, ``seat``) is attached to the
        trace and its observations until the next ``start_session``. A game
        still open is ended first.
        """
        self.end_session()
        self.session_id = session_id or f"fftcg-{int(time.time())}-{os.getpid()}"
        self.context = {key: value for key, value in metadata.items()}
        return self.session_id

    def end_session(self) -> None:
        """End the open game root observation (the trace is complete)."""
        root, self._root = self._root, None
        if root is None:
            return
        try:
            root.end()
        except Exception as err:  # noqa: BLE001 - tracing must never break a game
            self.enabled = False
            logger.warning("Langfuse call failed, tracing disabled: %r", err)

    def _game_root(self):
        """The game's root observation, opened on first use under its own
        ``propagate_attributes`` scope (session, trace name, session tags and
        metadata, but none of the first decision's).

        It is not made the *current* observation: each decision nests under it
        explicitly, so it does not matter which thread or call stack asks.
        """
        if self._root is None:
            with propagate_attributes(
                session_id=self.session_id,
                trace_name=GAME_TRACE_NAME,
                tags=self._tags(),
                metadata=self._metadata(None),
            ):
                self._root = self.client.start_observation(
                    name=GAME_TRACE_NAME,
                    as_type="span",
                    input=self._metadata(None),
                    metadata=self._metadata(None),
                )
        return self._root

    def _metadata(self, extra: dict | None) -> dict[str, str]:
        merged = {**self.context, **(extra or {})}
        return {
            str(key): _short(value)
            for key, value in merged.items()
            if value is not None
        }

    def _tags(self, extra: Sequence[str] = ()) -> list[str]:
        tags = [*self.tags, *extra]
        seed = self.context.get("seed")
        if seed is not None:
            tags.append(f"seed:{seed}")
        return list(dict.fromkeys(tags))

    # -- observations ---------------------------------------------------------
    @contextmanager
    def _observe(self, name: str, as_type: str, parent, **fields) -> Iterator[Any]:
        if not self.enabled:
            yield NULL_HANDLE
            return
        stack = ExitStack()
        try:
            observation = stack.enter_context(
                parent.start_as_current_observation(
                    name=name, as_type=as_type, **fields
                )
            )
        except Exception as err:  # noqa: BLE001
            self.enabled = False
            logger.warning("Langfuse call failed, tracing disabled: %r", err)
            yield NULL_HANDLE
            return
        handle = _Observation(self, observation, stack)
        try:
            yield handle
        except BaseException as err:
            handle.update(level="ERROR", status_message=f"{type(err).__name__}: {err}")
            raise
        finally:
            self._guard(stack.close)

    @contextmanager
    def decision(
        self,
        name: str,
        *,
        input: Any = None,
        metadata: dict | None = None,
        tags: Sequence[str] = (),
    ) -> Iterator[Any]:
        """One model decision, nested under the game's root observation (see
        the module docstring); yields a handle (``update``). Errors raised
        inside are recorded (on the decision and on the root) and re-raised."""
        if not self.enabled:
            yield NULL_HANDLE
            return
        stack = ExitStack()
        try:
            root = self._game_root()
            stack.enter_context(
                propagate_attributes(
                    session_id=self.session_id,
                    trace_name=GAME_TRACE_NAME,
                    tags=self._tags(tags),
                    metadata=self._metadata(metadata),
                )
            )
        except Exception as err:  # noqa: BLE001
            self.enabled = False
            logger.warning("Langfuse call failed, tracing disabled: %r", err)
            yield NULL_HANDLE
            return
        try:
            with self._observe(
                name, "agent", root, input=input, metadata=self._metadata(metadata)
            ) as handle:
                try:
                    yield handle
                except BaseException as err:
                    message = f"{name}: {type(err).__name__}: {err}"
                    self._guard(
                        lambda: root.update(level="ERROR", status_message=message)
                    )
                    raise
        finally:
            self._guard(stack.close)

    def callbacks(self) -> list:
        """A fresh Langfuse LangChain handler: nests the model runs of the
        current decision observation (and links managed prompts)."""
        return self._guard(lambda: [LangfuseUsageHandler()]) or []

    # -- prompt management --------------------------------------------------
    def get_prompt(self, name: str, fallback: str) -> PromptRef:
        full = prompt_name(name)
        fetched = self._guard(
            lambda: self.client.get_prompt(
                full,
                label=PROMPT_LABEL,
                type="text",
                fallback=fallback,
                fetch_timeout_seconds=PROMPT_FETCH_TIMEOUT,
            )
        )
        text = getattr(fetched, "prompt", None)
        if fetched is None or not isinstance(text, str) or not text.strip():
            return PromptRef(fallback, name=full)
        if getattr(fetched, "is_fallback", False):  # server had no such prompt
            return PromptRef(fallback, name=full)
        return PromptRef(text, fetched, full)

    def seed_prompts(self, defaults: dict[str, str], update: bool = False) -> list[str]:
        """Create (label ``production``, project tags, variables in ``config``)
        the prompts Langfuse does not have yet.

        Existing prompts are left alone, so edits made in the Langfuse UI are
        never overwritten, unless ``update`` is true: then an existing prompt
        whose ``production`` text differs from the local file gets a new
        version (the old ones stay in Langfuse's history). Returns the names
        created or updated.
        """
        changed: list[str] = []
        for name, text in defaults.items():
            full = prompt_name(name)
            current = self._guard(lambda full=full: self._current(full))
            if current is None:  # a Langfuse error: do nothing for this prompt
                continue
            if current[0] and not (update and current[1] != text):
                continue
            if (
                self._guard(
                    lambda full=full, text=text: self.client.create_prompt(
                        name=full,
                        prompt=text,
                        labels=[PROMPT_LABEL],
                        tags=prompt_tags(full),
                        config=prompt_config(full),
                        type="text",
                    )
                )
                is not None
            ):
                changed.append(full)
        return changed

    def _current(self, full_name: str) -> tuple[bool, str | None]:
        """``(exists, text)`` of the ``production`` version of ``full_name``."""
        try:
            fetched = self.client.get_prompt(
                full_name,
                label=PROMPT_LABEL,
                type="text",
                max_retries=0,
                fetch_timeout_seconds=PROMPT_FETCH_TIMEOUT,
            )
        except NotFoundError:  # 404: absent; other errors (network, auth) propagate
            return (False, None)
        return (True, getattr(fetched, "prompt", None))

    def flush(self) -> None:
        """End the game's root observation, then send everything."""
        self.end_session()
        self._guard(self.client.flush)


_default: Tracer | None = None


def default_tracer(refresh: bool = False) -> Tracer:
    """The process-wide tracer from the environment (disabled unless configured).

    Enabled only when ``LANGFUSE_PUBLIC_KEY`` and ``LANGFUSE_SECRET_KEY`` are
    set, ``LANGFUSE_TRACING_ENABLED`` is not false and ``auth_check`` succeeds
    against ``LANGFUSE_BASE_URL``/``LANGFUSE_HOST`` (default
    ``http://localhost:3000``). An unreachable server or rejected keys log a
    warning and give the disabled tracer.
    """
    global _default
    if _default is not None and not refresh:
        return _default
    _default = _tracer_from_env()
    return _default


def _tracer_from_env() -> Tracer:
    if not (
        os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY")
    ):
        return NULL_TRACER
    if os.environ.get("LANGFUSE_TRACING_ENABLED", "").lower() in ("0", "false", "no"):
        return NULL_TRACER
    host = (
        os.environ.get("LANGFUSE_BASE_URL")
        or os.environ.get("LANGFUSE_HOST")
        or DEFAULT_HOST
    )
    try:
        client = Langfuse(base_url=host)  # keys come from the environment
        if not client.auth_check():
            logger.warning("Langfuse auth check failed at %s; tracing disabled", host)
            return NULL_TRACER
    except Exception as err:  # noqa: BLE001 - unreachable server, bad config, ...
        logger.warning("Langfuse unavailable, tracing disabled: %r", err)
        return NULL_TRACER
    return LangfuseTracer(client)


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m crystalvision.simulation.llm``: check/seed Langfuse."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Check the Langfuse connection and seed the default prompts."
    )
    parser.add_argument(
        "--seed-prompts",
        action="store_true",
        help=(
            f"create the missing '{PROMPT_PREFIX}history/*' and "
            f"'{PROMPT_PREFIX}single/*' prompts with label '{PROMPT_LABEL}'"
        ),
    )
    parser.add_argument(
        "--update-prompts",
        action="store_true",
        help=(
            "also publish a new 'production' version of the prompts that exist "
            "but differ from the local files (overwrites edits made in the UI)"
        ),
    )
    args = parser.parse_args(argv)
    load_env()
    tracer = default_tracer(refresh=True)
    if not tracer.enabled:
        print(
            "Langfuse is not enabled: set LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY "
            f"for a reachable server (LANGFUSE_BASE_URL defaults to {DEFAULT_HOST}); "
            "see docs/simulation.md."
        )
        return 1
    print("Langfuse connection OK")
    if args.seed_prompts or args.update_prompts:
        created = tracer.seed_prompts(default_prompts(), update=args.update_prompts)
        print(f"Created or updated prompts: {created or 'none (already present)'}")
        tracer.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
