"""Optional Langfuse tracing and prompt management for the LLM player.

Everything here is opt-in and never breaks a game. The Langfuse SDK is
imported lazily (``poetry install --with simulation``; written against 5.x) and used only
when ``LANGFUSE_PUBLIC_KEY`` and ``LANGFUSE_SECRET_KEY`` are set (the SDK's
standard variables; ``LANGFUSE_HOST``/``LANGFUSE_BASE_URL`` default to
``http://localhost:3000`` here, ``LANGFUSE_TRACING_ENVIRONMENT`` and
``LANGFUSE_TRACING_ENABLED=false`` are honoured by the SDK). Without the
package, keys, a reachable server or valid credentials :func:`default_tracer`
returns a disabled :class:`Tracer` and every method is a no-op. A failing
Langfuse call logs one warning and disables tracing for the rest of the run.

What is recorded, per model decision (``kind`` is ``action``, ``payment`` or
``choice``): one trace (name ``fftcg-<kind>``) holding an ``agent``
observation with the options and game context as input/metadata and the chosen
index and label as output, plus one ``generation`` per model call with the
model, parameters, messages, reply, usage/cost when the backend reports it
and the linked Langfuse prompt version. Traces of one game share a Langfuse
``session_id`` (``Tracer.start_session``); tags mark the game and the
environment.
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import ExitStack, contextmanager
from typing import Any, Callable, Iterator, Sequence

logger = logging.getLogger(__name__)

DEFAULT_HOST = "http://localhost:3000"
DEFAULT_TAGS = ("crystalvision", "fftcg")
MAX_METADATA_CHARS = 200  # Langfuse propagated metadata values are short strings
PROMPT_PREFIX = "crystalvision-"
PROMPT_LABEL = "production"  # the stable label agents fetch
SYSTEM_PROMPT_NAME = f"{PROMPT_PREFIX}system"
PROMPT_FETCH_TIMEOUT = 3  # seconds; a slow server must not stall a game


def prompt_name(name: str) -> str:
    """``name`` with the ``crystalvision-`` prefix every managed prompt has."""
    return name if name.startswith(PROMPT_PREFIX) else f"{PROMPT_PREFIX}{name}"


class PromptRef:
    """Prompt text plus the Langfuse prompt object to link generations to."""

    def __init__(self, text: str, linked=None, name: str | None = None) -> None:
        self.text = text
        self.linked = linked  # None for the local default
        self.name = name

    @property
    def source(self) -> str:
        return "langfuse" if self.linked is not None else "local"


def _import_langfuse():
    """The ``langfuse`` module, or None when the SDK is not installed."""
    try:
        import langfuse
    except ImportError:
        return None
    return langfuse


class _NullHandle:
    """Stands in for a decision/generation when tracing is off."""

    def update(self, **_fields) -> None:
        return None

    def generation(self, *_args, **_kwargs):
        return _null_context(_NullHandle())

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

    def get_prompt(self, name: str, fallback: str) -> PromptRef:
        """The ``production`` prompt ``name`` from Langfuse, else ``fallback``."""
        return PromptRef(fallback)

    def seed_prompts(self, defaults: dict[str, str]) -> list[str]:
        """Create prompts missing in Langfuse (nothing when disabled)."""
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

    def generation(
        self,
        *,
        model: str | None,
        messages: Sequence[dict],
        model_parameters: dict | None = None,
        prompt=None,
        metadata: dict | None = None,
    ):
        """A ``generation`` child for one model call."""
        return self.tracer._observe(
            "fftcg.llm",
            "generation",
            input=[dict(message) for message in messages],
            model=model,
            model_parameters=model_parameters or None,
            prompt=prompt,
            metadata=metadata,
        )


class LangfuseTracer(Tracer):
    """Tracer backed by a Langfuse client (injectable for tests).

    ``propagate`` is ``langfuse.propagate_attributes`` (session, tags and
    metadata shared by every observation of a trace).
    """

    enabled = True

    def __init__(
        self,
        client,
        propagate: Callable[..., Any],
        *,
        tags: Sequence[str] = DEFAULT_TAGS,
        environment: str | None = None,
    ) -> None:
        self.client = client
        self.propagate = propagate
        self.tags = list(tags)
        self.environment = environment
        self.session_id: str | None = None
        self.context: dict[str, Any] = {}
        self.enabled = True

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
        """Group the following decisions under one Langfuse session (a game).

        ``metadata`` (e.g. ``seed``, ``decks``, ``seat``) is attached to every
        trace until the next ``start_session``.
        """
        self.session_id = session_id or f"fftcg-{int(time.time())}-{os.getpid()}"
        self.context = {key: value for key, value in metadata.items()}
        return self.session_id

    def _metadata(self, extra: dict | None) -> dict[str, str]:
        merged = {**self.context, **(extra or {})}
        return {
            str(key): str(value)[:MAX_METADATA_CHARS]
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
    def _observe(self, name: str, as_type: str, **fields) -> Iterator[Any]:
        if not self.enabled:
            yield NULL_HANDLE
            return
        stack = ExitStack()
        try:
            observation = stack.enter_context(
                self.client.start_as_current_observation(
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
        """One trace for one model decision; yields a handle (``update``,
        ``generation``). Errors raised inside are recorded and re-raised."""
        if not self.enabled:
            yield NULL_HANDLE
            return
        stack = ExitStack()
        try:
            stack.enter_context(
                self.propagate(
                    session_id=self.session_id,
                    trace_name=name,
                    tags=self._tags(tags),
                    metadata=self._metadata(metadata),
                    environment=self.environment,
                )
            )
        except Exception as err:  # noqa: BLE001
            self.enabled = False
            logger.warning("Langfuse call failed, tracing disabled: %r", err)
            yield NULL_HANDLE
            return
        try:
            with self._observe(
                name, "agent", input=input, metadata=self._metadata(metadata)
            ) as handle:
                yield handle
        finally:
            self._guard(stack.close)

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

    def seed_prompts(self, defaults: dict[str, str]) -> list[str]:
        """Create (label ``production``) the prompts Langfuse does not have yet.

        Existing prompts are left alone, so edits made in the Langfuse UI are
        never overwritten. Returns the names created.
        """
        created: list[str] = []
        for name, text in defaults.items():
            full = prompt_name(name)
            existing = self._guard(lambda full=full: self._exists(full))
            if existing is None or existing:
                continue
            if (
                self._guard(
                    lambda full=full, text=text: self.client.create_prompt(
                        name=full, prompt=text, labels=[PROMPT_LABEL], type="text"
                    )
                )
                is not None
            ):
                created.append(full)
        return created

    def _exists(self, full_name: str) -> bool:
        """Whether ``full_name`` has a ``production`` version on the server."""
        try:
            self.client.get_prompt(
                full_name,
                label=PROMPT_LABEL,
                type="text",
                max_retries=0,
                fetch_timeout_seconds=PROMPT_FETCH_TIMEOUT,
            )
        except Exception as err:  # noqa: BLE001
            # The SDK raises NotFoundError (404) when the prompt is absent;
            # anything else (network, auth) must not trigger a create.
            if type(err).__name__ == "NotFoundError" or "not found" in str(err).lower():
                return False
            raise
        return True

    def flush(self) -> None:
        self._guard(self.client.flush)


_default: Tracer | None = None


def default_tracer(refresh: bool = False) -> Tracer:
    """The process-wide tracer from the environment (disabled unless configured).

    Enabled only when the SDK is installed, ``LANGFUSE_PUBLIC_KEY`` and
    ``LANGFUSE_SECRET_KEY`` are set and ``auth_check`` succeeds against
    ``LANGFUSE_HOST`` (default ``http://localhost:3000``). Any problem logs a
    warning and returns the disabled tracer.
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
    module = _import_langfuse()
    if module is None:
        logger.warning("Langfuse keys are set but the langfuse package is missing")
        return NULL_TRACER
    try:
        host = (
            os.environ.get("LANGFUSE_BASE_URL")
            or os.environ.get("LANGFUSE_HOST")
            or DEFAULT_HOST
        )
        client = module.Langfuse(host=host)
        if not client.auth_check():
            logger.warning("Langfuse auth check failed at %s; tracing disabled", host)
            return NULL_TRACER
    except Exception as err:  # noqa: BLE001 - unreachable server, bad config, ...
        logger.warning("Langfuse unavailable, tracing disabled: %r", err)
        return NULL_TRACER
    return LangfuseTracer(
        client,
        module.propagate_attributes,
        environment=os.environ.get("LANGFUSE_TRACING_ENVIRONMENT"),
    )


def default_prompts() -> dict[str, str]:
    """The local default of every managed prompt, by (unprefixed) name."""
    from .observation import SYSTEM_PROMPT

    return {"system": SYSTEM_PROMPT}


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m crystalvision.simulation.llm.tracing``: check/seed Langfuse."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Check the Langfuse connection and seed the default prompts."
    )
    parser.add_argument(
        "--seed-prompts",
        action="store_true",
        help=f"create the missing '{PROMPT_PREFIX}*' prompts with label '{PROMPT_LABEL}'",
    )
    args = parser.parse_args(argv)
    tracer = default_tracer(refresh=True)
    if not tracer.enabled:
        print(
            "Langfuse is not enabled: install 'langfuse' and set LANGFUSE_PUBLIC_KEY "
            "and LANGFUSE_SECRET_KEY (LANGFUSE_HOST defaults to "
            f"{DEFAULT_HOST}); see docs/simulation.md."
        )
        return 1
    print("Langfuse connection OK")
    if args.seed_prompts:
        created = tracer.seed_prompts(default_prompts())
        print(f"Created prompts: {created or 'none (already present)'}")
        tracer.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
