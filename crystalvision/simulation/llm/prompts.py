"""The LLM player's prompts: local Jinja templates plus Langfuse management.

Prompts are LangChain prompt templates (``template_format="jinja2"``): a
:class:`~langchain_core.prompts.ChatPromptTemplate` per decision kind (system
message, optional ``conversation`` of earlier decisions, the kind's user
template, optional ``history`` for the corrective retry) that is piped into the chat model. LangChain renders Jinja in a sandbox.

Every prompt the model sees is a template file in ``templates/*.j2``; nothing is
spelled out in Python except the *variables* a decision fills in. Langfuse
Prompts can replace any of them (same names, prefix ``crystalvision-``, label
``production``); the local file is the fallback when Langfuse is off or has no
usable version. Local and Langfuse texts go through the same LangChain
renderer, so a decision looks the same wherever its template came from. A
Langfuse prompt is linked to its generation through the template's
``metadata["langfuse_prompt"]`` (the Langfuse LangChain integration).

======================  =====================================  ==============
template / prompt       used for                               variables
======================  =====================================  ==============
``system``              every request (rules, reply format)    none
``state``               the acting seat's view of the game,    turn, turn_owner, decision, combat, stack,
                        rendered once per decision             you_summary, you_cp, you_hand, you_board,
                                                               opponent_summary, opponent_seen_hand,
                                                               opponent_board, card_text, events
``action``              pick one legal action                  state, actions, last_index
``payment``             pick how to pay for ``action``         state, action, options, last_index
``choice``              mid-effect choice (target, search...)  state, header, source, options, last_index
``retry``               corrective message after a bad reply   key, last_index, state
======================  =====================================  ==============

The ``state`` prompt is rendered first (from
:func:`~crystalvision.simulation.llm.observation.state_variables`, plain facts
formatted from the engine) and its text is passed as the ``state`` variable of
``action`` / ``payment`` / ``choice`` / ``retry``, so the possibly large,
slowly changing part of a request is one separate prompt that can be tuned
(for example ordered for prompt caching) on its own. ``actions`` / ``options``
are the numbered ``[N] ...`` list, ``action`` the label of the chosen action,
``header`` / ``source`` the engine's question and the asking card,
``last_index`` the highest valid number and ``key`` the JSON key the reply must
use (``action``, ``payment`` or ``choice``). The local ``retry`` template does
not repeat ``state`` (the history already holds it) but a Langfuse version may.
Templates are Jinja; plain ``{{variable}}`` placeholders are what the Langfuse
editor understands, and ``{% if %}`` is available too.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

from jinja2 import TemplateError
from langchain_core.messages import SystemMessage
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder,
    PromptTemplate,
)

logger = logging.getLogger(__name__)

PROMPT_DIR = Path(__file__).parent / "templates"
PROMPT_PREFIX = "crystalvision-"
PROMPT_LABEL = "production"  # the stable label agents fetch
PROMPT_TAGS = ("crystalvision", "fftcg", "llm-player")

#: Variables each template may use (and which a Langfuse version may use).
STATE_VARIABLES = (
    "turn",
    "turn_owner",
    "decision",
    "combat",
    "stack",
    "you_summary",
    "you_cp",
    "you_hand",
    "you_board",
    "opponent_summary",
    "opponent_seen_hand",
    "opponent_board",
    "card_text",
    "events",
)
VARIABLES: dict[str, tuple[str, ...]] = {
    "system": (),
    "state": STATE_VARIABLES,
    "action": ("state", "actions", "last_index"),
    "payment": ("state", "action", "options", "last_index"),
    "choice": ("state", "header", "source", "options", "last_index"),
    "retry": ("key", "last_index", "state"),
}
PROMPT_NAMES = tuple(VARIABLES)
DECISIONS = ("action", "payment", "choice")  # kinds that ask the model


def prompt_name(name: str) -> str:
    """``name`` with the ``crystalvision-`` prefix every managed prompt has."""
    return name if name.startswith(PROMPT_PREFIX) else f"{PROMPT_PREFIX}{name}"


def short_name(name: str) -> str:
    """``name`` without the ``crystalvision-`` prefix (the template name)."""
    return name.removeprefix(PROMPT_PREFIX)


def prompt_tags(name: str) -> list[str]:
    """Langfuse tags for a managed prompt: project tags plus ``kind:<name>``."""
    return [*PROMPT_TAGS, f"kind:{short_name(name)}"]


def prompt_config(name: str) -> dict[str, Any]:
    """Langfuse prompt config: the variables the template takes."""
    return {"variables": list(VARIABLES[short_name(name)])}


@lru_cache(maxsize=None)
def local_template(name: str) -> str:
    """The local Jinja template ``name`` (the fallback for the Langfuse prompt)."""
    name = short_name(name)
    if name not in VARIABLES:
        raise KeyError(f"Unknown prompt {name!r}; expected one of {PROMPT_NAMES}")
    return (PROMPT_DIR / f"{name}.j2").read_text(encoding="utf-8").rstrip("\n")


def default_prompts() -> dict[str, str]:
    """Local text of every managed prompt, by (unprefixed) name."""
    return {name: local_template(name) for name in PROMPT_NAMES}


def prompt_template(template: str) -> PromptTemplate:
    """``template`` as a LangChain Jinja prompt template."""
    return PromptTemplate.from_template(template, template_format="jinja2")


def render(template: str, **variables: Any) -> str:
    """``template`` filled with ``variables`` (a missing variable is an error)."""
    return prompt_template(template).format(**variables)


def check_template(name: str, template: str) -> str | None:
    """Why ``template`` cannot serve prompt ``name`` (None when it can).

    It must parse and may only use the prompt's documented variables, so a
    bad Langfuse version is caught when loaded, not in the middle of a game.
    """
    name = short_name(name)
    try:
        used = set(prompt_template(template).input_variables)
    except TemplateError as err:
        return f"does not parse: {err}"
    unknown = sorted(used - set(VARIABLES[name]))
    if unknown:
        return f"uses unknown variables {unknown} (allowed: {list(VARIABLES[name])})"
    return None


class PromptRef:
    """Prompt text plus the Langfuse prompt object to link generations to."""

    def __init__(self, text: str, linked=None, name: str | None = None) -> None:
        self.text = text
        self.linked = linked  # None for the local template
        self.name = name

    @property
    def source(self) -> str:
        return "langfuse" if self.linked is not None else "local"

    @property
    def version(self) -> int | None:
        return getattr(self.linked, "version", None)


class PromptBook:
    """The five templates of one agent, each from Langfuse or from disk.

    ``tracer`` supplies Langfuse versions (``tracer.get_prompt``; the no-op
    tracer returns the local text). ``system_prompt`` overrides the system
    text outright. A Langfuse version that does not parse or uses variables
    the decision does not provide is skipped with a warning, so a bad edit in
    the UI can not break a game.
    """

    def __init__(self, tracer=None, system_prompt: str | None = None) -> None:
        self.refs: dict[str, PromptRef] = {}
        for name in PROMPT_NAMES:
            local = local_template(name)
            if name == "system" and system_prompt is not None:
                self.refs[name] = PromptRef(system_prompt, name=prompt_name(name))
                continue
            ref = tracer.get_prompt(name, local) if tracer is not None else None
            if ref is None:
                ref = PromptRef(local, name=prompt_name(name))
            problem = check_template(name, ref.text) if ref.linked is not None else None
            if problem:
                logger.warning(
                    "Langfuse prompt %s %s; using the local template",
                    ref.name,
                    problem,
                )
                ref = PromptRef(local, name=prompt_name(name))
            self.refs[name] = ref
        self.chat_prompts = {kind: self._chat_prompt(kind) for kind in DECISIONS}
        self._state_chain = prompt_template(self.refs["state"].text) | RunnableLambda(
            lambda value: value.to_string(), name="state"
        )

    def state_chain(self) -> Runnable:
        """Renders the ``state`` prompt: ``{state variables} -> state text``."""
        return self._state_chain

    def _chat_prompt(self, kind: str) -> ChatPromptTemplate:
        prompt = ChatPromptTemplate.from_messages(
            [
                SystemMessage(content=self.system),  # literal: never templated
                MessagesPlaceholder("conversation", optional=True),  # earlier turns
                ("human", self.refs[kind].text),
                MessagesPlaceholder("history", optional=True),
            ],
            template_format="jinja2",
        )
        if self.refs[kind].linked is not None:  # Langfuse links the generation
            prompt.metadata = {"langfuse_prompt": self.refs[kind].linked}
        return prompt

    def chat_prompt(self, kind: str) -> ChatPromptTemplate:
        """Chat prompt of decision ``kind`` (``action``, ``payment``, ``choice``).

        Takes the kind's variables, plus optional ``conversation`` (earlier
        decisions, before the prompt) and ``history`` (the corrective retry,
        after it) message lists.
        """
        return self.chat_prompts[kind]

    def ref(self, name: str) -> PromptRef:
        return self.refs[name]

    @property
    def system(self) -> str:
        return self.refs["system"].text

    def render(self, name: str, **variables: Any) -> str:
        """Prompt ``name`` filled in; ``variables`` must be exactly its own."""
        expected = set(VARIABLES[name])
        if set(variables) != expected:
            raise TypeError(
                f"Prompt {name!r} takes {sorted(expected)}, got {sorted(variables)}"
            )
        return render(self.refs[name].text, **variables)

    def versions(self) -> Mapping[str, int | None]:
        return {name: ref.version for name, ref in self.refs.items()}
