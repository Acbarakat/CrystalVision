"""The LLM player's prompts: local Jinja templates plus Langfuse management.

Prompts are LangChain prompt templates (``template_format="jinja2"``): a
:class:`~langchain_core.prompts.ChatPromptTemplate` per decision kind (system
message, optional ``conversation`` of earlier decisions, the kind's user
template, optional ``history`` for the corrective retry) that is piped into the chat model. LangChain renders Jinja in a sandbox.

There are two prompt *modes*, each a folder of prompts (``history`` has an eighth, ``news``):

``history``
    The default chat mode (``LLMAgent(history_turns=None | N)``): the seat's
    earlier decisions are earlier messages of one conversation, so a message
    only carries what is *new* to it. The newest user message has the snapshot
    of the game now (``state``), then the ``news``: events since the seat's
    last decision and the text of cards not printed earlier in the
    conversation. An earlier message is rendered with ``past=True``: a
    one-line header (turn and decision window), its news and its options, with
    no snapshot and no reply-format footer. A payment right after its action
    reuses that action's message (same game state) instead of repeating it.
    The system prompt explains this and that earlier option numbers expired.
``single``
    One self-contained request per decision (``history_turns=0``): the state
    (events and card text included), the options and the reply format are
    always in the one message.

Every prompt the model sees is a template file in ``templates/<mode>/*.j2``;
nothing is spelled out in Python except the *variables* a decision fills in.
Langfuse Prompts can replace any of them: the prompt ``<mode>/<kind>`` is the
Langfuse prompt ``crystalvision/<mode>/<kind>`` (Langfuse shows the ``/`` as
folders: ``crystalvision/history/action``, ``crystalvision/single/action``,
...), label ``production``, tags ``crystalvision``, ``fftcg``, ``llm-player``,
``mode:<mode>`` and ``kind:<kind>``. The local file is the fallback when
Langfuse is off or has no usable version. Local and Langfuse texts go through
the same LangChain renderer, so a decision looks the same wherever its
template came from. A Langfuse prompt is linked to its generation through the
template's ``metadata["langfuse_prompt"]`` (the Langfuse LangChain integration).

======================  =====================================  ==============
template / prompt       used for                               variables
======================  =====================================  ==============
``system``              every request (rules, reply format)    none
``state``               the acting seat's view of the game,    turn, turn_owner, decision, combat, stack,
                        rendered once per decision             you_summary, you_cp, you_hand, you_board,
                                                               opponent_summary, opponent_seen_hand,
                                                               opponent_board (+ card_text, events: single)
``news``                (history only) events and card text    events, card_text
                        the conversation does not hold yet
``action``              pick one legal action                  state, actions, last_index
``payment``             pick how to pay for ``action``         state, action, options, last_index
``choice``              mid-effect choice (target, search...)  state, header, source, options, last_index
``mulligan``            keep or mulligan the opening hand      going, hand, card_text, options, last_index
                        (turn 0, before the game starts)
``retry``               corrective message after a bad reply   key, last_index, state
======================  =====================================  ==============

In ``history`` mode ``action``, ``payment`` and ``choice`` also take ``news``,
``past`` (true when the message is a remembered earlier decision), ``turn`` and
``decision`` (its header), and ``mulligan`` takes ``past``.

The ``state`` prompt is rendered first (from
:func:`~crystalvision.simulation.llm.observation.state_variables`, plain facts
formatted from the engine) and its text is passed as the ``state`` variable of
``action`` / ``payment`` / ``choice`` / ``retry`` (empty in a ``past`` message
unless ``history_state`` keeps it), so the possibly large, slowly changing part
of a request is one separate prompt that can be tuned (for example ordered for
prompt caching) on its own. ``mulligan`` has no ``state``: turn 0 has no
board, only the opening hand (``hand``, its ``card_text``, ``going`` first or
second and the two ``options``, see
:func:`~crystalvision.simulation.llm.observation.mulligan_variables`).
``actions`` / ``options`` are the numbered ``[N] ...`` list, ``action`` the
label of the chosen action, ``header`` / ``source`` the engine's question and
the asking card, ``last_index`` the highest valid number and ``key`` the JSON
key the reply must use (``action``, ``payment``, ``choice`` or ``mulligan``).
The local ``retry`` template does not repeat ``state`` (the history already
holds it) but a Langfuse version may. Templates are Jinja; plain
``{{variable}}`` placeholders are what the Langfuse editor understands, and
``{% if %}`` is available too.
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
PROMPT_PREFIX = "crystalvision/"  # Langfuse folder of every managed prompt
PROMPT_LABEL = "production"  # the stable label agents fetch
PROMPT_TAGS = ("crystalvision", "fftcg", "llm-player")
MODES = ("history", "single")
DEFAULT_MODE = "history"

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
_SINGLE = {
    "system": (),
    "state": STATE_VARIABLES,
    "action": ("state", "actions", "last_index"),
    "payment": ("state", "action", "options", "last_index"),
    "choice": ("state", "header", "source", "options", "last_index"),
    "mulligan": ("going", "hand", "card_text", "options", "last_index"),
    "retry": ("key", "last_index", "state"),
}
_PAST = ("news", "past", "turn", "decision")  # history mode: news, remembered
NEWS_VARIABLES = ("events", "card_text")  # what the conversation does not hold yet
_HISTORY = {
    **_SINGLE,
    # the snapshot of the game now; what is new to the conversation is ``news``
    "state": tuple(v for v in STATE_VARIABLES if v not in NEWS_VARIABLES),
    "news": NEWS_VARIABLES,
    "action": (*_SINGLE["action"], *_PAST),
    "payment": (*_SINGLE["payment"], *_PAST),
    "choice": (*_SINGLE["choice"], *_PAST),
    "mulligan": (*_SINGLE["mulligan"], "past"),
}
#: ``"<mode>/<kind>"`` -> the variables of that template.
VARIABLES: dict[str, tuple[str, ...]] = {
    f"{mode}/{kind}": variables
    for mode, kinds in (("history", _HISTORY), ("single", _SINGLE))
    for kind, variables in kinds.items()
}
KINDS = tuple(_HISTORY)  # the eight prompt kinds of ``history`` mode
SINGLE_KINDS = tuple(_SINGLE)  # ``single`` mode has no ``news`` prompt
PROMPT_NAMES = tuple(VARIABLES)  # "<mode>/<kind>"
DECISIONS = ("action", "payment", "choice", "mulligan")  # kinds that ask the model


def full_name(mode: str, kind: str) -> str:
    """``"<mode>/<kind>"``, the template name inside the prompt folders."""
    name = f"{mode}/{kind}"
    if name not in VARIABLES:
        raise KeyError(f"Unknown prompt {name!r}; expected one of {PROMPT_NAMES}")
    return name


def prompt_name(name: str) -> str:
    """``name`` (``<mode>/<kind>``) with the ``crystalvision/`` Langfuse folder."""
    return name if name.startswith(PROMPT_PREFIX) else f"{PROMPT_PREFIX}{name}"


def short_name(name: str) -> str:
    """``name`` without the ``crystalvision/`` folder (the template name)."""
    return name.removeprefix(PROMPT_PREFIX)


def split_name(name: str) -> tuple[str, str]:
    """``(mode, kind)`` of a (prefixed or short) prompt name."""
    mode, _, kind = short_name(name).partition("/")
    return mode, kind


def prompt_tags(name: str) -> list[str]:
    """Langfuse tags for a managed prompt: project, ``mode:`` and ``kind:`` tags."""
    mode, kind = split_name(name)
    return [*PROMPT_TAGS, f"mode:{mode}", f"kind:{kind}"]


def prompt_config(name: str) -> dict[str, Any]:
    """Langfuse prompt config: the mode, kind and variables of the template."""
    mode, kind = split_name(name)
    return {"mode": mode, "kind": kind, "variables": list(VARIABLES[short_name(name)])}


@lru_cache(maxsize=None)
def local_template(name: str) -> str:
    """The local Jinja template ``name`` (the fallback for the Langfuse prompt)."""
    name = short_name(name)
    if name not in VARIABLES:
        raise KeyError(f"Unknown prompt {name!r}; expected one of {PROMPT_NAMES}")
    return (PROMPT_DIR / f"{name}.j2").read_text(encoding="utf-8").rstrip("\n")


def default_prompts() -> dict[str, str]:
    """Local text of every managed prompt, by ``<mode>/<kind>`` name."""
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
    """The templates of one agent in one mode, each from Langfuse or disk.

    ``mode`` is ``"history"`` (chat history across decisions, the default) or
    ``"single"`` (one self-contained request per decision); it picks the
    ``templates/<mode>/`` folder and the ``crystalvision/<mode>/`` Langfuse
    folder. ``tracer`` supplies Langfuse versions (``tracer.get_prompt``; the
    no-op tracer returns the local text). ``system_prompt`` overrides the
    system text outright. A Langfuse version that does not parse or uses
    variables the decision does not provide is skipped with a warning, so a
    bad edit in the UI can not break a game.
    """

    def __init__(
        self,
        tracer=None,
        system_prompt: str | None = None,
        mode: str = DEFAULT_MODE,
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.mode = mode
        self.refs: dict[str, PromptRef] = {}
        for kind in KINDS if mode == "history" else SINGLE_KINDS:
            name = full_name(mode, kind)
            local = local_template(name)
            if kind == "system" and system_prompt is not None:
                self.refs[kind] = PromptRef(system_prompt, name=prompt_name(name))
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
            self.refs[kind] = ref
        self.chat_prompts = {kind: self._chat_prompt(kind) for kind in DECISIONS}
        self._state_chain = prompt_template(self.refs["state"].text) | RunnableLambda(
            lambda value: value.to_string(), name="state"
        )
        self._news_chain = None  # only the history mode separates the news
        if "news" in self.refs:
            self._news_chain = prompt_template(self.refs["news"].text) | RunnableLambda(
                lambda value: value.to_string().strip(), name="news"
            )

    def variables(self, kind: str) -> tuple[str, ...]:
        """The variables the ``kind`` template of this mode takes."""
        return VARIABLES[full_name(self.mode, kind)]

    def pick(self, kind: str, values: Mapping[str, Any]) -> dict[str, Any]:
        """The part of ``values`` that the ``kind`` template takes."""
        return {name: values[name] for name in self.variables(kind)}

    def state_chain(self) -> Runnable:
        """Renders the ``state`` prompt: ``{state variables} -> state text``."""
        return self._state_chain

    def news_chain(self) -> Runnable | None:
        """Renders the ``news`` prompt (history mode; None in single mode):
        ``{state variables} -> events and card text new to the conversation``."""
        return self._news_chain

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
        """Chat prompt of decision ``kind`` (``action``, ``payment``, ``choice``,
        ``mulligan``).

        Takes the kind's variables, plus optional ``conversation`` (earlier
        decisions, before the prompt) and ``history`` (the corrective retry,
        after it) message lists.
        """
        return self.chat_prompts[kind]

    def ref(self, kind: str) -> PromptRef:
        return self.refs[kind]

    @property
    def system(self) -> str:
        return self.refs["system"].text

    def render(self, kind: str, **variables: Any) -> str:
        """Prompt ``kind`` filled in; ``variables`` must be exactly its own."""
        expected = set(self.variables(kind))
        if set(variables) != expected:
            raise TypeError(
                f"Prompt {kind!r} takes {sorted(expected)}, got {sorted(variables)}"
            )
        return render(self.refs[kind].text, **variables)

    def versions(self) -> Mapping[str, int | None]:
        return {kind: ref.version for kind, ref in self.refs.items()}
