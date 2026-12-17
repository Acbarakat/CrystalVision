"""The LLM player's prompts: local Jinja templates plus Langfuse management.

Prompts are LangChain prompt templates (``template_format="jinja2"``): a
:class:`~langchain_core.prompts.ChatPromptTemplate` per decision kind (system
message, optional ``conversation`` of earlier decisions, the kind's user
template, optional ``history`` for the corrective retry) that is piped into the chat model. LangChain renders Jinja in a sandbox.

Every prompt the model sees is a template file in ``templates/<group>/*.j2``;
nothing is spelled out in Python except the *variables* a decision fills in.
Langfuse Prompts can replace any of them (same names, label ``production``);
the local file is the fallback when Langfuse is off or has no usable version.
Local and Langfuse texts go through the same LangChain renderer, so a decision
looks the same wherever its template came from. A Langfuse prompt is linked to
its generation through the template's ``metadata["langfuse_prompt"]`` (the
Langfuse LangChain integration).

Two prompting modes
-------------------
The agent talks in one of two modes and each has its own ``system`` and
``state`` prompt; the decision prompts are shared:

* ``history`` (the default): one chat conversation per seat. Earlier decisions
  are earlier user/assistant messages, so the ``system`` prompt explains that
  conversation, the ``state`` prompt lists only the *new* events since the
  seat's previous decision, and the decision prompts of past messages carry a
  one-line note instead of the full game state (see ``agent.py``).
* ``single``: ``history_turns=0``; every decision is a fresh, self-contained
  prompt: full ``state`` with the recent events, no conversation.

Prompt files, Langfuse names and variables (a Langfuse *folder* is the part of
the name before the last ``/``; every name starts with
``crystalvision/llm-player/``)::

  group    prompt     used for                                  variables
  -------  ---------  ----------------------------------------  ---------------
  history  system     rules, reply format, how to read the      none
                      conversation
  history  state      the acting seat's view of the game        STATE_VARIABLES
  single   system     rules and reply format                    none
  single   state      the acting seat's view of the game        STATE_VARIABLES
  shared   action     pick one legal action                     state, actions,
                                                                last_index
  shared   payment    pick how to pay for ``action``            state, action,
                                                                options,
                                                                last_index
  shared   choice     mid-effect choice (target, search...)     state, header,
                                                                source,
                                                                options,
                                                                last_index
  shared   mulligan   turn 0: keep or replace the opening hand  going, hand,
                                                                card_text,
                                                                opponent,
                                                                options,
                                                                last_index
  shared   retry      corrective message after a bad reply      key, last_index,
                                                                state

``STATE_VARIABLES`` are turn, turn_owner, decision, combat, stack, you_summary,
you_cp, you_hand, you_board, opponent_summary, opponent_seen_hand,
opponent_board, card_text and events.

The ``state`` prompt is rendered first (from
:func:`~crystalvision.simulation.llm.observation.state_variables`, plain facts
formatted from the engine) and its text is passed as the ``state`` variable of
``action`` / ``payment`` / ``choice`` / ``retry``, so the possibly large,
slowly changing part of a request is one separate prompt that can be tuned
(for example ordered for prompt caching) on its own. In ``history`` mode that
text is a short note in past messages and when the state has not changed since
the previous message (a payment right after its action). ``actions`` /
``options`` are the numbered ``[N] ...`` list, ``action`` the label of the
chosen action, ``header`` / ``source`` the engine's question and the asking
card, ``last_index`` the highest valid number and ``key`` the JSON key the
reply must use (``action``, ``payment``, ``choice`` or ``mulligan``). The
mulligan prompt has no ``state``: turn 0 has no board, only the opening
``hand`` (numbered), ``going`` (``first`` or ``second``), ``opponent`` (what a
seat that goes second knows of the other seat's decision, else empty) and
``card_text``. The local ``retry`` template does not repeat ``state`` (the
chat already holds it) but a Langfuse version may. Templates are Jinja; plain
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
PROMPT_FOLDER = "crystalvision/llm-player"  # Langfuse folder of every managed prompt
PROMPT_PREFIX = PROMPT_FOLDER + "/"
PROMPT_LABEL = "production"  # the stable label agents fetch
PROMPT_TAGS = ("crystalvision", "fftcg", "llm-player")

#: Prompting modes, each with its own ``system`` and ``state`` prompts.
MODES = ("history", "single")
DEFAULT_MODE = "history"
SHARED = "shared"  # the group of the prompts both modes use
MODE_KINDS = ("system", "state")
SHARED_KINDS = ("action", "payment", "choice", "mulligan", "retry")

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
    "mulligan": ("going", "hand", "card_text", "opponent", "options", "last_index"),
    "retry": ("key", "last_index", "state"),
}
PROMPT_NAMES = tuple(VARIABLES)  # the kinds of prompt
DECISIONS = ("action", "payment", "choice", "mulligan")  # kinds that ask the model
PROMPT_IDS = tuple(
    [f"{mode}/{kind}" for mode in MODES for kind in MODE_KINDS]
    + [f"{SHARED}/{kind}" for kind in SHARED_KINDS]
)  # every template file, relative to templates/ and without ``.j2``


def prompt_id(kind: str, mode: str = DEFAULT_MODE) -> str:
    """``<group>/<kind>``: where prompt ``kind`` lives for ``mode``."""
    if kind not in VARIABLES:
        raise KeyError(f"Unknown prompt {kind!r}; expected one of {PROMPT_NAMES}")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
    return f"{mode if kind in MODE_KINDS else SHARED}/{kind}"


def resolve(name: str, mode: str = DEFAULT_MODE) -> str:
    """The prompt id of ``name``: a bare kind (``action``), an id
    (``history/system``) or a full Langfuse name (``crystalvision/llm-player/...``)."""
    name = name.removeprefix(PROMPT_PREFIX)
    if "/" not in name:
        return prompt_id(name, mode)
    if name not in PROMPT_IDS:
        raise KeyError(f"Unknown prompt {name!r}; expected one of {PROMPT_IDS}")
    return name


def prompt_name(name: str, mode: str = DEFAULT_MODE) -> str:
    """The full Langfuse name of ``name``: the managed folder plus its id."""
    return PROMPT_PREFIX + resolve(name, mode)


def short_name(name: str, mode: str = DEFAULT_MODE) -> str:
    """The kind of prompt ``name`` (``action``, ``system``, ...)."""
    return resolve(name, mode).split("/")[-1]


def prompt_tags(name: str, mode: str = DEFAULT_MODE) -> list[str]:
    """Langfuse tags for a managed prompt: project tags, ``kind:`` and ``mode:``."""
    group, kind = resolve(name, mode).split("/")
    return [*PROMPT_TAGS, f"kind:{kind}", f"mode:{group}"]


def prompt_config(name: str, mode: str = DEFAULT_MODE) -> dict[str, Any]:
    """Langfuse prompt config: the variables the template takes and its group."""
    group, kind = resolve(name, mode).split("/")
    return {"variables": list(VARIABLES[kind]), "mode": group}


@lru_cache(maxsize=None)
def _template_file(prompt: str) -> str:
    return (PROMPT_DIR / f"{prompt}.j2").read_text(encoding="utf-8").rstrip("\n")


def local_template(name: str, mode: str = DEFAULT_MODE) -> str:
    """The local Jinja template ``name`` (the fallback for the Langfuse prompt).

    A bare kind (``system``, ``state``) is the one of ``mode``.
    """
    return _template_file(resolve(name, mode))


def default_prompts() -> dict[str, str]:
    """Local text of every managed prompt of every mode, by prompt id."""
    return {prompt: _template_file(prompt) for prompt in PROMPT_IDS}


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
    """The templates of one agent in one ``mode``, each from Langfuse or from disk.

    ``mode`` (``history`` or ``single``) picks the mode's ``system`` and
    ``state`` prompts; the decision prompts are the shared ones. ``tracer``
    supplies Langfuse versions (``tracer.get_prompt``; the no-op tracer
    returns the local text). ``system_prompt`` overrides the system text
    outright. A Langfuse version that does not parse or uses variables the
    decision does not provide is skipped with a warning, so a bad edit in the
    UI can not break a game. Prompts are looked up by kind (``book.ref("action")``).
    """

    def __init__(
        self, tracer=None, system_prompt: str | None = None, mode: str = DEFAULT_MODE
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
        self.mode = mode
        self.refs: dict[str, PromptRef] = {}
        for name in PROMPT_NAMES:
            ident = prompt_id(name, mode)
            local = local_template(ident)
            full = prompt_name(ident)
            if name == "system" and system_prompt is not None:
                self.refs[name] = PromptRef(system_prompt, name=full)
                continue
            ref = tracer.get_prompt(ident, local) if tracer is not None else None
            if ref is None:
                ref = PromptRef(local, name=full)
            problem = check_template(name, ref.text) if ref.linked is not None else None
            if problem:
                logger.warning(
                    "Langfuse prompt %s %s; using the local template", ref.name, problem
                )
                ref = PromptRef(local, name=full)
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
        """Chat prompt of decision ``kind`` (``action``, ``payment``, ``choice``,
        ``mulligan``).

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
