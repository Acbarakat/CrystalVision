"""The LLM player's prompts: local Jinja templates plus Langfuse management.

Every prompt the model sees is a template file in ``templates/*.j2``; nothing is
spelled out in Python except the *variables* a decision fills in. Langfuse
Prompts can replace any of them (same names, prefix ``crystalvision-``, label
``production``); the local file is the fallback when Langfuse is off or has no
usable version. Local and Langfuse texts go through the same renderer, so a
decision looks the same wherever its template came from.

======================  =====================================  ==============
template / prompt       used for                               variables
======================  =====================================  ==============
``system``              every request (rules, reply format)    none
``action``              pick one legal action                  state, actions, last_index
``payment``             pick how to pay for ``action``         state, action, options, last_index
``choice``              mid-effect choice (target, search...)  state, header, source, options, last_index
``retry``               corrective message after a bad reply   key, last_index
======================  =====================================  ==============

``state`` is :func:`~crystalvision.simulation.llm.observation.describe_state`
(the acting seat's view), ``actions`` / ``options`` the numbered ``[N] ...``
list, ``action`` the label of the chosen action, ``header`` / ``source`` the
engine's question and the asking card, ``last_index`` the highest valid
number and ``key`` the JSON key the reply must use (``action``, ``payment`` or
``choice``). Templates are Jinja; plain ``{{variable}}`` placeholders are
what the Langfuse editor understands, and ``{% if %}`` is available too.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

from jinja2 import TemplateError, meta
from jinja2.sandbox import SandboxedEnvironment
from jinja2 import StrictUndefined

logger = logging.getLogger(__name__)

PROMPT_DIR = Path(__file__).parent / "templates"
PROMPT_PREFIX = "crystalvision-"
PROMPT_LABEL = "production"  # the stable label agents fetch
PROMPT_TAGS = ("crystalvision", "fftcg", "llm-player")

#: Variables each template may use (and which a Langfuse version may use).
VARIABLES: dict[str, tuple[str, ...]] = {
    "system": (),
    "action": ("state", "actions", "last_index"),
    "payment": ("state", "action", "options", "last_index"),
    "choice": ("state", "header", "source", "options", "last_index"),
    "retry": ("key", "last_index"),
}
PROMPT_NAMES = tuple(VARIABLES)

# Langfuse-edited templates are not trusted code: sandboxed, strict variables.
_ENVIRONMENT = SandboxedEnvironment(undefined=StrictUndefined, autoescape=False)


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


def render(template: str, **variables: Any) -> str:
    """``template`` filled with ``variables`` (undefined variables are errors)."""
    return _ENVIRONMENT.from_string(template).render(**variables)


def check_template(name: str, template: str) -> str | None:
    """Why ``template`` cannot serve prompt ``name`` (None when it can).

    It must parse and may only use the prompt's documented variables, so a
    bad Langfuse version is caught when loaded, not in the middle of a game.
    """
    name = short_name(name)
    try:
        used = meta.find_undeclared_variables(_ENVIRONMENT.parse(template))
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
