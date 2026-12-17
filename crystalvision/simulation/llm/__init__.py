"""LLM-backed FFTCG player (issue #17): serializers, backends and the agent."""

from .agent import (
    FallbackAgent,
    LLMChoiceError,
    LLMAgent,
    SeatedAgents,
    action_schema,
    mulligan_decider,
    parse_action_index,
    play_aec,
    play_mulligans,
)
from .backends import (
    DEFAULT_CLAUDE_MODEL,
    DEFAULT_OLLAMA_MODEL,
    BackendError,
    ChatClaudeCLI,
    ScriptedChatModel,
    make_ollama,
)
from .choices import attach_choices
from .observation import describe_actions, describe_state, label_action, state_variables
from .tracing import LangfuseTracer, NULL_TRACER, Tracer, default_tracer

__all__ = [
    "DEFAULT_CLAUDE_MODEL",
    "DEFAULT_OLLAMA_MODEL",
    "BackendError",
    "ChatClaudeCLI",
    "FallbackAgent",
    "LLMChoiceError",
    "LLMAgent",
    "LangfuseTracer",
    "NULL_TRACER",
    "Tracer",
    "default_tracer",
    "make_ollama",
    "ScriptedChatModel",
    "SeatedAgents",
    "action_schema",
    "attach_choices",
    "describe_actions",
    "describe_state",
    "state_variables",
    "label_action",
    "mulligan_decider",
    "parse_action_index",
    "play_aec",
    "play_mulligans",
]
