"""LLM-backed FFTCG player (issue #17): serializers, backends and the agent."""

from .agent import (
    FallbackAgent,
    LLMChoiceError,
    LLMAgent,
    SeatedAgents,
    action_schema,
    parse_action_index,
    play_aec,
)
from .backends import (
    DEFAULT_CLAUDE_MODEL,
    DEFAULT_OLLAMA_MODEL,
    BackendError,
    ChatModel,
    ClaudeCLIChatModel,
    OllamaChatModel,
    ScriptedChatModel,
)
from .choices import attach_choices
from .observation import describe_actions, describe_state, label_action
from .tracing import LangfuseTracer, NULL_TRACER, Tracer, default_tracer

__all__ = [
    "DEFAULT_CLAUDE_MODEL",
    "DEFAULT_OLLAMA_MODEL",
    "BackendError",
    "ChatModel",
    "ClaudeCLIChatModel",
    "FallbackAgent",
    "LLMChoiceError",
    "LLMAgent",
    "LangfuseTracer",
    "NULL_TRACER",
    "Tracer",
    "default_tracer",
    "OllamaChatModel",
    "ScriptedChatModel",
    "SeatedAgents",
    "action_schema",
    "attach_choices",
    "describe_actions",
    "describe_state",
    "label_action",
    "parse_action_index",
    "play_aec",
]
