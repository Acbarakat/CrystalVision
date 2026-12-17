"""Token usage and cost of the LLM player's model calls.

LangChain reports usage as ``AIMessage.usage_metadata``: ``input_tokens`` is the
*total* prompt size including cached tokens, with the cached part broken out in
``input_token_details`` (``cache_read``, ``cache_creation``), and likewise
``output_token_details`` (``reasoning``). Langfuse wants the opposite: mutually
exclusive buckets in ``usage_details`` (each token counted in exactly one key,
see https://langfuse.com/docs/observability/features/token-and-cost-tracking)
whose names match its model definitions. :func:`normalize_usage` converts:

======================  =========================================================
Langfuse key            tokens
======================  =========================================================
``input``               prompt tokens that were neither read from nor written to
                        the cache (inclusive count minus the cache buckets)
``output``              completion tokens minus ``output_reasoning_tokens``
``cache_read_input_tokens``      Claude: prompt tokens read from the cache
``cache_creation_input_tokens``  Claude: prompt tokens written to the cache
``input_cached_tokens``          other providers (OpenAI-style): cache hits
``output_reasoning_tokens``      reasoning / thinking tokens, when reported
``total``               sum of the buckets (what the provider billed)
======================  =========================================================

The Claude names are used when the model name mentions ``claude``/``anthropic``
(they match Langfuse's Anthropic model definitions); other models get the
OpenAI-style names. :class:`UsageTotals` adds the same buckets up per agent,
independent of Langfuse.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import ChatGeneration, LLMResult

_CLAUDE = re.compile(r"claude|anthropic", re.IGNORECASE)
_CLAUDE_KEYS = {
    "cache_read": "cache_read_input_tokens",
    "cache_creation": "cache_creation_input_tokens",
}
_OPENAI_KEYS = {"cache_read": "input_cached_tokens"}
_OUTPUT_KEYS = {"reasoning": "output_reasoning_tokens"}
#: Reply metadata key a chat model may set with the provider-reported cost (USD).
COST_KEY = "cost_usd"


def _ints(values: Mapping | None) -> dict[str, int]:
    """The integer entries of ``values`` (bools and negative counts excluded)."""
    return {
        str(key): int(value)
        for key, value in (values or {}).items()
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0
    }


def normalize_usage(
    usage_metadata: Mapping | None, model: str | None = None
) -> dict[str, int] | None:
    """Langfuse ``usage_details`` (exclusive buckets) from LangChain usage metadata.

    ``usage_metadata`` is a LangChain ``UsageMetadata`` mapping (inclusive
    ``input_tokens`` / ``output_tokens`` plus ``input_token_details`` /
    ``output_token_details``). None when there is no usable usage.
    """
    if not usage_metadata:
        return None
    names = _CLAUDE_KEYS if _CLAUDE.search(model or "") else _OPENAI_KEYS
    input_total = int(usage_metadata.get("input_tokens") or 0)
    output_total = int(usage_metadata.get("output_tokens") or 0)

    buckets: dict[str, int] = {}
    cached = 0
    for key, count in _ints(usage_metadata.get("input_token_details")).items():
        if not count:
            continue
        buckets[names.get(key, f"input_{key}")] = count
        cached += count
    reasoning = 0
    for key, count in _ints(usage_metadata.get("output_token_details")).items():
        if not count:
            continue
        buckets[_OUTPUT_KEYS.get(key, f"output_{key}")] = count
        reasoning += count
    buckets["input"] = max(0, input_total - cached)
    buckets["output"] = max(0, output_total - reasoning)
    buckets["total"] = sum(buckets.values())
    return buckets if buckets["total"] else None


def result_usage(
    result: LLMResult,
) -> tuple[dict[str, int] | None, float | None, str | None]:
    """``(usage_details, cost in USD, model name)`` of a finished model call."""
    generation = result.generations[-1][-1] if result.generations else None
    message = getattr(generation, "message", None)
    metadata = getattr(message, "response_metadata", None) or {}
    model = metadata.get("model_name") or (result.llm_output or {}).get("model_name")
    usage = normalize_usage(getattr(message, "usage_metadata", None), model)
    cost = metadata.get(COST_KEY)
    cost = float(cost) if isinstance(cost, (int, float)) and cost >= 0 else None
    return usage, cost, model


def without_usage(result: LLMResult) -> LLMResult:
    """A copy of ``result`` with every usage field removed (generation info,
    message metadata, ``llm_output``), so an integration cannot re-read it."""
    generations = []
    for row in result.generations:
        cleaned = []
        for generation in row:
            update: dict[str, Any] = {}
            info = dict(getattr(generation, "generation_info", None) or {})
            info.pop("usage_metadata", None)
            if isinstance(generation, ChatGeneration):
                message = generation.message
                metadata = {
                    key: value
                    for key, value in (message.response_metadata or {}).items()
                    if key not in ("usage", "token_usage", COST_KEY)
                }
                update["message"] = message.model_copy(
                    update={"usage_metadata": None, "response_metadata": metadata}
                )
            update["generation_info"] = info or None
            cleaned.append(generation.model_copy(update=update))
        generations.append(cleaned)
    llm_output = {
        key: value
        for key, value in (result.llm_output or {}).items()
        if key not in ("usage", "token_usage")
    }
    return LLMResult(generations=generations, llm_output=llm_output or None)


class UsageTotals(BaseCallbackHandler):
    """Adds up the usage buckets, cost and number of calls of model runs.

    Independent of Langfuse: the agent attaches one to every model call, so
    ``agent.usage`` has the same buckets Langfuse would show.
    """

    def __init__(self) -> None:
        self.tokens: Counter = Counter()
        self.cost_usd = 0.0
        self.calls = 0

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        usage, cost, _model = result_usage(response)
        self.calls += 1
        self.tokens.update(usage or {})
        if cost is not None:
            self.cost_usd += cost

    def summary(self) -> dict[str, Any]:
        """Totals as a plain dict (``cost_usd`` only when a backend reported it)."""
        data: dict[str, Any] = {"model_calls": self.calls, **self.tokens}
        if self.cost_usd:
            data["cost_usd"] = round(self.cost_usd, 6)
        return data
