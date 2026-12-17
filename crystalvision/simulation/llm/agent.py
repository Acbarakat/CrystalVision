"""LLM-backed player behind the engine's ``choose(game, actions)`` interface.

The engine keeps every rule; the model only picks one of the legal actions.
Failures are never hidden: an unparseable or out-of-range reply is retried
once with a corrective message, and if the model still gives no usable choice
(or a backend call fails, or a budget is spent) the agent raises
:class:`LLMChoiceError` and logs a warning. Substituting another player's move
is opt-in only (``LLMAgent(fallback=RandomAgent(...))`` or
:class:`FallbackAgent`).
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections import Counter, deque
from dataclasses import dataclass, replace
from typing import Any, Sequence

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser

from ..engine.abilities import ActivateAbility
from ..engine.actions import Action, PlayCard
from ..engine.agents import RandomAgent, mulligan_decider
from ..engine.rules import Game
from .backends import structured_kwargs
from .observation import (
    REVEAL_MODES,
    describe_actions,
    describe_payment,
    describe_payment_options,
    mulligan_variables,
    state_variables,
    label_action,
)
from .prompts import PromptBook
from .tracing import NULL_TRACER, default_tracer
from .usage import UsageTotals

logger = logging.getLogger(__name__)

# Safety bounds of the chat history (the turn window itself is uncapped by default)
HISTORY_MAX_DECISIONS = 200
HISTORY_MAX_CHARS = 100000

# The ``state`` text of a past user message of the chat history (the current
# state is only in the newest message) and of a message whose state is the one
# of the previous message (a payment right after its action).
OMITTED_STATE = (
    "(Earlier decision, turn {turn}: {decision}. Its game state is not repeated "
    "here and the option numbers below are stale.)"
)
UNCHANGED_STATE = "(The game state is unchanged since the previous message.)"
# In chat mode ``events`` lists what was logged since the seat's previous
# decision, at most this many times ``log_lines`` entries (the newest).
EVENTS_WINDOW = 4

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.S | re.I)
_JSON_OBJECT = re.compile(r"\{[^{}]*\}")


def action_schema(count: int, key: str = "action") -> dict:
    """JSON schema of a valid reply: ``{key: 0..count-1}`` (``key`` is
    ``"action"`` for a move and ``"payment"`` for how to pay)."""
    return {
        "type": "object",
        "properties": {
            key: {"type": "integer", "minimum": 0, "maximum": max(count - 1, 0)}
        },
        "required": [key],
    }


def parse_action_index(text: str, count: int, key: str = "action") -> int | None:
    """The chosen index in ``text``, or None when it is not a valid choice.

    Accepts ``{"action": 3}`` (also ``"3"`` or ``3.0``), the same object
    inside other text or a code fence, or a bare integer. Anything else, a
    bool, a non-integral number or an index outside ``0..count-1`` is None.
    """
    if not isinstance(text, str):
        return None
    text = _THINK_BLOCK.sub("", text).strip()
    candidates: list = []
    try:
        candidates.append(json.loads(text))
    except ValueError:
        candidates += _embedded_objects(text)
    for value in candidates:
        if isinstance(value, dict):
            value = value.get(key)
        index = _as_index(value)
        if index is not None and 0 <= index < count:
            return index
    return None


def _embedded_objects(text: str) -> list:
    found = []
    for match in _JSON_OBJECT.finditer(text):
        try:
            found.append(json.loads(match.group()))
        except ValueError:
            continue
    return found


def _as_index(value) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if value.is_integer() else None
    if isinstance(value, str) and re.fullmatch(r"\s*\d+\s*", value):
        return int(value)
    return None


@dataclass
class _Decision:
    """One kept decision of the chat history: the two renderings of its prompt."""

    turn: int  # game turn it was made in (0: before the first turn)
    full: str  # user message with the game state
    short: str  # user message with a one-line note instead of the state
    reply: str  # the accepted answer, canonical JSON
    size: int  # characters it adds to the history
    signature: tuple | None  # the state it showed (None: no state, never reused)


class LLMChoiceError(RuntimeError):
    """The model gave no usable choice (after retries) or a budget ran out.

    Raised by a strict :class:`LLMAgent` (no ``fallback``); the message says
    why (backend error, unusable reply, budget, observation failure).
    """


class FallbackAgent:
    """Wrap ``primary``; any failure or illegal result goes to ``fallback``.

    A result counts as legal when it is one of ``actions`` (a PlayCard /
    ActivateAbility may additionally carry the payment that was chosen for
    it). Use it to make any agent safe, e.g. a flaky network player.
    """

    def __init__(self, primary, fallback=None) -> None:
        self.primary = primary
        self.fallback = fallback if fallback is not None else RandomAgent()
        self.fallbacks = 0

    def choose(self, game: Game, actions: Sequence[Action]) -> Action:
        try:
            action = self.primary.choose(game, actions)
            if is_legal_choice(action, actions):
                return action
        except Exception:  # noqa: BLE001 - a bad agent must never end a game
            pass
        self.fallbacks += 1
        return self.fallback.choose(game, actions)

    def choose_payment(self, game: Game, action):
        return self.fallback.choose_payment(game, action)

    def choose_mulligan(self, game: Game, player_index: int) -> bool:
        choose = getattr(self.primary, "choose_mulligan", None)
        if choose is not None:
            try:
                return bool(choose(game, player_index))
            except Exception:  # noqa: BLE001
                self.fallbacks += 1
        return self.fallback.choose_mulligan(game, player_index)

    def choose_index(self, env, seat: int) -> int:
        actions = env.legal_actions
        try:
            index = self.primary.choose_index(env, seat)
            if isinstance(index, int) and 0 <= index < len(actions):
                return index
        except Exception:  # noqa: BLE001
            pass
        self.fallbacks += 1
        return self.fallback.choose_index(env, seat)

    def observe_outcome(self, *_args, **_kwargs) -> None:
        return None


def _same_action(a, b) -> bool:
    """Equal actions, ignoring a payment chosen for one of them."""
    if a == b:
        return True
    if isinstance(a, (PlayCard, ActivateAbility)) and isinstance(b, type(a)):
        return replace(a, payment=None) == replace(b, payment=None)
    return False


def is_legal_choice(action, actions: Sequence[Action]) -> bool:
    """Whether ``action`` is one of ``actions`` (ignoring a chosen payment)."""
    return any(_same_action(action, candidate) for candidate in actions)


class LLMAgent:
    """Play by asking a chat model to pick among the legal actions.

    Implements ``choose(game, actions)`` (usable by ``Game.play_out``, the
    pygame UI's ``choice_agent``/``ai_agent`` and ``SeatedAgents``) and
    ``choose_index(env, seat)`` (the AEC env / learning-harness protocol).
    It acts for the seat that must decide (``game.decision_player``) and sees
    only that seat's information (``reveal_mode``, default "forget").

    Parameters
    ----------
    model:
        A LangChain chat model (:class:`langchain_core.language_models.BaseChatModel`),
        e.g. from :func:`~crystalvision.simulation.llm.backends.make_ollama`.
    fallback:
        Opt-in substitute player used when the model fails (any agent, or
        ``True`` for ``RandomAgent(seed)``). Default None: no fallback, a
        failed decision raises :class:`LLMChoiceError` and is logged.
    llm_payments:
        Let the model choose how to pay (default True): when a PlayCard or
        ActivateAbility has more than one legal payment, the engine's legal
        payments are listed (cheapest first) and the model picks one with
        ``{"payment": N}``. A single legal payment is applied without a call.
    payment_agent:
        Opt out of model payments: when given, this agent chooses payments
        (``choose_payment``) and ``llm_payments`` is ignored. The model always
        makes the turn-0 mulligan decision (``choose_mulligan``); the agent
        only stands in for it with an opt-in ``fallback``.
    max_payments:
        Longest payment list shown (cheapest first; shown ones are legal).
    max_retries:
        Extra model calls after an unusable reply (default 1).
    max_calls / max_seconds:
        Whole-agent budgets over model calls / time spent in them; once one
        is spent the next decision fails (or uses the fallback, if given).
    skip_forced:
        Do not ask the model when only one action is legal.
    max_actions:
        Longest action list shown; longer lists are cut (shown ones are legal).
    system_prompt:
        Overrides the system prompt. By default every prompt (system, state,
        action, payment, choice, mulligan, retry) is the ``crystalvision/llm-player/...``
        prompt labelled ``production`` in Langfuse when ``tracer`` is enabled,
        else the local Jinja template in ``templates/`` (see :mod:`.prompts`).
        The ``system`` and ``state`` prompts depend on the mode: ``history``
        with chat history, ``single`` with ``history_turns=0``.
    tracer:
        A :class:`~crystalvision.simulation.llm.tracing.Tracer` recording each
        decision and model call in Langfuse. Default (None): tracing is on,
        i.e. :func:`~crystalvision.simulation.llm.tracing.default_tracer`,
        which reads ``LANGFUSE_*`` from the environment and, when Langfuse is
        not configured or reachable, is the disabled no-op tracer (the agent
        runs untraced, never fails). Opt out with ``tracer=False`` (or
        ``NULL_TRACER``).
    history_turns:
        Chat mode, **on by default**: the conversation of the seat's *game
        turns* is kept as message history. ``None`` (default) keeps every turn
        of the game (uncapped by turns), ``N`` keeps only the last N game
        turns and ``0`` turns chat mode off (every call is a fresh
        single-turn prompt). A game turn is ``game.state.turn``: the current
        turn counts as one, so N=1 keeps only what already happened in the
        current turn and everything from before it drops out when a new turn
        begins (N=3 keeps this turn and the two before it; opponent turns
        count too, since the seat decides blocks and payments there). Each
        kept decision is a user message (the kind's prompt: legal actions,
        payment options or choice options) and the assistant's reply (the
        accepted ``{"action": N}``-style answer, canonicalised), placed after
        the system prompt and before the current prompt; actions, payments and
        engine choices all count. Rejected replies and retries are not kept.
        History is per seat and dropped when a different game starts or on
        :meth:`reset_history`.
    history_state:
        Keep the full game state in past user messages (default False: they
        carry a short note instead, since the current prompt already has the
        up-to-date state; True costs a state's worth of tokens per decision).
        Also in chat mode, the ``events`` of the state are only the log entries
        since the seat's previous decision, and a payment made in the very
        state of the previous message (paying for the action just chosen)
        refers to that message instead of repeating the state.
    history_max_decisions:
        Safety bound on the decisions kept per seat inside the turn window,
        oldest dropped first (default 200; None for no bound), so the context
        cannot grow without limit when the turns are uncapped.
    history_max_chars:
        Also bound the kept history to this many characters, oldest decisions
        first (default 100000, roughly 25k tokens; None for no character
        bound). Lower it for a small context window (``simulate.py`` does so
        for Ollama from ``--ollama-num-ctx``).
    """

    name = "llm"

    def __init__(
        self,
        model: BaseChatModel,
        *,
        fallback=None,
        payment_agent=None,
        llm_payments: bool = True,
        max_payments: int = 40,
        seed: int | None = None,
        reveal_mode: str = "forget",
        max_retries: int = 1,
        max_calls: int | None = None,
        max_seconds: float | None = None,
        skip_forced: bool = True,
        max_actions: int = 40,
        log_lines: int = 10,
        card_text_chars: int = 400,
        system_prompt: str | None = None,
        tracer=None,
        history_turns: int | None = None,
        history_state: bool = False,
        history_max_decisions: int | None = HISTORY_MAX_DECISIONS,
        history_max_chars: int | None = HISTORY_MAX_CHARS,
    ) -> None:
        if history_turns is not None and history_turns < 0:
            raise ValueError("history_turns must be >= 0 (or None for every turn)")
        if history_max_decisions is not None and history_max_decisions < 1:
            raise ValueError("history_max_decisions must be >= 1 (or None)")
        if reveal_mode not in REVEAL_MODES:
            raise ValueError(f"reveal_mode must be one of {REVEAL_MODES}")
        self.model = model
        if fallback is True:
            fallback = RandomAgent(seed)
        self.fallback = fallback or None
        self.payment_agent = (
            payment_agent if payment_agent is not None else RandomAgent(seed)
        )
        self.llm_payments = llm_payments and payment_agent is None
        self.max_payments = max_payments
        self.reveal_mode = reveal_mode
        self.max_retries = max(0, max_retries)
        self.max_calls = max_calls
        self.max_seconds = max_seconds
        self.skip_forced = skip_forced
        self.max_actions = max_actions
        self.log_lines = log_lines
        self.card_text_chars = card_text_chars
        self.history_turns = history_turns
        self.history_state = history_state
        self.history_max_decisions = history_max_decisions
        self.history_max_chars = history_max_chars
        # seat -> kept decisions, oldest first
        self._memory: dict[int, deque[_Decision]] = {}
        # seat -> log entries already shown to it (chat mode: events are new ones)
        self._log_seen: dict[int, int] = {}
        self._memory_game: Game | None = None
        if tracer is None:
            tracer = default_tracer()  # tracing is on by default
        self.tracer = tracer or NULL_TRACER  # False: explicit opt-out
        # Each prompt: Langfuse's "production" version when configured, else the
        # local Jinja template (see prompts.py)
        self.mode = "single" if history_turns == 0 else "history"
        self.prompts = PromptBook(self.tracer, system_prompt, self.mode)
        self.system_prompt = self.prompts.system
        self.stats: Counter = Counter()
        self.usage = UsageTotals()  # tokens (Langfuse buckets) and cost of all calls
        self.seconds = 0.0
        self.last_error: str | None = None

    # -- engine interface -------------------------------------------------
    def choose(self, game: Game, actions: Sequence[Action]) -> Action:
        actions = list(actions)
        index = self.pick_index(game, actions)
        if index is None:  # only with an opt-in fallback
            action = self.fallback.choose(game, actions)
        else:
            action = actions[index]
        if isinstance(action, (PlayCard, ActivateAbility)) and action.payment is None:
            return self.choose_payment(game, action)
        return action

    def choose_payment(self, game: Game, action):
        """``action`` with a legal payment, chosen by the model.

        The engine lists the legal payments; one is applied directly, several
        are shown to the model (cheapest first). Without ``llm_payments`` (or
        with an explicit ``payment_agent``) the payment agent chooses.
        """
        if not self.llm_payments:
            return self.payment_agent.choose_payment(game, action)
        options = game.payment_options_for_action(action)
        if not options:
            raise ValueError(f"No legal payment available for {action!r}")
        if len(options) == 1:
            self.stats["payment_forced"] += 1
            return replace(action, payment=options[0])
        self.stats["payment_decisions"] += 1
        try:
            text, shown = describe_payment_options(
                game, action, options, self.max_payments
            )
            state_inputs = self._state_inputs(game, None)
            variables = {
                "action": label_action(game, action),
                "options": text,
                "last_index": len(shown) - 1,
            }
        except Exception as err:  # noqa: BLE001
            self.last_error = f"observation failed: {err!r}"
            self._failed()
            return self.payment_agent.choose_payment(game, action)
        index = self._decide(
            "payment",
            state_inputs,
            variables,
            len(shown),
            game,
            None,
            lambda: [describe_payment(game, action, option) for option in shown],
            {"action": label_action(game, action)},
        )
        if index is None:  # only with an opt-in fallback
            return self.payment_agent.choose_payment(game, action)
        self.stats["payment_llm"] += 1
        return replace(action, payment=shown[index])

    def choose_mulligan(self, game: Game, player_index: int) -> bool:
        """Turn 0: whether ``player_index`` replaces its opening hand, by the model.

        The model sees its opening hand (and, going second, what the first
        seat did) and answers ``{"mulligan": N}``: 0 keeps the hand, 1 takes
        the mulligan. Same retry / strict-failure / budget rules as every
        decision; a failure raises :class:`LLMChoiceError`, and only with an
        opt-in ``fallback`` does that agent (else the payment agent) decide.
        """
        self.stats["mulligan_decisions"] += 1
        try:
            variables = mulligan_variables(
                game, player_index, card_text_chars=self.card_text_chars
            )
        except Exception as err:  # noqa: BLE001
            self.last_error = f"observation failed: {err!r}"
            self._failed()
            return self._stand_in_mulligan(game, player_index)
        index = self._decide(
            "mulligan",
            None,
            variables,
            2,
            game,
            player_index,
            lambda: ["Keep this hand", "Mulligan"],
            {"turn": 0, "phase": "Opening hand"},
            turn=0,
        )
        if index is None:  # only with an opt-in fallback
            return self._stand_in_mulligan(game, player_index)
        self.stats["mulligan_llm"] += 1
        self.stats["mulligans"] += int(index == 1)
        return index == 1

    def _stand_in_mulligan(self, game: Game, player_index: int) -> bool:
        agent = getattr(self.fallback, "choose_mulligan", None)
        agent = self.fallback if agent else self.payment_agent
        return bool(agent.choose_mulligan(game, player_index))

    def attach(self, game: Game, seat: int | None = None) -> None:
        """Take over the engine's in-resolution choices for ``seat`` (or both).

        Targets, searched/played cards, discards, "you may" effects, EX
        Burst, Elements, Backup overflow and damage division are then asked
        of the model (see :mod:`~crystalvision.simulation.llm.choices`).
        """
        from .choices import attach_choices

        attach_choices(
            game, [self if seat in (None, index) else None for index in (0, 1)]
        )

    def ask_choice(
        self,
        game: Game,
        seat: int,
        header: str,
        options: Sequence[str],
        source: str = "",
    ) -> int | None:
        """Index of the model's pick among numbered ``options`` (a mid-effect choice).

        Same retry / strict-failure / budget rules as every decision; None
        only with an opt-in fallback, so the caller uses the engine default.
        """
        self.stats["choices"] += 1
        try:
            state_inputs = self._state_inputs(game, seat)
            variables = {
                "header": header,
                "source": source,
                "options": "\n".join(f"[{i}] {text}" for i, text in enumerate(options)),
                "last_index": len(options) - 1,
            }
        except Exception as err:  # noqa: BLE001
            self.last_error = f"observation failed: {err!r}"
            return self._failed()
        index = self._decide(
            "choice",
            state_inputs,
            variables,
            len(options),
            game,
            seat,
            lambda: list(options),
            {"header": header, "source": source},
        )
        if index is not None:
            self.stats["choices_llm"] += 1
        return index

    # -- AEC env / learning harness interface -------------------------------
    def choose_index(self, env, seat: int) -> int:
        actions = env.legal_actions
        index = self.pick_index(env.game, actions, seat=seat)
        if index is not None:
            return index
        choose_index = getattr(self.fallback, "choose_index", None)
        if choose_index is not None:
            return choose_index(env, seat)
        chosen = self.fallback.choose(env.game, actions)
        return next(
            i for i, action in enumerate(actions) if _same_action(chosen, action)
        )

    def observe_outcome(self, *_args, **_kwargs) -> None:
        return None

    # -- core ---------------------------------------------------------------
    def pick_index(
        self, game: Game, actions: Sequence[Action], seat: int | None = None
    ) -> int | None:
        """Index into ``actions`` chosen by the model.

        Every backend error, bad reply or spent budget is counted in
        ``stats``, logged and kept in ``last_error``. Without a ``fallback``
        it then raises :class:`LLMChoiceError`; with one it returns None so
        the caller can use the fallback agent.
        """
        count = len(actions)
        if count == 0:
            self.last_error = "no legal actions to choose from"
            return self._failed()
        if self.skip_forced and count == 1:
            self.stats["forced"] += 1
            return 0
        shown = min(count, self.max_actions)
        try:
            action_text, shown = describe_actions(game, actions, self.max_actions)
            state_inputs = self._state_inputs(game, seat)
            variables = {"actions": action_text, "last_index": shown - 1}
        except Exception as err:  # noqa: BLE001 - never let a view bug end a game
            self.last_error = f"observation failed: {err!r}"
            return self._failed()
        index = self._decide(
            "action",
            state_inputs,
            variables,
            shown,
            game,
            seat,
            lambda: [label_action(game, action) for action in actions[:shown]],
        )
        if index is not None:
            self.stats["llm"] += 1
        return index

    def _decide(
        self,
        key: str,
        state_inputs: dict | None,
        variables: dict,
        shown: int,
        game: Game | None = None,
        seat: int | None = None,
        labels=None,
        extra: dict | None = None,
        turn: int | None = None,
    ) -> int | None:
        """Ask the model for ``{key: N}`` (N < ``shown``), retrying once.

        ``key`` is the decision kind (``action``, ``payment``, ``choice`` or
        ``mulligan``), ``state_inputs`` fill the ``state`` prompt (rendered
        once, its text is the ``state`` variable of the kind's prompt and of
        ``retry``; None for the mulligan, which has no board) and ``variables``
        fill the kind's own prompt template. ``turn`` is the game turn the
        decision belongs to (default: the game's; 0 for the mulligan). Returns
        the index, or None with an opt-in fallback; otherwise a failure raises
        :class:`LLMChoiceError` (see :meth:`_failed`). With an enabled tracer
        the decision is one Langfuse trace (``labels`` names the options for
        the trace output; ``extra`` is added to its metadata).
        """
        # only a payment is made in the state of the message before it (the
        # action it pays for), so only it may refer back to that state
        signature = self._signature(state_inputs) if key == "payment" else None
        past, kept, reuse = self._past(game, seat, signature, state_inputs)
        if turn is None:
            turn = game.state.turn if game is not None else 0
        if not self.tracer.enabled:
            return self._ask(
                key,
                state_inputs,
                variables,
                shown,
                (),
                past,
                kept,
                turn,
                reuse,
                seat,
                game,
            )
        metadata = {"kind": key, "options": shown, "model": self._model_name()}
        metadata.update(self._game_context(game, seat))
        metadata.update(extra or {})
        prompt = self.prompts.ref(key)
        metadata["prompt"] = prompt.name
        metadata["prompt_version"] = prompt.version
        metadata["prompt_source"] = prompt.source
        metadata["prompt_mode"] = self.mode
        metadata["system_prompt_version"] = self.prompts.ref("system").version
        metadata["state_prompt_version"] = self.prompts.ref("state").version
        metadata["history_messages"] = len(past)
        trace_input = dict(variables)
        if state_inputs is not None:
            trace_input = {"state": state_inputs, **variables}
        with self.tracer.decision(
            f"fftcg-{key}",
            input=trace_input,
            metadata=metadata,
            tags=(f"kind:{key}", f"mode:{self.mode}"),
        ) as handle:
            index = self._ask(
                key,
                state_inputs,
                variables,
                shown,
                self.tracer.callbacks(),
                past,
                kept,
                turn,
                reuse,
                seat,
                game,
            )
            output: dict[str, Any] = {key: index}
            if index is not None:
                try:
                    output["label"] = labels()[index] if labels else None
                except Exception:  # noqa: BLE001 - labels are decoration only
                    output["label"] = None
            handle.update(output=output)
            return index

    def reset_history(self) -> None:
        """Forget every seat's conversation history."""
        self._memory.clear()
        self._log_seen.clear()
        self._memory_game = None

    def _sync_game(self, game: Game) -> None:
        if game is not self._memory_game:  # a new game: nothing carries over
            self._memory.clear()
            self._log_seen.clear()
            self._memory_game = game

    @staticmethod
    def _signature(state_inputs: dict | None) -> tuple | None:
        """What a state shows apart from its events (None: there is no state)."""
        if state_inputs is None:
            return None
        return tuple((k, v) for k, v in state_inputs.items() if k != "events")

    def _past(
        self,
        game: Game | None,
        seat: int | None,
        signature: tuple | None = None,
        state_inputs: dict | None = None,
    ) -> tuple[list, deque | None, bool]:
        """``(past messages, the seat's decision store, reuse)``; ``([], None, False)``
        when chat mode is off.

        Drops what fell out of the window first: decisions from game turns
        before ``turn - history_turns + 1``, then the oldest beyond the
        decision and character bounds. Past user messages carry a one-line note
        instead of the game state, except the newest one when the new decision
        is a payment made in that very state (``reuse``: no new events and
        ``signature`` equal to the one it showed), which then stays in the
        history instead of being repeated.
        """
        if self.history_turns == 0 or game is None:
            return [], None, False
        self._sync_game(game)
        seat = game.decision_player if seat is None else seat
        kept = self._memory.setdefault(seat, deque())
        self._trim(kept, game.state.turn)
        reuse = bool(
            kept
            and signature is not None
            and kept[-1].signature == signature
            and not (state_inputs or {}).get("events")
        )
        messages: list = []
        for position, entry in enumerate(kept):
            newest = position == len(kept) - 1
            show_state = self.history_state or (reuse and newest)
            messages += [
                HumanMessage(content=entry.full if show_state else entry.short),
                AIMessage(content=entry.reply),
            ]
        return messages, kept, reuse

    def _trim(self, kept: deque, turn: int) -> None:
        """Apply the turn window and the decision / character bounds."""
        if self.history_turns is not None:
            oldest = turn - self.history_turns + 1
            while kept and kept[0].turn < oldest:
                kept.popleft()
        if self.history_max_decisions is not None:
            while len(kept) > self.history_max_decisions:
                kept.popleft()
        if self.history_max_chars is not None:
            while len(kept) > 1 and self._chars(kept) > self.history_max_chars:
                kept.popleft()
            if kept and self._chars(kept) > self.history_max_chars:
                kept.clear()  # one decision alone is over the bound

    @staticmethod
    def _chars(kept) -> int:
        return sum(entry.size for entry in kept)

    def _model_name(self) -> str:
        return str(getattr(self.model, "model", None) or type(self.model).__name__)

    @staticmethod
    def _game_context(game: Game | None, seat: int | None) -> dict:
        """Where in the game a decision is made (turn, phase, seat, names)."""
        if game is None:
            return {}
        try:
            state = game.state
            seat = game.decision_player if seat is None else seat
            return {
                "seat": seat,
                "turn": state.turn,
                "turn_player": state.turn_player,
                "phase": getattr(state.phase, "name", str(state.phase)),
                "players": " vs ".join(player.name for player in state.players),
            }
        except Exception:  # noqa: BLE001 - context is decoration only
            return {}

    def _state_inputs(self, game: Game, seat: int | None) -> dict[str, Any]:
        """Variables of the ``state`` prompt: the seat's view of the game.

        In chat mode ``events`` are the log entries the seat has not been shown
        yet (see ``history_state``), else the latest ones.
        """
        seat = game.decision_player if seat is None else seat
        since = None
        log_lines = self.log_lines
        if self.mode == "history":
            self._sync_game(game)
            since = self._log_seen.get(seat)
            if since is not None:
                log_lines *= EVENTS_WINDOW
        return state_variables(
            game,
            seat,
            reveal_mode=self.reveal_mode,
            log_lines=log_lines,
            card_text_chars=self.card_text_chars,
            events_since=since,
        )

    def _ask(
        self,
        key: str,
        state_inputs: dict | None,
        variables: dict,
        shown: int,
        callbacks,
        past: Sequence = (),
        kept: deque | None = None,
        turn: int = 0,
        reuse: bool = False,
        seat: int | None = None,
        game: Game | None = None,
    ) -> int | None:
        """The retry loop of :meth:`_decide`: one LangChain run per attempt."""
        state = ""
        if state_inputs is not None:
            try:
                state = self.prompts.state_chain().invoke(
                    state_inputs,
                    config={"callbacks": list(callbacks), "run_name": "fftcg-state"},
                )
            except Exception as err:  # noqa: BLE001 - a template that cannot be filled
                self.last_error = f"observation failed: {err!r}"
                return self._failed()
            variables = {**variables, "state": UNCHANGED_STATE if reuse else state}
        chain = (
            self.prompts.chat_prompt(key)
            | self.model.bind(
                **structured_kwargs(self.model, action_schema(shown, key))
            )
            | StrOutputParser()
        )
        history: list = []
        for attempt in range(self.max_retries + 1):
            if self._budget_spent():
                self.stats["budget_exhausted"] += 1
                self.last_error = (
                    f"budget exhausted ({self.stats['calls']} calls, "
                    f"{self.seconds:.1f}s in the model)"
                )
                return self._failed()
            started = time.monotonic()
            try:
                self.stats["calls"] += 1
                reply = chain.invoke(
                    {**variables, "conversation": list(past), "history": history},
                    config={
                        "callbacks": [*callbacks, self.usage],
                        "run_name": f"fftcg-{key}",
                        "metadata": {"kind": key, "attempt": attempt},
                    },
                )
            except Exception as err:  # noqa: BLE001 - network, HTTP, timeout, ...
                self.last_error = f"backend error: {err!r}"
                logger.warning("LLM backend call failed: %s", self.last_error)
                self.stats["errors"] += 1
                continue
            finally:
                self.seconds += time.monotonic() - started
            index = parse_action_index(reply, shown, key)
            if index is not None:
                if kept is not None:  # chat mode: remember this decision
                    self._remember(
                        kept,
                        key,
                        state_inputs,
                        variables,
                        state,
                        index,
                        turn,
                        seat,
                        game,
                    )
                return index
            self.last_error = f"unusable reply: {str(reply)[:80]!r}"
            logger.warning("LLM reply was not a valid choice: %s", self.last_error)
            self.stats["invalid"] += 1
            history = [
                *history,
                AIMessage(content=str(reply)),
                HumanMessage(
                    content=self.prompts.render(
                        "retry", key=key, last_index=shown - 1, state=state
                    )
                ),
            ]
        return self._failed()

    def _remember(
        self,
        kept: deque,
        key: str,
        state_inputs: dict | None,
        variables: dict,
        state: str,
        index: int,
        turn: int,
        seat: int | None,
        game: Game | None,
    ) -> None:
        """Keep an accepted decision (both renderings of its prompt) for later."""
        own = {k: v for k, v in variables.items() if k != "state"}
        if state_inputs is None:  # no state in this prompt (the mulligan)
            full = short = self.prompts.render(key, **own)
        else:
            full = self.prompts.render(key, **own, state=state)
            note = OMITTED_STATE.format(
                turn=state_inputs["turn"], decision=state_inputs["decision"]
            )
            short = self.prompts.render(key, **own, state=note)
        reply = json.dumps({key: index})
        shown = full if self.history_state else short
        kept.append(
            _Decision(
                turn,
                full,
                short,
                reply,
                len(shown) + len(reply),
                self._signature(state_inputs),
            )
        )
        self._trim(kept, turn)
        if game is not None and state_inputs is not None:
            seat = game.decision_player if seat is None else seat
            self._log_seen[seat] = len(game.state.log)
        self.stats["history_decisions"] = sum(len(k) for k in self._memory.values())

    def _failed(self) -> None:
        """Record a failed decision: raise, or None to use the opt-in fallback."""
        message = f"LLM decision failed: {self.last_error}"
        logger.warning(message)
        if self.fallback is None:
            self.stats["failed"] += 1
            raise LLMChoiceError(message)
        self.stats["fallback"] += 1
        return None

    def _budget_spent(self) -> bool:
        return (
            self.max_calls is not None and self.stats["calls"] >= self.max_calls
        ) or (self.max_seconds is not None and self.seconds >= self.max_seconds)


class SeatedAgents:
    """One agent per seat behind a single ``choose`` (for ``Game.play_out``).

    ``SeatedAgents([llm, RandomAgent(1)])`` asks the agent of
    ``game.decision_player`` each time; payments and mulligans go to the
    same seat's agent.
    """

    def __init__(self, agents: Sequence) -> None:
        if len(agents) != 2:
            raise ValueError("SeatedAgents needs exactly one agent per seat")
        self.agents = list(agents)

    def choose(self, game: Game, actions: Sequence[Action]) -> Action:
        return self.agents[game.decision_player].choose(game, actions)

    def choose_payment(self, game: Game, action):
        return self.agents[game.decision_player].choose_payment(game, action)

    def choose_mulligan(self, game: Game, player_index: int) -> bool:
        return self.agents[player_index].choose_mulligan(game, player_index)

    def attach(self, game: Game) -> None:
        """Route in-resolution choices to each seat's agent that supports it."""
        from .choices import attach_choices

        attach_choices(
            game, [a if hasattr(a, "ask_choice") else None for a in self.agents]
        )


class _SeatPayments:
    """Env ``payment_agent`` that asks the paying seat's own agent how to pay."""

    def __init__(self, agents: Sequence, default) -> None:
        self.agents = agents
        self.default = default

    def choose_payment(self, game: Game, action):
        seat = (
            action.source.player
            if isinstance(action, ActivateAbility)
            else game.decision_player
        )
        agent = self.agents[seat]
        if hasattr(agent, "choose_payment"):
            return agent.choose_payment(game, action)
        return self.default.choose_payment(game, action)


def play_mulligans(game: Game, agents: Sequence) -> tuple[bool, bool]:
    """Turn 0: let each seat's agent mulligan its opening hand (first player first).

    The game must not have started (``Game(..., auto_start=False)``) and is
    still not started afterwards. Returns what each seat did.
    """
    return game.play_mulligans(mulligan_decider(agents))


def play_aec(env, agents: Sequence, max_steps: int = 5000) -> int | None:
    """Play one reset AEC env (``FFTCGAECEnv``) to the end; return the winner.

    ``agents[seat]`` implements ``choose_index(env, seat)`` (``LLMAgent``,
    ``RandomPolicy``, ...). The env is not reset here: to give the seats their
    turn-0 mulligan decision (``agent.choose_mulligan``) reset it with
    ``env.reset(options={"mulligan": agents})``. In ``action_mode="base"``
    (recommended for LLMs: one action per play) the env pays for a chosen
    PlayCard/ActivateAbility itself; here that payment is delegated to the
    paying seat's agent when it has ``choose_payment`` (so an ``LLMAgent``
    chooses how to pay) and to the env's own payment agent otherwise. The
    engine's in-resolution choices (targets, searches, ...) are routed to
    every seat's agent that has ``ask_choice``. In
    ``"payment"`` mode every legal payment is already a separate action.
    """
    from .choices import attach_choices

    attach_choices(env.game, [a if hasattr(a, "ask_choice") else None for a in agents])
    original = env.payment_agent
    if getattr(env, "action_mode", None) == "base":
        env.payment_agent = _SeatPayments(agents, original)
    steps = 0
    try:
        while not env.game.over and env.legal_actions and steps < max_steps:
            seat = env.possible_agents.index(env.agent_selection)
            env.step(agents[seat].choose_index(env, seat))
            steps += 1
    finally:
        env.payment_agent = original
    return env.game.state.winner
