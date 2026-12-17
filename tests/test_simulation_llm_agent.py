"""LLM-backed player (issue #17): everything runs offline with fake models."""

import json
import re
import subprocess

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

from crystalvision.simulation.decks import load_deck
from crystalvision.simulation.engine.actions import Attack, Pass, PlayCard
from crystalvision.simulation.engine.agents import RandomAgent
from crystalvision.simulation.engine.cards import deck_cards
from crystalvision.simulation.engine.rules import Game, GameRules
from crystalvision.simulation.engine.state import Permanent
from crystalvision.simulation.engine.abilities import ActivateAbility
from crystalvision.simulation.llm.agent import is_legal_choice
from crystalvision.simulation.llm.observation import (
    describe_payment,
    describe_payment_options,
)
from crystalvision.simulation.llm import (
    DEFAULT_OLLAMA_MODEL,
    BackendError,
    FallbackAgent,
    LLMAgent,
    ChatClaudeCLI,
    LLMChoiceError,
    make_ollama,
    ScriptedChatModel,
    SeatedAgents,
    action_schema,
    describe_actions,
    describe_state,
    parse_action_index,
    play_aec,
)

from .test_simulation_ui import make_card, make_deck


def real_game(seed=3, max_turns=40):
    decks = [
        deck_cards(load_deck("2016_FFVII")["code"].tolist()),
        deck_cards(load_deck("2016_FFX")["code"].tolist()),
    ]
    return Game(decks, seed=seed, rules=GameRules(max_turns=max_turns))


def reply_key(schema):
    """``"action"`` or ``"payment"``: the key a well-formed reply must use."""
    return next(iter(schema["properties"]))


def last_index(messages, schema):
    """A well-behaved model: always the last listed action (or payment)."""
    listed = re.findall(r"^\[(\d+)\]", messages[-1]["content"], re.M)
    return json.dumps({reply_key(schema): max(int(n) for n in listed)})


def first_index(_messages, schema):
    """A well-behaved model that always picks the first listed option."""
    return json.dumps({reply_key(schema): 0})


# ---------------------------------------------------------------- parsing
@pytest.mark.parametrize(
    "text, expected",
    [
        ('{"action": 2}', 2),
        ('{"action": "2"}', 2),
        ('{"action": 2.0}', 2),
        ('Sure! {"action": 1} hope it helps', 1),
        ('```json\n{"action": 0}\n```', 0),
        ('<think>maybe 3</think>{"action": 1}', 1),
        ("2", 2),
        ('{"action": 3}', None),  # out of range for count=3
        ('{"action": -1}', None),
        ('{"action": 1.5}', None),
        ('{"action": true}', None),
        ('{"action": null}', None),
        ('{"move": 1}', None),
        ("I choose the second one", None),
        ("", None),
    ],
)
def test_parse_action_index(text, expected):
    assert parse_action_index(text, 3) == expected


def test_action_schema_bounds():
    schema = action_schema(5)
    assert schema["properties"]["action"]["maximum"] == 4
    assert schema["required"] == ["action"]


# ------------------------------------------------------------- serializers
def secret_game():
    game = Game([make_deck("A"), make_deck("B")], seed=1)
    me, them = game.state.players
    me.hand = [make_card("MYHAND", cost=0)]
    them.hand = [make_card("SECRETHAND", cost=2), make_card("SECRETHAND2")]
    them.deck = [make_card("SECRETDECK")] + list(them.deck)
    me.forwards = [Permanent(make_card("MYFWD", power=3000), entered_turn=0)]
    them.forwards = [Permanent(make_card("THEIRFWD", power=2000), damage=500)]
    return game


def test_state_view_shows_own_hand_and_public_zones_only():
    game = secret_game()
    text = describe_state(game, 0)

    assert "MYHAND" in text and "MYFWD" in text and "THEIRFWD" in text
    assert "hand 2 (hidden)" in text
    assert "SECRETHAND" not in text and "SECRETDECK" not in text
    assert "damage 500" in text

    # The other seat sees the mirror image; the opponent's hand is just a count.
    other = describe_state(game, 1)
    assert "SECRETHAND" in other and "MYHAND" not in other


def test_state_view_defaults_to_the_deciding_seat():
    game = secret_game()
    assert describe_state(game) == describe_state(game, game.decision_player)


def test_persist_mode_shows_only_legally_seen_opponent_cards():
    game = secret_game()
    them = game.state.players[1]
    them.reveal("hand", [0], cards=[them.hand[0]])

    assert "SECRETHAND" not in describe_state(game, 0, reveal_mode="forget")
    persisted = describe_state(game, 0, reveal_mode="persist")
    assert "SECRETHAND " in persisted and "SECRETHAND2" not in persisted
    assert "SECRETDECK" not in persisted
    everything = describe_state(game, 0, reveal_mode="all")
    assert "SECRETHAND2" in everything and "SECRETDECK" not in everything
    with pytest.raises(ValueError):
        describe_state(game, 0, reveal_mode="peek")


def test_state_view_includes_combat_cp_and_log():
    game = secret_game()
    me = game.state.players[0]
    me.backups = [Permanent(make_card("BKUP", card_type="Backup", element="Ice"))]
    attack = next(a for a in game.legal_actions() if isinstance(a, Attack))
    game.apply(attack)

    for seat, side in ((0, "(you)"), (1, "(opponent)")):
        text = describe_state(game, seat)
        assert f"Attacking {side}: Card MYFWD power 3000" in text
        assert "Decision:" in text and "Recent events" in text
    assert "1 per active Backup [Card BKUP (Ice)]" in describe_state(game, 0)
    assert "Card BKUP" not in describe_state(game, 1).split("OPPONENT")[0]


def test_action_list_has_stable_indices_and_truncates():
    game = real_game()
    actions = game.legal_actions()
    text, shown = describe_actions(game, actions)
    assert shown == len(actions)
    for index in range(len(actions)):
        assert f"[{index}] " in text

    text, shown = describe_actions(game, actions * 30, max_actions=5)
    assert shown == 5 and "more legal actions not shown" in text


def test_pass_is_explained():
    game = real_game()
    pass_actions = [a for a in game.legal_actions() if isinstance(a, Pass)]
    text, _ = describe_actions(game, pass_actions or [Pass()])
    assert text.startswith("[0] Pass (")


# -------------------------------------------------- full games with a fake model
def test_llm_agent_plays_a_full_seeded_game_against_random():
    def run():
        game = real_game(seed=3)
        model = ScriptedChatModel(last_index)
        llm = LLMAgent(model, seed=5)
        game.play_out(SeatedAgents([llm, RandomAgent(7)]), max_steps=3000)
        return game, llm, model

    game, llm, model = run()
    assert game.over
    assert llm.stats["llm"] > 0 and model.calls
    assert llm.stats["fallback"] == 0 and llm.stats["invalid"] == 0
    assert llm.stats["failed"] == 0

    again, _, _ = run()  # temperature-0 style determinism end to end
    assert (again.state.winner, again.state.turn) == (
        game.state.winner,
        game.state.turn,
    )
    assert again.state.log == game.state.log


def test_llm_agent_as_both_seats_in_play_out():
    game = real_game(seed=2, max_turns=25)
    llm = LLMAgent(ScriptedChatModel(last_index), seed=1)
    game.play_out(llm, max_steps=3000)  # one agent drives both seats
    assert game.over


def test_every_prompt_is_hidden_information_safe():
    game = secret_game()
    seen = []

    def spy(messages, schema):
        seen.append("\n".join(m["content"] for m in messages))
        return first_index(messages, schema)

    llm = LLMAgent(ScriptedChatModel(spy), seed=1)
    actions = game.legal_actions()
    llm.choose(game, actions)

    assert seen, "the model was never asked"
    assert all("SECRETHAND" not in prompt for prompt in seen)
    assert all("SECRETDECK" not in prompt for prompt in seen)
    assert any("MYHAND" in prompt for prompt in seen)


def test_llm_choice_is_a_legal_action_with_a_payment():
    game = real_game(seed=3)
    llm = LLMAgent(ScriptedChatModel(first_index), seed=1)
    for _ in range(60):
        actions = game.legal_actions()
        chosen = llm.choose(game, actions)
        if isinstance(chosen, PlayCard):
            assert chosen.payment is not None
            assert game.can_pay_action(chosen, chosen.payment)
        game.apply(chosen)
        if game.over:
            break


# ------------------------------------------------- failures are surfaced
BAD_REPLIES = [
    "I think you should attack!",
    '{"action": 9999}',
    '{"action": "first"}',
    "[]",
    "",
    '{"action": -3}',
]


@pytest.mark.parametrize("reply", BAD_REPLIES)
def test_unusable_replies_raise_by_default(reply, caplog):
    game = real_game(seed=4, max_turns=25)
    model = ScriptedChatModel([reply])
    llm = LLMAgent(model, seed=1, max_retries=1)
    assert llm.fallback is None

    with caplog.at_level("WARNING"), pytest.raises(LLMChoiceError) as err:
        game.play_out(SeatedAgents([llm, RandomAgent(2)]), max_steps=3000)

    assert "unusable reply" in str(err.value)
    assert llm.stats["failed"] == 1 and llm.stats["llm"] == 0
    assert llm.stats["fallback"] == 0
    # The decision was retried once with a corrective message, then surfaced.
    assert llm.stats["calls"] == 2
    corrective = [c for c in model.calls if len(c[0]) > 2]
    assert corrective and "not a valid choice" in corrective[0][0][-1]["content"]
    assert "LLM decision failed" in caplog.text
    assert not game.over


@pytest.mark.parametrize("reply", BAD_REPLIES)
def test_opt_in_fallback_plays_on_after_unusable_replies(reply):
    game = real_game(seed=4, max_turns=25)
    llm = LLMAgent(ScriptedChatModel([reply]), seed=1, fallback=True)
    game.play_out(SeatedAgents([llm, RandomAgent(2)]), max_steps=3000)

    assert game.over
    assert llm.stats["fallback"] > 0 and llm.stats["llm"] == 0
    assert llm.stats["failed"] == 0
    assert "unusable reply" in llm.last_error
    assert llm.stats["calls"] == 2 * llm.stats["fallback"]


def test_retry_recovers_after_a_bad_reply():
    game = real_game()
    llm = LLMAgent(ScriptedChatModel(["nope", '{"action": 1}']), seed=1)
    actions = game.legal_actions()
    assert len(actions) > 1
    assert llm.pick_index(game, actions) == 1
    assert llm.stats["invalid"] == 1 and llm.stats["llm"] == 1


def test_backend_exceptions_raise_by_default_and_fall_back_when_opted_in():
    boom = ScriptedChatModel([BackendError("down"), TimeoutError("slow")])
    game = real_game(seed=4, max_turns=25)
    llm = LLMAgent(boom, seed=1)
    with pytest.raises(LLMChoiceError, match="backend error"):
        llm.choose(game, game.legal_actions())
    assert llm.stats["errors"] == 2 and llm.stats["failed"] == 1

    game = real_game(seed=4, max_turns=25)
    llm = LLMAgent(boom, seed=1, fallback=RandomAgent(3))
    game.play_out(SeatedAgents([RandomAgent(2), llm]), max_steps=3000)
    assert game.over
    assert llm.stats["errors"] > 0 and llm.stats["fallback"] > 0
    assert "backend error" in llm.last_error


def test_observation_failure_is_surfaced(monkeypatch):
    def broken(*_args, **_kwargs):
        raise RuntimeError("view bug")

    monkeypatch.setattr("crystalvision.simulation.llm.agent.state_variables", broken)
    game = real_game()
    llm = LLMAgent(ScriptedChatModel(), seed=1)
    with pytest.raises(LLMChoiceError, match="observation failed"):
        llm.choose(game, game.legal_actions())


def test_opt_in_fallback_is_deterministic_per_seed():
    def play(seed):
        game = real_game(seed=6, max_turns=25)
        llm = LLMAgent(ScriptedChatModel(["junk"]), seed=seed, fallback=True)
        game.play_out(SeatedAgents([llm, RandomAgent(2)]), max_steps=3000)
        return game.state.log

    assert play(11) == play(11)


def test_call_budget_raises_when_spent_unless_fallback():
    model = ScriptedChatModel(last_index)
    llm = LLMAgent(model, seed=1, max_calls=3)
    game = real_game(seed=3, max_turns=25)
    with pytest.raises(LLMChoiceError, match="budget exhausted"):
        game.play_out(SeatedAgents([llm, RandomAgent(2)]), max_steps=3000)
    assert len(model.calls) == 3
    assert llm.stats["budget_exhausted"] == 1

    model = ScriptedChatModel(last_index)
    llm = LLMAgent(model, seed=1, max_calls=3, fallback=True)
    game = real_game(seed=3, max_turns=25)
    game.play_out(SeatedAgents([llm, RandomAgent(2)]), max_steps=3000)
    assert game.over and len(model.calls) == 3
    assert llm.stats["budget_exhausted"] > 0


def test_time_budget_stops_model_use():
    game = real_game()
    model = ScriptedChatModel(last_index)
    llm = LLMAgent(model, seed=1, max_seconds=0.0)
    with pytest.raises(LLMChoiceError):
        llm.pick_index(game, game.legal_actions())
    assert not model.calls
    assert (
        LLMAgent(model, seed=1, max_seconds=0.0, fallback=True).pick_index(
            game, game.legal_actions()
        )
        is None
    )


def test_forced_choice_skips_the_model():
    game = real_game()
    model = ScriptedChatModel(last_index)
    llm = LLMAgent(model, seed=1)
    assert llm.pick_index(game, [Pass()]) == 0
    assert not model.calls and llm.stats["forced"] == 1
    forced_off = LLMAgent(model, seed=1, skip_forced=False)
    forced_off.pick_index(game, [Pass()])
    assert model.calls


def test_empty_action_list_is_an_error():
    with pytest.raises(LLMChoiceError, match="no legal actions"):
        LLMAgent(ScriptedChatModel()).pick_index(real_game(), [])


def test_fallback_agent_wraps_any_agent():
    game = real_game()
    actions = game.legal_actions()

    class Crashes:
        def choose(self, game, actions):
            raise RuntimeError("boom")

    class Illegal:
        def choose(self, game, actions):
            return PlayCard(999)

    for primary in (Crashes(), Illegal()):
        agent = FallbackAgent(primary, RandomAgent(1))
        assert is_legal_choice(agent.choose(game, actions), actions)
        assert agent.fallbacks == 1

    good = FallbackAgent(LLMAgent(ScriptedChatModel(first_index)), RandomAgent(1))
    assert is_legal_choice(good.choose(game, actions), actions)
    assert good.fallbacks == 0


def mulligan_game(seed=1):
    return Game([make_deck("A"), make_deck("B")], seed=seed, auto_start=False)


def test_mulligan_is_a_model_decision_keep_or_mulligan():
    game = mulligan_game()
    seen = []

    def answer(messages, schema):
        seen.append((messages, schema))
        return '{"mulligan": 1}' if len(seen) == 1 else '{"mulligan": 0}'

    llm = LLMAgent(ScriptedChatModel(answer), tracer=False)
    assert llm.choose_mulligan(game, 0) is True  # 1 = mulligan
    assert llm.choose_mulligan(game, 1) is False  # 0 = keep
    (messages, schema), _ = seen
    assert reply_key(schema) == "mulligan"
    assert schema["properties"]["mulligan"]["maximum"] == 1
    prompt = messages[-1]["content"]
    assert prompt.startswith("Game start, before turn 1: opening hand (you go first")
    assert (
        '{"mulligan": N}' in prompt
        and "[0] Keep" in prompt
        and "[1] Mulligan" in prompt
    )
    for card in game.state.players[0].hand:  # its own opening hand is listed
        assert card.name in prompt
    assert "YOU (" not in prompt  # turn 0 has no game state
    assert '"mulligan"' in messages[0]["content"]  # the system prompt explains it
    assert llm.stats["mulligan_decisions"] == 2 and llm.stats["mulligan_llm"] == 2


def test_second_player_hears_what_the_first_player_decided_not_its_hand():
    game = mulligan_game()
    prompts = []

    def answer(messages, schema):
        prompts.append(messages[-1]["content"])
        return '{"mulligan": 1}'

    game_hand_of_first = [c.name for c in game.state.players[0].hand]
    llm_first, llm_second = (LLMAgent(ScriptedChatModel(answer), tracer=False),) * 2
    assert game.offer_mulligans([llm_first, llm_second]) == [True, True]
    first, second = prompts
    assert "you go first" in first and "opponent" not in first.split("[0] Keep")[0]
    assert "you go second" in second
    assert "they took a mulligan" in second
    assert game_hand_of_first[0] not in second.split("Keep it or")[0]  # hidden


def test_mulligan_reply_is_retried_then_fails_without_a_default():
    game = mulligan_game()
    model = ScriptedChatModel(["maybe", '{"action": 1}'])  # wrong key, out of range
    llm = LLMAgent(model, tracer=False)
    with pytest.raises(LLMChoiceError, match="unusable reply"):
        llm.choose_mulligan(game, 0)
    assert len(model.calls) == 2  # one corrective retry
    assert '{"mulligan": N}' in model.calls[1][0][-1]["content"]
    assert llm.stats["failed"] == 1 and llm.stats["mulligan_llm"] == 0
    assert not any(game._mulligans)  # nothing was decided for the model

    boom = LLMAgent(ScriptedChatModel([RuntimeError("down")]), tracer=False)
    with pytest.raises(LLMChoiceError, match="backend error"):
        boom.choose_mulligan(game, 0)


def test_failed_mulligan_uses_a_fallback_only_when_opted_in():
    game = mulligan_game()
    llm = LLMAgent(
        ScriptedChatModel([RuntimeError("down")]), fallback=RandomAgent(1), tracer=False
    )
    expected = RandomAgent().choose_mulligan(game, 0)
    assert llm.choose_mulligan(game, 0) is expected
    assert llm.stats["fallback"] == 1


def test_mulligan_agent_opts_out_of_model_mulligans():
    game = mulligan_game()
    model = ScriptedChatModel()
    llm = LLMAgent(model, mulligan_agent=RandomAgent(1), tracer=False)
    assert llm.choose_mulligan(game, 0) is RandomAgent().choose_mulligan(game, 0)
    assert not model.calls


def test_offer_mulligans_goes_first_player_first_and_once_per_seat():
    game = Game(
        [make_deck("A"), make_deck("B")], seed=1, auto_start=False, first_player=1
    )
    order = []

    class Agent:
        def __init__(self, seat, answer):
            self.seat, self.answer = seat, answer

        def choose_mulligan(self, game, player_index):
            order.append(player_index)
            assert not game._started
            return self.answer

    class Keeps:  # no choose_mulligan: keeps its hand
        pass

    hand1 = [c.code for c in game.state.players[1].hand]
    took = game.offer_mulligans([Keeps(), Agent(1, True)])
    assert order == [1] and took == [False, True]
    assert [c.code for c in game.state.players[1].deck[-5:]] == hand1  # bottom
    with pytest.raises(Exception, match="Already mulliganed"):
        game.mulligan(1)

    one_agent = Game([make_deck("A"), make_deck("B")], seed=2, auto_start=False)
    order.clear()
    assert one_agent.offer_mulligans(Agent(0, False)) == [False, False]
    assert order == [0, 1]  # the first player decides first
    one_agent.start()
    with pytest.raises(Exception, match="before the first turn"):
        one_agent.mulligan(0)


# --------------------------------------------------------------- Ollama backend
def fake_ollama(monkeypatch, reply=first_index):
    """Replace the network call of ``ChatOllama``; returns the request params sent."""
    import ollama

    sent = []

    def chat(self, **params):
        sent.append(params)
        schema = params["format"]
        text = reply(list(params["messages"]), schema)
        yield ollama.ChatResponse(
            model=params["model"],
            message=ollama.Message(role="assistant", content=text),
            done=True,
            done_reason="stop",
        )

    monkeypatch.setattr(ollama.Client, "chat", chat)
    return sent


def test_ollama_model_is_deterministic_and_schema_bounded(monkeypatch):
    model = make_ollama(host="localhost:11434", max_tokens=32, seed=7)
    assert isinstance(model, ChatOllama)
    assert model.model == DEFAULT_OLLAMA_MODEL == "smtek/Qwen4-35B-A3B:IQ4_XS"
    assert model.base_url == "http://localhost:11434"
    sent = fake_ollama(monkeypatch)
    llm = LLMAgent(model, seed=1)
    game = real_game()
    assert llm.pick_index(game, game.legal_actions()) == 0

    (request,) = sent
    assert request["model"] == DEFAULT_OLLAMA_MODEL and request["stream"] is True
    assert request["options"] == {
        "temperature": 0.0,
        "num_predict": 32,
        "seed": 7,
        "num_ctx": 8192,
    }
    assert request["format"]["properties"]["action"]["maximum"] >= 0
    assert request["think"] is False and request["keep_alive"] == "30m"
    roles = [m["role"] for m in request["messages"]]
    assert roles == ["system", "user"]


def test_ollama_model_and_host_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", "other:tag")
    monkeypatch.setenv("OLLAMA_HOST", "10.0.0.5:1234")
    model = make_ollama()
    assert (model.model, model.base_url) == ("other:tag", "http://10.0.0.5:1234")
    assert make_ollama("explicit").model == "explicit"


def test_ollama_num_gpu_and_num_ctx_are_request_options(monkeypatch):
    monkeypatch.delenv("OLLAMA_NUM_GPU", raising=False)
    monkeypatch.delenv("OLLAMA_NUM_CTX", raising=False)
    sent = fake_ollama(monkeypatch)
    game = real_game()

    def options(**kwargs):
        sent.clear()
        LLMAgent(make_ollama(**kwargs), seed=1).pick_index(game, game.legal_actions())
        return sent[0]["options"]

    assert "num_gpu" not in options()  # unset: server decides
    tuned = options(num_gpu=16, num_ctx=4096)
    assert tuned["num_gpu"] == 16 and tuned["num_ctx"] == 4096
    assert "num_ctx" not in options(num_ctx=None)

    monkeypatch.setenv("OLLAMA_NUM_GPU", "12")
    monkeypatch.setenv("OLLAMA_NUM_CTX", "2048")
    env_model = make_ollama(num_ctx=None)
    assert (env_model.num_gpu, env_model.num_ctx) == (12, 2048)
    assert make_ollama(num_gpu=16).num_gpu == 16  # explicit wins
    monkeypatch.setenv("OLLAMA_NUM_GPU", "lots")
    with pytest.raises(ValueError, match="OLLAMA_NUM_GPU"):
        make_ollama()


def test_unreachable_ollama_is_reported_not_hidden():
    model = make_ollama(host="127.0.0.1:1", timeout=0.5)  # nothing listens
    llm = LLMAgent(model, seed=1, max_retries=0)
    game = real_game(seed=4, max_turns=20)
    with pytest.raises(LLMChoiceError, match="backend error"):
        llm.choose(game, game.legal_actions())
    assert llm.stats["errors"] == 1 and llm.stats["failed"] == 1

    game = real_game(seed=4, max_turns=20)
    llm = LLMAgent(model, seed=1, max_retries=0, max_calls=2, fallback=True)
    game.play_out(SeatedAgents([llm, RandomAgent(2)]), max_steps=3000)
    assert game.over
    assert llm.stats["errors"] == 2 and llm.stats["fallback"] > 0


# ------------------------------------------------------------------ PettingZoo
def make_env(**options):
    pytest.importorskip("pettingzoo")
    from crystalvision.simulation.envs.pettingzoo import FFTCGAECEnv

    decks = [
        deck_cards(load_deck("2016_FFVII")["code"].tolist()),
        deck_cards(load_deck("2016_FFX")["code"].tolist()),
    ]
    env = FFTCGAECEnv(decks, seed=3, rules=GameRules(max_turns=25), **options)
    env.reset(seed=3)
    return env


def test_llm_agent_is_seated_in_the_aec_env_against_random():
    from crystalvision.simulation.learning.policies import RandomPolicy

    env = make_env(action_mode="base")
    model = ScriptedChatModel(last_index)
    llm = LLMAgent(model, seed=1)
    winner = play_aec(env, [llm, RandomPolicy(2)], max_steps=3000)

    assert env.game.over
    assert winner in (None, 0, 1)
    assert llm.stats["llm"] > 0
    assert all(env.terminations.values())


def test_aec_env_surfaces_unusable_output_unless_fallback_is_opted_in():
    from crystalvision.simulation.learning.policies import RandomPolicy

    env = make_env(action_mode="base")
    llm = LLMAgent(ScriptedChatModel(["garbage"]), seed=1, max_retries=0)
    with pytest.raises(LLMChoiceError):
        play_aec(env, [RandomPolicy(2), llm], max_steps=3000)
    assert not env.game.over

    env = make_env(action_mode="base")
    llm = LLMAgent(ScriptedChatModel(["garbage"]), seed=1, max_retries=0, fallback=True)
    play_aec(env, [RandomPolicy(2), llm], max_steps=3000)
    assert env.game.over
    assert llm.stats["fallback"] > 0


def test_aec_payment_mode_actions_are_labelled_with_their_payment():
    env = make_env(action_mode="payment")
    seen = []

    def spy(messages, schema):
        seen.append(messages[-1]["content"])
        return first_index(messages, schema)

    llm = LLMAgent(ScriptedChatModel(spy), seed=1)
    seat = env.possible_agents.index(env.agent_selection)
    index = llm.choose_index(env, seat)
    assert 0 <= index < len(env.legal_actions)
    play_aec(env, [llm, llm], max_steps=40)
    assert any("[pay:" in prompt for prompt in seen)


def test_aec_labels_party_and_discard_helpers():
    from crystalvision.simulation.envs.pettingzoo import (
        DiscardOne,
        PartyAdd,
        PartyDeclare,
        PartyStart,
    )
    from crystalvision.simulation.llm import label_action

    game = secret_game()
    game.state.players[0].forwards.append(Permanent(make_card("TWO", power=1000)))
    assert "party" in label_action(game, PartyStart((0, 1))).lower()
    assert "MYFWD" in label_action(game, PartyAdd(0, (0,)))
    assert "MYFWD" in label_action(game, PartyDeclare((0, 1)))
    assert "MYHAND" in label_action(game, DiscardOne(0))


def test_learning_harness_accepts_the_llm_agent():
    pytest.importorskip("pettingzoo")
    from crystalvision.simulation.learning.harness import play_game
    from crystalvision.simulation.learning.policies import RandomPolicy

    decks = {
        "a": deck_cards(load_deck("2016_FFVII")["code"].tolist()),
        "b": deck_cards(load_deck("2016_FFX")["code"].tolist()),
    }
    llm = LLMAgent(ScriptedChatModel(last_index), seed=1)
    result = play_game(
        decks,
        ("a", "b"),
        [llm, RandomPolicy(2)],
        seed=3,
        rules=GameRules(max_turns=20),
    )
    assert not result.truncated


# ------------------------------------------------------------------- pygame UI
def test_pygame_ui_uses_the_llm_agent_for_both_seats(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pytest.importorskip("pygame")
    from crystalvision.simulation.engine.ui import PygameUI

    game = real_game(seed=3, max_turns=20)
    human_seat = LLMAgent(ScriptedChatModel(last_index), seed=1)
    ai_seat = LLMAgent(ScriptedChatModel(last_index), seed=2)
    ui = PygameUI(
        game,
        choice_agent=human_seat,
        ai_agent=ai_seat,
        ai_delay_ms=0,
        end_delay_ms=0,
        max_steps=3000,
    )
    ui.play()

    assert game.over
    assert human_seat.stats["llm"] > 0 and ai_seat.stats["llm"] > 0
    assert ui.ai is ai_seat


def test_pygame_ui_asks_the_choice_agent_for_the_mulligan(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pytest.importorskip("pygame")
    from crystalvision.simulation.engine.ui import PygameUI

    game = Game([make_deck("A"), make_deck("B")], seed=1, auto_start=False)
    llm = LLMAgent(ScriptedChatModel(['{"mulligan": 1}']), seed=1, tracer=False)
    ui = PygameUI(game, choice_agent=llm, ai_delay_ms=0, end_delay_ms=0)
    try:
        assert ui._choose_mulligan(0) is True  # the model's call
        assert llm.stats["mulligan_llm"] == 1
    finally:
        ui.renderer.pygame.quit()


# ------------------------------------------------------------------------- CLI
def test_simulate_cli_llm_flags():
    from crystalvision.simulate import build_parser

    args = build_parser().parse_args(
        ["2016_FFVII", "2016_FFX", "--llm", "2", "--llm-model", "m:tag"]
    )
    assert (args.llm, args.llm_model, args.ollama_host) == (2, "m:tag", None)
    assert (args.ollama_num_gpu, args.ollama_num_ctx) == (None, 8192)
    assert build_parser().parse_args(["a", "b"]).llm is None


def test_simulate_cli_runs_an_llm_seat_offline(monkeypatch, capsys):
    from crystalvision import simulate

    fake_ollama(monkeypatch)
    code = simulate.main(
        ["2016_FFVII", "2016_FFX", "--seed", "3", "--llm", "1", "--max-turns", "15"]
    )
    out = capsys.readouterr().out
    assert "LLM stats" in out
    assert code == 0


def test_simulate_cli_sends_num_gpu_and_num_ctx_to_ollama(monkeypatch, capsys):
    from crystalvision import simulate

    sent = fake_ollama(monkeypatch)
    code = simulate.main(
        [
            "2016_FFVII", "2016_FFX", "--seed", "3", "--llm", "1",
            "--llm-model", "smtek/Qwen4-35B-A3B:IQ4_XS",
            "--ollama-num-gpu", "16", "--ollama-num-ctx", "4096",
            "--max-turns", "10",
        ]
    )  # fmt: skip
    capsys.readouterr()
    assert code == 0 and sent
    assert {r["model"] for r in sent} == {"smtek/Qwen4-35B-A3B:IQ4_XS"}
    assert all(r["options"]["num_gpu"] == 16 for r in sent)
    assert all(r["options"]["num_ctx"] == 4096 for r in sent)
    assert all(r["options"]["temperature"] == 0.0 for r in sent)


def test_simulate_cli_reports_llm_failure_unless_fallback(monkeypatch, capsys):
    import ollama

    from crystalvision import simulate

    def down(self, **_params):
        raise BackendError("server down")

    monkeypatch.setattr(ollama.Client, "chat", down)
    argv = ["2016_FFVII", "2016_FFX", "--seed", "3", "--llm", "1", "--max-turns", "10"]
    assert simulate.main(argv) == 2
    out = capsys.readouterr().out
    assert "LLM decision failed" in out and "server down" in out

    assert simulate.main([*argv, "--llm-fallback"]) == 0
    assert "LLM stats" in capsys.readouterr().out


def test_simulate_cli_offers_the_llm_seat_its_mulligan_at_turn_zero(
    monkeypatch, capsys
):
    from crystalvision import simulate

    def reply(_messages, schema):
        key = reply_key(schema)
        return json.dumps({key: 1 if key == "mulligan" else 0})

    sent = fake_ollama(monkeypatch, reply)
    games = []

    class Recording(simulate.Game):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            games.append(self)

    monkeypatch.setattr(simulate, "Game", Recording)
    argv = ["2016_FFVII", "2016_FFX", "--seed", "1", "--llm", "2", "--max-turns", "3"]
    assert simulate.main(argv) == 0
    out = capsys.readouterr().out
    first = sent[0]  # the very first model call is the mulligan, before turn 1
    assert next(iter(first["format"]["properties"])) == "mulligan"
    assert "Game start, before turn 1" in first["messages"][-1]["content"]
    (game,) = games
    assert game._mulligans == [
        True,
        True,
    ]  # random seat by its rule, the LLM seat by choice
    assert "'mulligan_llm': 1" in out

    sent.clear()
    games.clear()
    assert simulate.main([*argv, "--no-mulligan"]) == 0
    assert all("mulligan" not in r["format"]["properties"] for r in sent)
    assert games[0]._mulligans == [False, False]  # every opening hand is kept


def test_simulate_cli_reports_a_failed_llm_mulligan_unless_fallback(
    monkeypatch, capsys
):
    from crystalvision import simulate

    fake_ollama(monkeypatch, lambda m, s: "not json")
    argv = ["2016_FFVII", "2016_FFX", "--seed", "1", "--llm", "1", "--max-turns", "3"]
    assert simulate.main(argv) == 2
    out = capsys.readouterr().out
    assert "LLM decision failed" in out and "unusable reply" in out
    assert "turn 1" in out  # failed before the first turn, nothing played

    assert simulate.main([*argv, "--llm-fallback"]) == 0  # opt-in only
    capsys.readouterr()


def test_fallback_agent_mulligan_uses_the_primary_then_the_fallback():
    game = mulligan_game()
    llm = LLMAgent(ScriptedChatModel(['{"mulligan": 0}']), tracer=False)
    safe = FallbackAgent(llm, RandomAgent(1))
    assert safe.choose_mulligan(game, 0) is False and safe.fallbacks == 0
    broken = FallbackAgent(
        LLMAgent(ScriptedChatModel([RuntimeError("down")]), tracer=False),
        RandomAgent(1),
    )
    assert broken.choose_mulligan(game, 0) is RandomAgent().choose_mulligan(game, 0)
    assert broken.fallbacks == 1


def test_aec_env_offers_mulligans_before_the_first_turn_on_request():
    env = make_env(action_mode="base")
    env.reset(seed=1)
    assert env.game._started and env.game._mulligans == [False, False]

    asked = []

    class Agent:
        def choose_mulligan(self, game, player_index):
            asked.append((player_index, game._started))
            return player_index == 1

    env.reset(seed=1, options={"mulligan_agents": [Agent(), Agent()]})
    assert asked == [(0, False), (1, False)]
    assert env.game._started and env.game._mulligans == [False, True]
    assert env.legal_actions  # the game goes on after turn 0


# ------------------------------------------------------- Claude CLI backend
def completed(stdout="", returncode=0, stderr=""):
    return subprocess.CompletedProcess([], returncode, stdout, stderr)


def test_claude_cli_command_is_isolated_and_structured():
    model = ChatClaudeCLI()
    assert model.model == "claude-haiku-5-5"
    argv = model.command("be brief", action_schema(3))
    assert argv[:2] == ["claude", "-p"]
    assert argv[argv.index("--model") + 1] == "claude-haiku-5-5"
    assert argv[argv.index("--tools") + 1] == ""  # no tools
    assert argv[argv.index("--setting-sources") + 1] == ""  # no project settings
    assert "--no-session-persistence" in argv
    assert argv[argv.index("--system-prompt") + 1] == "be brief"
    assert json.loads(argv[argv.index("--json-schema") + 1]) == action_schema(3)
    assert "--json-schema" not in model.command("x")


def test_claude_cli_renders_system_and_transcript():
    messages = [SystemMessage(content="SYS"), HumanMessage(content="state")]
    assert ChatClaudeCLI.render_prompt(messages) == ("SYS", "state")
    retry = [*messages, AIMessage(content="oops"), HumanMessage(content="again")]
    system, prompt = ChatClaudeCLI.render_prompt(retry)
    assert system == "SYS"
    assert prompt == "User: state\n\nAssistant: oops\n\nUser: again"


def test_claude_cli_complete_returns_structured_output_or_text(monkeypatch):
    seen = []

    def run(argv, **kwargs):
        seen.append((argv, kwargs))
        return completed(json.dumps({"is_error": False, "result": '{"action":1}',
                                     "structured_output": {"action": 1}}))  # fmt: skip

    monkeypatch.setattr("subprocess.run", run)
    model = ChatClaudeCLI(timeout=7)
    messages = [SystemMessage(content="S"), HumanMessage(content="U")]
    assert json.loads(model.complete(messages, schema=action_schema(2))) == {
        "action": 1
    }
    argv, kwargs = seen[0]
    assert kwargs["input"] == "U" and kwargs["timeout"] == 7
    assert kwargs["cwd"] != "." and "CrystalVision" not in kwargs["cwd"]

    monkeypatch.setattr(
        "subprocess.run",
        lambda *a, **k: completed(json.dumps({"result": "plain text"})),
    )
    assert model.complete(messages) == "plain text"


@pytest.mark.parametrize(
    "outcome",
    [
        completed("", 1, "not logged in"),
        completed("not json"),
        completed(json.dumps({"is_error": True, "result": "overloaded"})),
        completed(json.dumps({"is_error": False})),
        subprocess.TimeoutExpired("claude", 1),
        FileNotFoundError("claude"),
    ],
)
def test_claude_cli_failures_raise_backend_error(monkeypatch, outcome):
    def run(*_args, **_kwargs):
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    monkeypatch.setattr("subprocess.run", run)
    with pytest.raises(BackendError):
        ChatClaudeCLI().complete([HumanMessage(content="x")])


def test_llm_agent_plays_a_game_through_the_claude_backend_offline(monkeypatch):
    def run(argv, input, **_kwargs):
        schema = json.loads(argv[argv.index("--json-schema") + 1])
        current = input[input.rindex("YOU (") :]  # past turns list older options
        reply = last_index([{"content": current}], schema)
        return completed(json.dumps({"structured_output": json.loads(reply)}))

    monkeypatch.setattr("subprocess.run", run)
    game = real_game(seed=3, max_turns=25)
    llm = LLMAgent(ChatClaudeCLI(), seed=1)
    game.play_out(SeatedAgents([llm, RandomAgent(2)]), max_steps=3000)
    assert game.over and llm.stats["llm"] > 0 and llm.stats["failed"] == 0


def test_simulate_cli_claude_backend(monkeypatch, capsys):
    from crystalvision import simulate

    args = simulate.build_parser().parse_args(["a", "b", "--llm", "1"])
    assert args.llm_backend == "ollama"

    models = []

    def run(argv, input, **_kwargs):
        models.append(argv[argv.index("--model") + 1])
        schema = json.loads(argv[argv.index("--json-schema") + 1])
        return completed(
            json.dumps({"structured_output": json.loads(first_index([], schema))})
        )

    monkeypatch.setattr("subprocess.run", run)
    code = simulate.main(
        ["2016_FFVII", "2016_FFX", "--seed", "3", "--llm", "2", "--llm-backend",
         "claude", "--max-turns", "8"]
    )  # fmt: skip
    assert code == 0 and "LLM stats" in capsys.readouterr().out
    assert set(models) == {"claude-haiku-5-5"}


# ------------------------------------------------------- payment choice
def payment_game():
    """A turn-1 hand of Backups/Forwards where a play has several legal payments."""
    game = Game([make_deck("A"), make_deck("B")], seed=1)
    me = game.state.players[0]
    me.hand = [
        make_card("TARGET", cost=2, element="Fire"),
        make_card("CHEAP1", cost=1, element="Fire"),
        make_card("CHEAP2", cost=1, element="Fire"),
        make_card("STRONG", cost=6, element="Fire", power=9000),
    ]
    me.backups = [
        Permanent(make_card("BKA", card_type="Backup", element="Fire"), entered_turn=0),
        Permanent(make_card("BKB", card_type="Backup", element="Fire"), entered_turn=0),
    ]
    return game, PlayCard(0)


def test_payment_options_are_described_in_full_and_cheapest_first():
    game, action = payment_game()
    options = game.payment_options_for_action(action)
    assert len(options) > 1
    text, shown = describe_payment_options(game, action, options)

    assert len(shown) == len(options)  # nothing legal is dropped
    assert text.splitlines()[0].startswith("[0] dull Backup")  # no card lost first
    assert "discard" in text and "STRONG" in text and "dull Backup Card BKA" in text
    assert "spend Fire" in text
    prices = [(len(p.discards), len(p.spent_cp)) for p in shown]
    assert [p[0] for p in prices] == sorted(p[0] for p in prices)

    cut, kept = describe_payment_options(game, action, options, max_options=2)
    assert len(kept) == 2 and "more legal payments not shown" in cut
    assert all(p in options for p in kept)
    assert describe_payment(game, action, shown[0]) in text


def test_model_is_asked_how_to_pay_and_its_choice_is_applied():
    game, action = payment_game()
    options = game.payment_options_for_action(action)
    seen = []

    def pick_last(messages, schema):
        seen.append((messages, schema))
        return last_index(messages, schema)

    llm = LLMAgent(ScriptedChatModel(pick_last), seed=1)
    paid = llm.choose_payment(game, action)

    assert len(seen) == 1
    messages, schema = seen[0]
    prompt = messages[-1]["content"]
    assert reply_key(schema) == "payment"
    assert "You chose: Play TARGET" in prompt
    assert "Legal payments, cheapest first" in prompt and '{"payment": N}' in prompt
    assert "[0] " in prompt and f"[{len(options) - 1}] " in prompt
    assert '"payment"' in messages[0]["content"]  # system prompt explains it
    assert paid.payment in options and game.can_pay_action(paid, paid.payment)
    # The model picked the LAST (most expensive) option shown, not the first.
    text, shown = describe_payment_options(game, action, options)
    assert paid.payment == shown[-1] and paid.payment != shown[0]
    assert llm.stats["payment_decisions"] == 1 and llm.stats["payment_llm"] == 1

    first = LLMAgent(ScriptedChatModel(first_index), seed=1).choose_payment(
        game, action
    )
    assert first.payment == shown[0]
    game.apply(first)  # the engine accepts the chosen payment


def test_every_choice_of_payment_is_selectable_and_legal():
    game, action = payment_game()
    _, shown = describe_payment_options(
        game, action, game.payment_options_for_action(action)
    )
    for index, expected in enumerate(shown):
        reply = json.dumps({"payment": index})
        llm = LLMAgent(ScriptedChatModel([reply]), seed=1)
        assert llm.choose_payment(game, action).payment == expected


def test_single_legal_payment_is_applied_without_a_model_call():
    game = Game([make_deck("A"), make_deck("B")], seed=1)
    game.state.players[0].hand = [make_card("FREE", cost=0)]
    model = ScriptedChatModel()
    llm = LLMAgent(model, seed=1)
    paid = llm.choose_payment(game, PlayCard(0))
    assert not model.calls and llm.stats["payment_forced"] == 1
    assert game.can_pay_action(paid, paid.payment)


def test_unusable_payment_reply_raises_unless_fallback():
    game, action = payment_game()
    model = ScriptedChatModel(['{"action": 0}'])  # wrong key for a payment
    llm = LLMAgent(model, seed=1)
    with pytest.raises(LLMChoiceError, match="unusable reply"):
        llm.choose_payment(game, action)
    assert llm.stats["invalid"] == 2 and llm.stats["failed"] == 1
    assert '{"payment": N}' in model.calls[1][0][-1]["content"]  # corrective retry

    llm = LLMAgent(ScriptedChatModel(["junk"]), seed=1, fallback=True)
    paid = llm.choose_payment(game, action)
    assert game.can_pay_action(paid, paid.payment) and llm.stats["fallback"] == 1


def test_payment_agent_opts_out_of_model_payments():
    game, action = payment_game()
    model = ScriptedChatModel()
    llm = LLMAgent(model, seed=1, payment_agent=RandomAgent(4))
    paid = llm.choose_payment(game, action)
    assert not model.calls and game.can_pay_action(paid, paid.payment)
    off = LLMAgent(model, seed=1, llm_payments=False)
    assert game.can_pay_action(
        *(lambda p: (p, p.payment))(off.choose_payment(game, action))
    )
    assert not model.calls


def test_choose_asks_for_the_action_then_the_payment():
    game, _ = payment_game()
    actions = game.legal_actions()
    plays = [i for i, a in enumerate(actions) if isinstance(a, PlayCard)]
    keys = []

    def script(messages, schema):
        keys.append(reply_key(schema))
        if reply_key(schema) == "action":
            return json.dumps({"action": plays[0]})
        return first_index(messages, schema)

    llm = LLMAgent(ScriptedChatModel(script), seed=1)
    chosen = llm.choose(game, actions)
    assert keys == ["action", "payment"]
    assert isinstance(chosen, PlayCard) and chosen.payment is not None


def test_ability_payments_are_offered_to_the_model():
    from crystalvision.simulation.engine.cards import load_card_database

    black_mage = load_card_database().get("1-010C")  # Backup with an activated ability
    game = Game([make_deck("A"), make_deck("B")], seed=1)
    me = game.state.players[0]
    me.hand = [make_card("H1")]
    me.backups = [Permanent(black_mage, entered_turn=0)]
    me.forwards = [Permanent(make_card("F1", power=3000), entered_turn=0)]
    action = next(a for a in game.legal_actions() if isinstance(a, ActivateAbility))
    options = game.payment_options_for_action(action)
    assert options
    assert describe_payment(game, action, options[0])

    seen = []

    def spy(messages, schema):
        seen.append(messages[-1]["content"])
        return first_index(messages, schema)

    llm = LLMAgent(ScriptedChatModel(spy), seed=1)
    paid = llm.choose_payment(game, action)
    assert game.can_pay_action(paid, paid.payment)
    assert (len(options) > 1) == bool(seen)
    if seen:
        assert "You chose: Activate 1-010C" in seen[0]


def test_aec_base_mode_routes_payment_to_the_llm_seat():
    from crystalvision.simulation.learning.policies import RandomPolicy

    env = make_env(action_mode="base")
    kinds = []

    def script(messages, schema):
        kinds.append(reply_key(schema))
        text = messages[-1]["content"]
        plays = re.findall(r"^\[(\d+)\] Play ", text, re.M)
        if reply_key(schema) == "action" and plays:
            return json.dumps({"action": int(plays[0])})  # play cards when possible
        return last_index(messages, schema)

    llm = LLMAgent(ScriptedChatModel(script), seed=1)
    original = env.payment_agent
    play_aec(env, [llm, RandomPolicy(2)], max_steps=3000)
    assert env.game.over
    assert "payment" in kinds and llm.stats["payment_llm"] > 0
    assert env.payment_agent is original  # restored afterwards


# ------------------------------------------------ engine choices (targets, ...)
def choice_game():
    """Seat 0 (LLM) with a source card; seat 1 has three Forwards to target."""
    game = Game([make_deck("A"), make_deck("B")], seed=1)
    me, them = game.state.players
    me.hand = [make_card("H0", cost=3), make_card("H1", cost=5), make_card("H2")]
    me.forwards = [Permanent(make_card("SRC", power=3000), entered_turn=0)]
    them.hand = [make_card("SECRETHAND")]
    them.forwards = [
        Permanent(make_card(f"THEIR{i}", power=1000 * (i + 1)), entered_turn=0)
        for i in range(3)
    ]
    return game, me.forwards[0]


def attached(game, script, seat=0, **options):
    """An LLMAgent driving ``seat``'s engine choices; returns (agent, prompts)."""
    prompts = []

    def model(messages, schema):
        prompts.append((messages[-1]["content"], schema))
        return script(messages, schema) if callable(script) else script

    llm = LLMAgent(ScriptedChatModel(model), seed=1, **options)
    llm.attach(game, seat)
    return llm, prompts


def pick(index):
    return lambda _messages, _schema: json.dumps({"choice": index})


def refs_of(game, player=1):
    from crystalvision.simulation.engine.abilities import PermanentRef

    return tuple(PermanentRef(player, "forwards", i) for i in range(3))


def test_target_choice_is_presented_and_the_selection_applied():
    game, source = choice_game()
    refs = refs_of(game)
    llm, prompts = attached(game, pick(1))

    chosen = game.ability_resolver.target_selector(game, 0, source, refs)

    assert chosen == refs[1]
    text, schema = prompts[0]
    assert reply_key(schema) == "choice"
    assert "Choose a target" in text and "Effect asking: SRC" in text
    for i in range(3):
        assert f"[{i}] opponent's forward: THEIR{i}" in text or f"Card THEIR{i}" in text
    assert "SECRETHAND" not in text  # hidden information stays hidden
    assert llm.stats["choices_llm"] == 1


def test_target_choice_forced_declinable_and_other_seat():
    game, source = choice_game()
    refs = refs_of(game)
    llm, prompts = attached(game, pick(3))

    assert game.ability_resolver.target_selector(game, 0, source, refs[:1]) == refs[0]
    assert not prompts and llm.stats["choices_forced"] == 1

    game.ability_resolver.target_declinable = True
    assert game.ability_resolver.target_selector(game, 0, source, refs) is None
    assert "No target (stop choosing)" in prompts[0][0]
    game.ability_resolver.target_declinable = False

    # The other seat keeps the engine's default (first legal): no model call.
    assert game.ability_resolver.target_selector(game, 1, source, refs) == refs[0]
    assert len(prompts) == 1


def test_multi_target_choice_with_early_stop():
    game, source = choice_game()
    refs = refs_of(game)
    replies = iter([2, 2])  # first THEIR2, then "Done choosing" (index 2 of 2 left)
    llm, prompts = attached(game, lambda *_: json.dumps({"choice": next(replies)}))
    chosen = game.ability_resolver.multi_target_selector(game, 0, source, refs, 1, 3)
    assert chosen == (refs[2],)
    assert "Done choosing targets" in prompts[1][0]
    assert "Done choosing targets" not in prompts[0][0]  # min 1 not met yet
    assert llm.stats["choices_llm"] == 2

    # min == len(refs): every target is required, nothing to ask.
    llm, prompts = attached(game, pick(0))
    both = game.ability_resolver.multi_target_selector(game, 0, source, refs[:2], 2, 2)
    assert both == refs[:2] and not prompts


def test_search_choice_lists_cards_and_returns_the_offered_one():
    game, source = choice_game()
    cards = tuple(game.state.players[0].deck[:3])
    llm, prompts = attached(game, pick(2))

    got = game.search_choice_selector(game, 0, source.card, cards, "Forward", True)
    assert got is cards[2]
    text = prompts[0][0]
    assert "Choose a card (Forward)" in text
    assert all(f"[{i}] {cards[i].code}" in text for i in range(3))
    assert "None (do not choose" not in text  # required: no opt-out

    # Optional search offers an explicit "none" and honours it.
    llm, prompts = attached(game, pick(3))
    assert game.search_choice_selector(game, 0, source.card, cards, "x", False) is None
    assert "None (do not choose any card)" in prompts[0][0]

    # A required single candidate is forced; the opponent seat takes the default.
    assert (
        game.search_choice_selector(game, 0, source.card, cards[:1], "x", True)
        is cards[0]
    )
    assert (
        game.search_choice_selector(game, 1, source.card, cards, "x", True) is cards[0]
    )


def test_search_choice_collapses_identical_copies():
    game, source = choice_game()
    copy_a, copy_b = make_card("TWIN"), make_card("TWIN")
    other = make_card("OTHER")
    llm, prompts = attached(game, pick(0))
    got = game.search_choice_selector(
        game, 0, source.card, (copy_a, copy_b, other), "x", True
    )
    assert got is copy_a  # an offered object, the first copy
    options = prompts[0][0].split("Options:")[1]
    assert "[0] TWIN Card TWIN" in options and "x2 copies" in options
    assert "[1] OTHER" in options and "[2]" not in options.split("Choose one")[0]


def test_discard_choice_applies_the_chosen_hand_index():
    game, _ = choice_game()
    hand = tuple(game.state.players[0].hand)
    llm, prompts = attached(game, pick(2))
    assert game.discard_selector(game, 0, hand) == 2
    text = prompts[0][0]
    assert "Choose a card to discard" in text and "[2] " in text
    assert game.discard_selector(game, 1, tuple(game.state.players[1].hand)) is None


def test_optional_and_ex_burst_yes_no():
    game, source = choice_game()
    for index, expected in ((0, True), (1, False)):
        llm, prompts = attached(game, pick(index))
        assert game.optional_selector(game, 0, source) is expected
        assert "you may" in prompts[0][0] and "Effect asking: SRC" in prompts[0][0]
        assert game.ex_burst_selector(game, 0, source.card) is expected
        assert "EX Burst" in prompts[1][0]
    # The other seat keeps the engine default (use the effect / trigger it).
    assert game.optional_selector(game, 1, source) is True
    assert game.ex_burst_selector(game, 1, source.card) is True


def test_element_and_backup_overflow_choices():
    game, source = choice_game()
    llm, prompts = attached(game, pick(2))
    elements = ["Fire", "Ice", "Wind", "Earth"]
    assert game.element_selector(game, 0, source, elements) == "Wind"
    assert "[2] Wind" in prompts[0][0]

    backups = tuple(
        Permanent(make_card(f"BK{i}", card_type="Backup")) for i in range(3)
    )
    assert game.backup_overflow_selector(game, 0, backups) is backups[2]
    assert "put into the Break Zone" in prompts[1][0]


def test_damage_division_lists_legal_splits():
    game, source = choice_game()
    targets = tuple(game.state.players[1].forwards[:2])
    llm, prompts = attached(game, pick(2))
    amounts = game.damage_division_selector(game, 0, source.card, targets, 4000, 1000)
    assert amounts == [3000, 1000]
    text = prompts[0][0]
    assert "Divide 4000 damage" in text
    assert "[0] Card THEIR0 1000, Card THEIR1 3000" in text
    assert sum(amounts) == 4000
    # The opponent seat keeps the engine's round-robin split.
    assert game.damage_division_selector(game, 1, source.card, targets, 4000, 1000) == [
        2000,
        2000,
    ]


def test_choice_failures_are_strict_unless_fallback_opted_in():
    game, source = choice_game()
    refs = refs_of(game)
    llm, _ = attached(game, "not json")
    with pytest.raises(LLMChoiceError, match="unusable reply"):
        game.ability_resolver.target_selector(game, 0, source, refs)
    assert llm.stats["failed"] == 1

    game, source = choice_game()
    llm, _ = attached(game, "not json", fallback=True)
    assert game.ability_resolver.target_selector(game, 0, source, refs) == refs[0]
    assert (
        game.search_choice_selector(game, 0, source.card, (source.card,), "x", False)
        is source.card
    )
    assert llm.stats["fallback"] == 2


def test_choices_wrong_key_is_invalid():
    game, source = choice_game()
    llm, _ = attached(game, '{"action": 1}')
    with pytest.raises(LLMChoiceError):
        game.ability_resolver.target_selector(game, 0, source, refs_of(game))


def test_full_game_routes_engine_choices_to_both_llm_seats():
    kinds = []

    def script(messages, schema):
        text = messages[-1]["content"]
        kinds.append((reply_key(schema), text))
        if reply_key(schema) == "action":  # be active: anything but Pass/End turn
            lines = re.findall(r"^\[(\d+)\] (.*)$", text, re.M)
            busy = [
                int(n) for n, label in lines if not label.startswith(("Pass", "End"))
            ]
            return json.dumps({"action": busy[0] if busy else int(lines[-1][0])})
        return last_index(messages, schema)

    game = real_game(seed=3, max_turns=30)
    llms = [LLMAgent(ScriptedChatModel(script), seed=i) for i in (1, 2)]
    seated = SeatedAgents(llms)
    seated.attach(game)
    game.play_out(seated, max_steps=3000)

    assert game.over
    assert (
        sum(llm.stats["choices_llm"] + llm.stats["choices_forced"] for llm in llms) > 0
    )
    assert sum(llm.stats["failed"] for llm in llms) == 0
    choice_prompts = [text for key, text in kinds if key == "choice"]
    assert choice_prompts and all("Options:" in text for text in choice_prompts)


def test_play_aec_and_pygame_ui_attach_the_choice_hooks(monkeypatch):
    from crystalvision.simulation.learning.policies import RandomPolicy

    env = make_env(action_mode="base")
    llm = LLMAgent(ScriptedChatModel(last_index), seed=1)
    play_aec(env, [llm, RandomPolicy(2)], max_steps=3000)
    assert env.game.over
    assert type(env.game.search_choice_selector.__self__).__name__ == "_Choices"

    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pytest.importorskip("pygame")
    from crystalvision.simulation.engine.ui import PygameUI

    game = real_game(seed=3, max_turns=20)
    human = LLMAgent(ScriptedChatModel(last_index), seed=1)
    ui = PygameUI(game, choice_agent=human, ai_delay_ms=0, end_delay_ms=0)
    try:
        hooks = game.ability_resolver.target_selector.__self__
        assert type(hooks).__name__ == "_Choices"
        assert hooks.agents == [human, None]  # the human seat only
    finally:
        ui.renderer.pygame.quit()
