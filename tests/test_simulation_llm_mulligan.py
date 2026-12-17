"""Turn 0 of the LLM player: the opening-hand mulligan decision (offline)."""

import json
import logging

import pytest

from crystalvision.simulation.decks import load_deck
from crystalvision.simulation.engine.agents import RandomAgent
from crystalvision.simulation.engine.cards import deck_cards
from crystalvision.simulation.engine.rules import Game, GameRules, IllegalAction
from crystalvision.simulation.llm import (
    LLMAgent,
    LLMChoiceError,
    ScriptedChatModel,
    SeatedAgents,
)
from crystalvision.simulation.llm.observation import mulligan_variables

from .test_simulation_llm_agent import fake_ollama, first_index, reply_key
from .test_simulation_llm_tracing import (  # noqa: F401 - the autouse fakes
    FakeClient,
    clean_env,
    fake_callbacks,
    fake_propagation,
    traced,
)


def unstarted(seed=3, first_player=0):
    decks = [
        deck_cards(load_deck("2016_FFVII")["code"].tolist()),
        deck_cards(load_deck("2016_FFX")["code"].tolist()),
    ]
    return Game(
        decks,
        seed=seed,
        rules=GameRules(max_turns=40),
        first_player=first_player,
        auto_start=False,
    )


def answer(value):
    """A model that always answers the mulligan with ``value`` (0 keep, 1 redraw)."""
    return lambda _messages, schema: json.dumps({reply_key(schema): value})


def codes(game, seat):
    return [card.code for card in game.state.players[seat].hand]


# ------------------------------------------------------------- the decision
def test_the_model_chooses_keep_or_mulligan_with_the_opening_hand_in_view():
    game = unstarted()
    hand = codes(game, 0)
    model = ScriptedChatModel(answer(0))
    llm = LLMAgent(model, seed=1)
    assert llm.choose_mulligan(game, 0) is False
    ((messages, schema),) = model.calls
    assert schema["properties"] == {
        "mulligan": {"type": "integer", "minimum": 0, "maximum": 1}
    }
    assert [m["role"] for m in messages] == ["system", "user"]
    prompt = messages[-1]["content"]
    assert prompt.startswith("Opening hand (you go first):")
    assert all(code in prompt for code in hand)
    assert "[0] Keep this hand" in prompt and "[1] Mulligan" in prompt
    assert 'Reply with only {"mulligan": N}, N from 0 to 1.' in prompt
    assert llm.stats["mulligan_decisions"] == 1 and llm.stats["mulligan_llm"] == 1

    assert LLMAgent(ScriptedChatModel(answer(1)), seed=1).choose_mulligan(game, 0)


def test_only_the_seats_own_hand_is_shown_and_the_second_seat_is_told():
    game = unstarted()
    facts = mulligan_variables(game, 1)
    assert facts["going"] == "second"
    assert mulligan_variables(game, 0)["going"] == "first"
    text = facts["hand"] + facts["card_text"]
    assert all(code in facts["hand"] for code in codes(game, 1))
    assert not any(
        card.code in text and card.code not in codes(game, 1)
        for card in game.state.players[0].hand
    )
    assert facts["last_index"] == 1 and "5 new cards" in facts["options"]
    assert mulligan_variables(game, 1, card_text_chars=0)["card_text"] == ""


def test_the_mulligan_prompt_mentions_the_rule_in_the_system_prompt():
    model = ScriptedChatModel(answer(0))
    LLMAgent(model, seed=1).choose_mulligan(unstarted(), 0)
    system = model.calls[0][0][0]["content"]
    assert '{"mulligan": <index>}' in system and "Opening hand" in system


def test_a_bad_reply_is_retried_then_raises_without_a_random_default():
    game = unstarted()
    model = ScriptedChatModel(["maybe", '{"mulligan": 1}'])
    llm = LLMAgent(model, seed=1)
    assert llm.choose_mulligan(game, 0) is True  # the corrective retry worked
    assert "latest options" in model.calls[1][0][-1]["content"]

    for replies in (["nonsense"], ['{"mulligan": 2}'], ['{"action": 0}']):
        model = ScriptedChatModel(replies)
        llm = LLMAgent(model, seed=1)
        with pytest.raises(LLMChoiceError, match="unusable reply"):
            llm.choose_mulligan(game, 0)
        assert llm.stats["failed"] == 1 and len(model.calls) == 2


def test_backend_errors_and_budgets_raise_for_the_mulligan_too(caplog):
    game = unstarted()
    boom = ScriptedChatModel([RuntimeError("down")])
    with caplog.at_level(logging.WARNING), pytest.raises(LLMChoiceError, match="down"):
        LLMAgent(boom, seed=1).choose_mulligan(game, 0)
    assert "LLM decision failed" in caplog.text
    spent = ScriptedChatModel(answer(0))
    with pytest.raises(LLMChoiceError, match="budget"):
        LLMAgent(spent, seed=1, max_calls=0).choose_mulligan(game, 0)
    assert not spent.calls


def test_only_an_opt_in_fallback_decides_for_a_failed_mulligan():
    game = unstarted()
    llm = LLMAgent(ScriptedChatModel(["nonsense"]), seed=1, fallback=True)
    assert llm.choose_mulligan(game, 0) == RandomAgent(1).choose_mulligan(game, 0)
    assert llm.stats["fallback"] == 1 and llm.stats["failed"] == 0

    class Always:
        def choose_mulligan(self, game, player_index):
            return True

    other = LLMAgent(ScriptedChatModel(["nonsense"]), seed=1, fallback=Always())
    assert other.choose_mulligan(game, 0) is True


def test_a_view_failure_raises_instead_of_guessing(monkeypatch):
    import crystalvision.simulation.llm.agent as agent_module

    def broken(*_args, **_kwargs):
        raise RuntimeError("view bug")

    monkeypatch.setattr(agent_module, "mulligan_variables", broken)
    with pytest.raises(LLMChoiceError, match="observation failed"):
        LLMAgent(ScriptedChatModel(answer(0)), seed=1).choose_mulligan(unstarted(), 0)


def test_payment_agent_or_opt_out_keeps_the_seeded_random_rule():
    game = unstarted()
    model = ScriptedChatModel(answer(1))
    for llm in (
        LLMAgent(model, seed=1, llm_mulligan=False),
        LLMAgent(model, seed=1, payment_agent=RandomAgent(1), llm_mulligan=False),
    ):
        assert llm.choose_mulligan(game, 0) == RandomAgent(1).choose_mulligan(game, 0)
    assert not model.calls
    # an explicit payment agent only takes over payments, not the mulligan
    assert LLMAgent(model, payment_agent=RandomAgent(1)).llm_mulligan is True


# ------------------------------------------------------------ engine / flows
def test_offer_mulligans_asks_the_first_player_first_and_replaces_the_hand():
    game = unstarted(first_player=1)
    before = [codes(game, 0), codes(game, 1)]
    asked = []

    class Agent:
        def choose_mulligan(self, game, player_index):
            asked.append(player_index)
            return player_index == 0

    assert game.offer_mulligans(Agent()) == [True, False]
    assert asked == [1, 0]  # the first-turn player decides first
    assert codes(game, 0) != before[0] and codes(game, 1) == before[1]
    assert not game.started
    game.start()
    assert game.started and game.state.turn == 1
    with pytest.raises(IllegalAction, match="before the first turn"):
        game.offer_mulligans(Agent())


def test_an_agent_without_a_mulligan_hook_keeps_every_hand():
    game = unstarted()
    before = codes(game, 0), codes(game, 1)
    assert game.offer_mulligans(object()) == [False, False]
    assert (codes(game, 0), codes(game, 1)) == before


def test_seated_agents_route_each_seat_and_tolerate_a_missing_hook():
    game = unstarted()
    llm_model = ScriptedChatModel(answer(1))
    seats = SeatedAgents([object(), LLMAgent(llm_model, seed=1)])
    first, second = codes(game, 0), codes(game, 1)
    assert game.offer_mulligans(seats) == [False, True]
    assert codes(game, 0) == first and codes(game, 1) != second
    assert len(llm_model.calls) == 1
    assert "you go second" in llm_model.calls[0][0][-1]["content"]


def test_an_llm_seat_mulligans_and_the_game_plays_on():
    game = unstarted()
    llm = LLMAgent(ScriptedChatModel(first_index), seed=1)
    game.offer_mulligans(SeatedAgents([llm, RandomAgent(2)]))
    game.start()
    assert llm.stats["mulligan_llm"] == 1 and game.state.turn == 1
    assert game.state.players[0].hand  # the (kept) opening hand plus the draw


def test_the_aec_env_offers_the_mulligan_when_given_an_agent():
    from crystalvision.simulation.envs.pettingzoo import FFTCGAECEnv

    decks = [
        deck_cards(load_deck("2016_FFVII")["code"].tolist()),
        deck_cards(load_deck("2016_FFX")["code"].tolist()),
    ]
    model = ScriptedChatModel(answer(1))
    llm = LLMAgent(model, seed=1)
    env = FFTCGAECEnv(decks, seed=3, mulligan_agent=SeatedAgents([llm, object()]))
    env.reset()
    assert env.game.started and env.game._mulligans == [True, False]
    assert len(model.calls) == 1

    plain = FFTCGAECEnv(decks, seed=3)  # default: no mulligans, as before
    plain.reset()
    assert plain.game.started and plain.game._mulligans == [False, False]


# ------------------------------------------------- history / single-turn modes
def test_the_mulligan_is_turn_zero_of_the_conversation_history():
    game = unstarted()
    model = ScriptedChatModel(first_index)
    llm = LLMAgent(model, seed=1)
    llm.choose_mulligan(game, 0)
    game.start()
    llm.pick_index(game, game.legal_actions())
    messages = model.calls[1][0]
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    past = messages[1]["content"]
    assert past.startswith("[Earlier decision, before turn 1: the opening hand.")
    assert "Hand (5 cards" in past  # the opening hand stays as an anchor
    assert "Reply with only" not in past
    assert messages[2]["content"] == json.dumps({"mulligan": 0})
    assert "Legal actions:" in messages[-1]["content"]


def test_a_one_turn_window_drops_the_mulligan_once_turn_one_is_over():
    game = unstarted()
    llm = LLMAgent(ScriptedChatModel(first_index), seed=1, history_turns=1)
    llm.choose_mulligan(game, 0)
    game.start()  # turn 1
    model = llm.model
    llm.pick_index(game, game.legal_actions())
    assert len(model.calls[1][0]) == 2  # window of 1: the turn-0 hand is gone
    keep = LLMAgent(ScriptedChatModel(first_index), seed=1, history_turns=2)
    game2 = unstarted()
    keep.choose_mulligan(game2, 0)
    game2.start()
    keep.pick_index(game2, game2.legal_actions())
    assert len(keep.model.calls[1][0]) == 4  # window of 2 still holds turn 0


def test_single_turn_mode_uses_its_own_mulligan_prompt_without_history():
    game = unstarted()
    model = ScriptedChatModel(first_index)
    llm = LLMAgent(model, seed=1, history_turns=0)
    llm.choose_mulligan(game, 0)
    game.start()
    llm.pick_index(game, game.legal_actions())
    assert [m["role"] for m in model.calls[1][0]] == ["system", "user"]
    prompt = model.calls[0][0][-1]["content"]
    assert "Choose one. Reply with only" in prompt  # the single-turn wording
    assert "continuous conversation" not in model.calls[0][0][0]["content"]


# ------------------------------------------------------------------- tracing
def test_the_mulligan_is_traced_as_a_turn_zero_decision():
    client = FakeClient()
    llm, _ = traced(client)
    game = unstarted()
    llm.choose_mulligan(game, 0)
    (trace,) = client.kinds("agent")
    assert trace["name"] == "fftcg-mulligan"
    metadata = trace["metadata"]
    assert (
        metadata["kind"] == "mulligan" and metadata["turn"] == "0"
    )  # Langfuse metadata is text
    assert metadata["seat"] == "0" and metadata["going"] == "first"
    assert metadata["prompt"] == "crystalvision/history/mulligan"
    assert metadata["prompt_mode"] == "history"
    assert "state" not in trace["input"] and "hand" in trace["input"]
    assert trace["output"] == {"mulligan": 0, "label": "keep"}
    assert "kind:mulligan" in client.propagated[-1]["tags"]
    (generation,) = client.kinds("generation")
    assert generation["input"][-1]["content"].startswith("Opening hand")


def test_langfuse_mulligan_prompt_is_used_and_linked():
    client = FakeClient(
        prompts={
            "crystalvision/history/mulligan": "REMOTE MULL {{going}}:\n{{options}}"
        }
    )
    llm, _ = traced(client)
    llm.choose_mulligan(unstarted(), 0)
    (generation,) = client.kinds("generation")
    assert generation["input"][-1]["content"].startswith("REMOTE MULL first:")
    assert generation["prompt"] is llm.prompts.ref("mulligan").linked


# ------------------------------------------------------------------------ CLI
def test_simulate_cli_asks_the_llm_for_its_mulligan_before_turn_one(
    monkeypatch, capsys
):
    from crystalvision import simulate

    sent = fake_ollama(monkeypatch)
    code = simulate.main(
        ["2016_FFVII", "2016_FFX", "--seed", "3", "--llm", "1", "--max-turns", "3"]
    )
    out = capsys.readouterr().out
    assert code == 0 and "LLM stats" in out and "'mulligan_llm': 1" in out
    first = sent[0]["messages"][-1]["content"]
    assert first.startswith("Opening hand (you go first)")  # the first model call


def test_simulate_cli_stops_on_a_failed_mulligan_instead_of_guessing(
    monkeypatch, capsys
):
    from crystalvision import simulate

    fake_ollama(monkeypatch, reply=lambda _messages, _schema: "no idea")
    code = simulate.main(
        ["2016_FFVII", "2016_FFX", "--seed", "3", "--llm", "1", "--max-turns", "3"]
    )
    out = capsys.readouterr().out
    assert code == 2
    assert "LLM decision failed" in out and "(turn 0;" in out


def test_simulate_cli_gives_a_random_seat_its_mulligan_rule_too(monkeypatch, capsys):
    from crystalvision import simulate

    seen = []
    original = RandomAgent.choose_mulligan

    def spy(self, game, player_index):
        seen.append((game.started, player_index))
        return original(self, game, player_index)

    monkeypatch.setattr(RandomAgent, "choose_mulligan", spy)
    assert (
        simulate.main(["2016_FFVII", "2016_FFX", "--seed", "3", "--max-turns", "2"])
        == 0
    )
    assert sorted(seen) == [(False, 0), (False, 1)]  # both seats, before the start
    capsys.readouterr()


def test_showdown_damage_is_dealt_after_the_mulligans_and_before_turn_one():
    from crystalvision.simulate import _start_game

    game = unstarted()
    order = []

    class Agent:
        def choose_mulligan(self, game, player_index):
            order.append((player_index, game.started, game.state.players[0].damage))
            return True

    _start_game(game, [Agent(), Agent()], showdown=True)
    assert order == [(0, False, 0), (1, False, 0)]  # no damage yet while deciding
    assert [player.damage for player in game.state.players] == [6, 6]
    assert game.started and game._mulligans == [True, True]
