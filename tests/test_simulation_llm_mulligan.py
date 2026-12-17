"""Turn 0: the mulligan decision of the engine, the LLM player and the CLI (offline)."""

import json

import pytest

from crystalvision.simulation.engine.agents import RandomAgent
from crystalvision.simulation.engine.rules import Game, IllegalAction
from crystalvision.simulation.llm import (
    FallbackAgent,
    LLMAgent,
    LLMChoiceError,
    ScriptedChatModel,
    SeatedAgents,
    play_aec,
    play_mulligans,
)
from crystalvision.simulation.llm.observation import mulligan_variables
from crystalvision.simulation.llm.tracing import LangfuseTracer

from .test_simulation_llm_agent import first_index, make_env, real_game
from .test_simulation_llm_tracing import (  # noqa: F401 - autouse fixtures
    FOLDER,
    REMOTE,
    FakeClient,
    clean_env,
    fake_propagation,
    fake_callbacks,
)
from .test_simulation_ui import make_deck


def unstarted(seed=1, first_player=0):
    return Game(
        [make_deck("A"), make_deck("B")],
        seed=seed,
        first_player=first_player,
        auto_start=False,
    )


def mulligan_reply(*answers):
    """A model that answers each mulligan in turn: 1 takes it, 0 keeps the hand."""
    queue = list(answers)
    return lambda messages, schema: json.dumps({"mulligan": queue.pop(0)})


def hand_codes(game, seat):
    return [card.code for card in game.state.players[seat].hand]


# ------------------------------------------------------------------ engine
def test_play_mulligans_offers_the_first_player_first_and_leaves_the_game_unstarted():
    for first in (0, 1):
        game = unstarted(first_player=first)
        seen = []

        def choose(g, seat):
            seen.append((seat, g.mulliganed))  # the earlier decision is visible
            return seat == first  # only the first player takes it

        before = hand_codes(game, first)
        taken = game.play_mulligans(choose)
        assert [seat for seat, _ in seen] == [first, 1 - first]
        assert seen[0][1] == (False, False) and seen[1][1][first] is True
        assert taken == game.mulliganed and taken[first] and not taken[1 - first]
        assert hand_codes(game, first) != before and not game._started
        assert len(game.state.players[first].hand) == game.rules.starting_hand
        game.start()  # the caller starts it afterwards
        assert game.legal_actions()


def test_play_mulligans_is_turn_zero_only_and_once_per_seat():
    game = unstarted()
    game.play_mulligans(lambda g, seat: True)
    assert game.mulliganed == (True, True)
    asked = []
    game.play_mulligans(lambda g, seat: asked.append(seat))  # nobody left to ask
    assert asked == []
    game.start()
    with pytest.raises(IllegalAction):
        game.play_mulligans(lambda g, seat: False)


# ----------------------------------------------------- the model decides
def test_the_model_chooses_the_mulligan_and_its_choice_is_applied():
    game = unstarted()
    model = ScriptedChatModel(mulligan_reply(1, 0))
    llm = LLMAgent(model, seed=1)
    before = [hand_codes(game, 0), hand_codes(game, 1)]
    taken = play_mulligans(game, [llm, llm])

    assert taken == (True, False) == game.mulliganed
    assert hand_codes(game, 0) != before[0] and hand_codes(game, 1) == before[1]
    assert llm.stats["mulligan_decisions"] == 2 and llm.stats["mulligan_llm"] == 2
    assert llm.stats["mulligans"] == 1
    # one model call each, no state prompt: a reply schema of two options
    assert len(model.calls) == 2
    assert model.calls[0][1]["properties"]["mulligan"]["maximum"] == 1


def test_the_mulligan_prompt_shows_the_hand_and_the_other_seats_decision():
    game = unstarted()
    model = ScriptedChatModel(mulligan_reply(1, 0))
    llm = LLMAgent(model, seed=1)
    first_hand = hand_codes(game, 0)
    play_mulligans(game, [llm, llm])

    system, user = model.calls[0][0]
    assert system["role"] == "system" and '{"mulligan": <index>}' in system["content"]
    text = user["content"]
    assert text.startswith(
        "Opening hand (turn 0, before the first turn). You go first."
    )
    assert all(code in text for code in first_hand)  # the hand, numbered
    assert "[0] Keep this hand" in text and "[1] Mulligan" in text
    assert "The opponent decides after you." in text
    assert 'Reply with only {"mulligan": N}, N from 0 to 1.' in text
    # turn 0 has no board: the state prompt is not part of it
    assert "YOU (" not in text and "OPPONENT" not in text and "Turn 1" not in text

    # the seat going second knows the first seat's (public) decision, not its hand
    second = model.calls[1][0][-1]["content"]
    assert "You go second." in second
    assert "The opponent took a mulligan and drew a new hand." in second
    assert all(code not in second for code in first_hand)
    assert not any(code in second for code in hand_codes(game, 0))


def test_second_seat_sees_that_the_first_kept():
    game = unstarted()
    facts = mulligan_variables(game, 1)
    assert facts["going"] == "second" and facts["opponent"] == "kept their opening hand"
    assert mulligan_variables(game, 0)["opponent"] == ""
    assert facts["last_index"] == 1 and "Mulligan: put all 5 cards" in facts["options"]
    game.mulligan(0)
    assert mulligan_variables(game, 1)["opponent"].startswith("took a mulligan")


def test_a_failed_mulligan_decision_is_never_defaulted():
    game = unstarted()
    llm = LLMAgent(ScriptedChatModel(["maybe", "perhaps"]), seed=1)
    with pytest.raises(LLMChoiceError, match="unusable reply"):
        llm.choose_mulligan(game, 0)
    assert llm.stats["failed"] == 1 and llm.stats["invalid"] == 2
    assert game.mulliganed == (False, False)

    # an out-of-range index is just as unusable as text
    llm = LLMAgent(ScriptedChatModel(['{"mulligan": 2}']), seed=1)
    with pytest.raises(LLMChoiceError):
        llm.choose_mulligan(game, 0)

    budget = LLMAgent(ScriptedChatModel(first_index), seed=1, max_calls=0)
    with pytest.raises(LLMChoiceError, match="budget"):
        budget.choose_mulligan(game, 0)
    assert not budget.model.calls  # type: ignore[attr-defined]


def test_a_backend_error_in_the_mulligan_raises_and_a_fallback_is_opt_in():
    def broken(messages, schema):
        raise RuntimeError("offline")

    game = unstarted()
    with pytest.raises(LLMChoiceError, match="backend error"):
        LLMAgent(ScriptedChatModel(broken), seed=1).choose_mulligan(game, 0)

    # the opt-in fallback decides with the engine's rule (no zero-cost card)
    llm = LLMAgent(ScriptedChatModel(broken), seed=1, fallback=True)
    expected = RandomAgent(1).choose_mulligan(game, 0)
    assert llm.choose_mulligan(game, 0) is expected
    assert llm.stats["fallback"] == 1 and llm.stats["mulligan_llm"] == 0


def test_a_corrective_retry_can_save_the_mulligan_decision():
    llm = LLMAgent(ScriptedChatModel(["hmm", '{"mulligan": 1}']), seed=1)
    game = unstarted()
    assert llm.choose_mulligan(game, 0) is True
    assert llm.stats["invalid"] == 1 and llm.stats["calls"] == 2
    retry = llm.model.calls[1][0][-1]["content"]  # type: ignore[attr-defined]
    assert retry == (
        'That was not a valid choice. Reply with only {"mulligan": N} '
        "where N is an integer from 0 to 1."
    )


def test_fallback_agent_asks_the_primary_then_the_fallback_for_the_mulligan():
    game = unstarted()
    good = FallbackAgent(LLMAgent(ScriptedChatModel(mulligan_reply(1)), seed=1))
    assert good.choose_mulligan(game, 0) is True and good.fallbacks == 0

    bad = FallbackAgent(LLMAgent(ScriptedChatModel(["x"]), seed=1))
    assert bad.choose_mulligan(game, 0) is RandomAgent().choose_mulligan(game, 0)
    assert bad.fallbacks == 1

    plain = FallbackAgent(RandomAgent(1))  # a primary without the decision
    assert plain.choose_mulligan(game, 0) is RandomAgent().choose_mulligan(game, 0)
    assert plain.fallbacks == 0


def test_seated_agents_route_each_mulligan_to_its_own_agent():
    game = unstarted()
    llm = LLMAgent(ScriptedChatModel(mulligan_reply(1)), seed=1)
    seated = SeatedAgents([RandomAgent(1), llm])
    keep_rule = RandomAgent(1).choose_mulligan(game, 0)
    taken = game.play_mulligans(lambda g, seat: seated.choose_mulligan(g, seat))
    assert taken == (keep_rule, True)


def test_a_seat_without_a_mulligan_decision_keeps_its_hand():
    game = unstarted()

    class NoMulligan:
        pass

    assert play_mulligans(game, [NoMulligan(), NoMulligan()]) == (False, False)


# -------------------------------------------------- history, modes and tracing
def test_the_mulligan_is_the_first_message_of_the_conversation():
    game = unstarted()
    model = ScriptedChatModel(first_index)
    llm = LLMAgent(model, seed=1)  # chat history is the default
    assert llm.choose_mulligan(game, 0) is False  # index 0: keep
    game.start()
    llm.pick_index(game, game.legal_actions())
    roles = [m["role"] for m in model.calls[1][0]]
    assert roles == ["system", "user", "assistant", "user"]
    past = model.calls[1][0]
    assert past[1]["content"].startswith("Opening hand (turn 0")
    assert json.loads(past[2]["content"]) == {"mulligan": 0}
    assert "YOU (" in past[3]["content"]  # the real state comes with the first turn
    assert llm.stats["history_decisions"] == 2


def test_a_one_turn_window_drops_the_mulligan_at_the_first_decision():
    game = unstarted()
    model = ScriptedChatModel(first_index)
    llm = LLMAgent(model, seed=1, history_turns=1)
    llm.choose_mulligan(game, 0)
    game.start()
    llm.pick_index(game, game.legal_actions())
    assert [m["role"] for m in model.calls[1][0]] == ["system", "user"]


def test_single_turn_mode_asks_the_mulligan_without_any_history():
    game = unstarted()
    model = ScriptedChatModel(first_index)
    llm = LLMAgent(model, seed=1, history_turns=0)
    llm.choose_mulligan(game, 0)
    llm.choose_mulligan(game, 1)
    assert all(
        [m["role"] for m in call[0]] == ["system", "user"] for call in model.calls
    )
    assert llm.prompts.mode == "single"
    assert "LAST user message" not in model.calls[0][0][0]["content"]


def test_the_mulligan_is_traced_as_its_own_decision():
    client = FakeClient()
    llm = LLMAgent(
        ScriptedChatModel(mulligan_reply(1)), seed=1, tracer=LangfuseTracer(client)
    )
    game = unstarted()
    assert llm.choose_mulligan(game, 0) is True

    (agent,) = client.kinds("agent")
    assert agent["name"] == "fftcg-mulligan"
    meta = agent["metadata"]
    assert (meta["kind"], meta["turn"], meta["phase"]) == (
        "mulligan",
        "0",
        "Opening hand",
    )
    assert (
        meta["prompt"] == FOLDER + "shared/mulligan"
        and meta["prompt_mode"] == "history"
    )
    assert (meta["seat"], meta["options"]) == ("0", "2")
    assert agent["output"] == {"mulligan": 1, "label": "Mulligan"}
    assert "state" not in agent["input"] and "hand" in agent["input"]
    assert "kind:mulligan" in client.propagated[0]["tags"]
    assert "mode:history" in client.propagated[0]["tags"]


def test_the_mulligan_prompt_can_come_from_langfuse():
    client = FakeClient(prompts=REMOTE)
    llm = LLMAgent(
        ScriptedChatModel(mulligan_reply(0)), seed=1, tracer=LangfuseTracer(client)
    )
    llm.choose_mulligan(unstarted(), 0)
    (generation,) = client.kinds("generation")
    assert generation["input"][-1]["content"].startswith(
        "REMOTE MULL first Your opening hand:"
    )
    assert generation["prompt"] is llm.prompts.ref("mulligan").linked


# ----------------------------------------------------------------- AEC env
def test_aec_env_offers_the_mulligan_when_reset_with_the_agents():
    from crystalvision.simulation.learning.policies import RandomPolicy

    env = make_env(action_mode="base")
    env.reset(seed=3)
    assert env.game.mulliganed == (False, False)  # the default reset does not offer it

    llm = LLMAgent(ScriptedChatModel(first_index), seed=1)
    taking = LLMAgent(ScriptedChatModel(mulligan_reply(1)), seed=2)
    env.reset(seed=3, options={"mulligan": [taking, RandomPolicy(2)]})
    assert env.game._started and env.game.mulliganed == (True, False)
    assert taking.stats["mulligan_llm"] == 1
    assert env.legal_actions  # the first turn is under way
    play_aec(env, [llm, RandomPolicy(2)], max_steps=3000)
    assert env.game.over


# --------------------------------------------------------------------- CLI
def run_cli(*flags, seed="3"):
    from crystalvision import simulate

    return simulate.main(
        ["2016_FFVII", "2016_FFX", "--seed", seed, "--max-turns", "6", *flags]
    )


def test_cli_asks_the_llm_player_for_its_mulligan(monkeypatch, capsys):
    from .test_simulation_llm_agent import fake_ollama

    sent = fake_ollama(monkeypatch)
    assert run_cli("--llm", "1", "--no-langfuse") == 0
    out = capsys.readouterr().out
    assert "Mulligan: 2016_FFVII keeps, 2016_FFX " in out
    first = sent[0]  # the very first request is the mulligan
    assert "Opening hand (turn 0" in first["messages"][-1]["content"]
    assert list(first["format"]["properties"]) == ["mulligan"]
    assert any("Legal actions" in r["messages"][-1]["content"] for r in sent[1:])


def test_cli_mulligan_is_off_without_an_llm_so_random_games_replay_unchanged(capsys):
    assert run_cli("--no-langfuse") in (0, 1)
    plain = capsys.readouterr().out
    assert "Mulligan:" not in plain
    assert run_cli("--mulligan") in (0, 1)
    assert "Mulligan: 2016_FFVII " in capsys.readouterr().out
    assert run_cli("--no-mulligan") in (0, 1)
    assert capsys.readouterr().out == plain


def test_cli_no_mulligan_skips_the_llm_decision(monkeypatch, capsys):
    from .test_simulation_llm_agent import fake_ollama

    sent = fake_ollama(monkeypatch)
    assert run_cli("--llm", "2", "--no-langfuse", "--no-mulligan") == 0
    assert "Mulligan:" not in capsys.readouterr().out
    assert all("mulligan" not in r["format"]["properties"] for r in sent)


def test_cli_a_failed_llm_mulligan_stops_the_game_unless_a_fallback_is_opted_in(
    monkeypatch, capsys
):
    from .test_simulation_llm_agent import fake_ollama

    fake_ollama(monkeypatch, reply=lambda messages, schema: "garbage")
    assert run_cli("--llm", "1", "--no-langfuse") == 2
    out = capsys.readouterr().out
    assert "LLM decision failed" in out and "--llm-fallback" in out
    assert "Mulligan:" not in out

    assert run_cli("--llm", "1", "--no-langfuse", "--llm-fallback") in (0, 1)
    assert "Mulligan: " in capsys.readouterr().out


def test_cli_mulligan_then_showdown_deals_damage_after_the_new_hand(
    monkeypatch, capsys
):
    from .test_simulation_llm_agent import fake_ollama

    fake_ollama(monkeypatch)
    assert run_cli("--llm", "1", "--no-langfuse", "--showdown") in (0, 1)
    assert "Mulligan: " in capsys.readouterr().out


def test_cli_rejects_a_terminal_human_mulligan():
    with pytest.raises(SystemExit):
        run_cli("--human", "--mulligan")


def test_full_game_with_mulligans_in_both_seats_plays_to_the_end():
    game = real_game(seed=3)  # auto-started: use an unstarted twin instead
    decks = [
        [*game.state.players[0].hand, *game.state.players[0].deck],
        [*game.state.players[1].hand, *game.state.players[1].deck],
    ]
    fresh = Game(decks, seed=3, auto_start=False)
    llm = LLMAgent(ScriptedChatModel(first_index), seed=1)
    play_mulligans(fresh, [llm, llm])
    fresh.start()
    llm.attach(fresh)
    fresh.play_out(SeatedAgents([llm, llm]), max_steps=2000)
    assert fresh.state.turn > 1 and llm.stats["failed"] == 0
