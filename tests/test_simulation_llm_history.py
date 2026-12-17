"""Chat mode of the LLM player: message history across decisions (offline)."""

import json

import pytest

from crystalvision.simulation.engine.agents import RandomAgent
from crystalvision.simulation.llm import LLMAgent, ScriptedChatModel, SeatedAgents
from crystalvision.simulation.llm.agent import OMITTED_STATE

from .test_simulation_llm_agent import first_index, payment_game, real_game


def agent(**options):
    model = ScriptedChatModel(first_index)
    return LLMAgent(model, seed=1, **options), model


def roles(call):
    return [message["role"] for message in call[0]]


def past_pairs(call):
    return (len(call[0]) - 2) // 2


def test_chat_mode_is_the_default_and_keeps_every_turn_of_the_game():
    llm, model = agent()
    assert llm.history_turns is None  # no cap by turns
    game = real_game()
    start = game.state.turn
    for turn in range(start, start + 6):  # six game turns, one decision each
        game.state.turn = turn
        llm.pick_index(game, game.legal_actions())
    assert [past_pairs(call) for call in model.calls] == [0, 1, 2, 3, 4, 5]
    assert llm.stats["history_decisions"] == 6


def test_zero_turns_turns_chat_mode_off():
    llm, model = agent(history_turns=0)
    game = real_game()
    for _ in range(3):
        llm.pick_index(game, game.legal_actions())
    assert all(roles(call) == ["system", "user"] for call in model.calls)
    assert "history_decisions" not in llm.stats


def test_default_safety_bounds_still_apply_to_uncapped_turns():
    llm, model = agent(history_max_decisions=4)
    game = real_game()
    for turn in range(game.state.turn, game.state.turn + 8):
        game.state.turn = turn
        llm.pick_index(game, game.legal_actions())
    assert [past_pairs(call) for call in model.calls] == [0, 1, 2, 3, 4, 4, 4, 4]


def test_chat_mode_replays_earlier_decisions_as_conversation():
    llm, model = agent(history_turns=2)
    game = real_game()
    for _ in range(4):
        llm.pick_index(game, game.legal_actions())

    # every decision so far was made in the current game turn: all are kept
    assert roles(model.calls[0]) == ["system", "user"]
    assert roles(model.calls[1]) == ["system", "user", "assistant", "user"]
    assert roles(model.calls[3]) == ["system"] + ["user", "assistant"] * 3 + ["user"]
    messages = model.calls[3][0]
    past_user, past_reply = messages[1]["content"], messages[2]["content"]
    assert "Legal actions:" in past_user and "Reply with only" in past_user
    assert past_reply == json.dumps({"action": 0})  # canonical accepted reply
    assert OMITTED_STATE in past_user and "YOU (" not in past_user
    assert "YOU (" in messages[-1]["content"]  # the current prompt has the state
    assert llm.stats["history_decisions"] == 4


def test_the_window_counts_game_turns_not_messages():
    llm, model = agent(history_turns=2)
    game = real_game()
    start = game.state.turn
    for turn, decisions in ((start, 3), (start + 1, 2), (start + 2, 2)):
        game.state.turn = turn
        for _ in range(decisions):
            llm.pick_index(game, game.legal_actions())
    sizes = [past_pairs(call) for call in model.calls]
    # turn 1 grows 0, 1, 2; turn 2 keeps all of turn 1 (3) + its own: 3, 4;
    # turn 3 drops turn 1 (window = this turn + the one before): 2 + 0, 2 + 1
    assert sizes == [0, 1, 2, 3, 4, 2, 3]


def test_a_one_turn_window_forgets_everything_at_a_new_turn():
    llm, model = agent(history_turns=1)
    game = real_game()
    for turn in (5, 5, 5, 6, 6):
        game.state.turn = turn
        llm.pick_index(game, game.legal_actions())
    assert [past_pairs(call) for call in model.calls] == [0, 1, 2, 0, 1]
    assert llm.stats["history_decisions"] == 2


def test_the_decision_bound_caps_a_long_turn():
    llm, model = agent(history_turns=5, history_max_decisions=3)
    game = real_game()
    for _ in range(8):
        llm.pick_index(game, game.legal_actions())
    assert [past_pairs(call) for call in model.calls] == [0, 1, 2, 3, 3, 3, 3, 3]
    assert llm.stats["history_decisions"] == 3


def test_history_state_keeps_the_full_state_in_past_turns():
    llm, model = agent(history_turns=1, history_state=True)
    game = real_game()
    llm.pick_index(game, game.legal_actions())
    llm.pick_index(game, game.legal_actions())
    past_user = model.calls[1][0][1]["content"]
    assert "YOU (" in past_user and OMITTED_STATE not in past_user


def test_history_is_bounded_by_characters_oldest_first():
    llm, model = agent(history_turns=10, history_max_chars=600)
    game = real_game()
    for _ in range(5):
        llm.pick_index(game, game.legal_actions())
    kept = (len(model.calls[-1][0]) - 2) // 2
    assert 0 <= kept < 4  # far fewer than the 4 earlier decisions fit
    past = model.calls[-1][0][1:-1]
    assert sum(len(m["content"]) for m in past) <= 600

    tiny, model = agent(history_turns=3, history_max_chars=10)
    for _ in range(3):
        tiny.pick_index(game, game.legal_actions())
    assert all(roles(call) == ["system", "user"] for call in model.calls)


def test_history_covers_payments_and_choices_and_is_kept_per_seat():
    llm, model = agent(history_turns=5)
    game, action = payment_game()
    llm.choose_payment(game, action)
    llm.ask_choice(game, 0, "Pick a target", ["Cloud", "Tifa"], "Fire")
    llm.ask_choice(game, 1, "Pick a target", ["Zack", "Aerith"], "Fire")  # other seat

    assert roles(model.calls[1]) == ["system", "user", "assistant", "user"]
    assert "You chose: " in model.calls[1][0][1]["content"]
    assert json.loads(model.calls[1][0][2]["content"]) == {"payment": 0}
    assert roles(model.calls[2]) == ["system", "user"]  # seat 1 has no history yet
    llm.ask_choice(game, 1, "Pick again", ["Zack", "Aerith"], "Fire")
    seat1 = model.calls[3][0]
    assert "Pick a target" in seat1[1]["content"] and "Cloud" not in json.dumps(seat1)


def test_rejected_replies_and_failed_decisions_are_not_remembered():
    from crystalvision.simulation.llm import LLMChoiceError

    llm = LLMAgent(
        ScriptedChatModel(["nonsense", '{"action": 1}', "bad", "worse"]),
        seed=1,
        history_turns=3,
    )
    game = real_game()
    llm.pick_index(game, game.legal_actions())
    (decision,) = llm._memory[0]
    assert json.loads(decision[2]) == {
        "action": 1
    }  # the accepted reply, not "nonsense"
    with pytest.raises(LLMChoiceError):
        llm.pick_index(game, game.legal_actions())
    assert len(llm._memory[0]) == 1


def test_a_new_game_and_reset_clear_the_history():
    llm, model = agent(history_turns=3)
    first = real_game(seed=3)
    llm.pick_index(first, first.legal_actions())
    llm.pick_index(first, first.legal_actions())
    assert roles(model.calls[1])[-2:] == ["assistant", "user"]

    second = real_game(seed=4)
    llm.pick_index(second, second.legal_actions())
    assert roles(model.calls[2]) == ["system", "user"]
    llm.pick_index(second, second.legal_actions())
    llm.reset_history()
    llm.pick_index(second, second.legal_actions())
    assert roles(model.calls[-1]) == ["system", "user"]


def test_invalid_history_options_are_rejected():
    with pytest.raises(ValueError, match="history_turns"):
        LLMAgent(ScriptedChatModel(first_index), history_turns=-1)
    with pytest.raises(ValueError, match="history_max_decisions"):
        LLMAgent(ScriptedChatModel(first_index), history_max_decisions=0)


def test_a_full_game_in_chat_mode_stays_within_the_turn_window():
    def play(turns):
        model = ScriptedChatModel(first_index)
        llm = LLMAgent(model, seed=1, history_turns=turns)
        game = real_game(seed=3, max_turns=25)
        game.play_out(SeatedAgents([llm, RandomAgent(2)]), max_steps=3000)
        assert game.over and llm.stats["llm"] > 0 and llm.stats["failed"] == 0
        for kept in llm._memory.values():  # nothing older than the window survives
            assert all(entry[0] > game.state.turn - turns for entry in kept)
        return sum(len(call[0]) for call in model.calls)

    one, three = play(1), play(3)
    assert one < three  # a wider turn window sends more history


def test_cli_history_defaults_and_flags(monkeypatch, capsys):
    from crystalvision import simulate
    from tests.test_simulation_llm_agent import fake_ollama

    args = simulate.build_parser().parse_args(["a", "b", "--llm", "1"])
    assert args.llm_history is None  # chat mode on, every turn kept
    assert args.llm_history_state is False
    assert args.llm_history_max_decisions == 200
    assert args.llm_history_max_chars is None  # sized to the backend
    assert simulate._history_max_chars(args) == min(100000, 2 * args.ollama_num_ctx)
    args = simulate.build_parser().parse_args(
        ["a", "b", "--llm", "1", "--llm-backend", "claude"]
    )
    assert simulate._history_max_chars(args) == 100000
    args = simulate.build_parser().parse_args(
        ["a", "b", "--llm", "1", "--llm-history-max-chars", "0"]
    )
    assert simulate._history_max_chars(args) is None

    sent = fake_ollama(monkeypatch)  # default: history on, uncapped turns
    argv = ["2016_FFVII", "2016_FFX", "--seed", "3", "--llm", "1", "--max-turns", "8"]
    assert simulate.main(argv) == 0
    capsys.readouterr()
    assert any(len(request["messages"]) > 2 for request in sent)

    sent.clear()  # --llm-history 0 opts out: every request is system + user
    assert simulate.main([*argv, "--llm-history", "0"]) == 0
    capsys.readouterr()
    assert sent and all(len(request["messages"]) == 2 for request in sent)

    sent.clear()  # a cap by decisions bounds the context
    assert simulate.main([*argv, "--llm-history-max-decisions", "3"]) == 0
    capsys.readouterr()
    assert max(len(request["messages"]) for request in sent) <= 2 + 2 * 3 + 2

    for extra in (
        ["--llm", "1", "--llm-history", "-1"],
        ["--llm", "1", "--llm-history-max-chars", "-5"],
        ["--llm-history", "2"],
        ["--llm-history-state"],
    ):
        with pytest.raises(SystemExit):
            simulate.main(["2016_FFVII", "2016_FFX", *extra])


def test_the_mulligan_is_turn_zero_of_the_history():
    from .test_simulation_llm_agent import mulligan_game

    llm, model = agent()
    game = mulligan_game()
    assert llm.choose_mulligan(game, 0) is False  # first_index: keep
    game.start()
    llm.pick_index(game, game.legal_actions())
    messages = model.calls[1][0]
    assert roles(model.calls[1]) == ["system", "user", "assistant", "user"]
    assert messages[1]["content"].startswith("Game start, before turn 1")
    assert json.loads(messages[2]["content"]) == {"mulligan": 0}
    assert "Card text:" in messages[1]["content"] or "[0] " in messages[1]["content"]

    # a one-turn window forgets turn 0 as soon as turn 1 begins (it is not turn 1)
    short, model = agent(history_turns=1)
    game = mulligan_game()
    short.choose_mulligan(game, 0)
    game.start()
    short.pick_index(game, game.legal_actions())
    assert roles(model.calls[1]) == ["system", "user"]


def test_past_decisions_keep_a_one_line_note_of_when_they_were_made():
    llm, model = agent()
    game = real_game()
    llm.pick_index(game, game.legal_actions())
    llm.pick_index(game, game.legal_actions())
    past_user = model.calls[1][0][1]["content"]
    note = past_user.splitlines()[0]
    assert note == (
        "(Turn 1; it was your turn. Decision: Main Phase 1 - your turn; "
        f"{OMITTED_STATE}.)"
    )
    assert "YOU (" not in past_user and "Legal actions:" in past_user
    assert len(past_user) < len(model.calls[1][0][-1]["content"])  # state only once


def test_chat_and_single_turn_modes_use_their_own_prompts():
    chat, chat_model = agent()
    single, single_model = agent(history_turns=0)
    game = real_game()
    for llm in (chat, single):
        llm.pick_index(game, game.legal_actions())
    chat_system = chat_model.calls[0][0][0]["content"]
    single_system = single_model.calls[0][0][0]["content"]
    assert "one continuous conversation" in chat_system
    assert "one continuous conversation" not in single_system
    assert chat.prompts.mode == "chat" and single.prompts.mode == "single"
    assert chat_model.calls[0][0][-1]["content"].endswith(
        'Reply with only {"action": N}, N from 0 to 6.'
    )
    assert single_model.calls[0][0][-1]["content"].endswith(
        'Choose one. Reply with only {"action": N}, N from 0 to 6.'
    )
