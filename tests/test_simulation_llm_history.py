"""Chat mode of the LLM player: message history across decisions (offline)."""

import json

import pytest

from crystalvision.simulation.engine.agents import RandomAgent
from crystalvision.simulation.llm import LLMAgent, ScriptedChatModel, SeatedAgents
from crystalvision.simulation.llm.agent import OMITTED_STATE, UNCHANGED_STATE
from .test_simulation_llm_agent import first_index, payment_game, real_game

NOTE = OMITTED_STATE.split("{turn}")[0]  # the fixed start of the one-line note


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
    assert "Legal actions:" in past_user and "Choose one." in past_user
    assert past_reply == json.dumps({"action": 0})  # canonical accepted reply
    assert NOTE in past_user and "YOU (" not in past_user
    assert "turn 1: Main Phase 1" in past_user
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
    assert "YOU (" in past_user and NOTE not in past_user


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
    assert "Now choose how to pay" in model.calls[1][0][1]["content"]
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
    assert json.loads(decision.reply) == {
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
            assert all(entry.turn > game.state.turn - turns for entry in kept)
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


# ------------------------------------------- history mode: no repeated state
def test_a_payment_refers_back_to_the_state_of_the_action_it_pays_for():
    from crystalvision.simulation.engine.actions import PlayCard

    llm, model = agent(history_turns=3)
    game, action = payment_game()
    assert isinstance(action, PlayCard)
    llm.pick_index(game, game.legal_actions())  # the action, with the full state
    llm.choose_payment(game, action)  # same state: pay for it

    messages = model.calls[1][0]
    assert roles(model.calls[1]) == ["system", "user", "assistant", "user"]
    assert "YOU (" in messages[1]["content"]  # the state stays in the message before
    payment = messages[-1]["content"]
    assert payment.startswith(UNCHANGED_STATE) and "YOU (" not in payment
    assert "Now choose how to pay" in payment and "[0] " in payment

    # a later decision in another state shows the state again; the old ones shrink
    game.state.turn += 1
    llm.pick_index(game, game.legal_actions())
    last = model.calls[2][0]
    assert all("YOU (" not in m["content"] for m in last[1:-1])
    assert NOTE in last[1]["content"] and NOTE in last[3]["content"]
    assert "YOU (" in last[-1]["content"]


def test_a_payment_in_a_changed_state_shows_the_state_again():
    llm, model = agent(history_turns=3)
    game, action = payment_game()
    llm.pick_index(game, game.legal_actions())
    game.state.players[0].hand.pop()  # something changed since the action
    llm.choose_payment(game, action)
    payment = model.calls[1][0][-1]["content"]
    assert UNCHANGED_STATE not in payment and "YOU (" in payment
    assert NOTE in model.calls[1][0][1]["content"]


def test_history_state_keeps_every_state_but_a_payment_still_refers_back():
    llm, model = agent(history_turns=3, history_state=True)
    game, action = payment_game()
    llm.pick_index(game, game.legal_actions())
    llm.choose_payment(game, action)
    messages = model.calls[1][0]
    assert "YOU (" in messages[1]["content"]
    assert messages[-1]["content"].startswith(UNCHANGED_STATE)


def test_an_action_is_never_answered_by_reference_to_an_earlier_state():
    llm, model = agent(history_turns=3)
    game = real_game()
    llm.pick_index(game, game.legal_actions())
    llm.pick_index(game, game.legal_actions())  # same state again
    last = model.calls[1][0][-1]["content"]
    assert UNCHANGED_STATE not in last and "YOU (" in last


def test_a_retry_after_a_reference_has_the_corrective_message_only():
    model = ScriptedChatModel(
        ['{"action": 0}', "nonsense", '{"payment": 0}']  # action, bad pay, pay
    )
    llm = LLMAgent(model, seed=1, history_turns=3)
    game, action = payment_game()
    llm.pick_index(game, game.legal_actions())
    llm.choose_payment(game, action)
    assert llm.stats["invalid"] == 1
    retry_call = model.calls[2][0]
    assert retry_call[-1]["content"].startswith("That was not a valid choice")
    assert retry_call[-3]["content"].startswith(UNCHANGED_STATE)  # prompt unchanged


def seen_events(call):
    """The lines under the events heading of the call's last user message."""
    text = call[0][-1]["content"]
    for heading in ("New events since your previous decision:", "Recent events:"):
        if heading in text:
            return (
                heading,
                text.split(heading + "\n", 1)[1].split("\n\n")[0].splitlines(),
            )
    return None, []


def test_chat_mode_lists_only_the_events_since_the_previous_decision():
    llm, model = agent(history_turns=3)
    game = real_game()
    game.state.log[:] = ["old one", "old two"]
    llm.pick_index(game, game.legal_actions())
    heading, lines = seen_events(model.calls[0])
    assert heading == "New events since your previous decision:"
    assert [line.strip() for line in lines] == ["old one", "old two"]

    game.state.turn += 1
    game.state.record("fresh one")
    llm.pick_index(game, game.legal_actions())
    assert [line.strip() for line in seen_events(model.calls[1])[1]] == [
        "[turn 2] fresh one"
    ]

    game.state.turn += 1  # nothing new: no events block at all
    llm.pick_index(game, game.legal_actions())
    assert seen_events(model.calls[2]) == (None, [])
    assert "events" not in model.calls[2][0][-1]["content"]


def test_events_are_per_seat_and_a_failed_decision_does_not_consume_them():
    from crystalvision.simulation.llm import LLMChoiceError

    model = ScriptedChatModel(["bad", "bad", '{"action": 0}'])
    llm = LLMAgent(model, seed=1, history_turns=3)
    game = real_game()
    game.state.log[:] = ["seen late"]
    with pytest.raises(LLMChoiceError):
        llm.pick_index(game, game.legal_actions())
    llm.pick_index(game, game.legal_actions())  # the events are still new
    assert [line.strip() for line in seen_events(model.calls[2])[1]] == ["seen late"]
    # the other seat has not been shown anything yet
    assert llm._log_seen == {0: 1}


def test_events_window_is_bounded_and_single_turn_mode_keeps_recent_events():
    llm, model = agent(history_turns=3, log_lines=2)
    game = real_game()
    game.state.log[:] = ["a"]
    llm.pick_index(game, game.legal_actions())
    game.state.turn += 1
    game.state.log.extend(f"e{n}" for n in range(30))
    llm.pick_index(game, game.legal_actions())
    lines = seen_events(model.calls[1])[1]
    assert [line.strip() for line in lines] == [f"e{n}" for n in range(22, 30)]  # 4 x 2

    single, model = agent(history_turns=0, log_lines=2)
    game.state.log[:] = ["x", "y", "z"]
    for _ in range(2):  # every single-turn prompt repeats the recent events
        single.pick_index(game, game.legal_actions())
    for call in model.calls:
        heading, lines = seen_events(call)
        assert heading == "Recent events:" and [x.strip() for x in lines] == ["y", "z"]


def test_a_new_game_starts_with_fresh_event_tracking():
    llm, model = agent(history_turns=3)
    first, second = real_game(seed=3), real_game(seed=4)
    first.state.log[:] = ["g1"]
    second.state.log[:] = ["g2"]
    llm.pick_index(first, first.legal_actions())
    llm.pick_index(second, second.legal_actions())
    assert [line.strip() for line in seen_events(model.calls[1])[1]] == ["g2"]
