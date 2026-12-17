"""Chat mode of the LLM player: message history across decisions (offline)."""

import json

import pytest

from crystalvision.simulation.engine.agents import RandomAgent
from crystalvision.simulation.llm import LLMAgent, ScriptedChatModel, SeatedAgents
from .test_simulation_llm_agent import (
    first_index,
    payment_game,
    real_game,
)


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
    assert "Legal actions:" in past_user and "Reply with only" not in past_user
    assert past_reply == json.dumps({"action": 0})  # canonical accepted reply
    # an earlier message: a short header and the options, no state, no footer
    assert past_user.startswith("[Earlier decision, turn 1: ")
    assert "expired" in past_user and "YOU (" not in past_user
    assert "Turn 1; it is" not in past_user and "Decision:" not in past_user
    current = messages[-1]["content"]  # the current prompt has the state
    assert "YOU (" in current and "Reply with only" in current
    assert "Earlier decision" not in current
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
    assert "YOU (" in past_user and past_user.startswith("[Earlier decision")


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


def test_chat_mode_uses_the_history_prompts_and_single_turn_the_single_ones():
    llm, model = agent()
    single, single_model = agent(history_turns=0)
    assert (llm.prompt_mode, single.prompt_mode) == ("history", "single")
    game = real_game()
    for who in (llm, single):
        who.pick_index(game, game.legal_actions())
        who.pick_index(game, game.legal_actions())

    history_system = model.calls[1][0][0]["content"]
    single_system = single_model.calls[1][0][0]["content"]
    assert "continuous conversation" in history_system
    assert "continuous conversation" not in single_system
    # single-turn: every call is one self-contained request
    assert all(roles(call) == ["system", "user"] for call in single_model.calls)
    first, second = (call[0][-1]["content"] for call in single_model.calls)
    assert first == second and 'Reply with only {"action": N}' in first
    assert "Choose one." in first  # the single-turn wording
    assert "Choose one from this list." in model.calls[1][0][-1]["content"]


def test_history_messages_do_not_repeat_the_state_of_earlier_decisions():
    llm, model = agent()
    game = real_game()
    for _ in range(4):
        llm.pick_index(game, game.legal_actions())
    messages = model.calls[3][0]
    users = [m["content"] for m in messages if m["role"] == "user"]
    assert sum("YOU (" in text for text in users) == 1  # the last one only
    assert sum("Reply with only" in text for text in users) == 1
    # nothing happened between the decisions: no news is repeated either
    assert sum("Card text:" in text for text in users) <= 1
    assert sum("events:" in text for text in users) <= 1
    assert all("Decision:" not in text for text in users[:-1])


def play_one(llm, game):
    """One decision of the seat to act, paid for and applied (the log grows)."""
    seat = game.decision_player
    game.apply(llm.choose(game, game.legal_actions()), player_index=seat)
    return seat


def play_seat_zero(llm, game, decisions=6):
    """Up to ``decisions`` decisions while seat 0 is the one to act."""
    for _ in range(decisions):
        if game.over or game.decision_player != 0:
            break
        play_one(llm, game)


def card_codes(text):
    """Codes of the cards explained in the ``Card text:`` block of a message."""
    codes, inside = set(), False
    for line in text.splitlines():
        if line == "Card text:":
            inside = True
        elif inside and line.startswith("  "):
            codes.add(line.split()[0])
        else:
            inside = False
    return codes


def action_messages(model):
    """The newest user message of every action decision (not payments)."""
    return [
        call[0][-1]["content"]
        for call in model.calls
        if "Legal actions:" in call[0][-1]["content"]
    ]


def test_chat_mode_sends_only_new_events_and_unseen_card_text():
    llm, model = agent()
    game = real_game()
    play_seat_zero(llm, game)  # one seat's conversation: two decisions, two payments
    first, second = action_messages(model)[:2]

    assert "Recent events:" in first and "New events:" not in first  # nothing earlier
    assert "Recent events:" not in second
    entries = lambda text: {  # noqa: E731
        line.strip() for line in text.splitlines() if line.strip().startswith("[turn ")
    }
    assert entries(first) and entries(second) <= set(game.state.log)
    assert "New events:" in second  # what the first play did, and nothing else
    assert not entries(first) & entries(second)  # what was told once is not repeated
    # a card whose text was printed once is not explained again
    assert card_codes(first)  # the opening hand was explained
    assert not card_codes(first) & card_codes(second)
    # the explanation stays in the conversation as part of the first message
    kept_first = model.calls[-1][0][1]["content"]
    assert "Card text:" in kept_first and "Recent events:" in kept_first
    assert "YOU (" not in kept_first and "Decision:" not in kept_first


def test_card_text_is_repeated_once_its_message_leaves_the_window():
    llm, model = agent(history_max_decisions=1)
    game = real_game()
    play_seat_zero(llm, game)
    first, second = action_messages(model)[:2]
    assert card_codes(first)
    assert card_codes(first) & card_codes(second)  # the first message was dropped
    assert "New events:" in second  # events are cut at the last kept decision


def test_single_turn_mode_keeps_events_and_card_text_in_the_state():
    single, model = agent(history_turns=0)
    game = real_game()
    for _ in range(2):
        play_one(single, game)
    first, second = action_messages(model)[:2]
    assert "Card text:" in first and "Card text:" in second
    assert "Recent events:" in second and "New events:" not in second
    assert "Turn for Player 1" in second  # nothing is dropped as old news


def test_a_payment_reuses_the_game_state_of_the_action_before_it():
    llm, model = agent()
    game, action = payment_game()
    llm.pick_index(game, game.legal_actions())
    llm.choose_payment(game, action)
    messages = model.calls[1][0]
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    action_message, payment = messages[1]["content"], messages[3]["content"]
    assert "YOU (" in action_message and "Earlier decision" in action_message
    assert "Legal actions:" in action_message
    assert "YOU (" not in payment and "Decision:" not in payment  # not repeated
    assert payment.startswith("You chose: ") and "Reply with only" in payment
    # once it is no longer the newest message the action drops its state again
    llm.pick_index(game, game.legal_actions())
    older = model.calls[2][0][1]["content"]
    assert "YOU (" not in older and "Legal actions:" in older


def test_a_payment_after_new_events_brings_its_own_state():
    llm, model = agent()
    game, action = payment_game()
    llm.pick_index(game, game.legal_actions())
    game.state.record("something happened")
    llm.choose_payment(game, action)
    messages = model.calls[1][0]
    assert "YOU (" not in messages[1]["content"]
    payment = messages[3]["content"]
    assert "YOU (" in payment and "New events:" in payment
    assert "something happened" in payment


def test_payment_reuse_is_off_with_full_state_history():
    llm, model = agent(history_state=True)
    game, action = payment_game()
    llm.pick_index(game, game.legal_actions())
    llm.choose_payment(game, action)
    messages = model.calls[1][0]
    assert "YOU (" in messages[1]["content"]  # kept in full anyway
    assert "YOU (" not in messages[3]["content"]


def test_retry_in_chat_mode_points_at_the_latest_options_only():
    model = ScriptedChatModel(["nonsense", '{"action": 0}'])
    llm = LLMAgent(model, seed=1)
    game = real_game()
    llm.pick_index(game, game.legal_actions())
    retry = model.calls[1][0][-1]["content"]
    assert "latest options" in retry
    single_model = ScriptedChatModel(["nonsense", '{"action": 0}'])
    LLMAgent(single_model, seed=1, history_turns=0).pick_index(
        game, game.legal_actions()
    )
    assert "latest options" not in single_model.calls[1][0][-1]["content"]


def test_payment_and_choice_decisions_are_remembered_with_their_own_headers():
    llm, model = agent()
    game, action = payment_game()
    llm.choose_payment(game, action)
    llm.ask_choice(game, 0, "Pick one", ["a", "b"], "Card X")
    llm.ask_choice(game, 0, "Pick again", ["a", "b"], "")
    remembered = [m["content"] for m in model.calls[2][0] if m["role"] == "user"]
    payment, choice = remembered[0], remembered[1]
    assert payment.startswith("[Earlier decision") and "You chose: " in payment
    assert "Now choose how to pay" in payment and "Reply with only" not in payment
    assert choice.startswith("[Earlier decision") and "Pick one" in choice
    assert "Effect asking: Card X" in choice and "Reply with only" not in choice
