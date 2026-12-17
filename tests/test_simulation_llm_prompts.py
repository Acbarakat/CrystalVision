"""LLM player prompts: local Jinja templates and their rendering (offline)."""

import pytest

from crystalvision.simulation.llm import prompts
from crystalvision.simulation.llm.prompts import (
    PROMPT_DIR,
    PROMPT_NAMES,
    VARIABLES,
    PromptBook,
    PromptRef,
    check_template,
    local_template,
    render,
)

MODES = ("history", "single")
KINDS = ("system", "state", "action", "payment", "choice", "mulligan", "retry")
HISTORY_KINDS = (*KINDS, "news")  # only chat mode separates what is new


def test_every_prompt_has_a_template_file_in_its_mode_folder_and_no_stray_files():
    files = {f"{path.parent.name}/{path.stem}" for path in PROMPT_DIR.rglob("*.j2")}
    assert files == set(PROMPT_NAMES) == set(VARIABLES)
    assert set(PROMPT_NAMES) == {f"history/{kind}" for kind in HISTORY_KINDS} | {
        f"single/{kind}" for kind in KINDS
    }
    assert not list(PROMPT_DIR.glob("*.j2"))  # nothing outside a mode folder


@pytest.mark.parametrize("name", PROMPT_NAMES)
def test_template_uses_exactly_its_documented_variables(name):
    used = set(prompts.prompt_template(local_template(name)).input_variables)
    if name.endswith(
        "/retry"
    ):  # may use ``state`` (a Langfuse version), local does not
        assert used <= set(VARIABLES[name]) and "state" in VARIABLES[name]
    else:
        assert used == set(VARIABLES[name])
    assert check_template(name, local_template(name)) is None


def test_single_templates_render_the_exact_text_the_model_saw_before_modes():
    state, actions = "STATE", "[0] a\n[1] b"
    assert render(
        local_template("single/action"), state=state, actions=actions, last_index=1
    ) == (
        "STATE\n\nLegal actions:\n[0] a\n[1] b\n\n"
        'Choose one. Reply with only {"action": N}, N from 0 to 1.'
    )
    assert render(
        local_template("single/payment"),
        state=state,
        action="Play X",
        options=actions,
        last_index=1,
    ) == (
        "STATE\n\nYou chose: Play X\n"
        "Now choose how to pay. Legal payments, cheapest first:\n[0] a\n[1] b\n\n"
        'Choose one. Reply with only {"payment": N}, N from 0 to 1.'
    )
    choice = dict(state=state, header="Pick", options=actions, last_index=1)
    assert render(local_template("single/choice"), source="Card", **choice) == (
        "STATE\n\nPick\nEffect asking: Card\nOptions:\n[0] a\n[1] b\n\n"
        'Choose one. Reply with only {"choice": N}, N from 0 to 1.'
    )
    assert render(local_template("single/choice"), source="", **choice) == (
        "STATE\n\nPick\nOptions:\n[0] a\n[1] b\n\n"
        'Choose one. Reply with only {"choice": N}, N from 0 to 1.'
    )
    assert render(local_template("single/retry"), key="payment", last_index=3) == (
        "That was not a valid choice. Reply with only "
        '{"payment": N} where N is an integer from 0 to 3.'
    )


def test_mulligan_prompt_shows_the_opening_hand_and_two_options():
    facts = dict(
        going="first",
        hand="  Hand (5 cards, deck 45):\n    - 1-001H Cid",
        card_text="Card text:\n  1-001H Cid: text",
        options="[0] Keep this hand\n[1] Mulligan: redraw",
        last_index=1,
    )
    text = render(local_template("single/mulligan"), **facts)
    assert text == (
        "Opening hand (you go first):\n  Hand (5 cards, deck 45):\n"
        "    - 1-001H Cid\n\nCard text:\n  1-001H Cid: text\n\n"
        "Keep it or mulligan?\n[0] Keep this hand\n[1] Mulligan: redraw\n\n"
        'Choose one. Reply with only {"mulligan": N}, N from 0 to 1.'
    )
    assert "STATE" not in text  # turn 0 has no game state
    current = render(local_template("history/mulligan"), past=False, **facts)
    assert current.endswith('Reply with only {"mulligan": N}, N from 0 to 1.')
    remembered = render(local_template("history/mulligan"), past=True, **facts)
    assert remembered.startswith("[Earlier decision, before turn 1")
    assert "Reply with only" not in remembered  # the footer is not repeated


def test_history_templates_do_not_repeat_state_or_the_reply_format_when_past():
    base = dict(state="STATE", news="", turn=3, decision="Main Phase 1", last_index=1)
    action = dict(actions="[0] a\n[1] b", **base)
    current = render(local_template("history/action"), past=False, **action)
    assert current == (
        "STATE\n\nLegal actions:\n[0] a\n[1] b\n\n"
        'Choose one from this list. Reply with only {"action": N}, N from 0 to 1.'
    )
    remembered = render(
        local_template("history/action"), past=True, **{**action, "state": ""}
    )
    assert remembered == (
        "[Earlier decision, turn 3: Main Phase 1. These numbers have expired.]\n\n"
        "Legal actions:\n[0] a\n[1] b"
    )
    pay = dict(action="Play X", options="[0] a", **base)
    past_pay = render(
        local_template("history/payment"), past=True, **{**pay, "state": ""}
    )
    assert "You chose: Play X" in past_pay and "Reply with only" not in past_pay
    pick = dict(header="Pick", source="Card", options="[0] a", **base)
    past_pick = render(
        local_template("history/choice"), past=True, **{**pick, "state": ""}
    )
    assert "Effect asking: Card" in past_pick and "Reply with only" not in past_pick
    with_state = render(local_template("history/action"), past=True, **action)
    assert with_state.index("STATE") > with_state.index("Earlier decision")


def test_history_news_is_kept_in_the_remembered_message_and_state_is_not():
    news = "New events:\n  [turn 2] X\n\nCard text:\n  1-001H Cid: text"
    base = dict(
        state="", news=news, turn=3, decision="Main", actions="[0] a", last_index=0
    )
    remembered = render(local_template("history/action"), past=True, **base)
    assert remembered == (
        "[Earlier decision, turn 3: Main. These numbers have expired.]\n\n"
        f"{news}\n\nLegal actions:\n[0] a"
    )
    current = render(
        local_template("history/action"), past=False, **{**base, "state": "STATE"}
    )
    assert current.startswith(f"STATE\n\n{news}\n\nLegal actions:")


def test_news_template_lists_events_then_unseen_card_text():
    news = local_template("history/news")
    both = render(news, events="EVENTS", card_text="TEXT")
    assert both == "EVENTS\n\nTEXT"
    assert render(news, events="EVENTS", card_text="").strip() == "EVENTS"
    assert render(news, events="", card_text="TEXT").strip() == "TEXT"
    assert render(news, events="", card_text="").strip() == ""
    chain = PromptBook().news_chain()
    assert chain.invoke({"events": "E", "card_text": ""}) == "E"  # stripped
    assert PromptBook(mode="single").news_chain() is None


def test_history_state_is_the_snapshot_and_single_state_keeps_everything():
    snapshot = set(VARIABLES["history/state"])
    assert snapshot == set(prompts.STATE_VARIABLES) - {"events", "card_text"}
    assert set(VARIABLES["history/news"]) == {"events", "card_text"}
    assert set(VARIABLES["single/state"]) == set(prompts.STATE_VARIABLES)
    assert "events" not in local_template("history/state")
    assert "events" in local_template("single/state")


def test_history_retry_points_at_the_latest_options():
    text = render(local_template("history/retry"), key="action", last_index=4)
    assert "latest options" in text and '{"action": N}' in text and "0 to 4" in text


@pytest.mark.parametrize("mode", MODES)
def test_system_prompt_is_the_template_file_verbatim(mode):
    text = local_template(f"{mode}/system")
    assert render(text) == text  # no variables, nothing to substitute
    assert text.startswith("You are a strong Final Fantasy Trading Card Game")
    assert "Comprehensive Rules v3.3" in text
    for reply in ("action", "payment", "choice", "mulligan"):
        assert f'{{"{reply}": <index>}}' in text


def test_history_system_prompt_explains_the_conversation_single_does_not():
    history = local_template("history/system")
    single = local_template("single/system")
    assert "continuous conversation" in history and "expired" in history
    assert "conversation" not in single
    rules = "Rules (FFTCG Comprehensive Rules v3.3), 1v1:"
    assert history[history.index(rules) :] == single[single.index(rules) :]


def test_values_are_not_re_rendered_or_escaped():
    out = render("{{state}}", state="{{ evil }} <b>{% raw %}")
    assert out == "{{ evil }} <b>{% raw %}"


HISTORY_EXTRA = dict(past=False, news="", turn=1, decision="Main Phase 1")


def test_chat_prompts_require_their_variables_and_unsafe_templates_are_errors():
    book = PromptBook()
    with pytest.raises(KeyError):  # LangChain validates the inputs
        book.chat_prompt("action").invoke({"state": "S"})
    with pytest.raises(Exception):
        render("{{ ''.__class__.__mro__ }}")  # sandboxed


def test_check_template_reports_parse_errors_and_unknown_variables():
    assert "does not parse" in check_template("single/action", "{% if %}")
    assert "unknown variables ['nope']" in check_template(
        "single/action", "{{state}} {{nope}}"
    )
    assert check_template("single/action", "{{state}}") is None  # fewer is fine
    assert check_template("crystalvision/single/action", "{{state}}") is None
    # the history-only variables are not available to a single-turn prompt
    assert "unknown variables ['past']" in check_template(
        "single/action", "{{state}} {{past}}"
    )
    assert check_template("history/action", "{{state}} {{past}}") is None


def test_local_template_rejects_unknown_names_and_accepts_prefixed():
    for name in ("nope", "action", "crystalvision-retry", "other/action"):
        with pytest.raises(KeyError):
            local_template(name)
    assert local_template("crystalvision/single/retry") == local_template(
        "single/retry"
    )


def test_names_folders_tags_and_config_describe_each_prompt():
    assert prompts.prompt_name("history/action") == "crystalvision/history/action"
    assert prompts.prompt_name("crystalvision/history/action") == (
        "crystalvision/history/action"
    )
    assert prompts.short_name("crystalvision/single/system") == "single/system"
    assert prompts.split_name("crystalvision/single/system") == ("single", "system")
    assert prompts.prompt_tags("crystalvision/single/payment") == [
        "crystalvision",
        "fftcg",
        "llm-player",
        "mode:single",
        "kind:payment",
    ]
    assert prompts.prompt_tags("history/mulligan")[-2:] == [
        "mode:history",
        "kind:mulligan",
    ]
    assert prompts.prompt_config("single/choice") == {
        "mode": "single",
        "kind": "choice",
        "variables": ["state", "header", "source", "options", "last_index"],
    }
    assert prompts.prompt_config("crystalvision/history/mulligan")["variables"] == [
        "going",
        "hand",
        "card_text",
        "options",
        "last_index",
        "past",
    ]


def test_prompt_book_defaults_to_history_and_validates_the_mode():
    assert PromptBook().mode == "history"
    assert PromptBook().ref("action").name == "crystalvision/history/action"
    assert PromptBook(mode="single").ref("action").name == "crystalvision/single/action"
    with pytest.raises(ValueError, match="mode must be one of"):
        PromptBook(mode="chat")


@pytest.mark.parametrize("mode", MODES)
def test_prompt_book_renders_only_with_exactly_the_documented_variables(mode):
    book = PromptBook(mode=mode)
    assert book.system == local_template(f"{mode}/system")
    assert book.ref("action").source == "local"
    values = dict(state="S", actions="[0] x", last_index=0, **HISTORY_EXTRA)
    text = book.render("action", **book.pick("action", values))
    assert text.startswith("S\n\nLegal actions:")
    with pytest.raises(TypeError, match="takes"):
        book.render("action", state="S")
    with pytest.raises(TypeError, match="takes"):
        book.render("retry", key="action", last_index=1, extra=1)
    # pick keeps exactly the mode's own variables
    assert set(book.pick("action", values)) == set(book.variables("action"))
    assert ("past" in book.pick("action", values)) == (mode == "history")


def test_prompt_book_uses_the_tracer_version_when_it_is_usable():
    asked = []

    class Tracer:
        def get_prompt(self, name, fallback):
            asked.append(name)
            linked = object()
            return PromptRef(
                "T {{state}} {{actions}} {{last_index}}", linked, "x-" + name
            )

    book = PromptBook(Tracer(), system_prompt="SYS", mode="single")
    # only its own folder; the explicit system prompt is not fetched
    assert asked == [f"single/{kind}" for kind in KINDS if kind != "system"]
    assert not PromptBook(mode="single").refs.keys() & {"news"}
    assert book.system == "SYS" and book.ref("system").linked is None
    assert book.render("action", state="a", actions="b", last_index=2) == "T a b 2"
    assert book.ref("action").source == "langfuse"


@pytest.mark.parametrize("mode", MODES)
def test_chat_prompt_is_system_user_and_optional_history(mode):
    from langchain_core.messages import AIMessage, HumanMessage

    book = PromptBook(system_prompt="SYS {{not_a_variable}}", mode=mode)
    values = dict(state="S", actions="[0] a", last_index=0, **HISTORY_EXTRA)
    values = book.pick("action", values)
    first = book.chat_prompt("action").invoke(values).to_messages()
    assert [m.type for m in first] == ["system", "human"]
    assert first[0].content == "SYS {{not_a_variable}}"  # system text is literal
    assert first[1].content.startswith("S\n\nLegal actions:")

    again = book.chat_prompt("action").invoke(
        {**values, "history": [AIMessage(content="x"), HumanMessage(content="y")]}
    )
    assert [m.type for m in again.to_messages()] == ["system", "human", "ai", "human"]


def test_linked_langfuse_prompt_travels_in_the_template_metadata():
    class Tracer:
        def get_prompt(self, name, fallback):
            linked = object() if name.endswith("/action") else None
            return PromptRef(fallback, linked, "crystalvision/" + name)

    book = PromptBook(Tracer())
    assert (
        book.chat_prompt("action").metadata["langfuse_prompt"]
        is book.ref("action").linked
    )
    assert not book.chat_prompt("payment").metadata  # local template: no link


def test_state_is_its_own_prompt_rendered_from_documented_facts():
    from crystalvision.simulation.llm import state_variables
    from crystalvision.simulation.llm.observation import describe_state

    from .test_simulation_llm_agent import real_game

    game = real_game()
    facts = state_variables(game, 0)
    assert set(facts) == set(VARIABLES["single/state"]) == set(prompts.STATE_VARIABLES)
    assert facts["turn"] == 1 and facts["turn_owner"] == "your"
    assert facts["you_summary"].startswith("YOU (")
    assert facts["opponent_summary"].endswith(
        f"break zone {len(game.state.players[1].break_zone)}"
    )
    assert facts["stack"] == "" and facts["opponent_seen_hand"] == ""  # optional parts

    for mode in MODES:
        text = PromptBook(mode=mode).state_chain().invoke(facts)
        assert text == render(local_template(f"{mode}/state"), **facts)
        assert text.splitlines()[0] == "Turn 1; it is your turn."
    assert describe_state(game, 0) == text  # single: the whole view, news included
    history = PromptBook().state_chain().invoke(facts)
    assert "Recent events" not in history and "Recent events" in text


def test_state_text_is_passed_to_the_other_prompts_as_a_variable():
    for mode in MODES:
        for kind in ("action", "payment", "choice", "retry"):
            assert "state" in VARIABLES[f"{mode}/{kind}"]
        assert "state" not in VARIABLES[f"{mode}/system"]
        assert "state" not in VARIABLES[f"{mode}/mulligan"]  # turn 0: no state
    for kind in ("action", "payment", "choice"):
        assert "news" in VARIABLES[f"history/{kind}"]
        assert "news" not in VARIABLES[f"single/{kind}"]
    book = PromptBook()
    values = dict(state="THE STATE", actions="[0] x", last_index=0, **HISTORY_EXTRA)
    messages = book.chat_prompt("action").invoke(values).to_messages()
    assert "THE STATE" in messages[1].content
