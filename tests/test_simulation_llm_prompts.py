"""LLM player prompts: local Jinja templates and their rendering (offline)."""

import pytest

from crystalvision.simulation.llm import prompts
from crystalvision.simulation.llm.prompts import (
    MODES,
    PROMPT_DIR,
    PROMPT_KEYS,
    PROMPT_NAMES,
    VARIABLES,
    PromptBook,
    PromptRef,
    check_template,
    local_template,
    render,
)


def test_every_prompt_has_a_template_file_in_its_folder_and_no_stray_files():
    files = {
        path.relative_to(PROMPT_DIR).with_suffix("").as_posix()
        for path in PROMPT_DIR.rglob("*.j2")
    }
    assert files == set(PROMPT_KEYS)
    assert {key.split("/")[0] for key in PROMPT_KEYS} == {*MODES, "shared"}
    assert (
        {key.split("/")[1] for key in PROMPT_KEYS}
        == set(PROMPT_NAMES)
        == set(VARIABLES)
    )
    for mode in MODES:  # each mode folder is a complete set of its own prompts
        names = {key.split("/")[1] for key in PROMPT_KEYS if key.startswith(mode)}
        assert names == {"system", "action", "payment", "choice", "mulligan"}
    shared = {key.split("/")[1] for key in PROMPT_KEYS if key.startswith("shared")}
    assert shared == {"state", "retry"}


@pytest.mark.parametrize("key", PROMPT_KEYS)
def test_template_uses_exactly_its_documented_variables(key):
    name = key.split("/")[1]
    used = set(prompts.prompt_template(local_template(key)).input_variables)
    if (
        name == "retry"
    ):  # may use ``state`` (a Langfuse version), the local one does not
        assert used <= set(VARIABLES[name]) and "state" in VARIABLES[name]
    else:
        assert used == set(VARIABLES[name])
    assert check_template(key, local_template(key)) is None


def test_chat_templates_render_terse_messages_for_the_history():
    state, actions = "STATE", "[0] a\n[1] b"
    assert (
        render(
            local_template("chat/action"), state=state, actions=actions, last_index=1
        )
        == 'STATE\n\nLegal actions:\n[0] a\n[1] b\n\nReply with only {"action": N}, N from 0 to 1.'
    )
    assert render(
        local_template("chat/payment"),
        state=state,
        action="Play X",
        options=actions,
        last_index=1,
    ) == (
        "STATE\n\nYou chose: Play X\nLegal payments, cheapest first:\n[0] a\n[1] b\n\n"
        'Reply with only {"payment": N}, N from 0 to 1.'
    )
    choice = dict(state=state, header="Pick", options=actions, last_index=1)
    assert render(local_template("chat/choice"), source="Card", **choice) == (
        "STATE\n\nPick\nEffect asking: Card\nOptions:\n[0] a\n[1] b\n\n"
        'Reply with only {"choice": N}, N from 0 to 1.'
    )
    assert render(local_template("chat/choice"), source="", **choice) == (
        "STATE\n\nPick\nOptions:\n[0] a\n[1] b\n\n"
        'Reply with only {"choice": N}, N from 0 to 1.'
    )


def test_single_turn_templates_are_the_self_contained_instructions():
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


def test_retry_is_shared_and_never_repeats_the_state():
    assert render(local_template("retry"), key="payment", last_index=3) == (
        "That was not a valid choice. Reply with only "
        '{"payment": N} where N is an integer from 0 to 3.'
    )
    assert local_template("retry") == local_template("shared/retry")
    assert local_template("state", "single") == local_template("state", "chat")


def test_mulligan_templates_list_the_hand_and_ask_keep_or_mulligan():
    facts = dict(
        turn_order="you go first",
        hand="  [0] A\n  [1] B",
        card_text="Card text:\n  A: x",
        opponent_decision="",
        hand_size=5,
        deck_size=45,
        last_index=1,
    )
    chat = render(local_template("chat/mulligan"), **facts)
    single = render(local_template("single/mulligan"), **facts)
    for text in (chat, single):
        assert "[0] A" in text and "Card text:" in text
        assert "[0] Keep this hand\n[1] Mulligan" in text
        assert text.endswith('Reply with only {"mulligan": N}, N from 0 to 1.')
        assert "all 5 cards" in text and "45" in text  # hand and deck size
    assert chat.startswith("Game start, before turn 1: opening hand (you go first):")
    assert "Choose one." in single and "Choose one." not in chat
    second = render(
        local_template("chat/mulligan"),
        **{**facts, "opponent_decision": "The opponent took a mulligan."},
    )
    assert "\n\nThe opponent took a mulligan.\n\n" in second


@pytest.mark.parametrize("mode", MODES)
def test_system_prompt_is_the_template_file_verbatim(mode):
    text = local_template("system", mode)
    assert render(text) == text  # no variables, nothing to substitute
    assert text.startswith("You are a strong Final Fantasy Trading Card Game")
    assert "Comprehensive Rules v3.3" in text
    assert '{"action": <index>}' in text and '{"payment": <index>}' in text
    assert '{"mulligan": <index>}' in text  # turn 0: keep (0) or mulligan (1)


def test_chat_system_prompt_adds_the_conversation_rules_to_the_single_turn_one():
    single, chat = local_template("single/system"), local_template("chat/system")
    assert chat.startswith(single)  # same rules and reply formats, one source of truth
    extra = chat[len(single) :]
    assert "one continuous conversation" in extra and "latest message" in extra
    assert "conversation" not in single and "earlier messages" not in single


def test_values_are_not_re_rendered_or_escaped():
    out = render("{{state}}", state="{{ evil }} <b>{% raw %}")
    assert out == "{{ evil }} <b>{% raw %}"


def test_chat_prompts_require_their_variables_and_unsafe_templates_are_errors():
    book = PromptBook()
    with pytest.raises(KeyError):  # LangChain validates the inputs
        book.chat_prompt("action").invoke({"state": "S"})
    with pytest.raises(Exception):
        render("{{ ''.__class__.__mro__ }}")  # sandboxed


def test_check_template_reports_parse_errors_and_unknown_variables():
    assert "does not parse" in check_template("action", "{% if %}")
    assert "unknown variables ['nope']" in check_template(
        "action", "{{state}} {{nope}}"
    )
    assert check_template("action", "{{state}}") is None  # using fewer is fine
    assert check_template("crystalvision/chat/action", "{{state}}") is None  # full ok
    assert check_template("mulligan", "{{state}}")  # the mulligan has no state


def test_local_template_rejects_unknown_names_and_resolves_folders():
    with pytest.raises(KeyError):
        local_template("nope")
    with pytest.raises(KeyError):
        local_template("chat/nope")
    with pytest.raises(KeyError):
        local_template("action", "other")
    assert local_template("crystalvision/shared/retry") == local_template("retry")
    assert local_template("action") == local_template("chat/action")  # chat default
    assert local_template("action", "single") == local_template("single/action")
    assert prompts.prompt_key("state", "single") == "shared/state"
    assert prompts.prompt_key("mulligan", "single") == "single/mulligan"
    assert prompts.mode_for(None) == prompts.mode_for(3) == "chat"
    assert prompts.mode_for(0) == "single"


def test_prompt_book_renders_only_with_exactly_the_documented_variables():
    book = PromptBook()
    assert book.system == local_template("chat/system")
    assert book.ref("action").source == "local"
    assert book.ref("action").name == "crystalvision/chat/action"
    assert PromptBook(mode="single").ref("action").name == "crystalvision/single/action"
    assert PromptBook(mode="single").ref("retry").name == "crystalvision/shared/retry"
    with pytest.raises(ValueError):
        PromptBook(mode="nope")
    text = book.render("action", state="S", actions="[0] x", last_index=0)
    assert text.startswith("S\n\nLegal actions:")
    with pytest.raises(TypeError, match="takes"):
        book.render("action", state="S")
    with pytest.raises(TypeError, match="takes"):
        book.render("retry", key="action", last_index=1, extra=1)


def test_prompt_book_uses_the_tracer_version_when_it_is_usable():
    class Tracer:
        def get_prompt(self, key, fallback):
            linked = object()
            return PromptRef(
                "T {{state}} {{actions}} {{last_index}}", linked, "x-" + key
            )

    book = PromptBook(Tracer(), system_prompt="SYS")
    assert book.system == "SYS" and book.ref("system").linked is None
    assert book.render("action", state="a", actions="b", last_index=2) == "T a b 2"
    assert book.ref("action").source == "langfuse"


def test_tags_and_config_describe_each_prompt():
    assert prompts.prompt_tags("single/payment") == [
        "crystalvision",
        "fftcg",
        "llm-player",
        "mode:single",
        "kind:payment",
    ]
    assert prompts.prompt_tags("state", "single")[-2:] == ["mode:shared", "kind:state"]
    assert prompts.prompt_config("choice") == {
        "variables": ["state", "header", "source", "options", "last_index"]
    }
    assert prompts.prompt_config("mulligan")["variables"][0] == "turn_order"
    assert prompts.short_name("crystalvision/chat/system") == "system"


def test_chat_prompt_is_system_user_and_optional_history():
    from langchain_core.messages import AIMessage, HumanMessage

    book = PromptBook(system_prompt="SYS {{not_a_variable}}")
    values = dict(state="S", actions="[0] a", last_index=0)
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
        def get_prompt(self, key, fallback):
            linked = object() if key == "chat/action" else None
            return PromptRef(fallback, linked, "crystalvision/" + key)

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
    assert set(facts) == set(VARIABLES["state"]) == set(prompts.STATE_VARIABLES)
    assert facts["turn"] == 1 and facts["turn_owner"] == "your"
    assert facts["you_summary"].startswith("YOU (")
    assert facts["opponent_summary"].endswith(
        f"break zone {len(game.state.players[1].break_zone)}"
    )
    assert facts["stack"] == "" and facts["opponent_seen_hand"] == ""  # optional parts

    book = PromptBook()
    text = book.state_chain().invoke(facts)
    assert text == describe_state(game, 0) == render(local_template("state"), **facts)
    assert text.splitlines()[0] == "Turn 1; it is your turn."


def test_state_text_is_passed_to_the_other_prompts_as_a_variable():
    for kind in ("action", "payment", "choice", "retry"):
        assert "state" in VARIABLES[kind]
    assert "state" not in VARIABLES["system"]
    book = PromptBook()
    values = dict(state="THE STATE", actions="[0] x", last_index=0)
    messages = book.chat_prompt("action").invoke(values).to_messages()
    assert "THE STATE" in messages[1].content
