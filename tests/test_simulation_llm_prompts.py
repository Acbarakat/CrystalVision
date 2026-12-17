"""LLM player prompts: local Jinja templates and their rendering (offline)."""

import pytest

from crystalvision.simulation.llm import prompts
from crystalvision.simulation.llm.prompts import (
    MODES,
    PROMPT_DIR,
    PROMPT_IDS,
    PROMPT_NAMES,
    VARIABLES,
    PromptBook,
    PromptRef,
    check_template,
    local_template,
    render,
)


def test_every_prompt_has_a_template_file_and_no_stray_files():
    files = {
        path.relative_to(PROMPT_DIR).with_suffix("").as_posix()
        for path in PROMPT_DIR.glob("*/*.j2")
    }
    assert files == set(PROMPT_IDS)
    assert not list(PROMPT_DIR.glob("*.j2"))  # every template is in a group folder
    assert {i.split("/")[1] for i in PROMPT_IDS} == set(PROMPT_NAMES) == set(VARIABLES)
    # system and state per mode, the decision prompts and retry shared by both
    assert {i.split("/")[0] for i in PROMPT_IDS} == {*MODES, "shared"}
    assert {i for i in PROMPT_IDS if i.endswith(("/system", "/state"))} == {
        f"{mode}/{kind}" for mode in MODES for kind in ("system", "state")
    }


@pytest.mark.parametrize("ident", PROMPT_IDS)
def test_template_uses_exactly_its_documented_variables(ident):
    name = ident.split("/")[1]
    text = local_template(ident)
    used = set(prompts.prompt_template(text).input_variables)
    if (
        name == "retry"
    ):  # may use ``state`` (a Langfuse version), the local one does not
        assert used <= set(VARIABLES[name]) and "state" in VARIABLES[name]
    else:
        assert used == set(VARIABLES[name])
    assert check_template(ident, text) is None


def test_templates_render_the_exact_text_the_model_saw_before_they_were_files():
    state, actions = "STATE", "[0] a\n[1] b"
    assert render(
        local_template("action"), state=state, actions=actions, last_index=1
    ) == (
        "STATE\n\nLegal actions:\n[0] a\n[1] b\n\n"
        'Choose one. Reply with only {"action": N}, N from 0 to 1.'
    )
    assert render(
        local_template("payment"),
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
    assert render(local_template("choice"), source="Card", **choice) == (
        "STATE\n\nPick\nEffect asking: Card\nOptions:\n[0] a\n[1] b\n\n"
        'Choose one. Reply with only {"choice": N}, N from 0 to 1.'
    )
    assert render(local_template("choice"), source="", **choice) == (
        "STATE\n\nPick\nOptions:\n[0] a\n[1] b\n\n"
        'Choose one. Reply with only {"choice": N}, N from 0 to 1.'
    )
    assert render(local_template("retry"), key="payment", last_index=3) == (
        "That was not a valid choice. Reply with only "
        '{"payment": N} where N is an integer from 0 to 3.'
    )


def test_system_prompt_is_the_template_file_verbatim():
    for mode in MODES:
        text = local_template("system", mode)
        assert render(text) == text  # no variables, nothing to substitute
        assert text.startswith("You are a strong Final Fantasy Trading Card Game")
        assert "Comprehensive Rules v3.3" in text
        assert '{"action": <index>}' in text and '{"payment": <index>}' in text
        assert '{"mulligan": <index>}' in text  # turn 0
    history, single = (local_template("system", mode) for mode in MODES)
    assert "LAST user message" in history and "conversation" in history
    assert "conversation" not in single  # single-turn prompts have none
    assert history.replace(history.split("\n\nRules")[0], "").endswith(
        single.split("\n\nRules")[1]
    )  # the rules themselves are the same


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
    assert (
        check_template(prompts.prompt_name("action"), "{{state}}") is None
    )  # full name
    assert check_template("shared/action", "{{state}}") is None  # id


def test_local_template_rejects_unknown_names_and_accepts_every_spelling():
    for bad in ("nope", "history/action", "shared/system", "single/nope"):
        with pytest.raises(KeyError):
            local_template(bad)
    with pytest.raises(ValueError):
        local_template("system", "both")
    retry = local_template("retry")
    assert local_template("shared/retry") == retry
    assert local_template("crystalvision/llm-player/shared/retry") == retry
    # a bare mode prompt is the one of the mode, the default mode is chat history
    assert local_template("state") == local_template("history/state")
    assert local_template("state", "single") == local_template("single/state")
    assert local_template("state", "single") != local_template("state")


def test_prompt_book_renders_only_with_exactly_the_documented_variables():
    book = PromptBook()
    assert book.mode == "history" and book.system == local_template("history/system")
    assert book.ref("action").source == "local"
    assert book.ref("action").name == "crystalvision/llm-player/shared/action"
    assert book.ref("state").name == "crystalvision/llm-player/history/state"
    single = PromptBook(mode="single")
    assert single.system == local_template("single/system") != book.system
    assert single.ref("system").name == "crystalvision/llm-player/single/system"
    assert single.ref("action").name == book.ref("action").name  # shared
    with pytest.raises(ValueError):
        PromptBook(mode="both")
    text = book.render("action", state="S", actions="[0] x", last_index=0)
    assert text.startswith("S\n\nLegal actions:")
    with pytest.raises(TypeError, match="takes"):
        book.render("action", state="S")
    with pytest.raises(TypeError, match="takes"):
        book.render("retry", key="action", last_index=1, extra=1)


def test_prompt_book_uses_the_tracer_version_when_it_is_usable():
    asked = []

    class Tracer:
        def get_prompt(self, name, fallback):
            asked.append(name)
            linked = object()
            return PromptRef(
                "T {{state}} {{actions}} {{last_index}}", linked, "x-" + name
            )

    book = PromptBook(Tracer(), system_prompt="SYS")
    assert book.system == "SYS" and book.ref("system").linked is None
    assert book.render("action", state="a", actions="b", last_index=2) == "T a b 2"
    assert book.ref("action").source == "langfuse"
    assert set(asked) == {  # the mode's own and the shared prompts, by id
        i for i in PROMPT_IDS if i.split("/")[0] in ("history", "shared")
    } - {
        "history/system"
    }  # overridden outright


def test_tags_and_config_describe_each_prompt():
    assert prompts.prompt_tags("shared/payment") == [
        "crystalvision",
        "fftcg",
        "llm-player",
        "kind:payment",
        "mode:shared",
    ]
    assert prompts.prompt_tags("system", "single")[-2:] == [
        "kind:system",
        "mode:single",
    ]
    assert prompts.prompt_config("choice") == {
        "variables": ["state", "header", "source", "options", "last_index"],
        "mode": "shared",
    }
    assert prompts.prompt_config("history/state")["mode"] == "history"
    assert prompts.short_name("crystalvision/llm-player/history/system") == "system"


def test_langfuse_names_are_folders_per_mode():
    names = {prompts.prompt_name(ident) for ident in PROMPT_IDS}
    assert names == {
        "crystalvision/llm-player/history/system",
        "crystalvision/llm-player/history/state",
        "crystalvision/llm-player/single/system",
        "crystalvision/llm-player/single/state",
        "crystalvision/llm-player/shared/action",
        "crystalvision/llm-player/shared/payment",
        "crystalvision/llm-player/shared/choice",
        "crystalvision/llm-player/shared/mulligan",
        "crystalvision/llm-player/shared/retry",
    }
    assert prompts.prompt_name("system", "single") == (
        "crystalvision/llm-player/single/system"
    )
    # already a full name: unchanged
    full = prompts.prompt_name("shared/retry")
    assert prompts.prompt_name(full) == full
    assert prompts.default_prompts() == {i: local_template(i) for i in PROMPT_IDS}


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
        def get_prompt(self, name, fallback):
            linked = object() if name == "shared/action" else None
            return PromptRef(fallback, linked, prompts.prompt_name(name))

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
    assert facts["events"].startswith("  ")  # the lines only: the template titles them
    assert facts["turn"] == 1 and facts["turn_owner"] == "your"
    assert facts["you_summary"].startswith("YOU (")
    assert facts["opponent_summary"].endswith(
        f"break zone {len(game.state.players[1].break_zone)}"
    )
    assert facts["stack"] == "" and facts["opponent_seen_hand"] == ""  # optional parts

    book = PromptBook()
    text = book.state_chain().invoke(facts)
    # describe_state is the self-contained single-turn view
    assert describe_state(game, 0) == render(local_template("state", "single"), **facts)
    assert text == render(local_template("history/state"), **facts)
    assert text.splitlines()[0] == "Turn 1; it is your turn."
    assert "\nRecent events:\n" in describe_state(game, 0)
    assert "\nNew events since your previous decision:\n" in text
    assert "Recent events" not in text


def test_state_text_is_passed_to_the_other_prompts_as_a_variable():
    for kind in ("action", "payment", "choice", "retry"):
        assert "state" in VARIABLES[kind]
    assert "state" not in VARIABLES["system"]
    book = PromptBook()
    values = dict(state="THE STATE", actions="[0] x", last_index=0)
    messages = book.chat_prompt("action").invoke(values).to_messages()
    assert "THE STATE" in messages[1].content
