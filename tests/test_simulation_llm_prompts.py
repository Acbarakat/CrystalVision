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


def test_every_prompt_has_a_template_file_and_no_stray_files():
    files = {path.stem for path in PROMPT_DIR.glob("*.j2")}
    assert files == set(PROMPT_NAMES) == set(VARIABLES)


@pytest.mark.parametrize("name", PROMPT_NAMES)
def test_template_uses_exactly_its_documented_variables(name):
    used = set(prompts.prompt_template(local_template(name)).input_variables)
    if (
        name == "retry"
    ):  # may use ``state`` (a Langfuse version), the local one does not
        assert used <= set(VARIABLES[name]) and "state" in VARIABLES[name]
    else:
        assert used == set(VARIABLES[name])
    assert check_template(name, local_template(name)) is None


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
    text = local_template("system")
    assert render(text) == text  # no variables, nothing to substitute
    assert text.startswith("You are a strong Final Fantasy Trading Card Game")
    assert "Comprehensive Rules v3.3" in text
    assert '{"action": <index>}' in text and '{"payment": <index>}' in text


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
    assert check_template("crystalvision-action", "{{state}}") is None  # prefixed ok


def test_local_template_rejects_unknown_names_and_accepts_prefixed():
    with pytest.raises(KeyError):
        local_template("nope")
    assert local_template("crystalvision-retry") == local_template("retry")


def test_prompt_book_renders_only_with_exactly_the_documented_variables():
    book = PromptBook()
    assert book.system == local_template("system")
    assert book.ref("action").source == "local"
    assert book.ref("action").name == "crystalvision-action"
    text = book.render("action", state="S", actions="[0] x", last_index=0)
    assert text.startswith("S\n\nLegal actions:")
    with pytest.raises(TypeError, match="takes"):
        book.render("action", state="S")
    with pytest.raises(TypeError, match="takes"):
        book.render("retry", key="action", last_index=1, extra=1)


def test_prompt_book_uses_the_tracer_version_when_it_is_usable():
    class Tracer:
        def get_prompt(self, name, fallback):
            linked = object()
            return PromptRef(
                "T {{state}} {{actions}} {{last_index}}", linked, "x-" + name
            )

    book = PromptBook(Tracer(), system_prompt="SYS")
    assert book.system == "SYS" and book.ref("system").linked is None
    assert book.render("action", state="a", actions="b", last_index=2) == "T a b 2"
    assert book.ref("action").source == "langfuse"


def test_tags_and_config_describe_each_prompt():
    assert prompts.prompt_tags("crystalvision-payment") == [
        "crystalvision",
        "fftcg",
        "llm-player",
        "kind:payment",
    ]
    assert prompts.prompt_config("choice") == {
        "variables": ["state", "header", "source", "options", "last_index"]
    }
    assert prompts.short_name("crystalvision-system") == "system"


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
            linked = object() if name == "action" else None
            return PromptRef(fallback, linked, "crystalvision-" + name)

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
