"""Reprints across sets: one Lua script per card, any printing code (#68).

Sample families (all real ``fftcg_data.csv`` pairs, ``<printing>/<original>``):

* ``8-017C/1-023R`` Brynhildr: numbered-Opus reprint of a scripted Summon.
* ``Re-008C/1-007R`` Gadot: a Legacy Collection pair (scripted ``on_enter``).
* ``Re-009C/3-009C`` Cater: Legacy Collection, two activated abilities.
* ``Re-122L/2-099L`` Edea: Legacy Collection, entry + EX Burst + Special.
* ``13-071R/2-101H`` Exdeath: numbered reprint with continuous power grants.
* ``8-083C/1-117R`` + ``Re-109C/1-117R`` Hecatoncheir: three printings.
* ``11-062R/PR-055`` Yuri and ``Re-014H/PR-108`` Squall: promo pairs whose
  promo has no row of its own (resolution and copy counting only; their
  effects stay with the per-set issues).
"""

from __future__ import annotations

import os

import pytest

from crystalvision.simulation.engine import scripting
from crystalvision.simulation.engine.cards import (
    DEFAULT_CSV,
    deck_cards,
    load_card_database,
    load_cards_from_csv,
)
from crystalvision.simulation.engine.decklist import (
    DeckValidationError,
    deck_problems,
    validate_deck,
)
from crystalvision.simulation.engine.reprints import (
    ReprintIndex,
    build_index,
    field_pairs,
    load_reprint_index,
    printed_rarity,
    source_code_fields,
)
from crystalvision.simulation.engine.scripting import (
    SCRIPT_DIR,
    LuaCardRegistry,
    ScriptError,
    get_registry,
)

from .opus3_support import activate, choose, cp, enter, new_game, play, put, vanilla

DB = load_card_database()

SCRIPTED_FAMILIES = {
    "1-023R": ("8-017C",),
    "1-007R": ("Re-008C",),
    "3-009C": ("Re-009C",),
    "2-099L": ("Re-122L",),
    "2-101H": ("13-071R",),
    "1-117R": ("8-083C", "Re-109C"),
}
SCRIPTED_PAIRS = [
    (original, reprint)
    for original, reprints in SCRIPTED_FAMILIES.items()
    for reprint in reprints
]


def _slash_fields():
    return sorted({f for f in source_code_fields(DEFAULT_CSV) if "/" in f})


# ------------------------------------------------------------ card database
def test_every_slash_field_resolves_to_both_codes():
    fields = _slash_fields()
    assert len(fields) == 249  # issue #68 count
    for field in fields:
        printing, original = field.split("/")
        assert DB.get(printing).rules_code == original, field
        assert DB.get(original).rules_code == original, field
        assert DB.get(field) is DB.get(printing)  # raw field still loads
        assert DB.get(printing).numbers == (printing, original)


def test_printing_data_follows_listed_code_effects_follow_canonical():
    reprint, original = DB.get("8-017C"), DB.get("1-023R")
    assert (reprint.code, reprint.set_name, reprint.rarity) == (
        "8-017C",
        "('Opus VIII',)",
        "C",
    )
    assert (original.code, original.set_name, original.rarity) == (
        "1-023R",
        "('Opus I',)",
        "R",
    )
    for field in (
        "name",
        "text",
        "cost",
        "power",
        "elements",
        "card_type",
        "job",
        "categories",
        "ex_burst",
        "multicard",
        "limit_break",
    ):
        assert getattr(reprint, field) == getattr(original, field), field
    assert reprint.is_reprint and not original.is_reprint
    # Legacy Collection reprint text only differs in templating; the canonical
    # text is the one the card plays with.
    assert DB.get("Re-008C").text == DB.get("1-007R").text
    assert DB.get("Re-008C").rarity == "C" and DB.get("1-007R").rarity == "R"


def test_three_printing_family():
    assert DB.printings("Re-109C") == ("1-117R", "8-083C", "Re-109C")
    assert DB.printings("1-117R") == DB.printings("8-083C")
    assert {DB.canonical_code(c) for c in ("1-117R", "8-083C", "Re-109C")} == {"1-117R"}


def test_promo_pairs_resolve_both_halves():
    for printing, promo, name in (
        ("11-062R", "PR-055", "Yuri"),
        ("Re-014H", "PR-108", "Squall"),
    ):
        assert DB.get(promo).name == DB.get(printing).name == name
        assert DB.get(printing).rules_code == promo
        assert DB.get(promo).rarity == "PR" and DB.get(promo).set_name == "Promo"
        # One physical card bearing both numbers.
        assert DB.get(promo).numbers == DB.get(printing).numbers == (printing, promo)
    assert DB.get("Re-014H").rarity == "H"  # printed in the number (5.2.5.1)


def test_deck_lists_load_any_printing_and_unknown_codes_still_error():
    codes = ["1-023R", "8-017C", "Re-008C", "Re-109C", "PR-108", "Re-014H/PR-108"]
    assert [c.name for c in deck_cards(codes, DB)] == [
        "Brynhildr",
        "Brynhildr",
        "Gadot",
        "Hecatoncheir",
        "Squall",
        "Squall",
    ]
    with pytest.raises(KeyError, match="Unknown card code: 99-999Z"):
        deck_cards(["1-023R", "99-999Z"], DB)


def test_standalone_cards_are_unchanged():
    card = DB.get("1-001H")
    assert (card.code, card.rules_code, card.numbers, card.is_reprint) == (
        "1-001H",
        "1-001H",
        ("1-001H",),
        False,
    )


def test_generic_stays_distinct_from_reprint_identity():
    generic = next(c for c in DB if c.generic and not c.is_reprint)
    assert generic.numbers == (generic.code,)
    reprint_generic = [c for c in DB if c.is_reprint and c.generic]
    for card in reprint_generic:  # generic follows the canonical card
        assert DB.get(card.rules_code).generic
    assert any(c.is_reprint and not c.generic for c in DB)


def test_printed_rarity():
    assert printed_rarity("8-017C") == "C"
    assert printed_rarity("Re-122L") == "L"
    assert printed_rarity("PR-055", "R") == "PR"
    assert printed_rarity("odd", "X") == "X"


# ------------------------------------------------------------- alias index
def test_index_resolves_chains_and_rejects_conflicts_and_cycles():
    index = build_index([("A", "B"), ("B", "C"), ("D", "C")])
    assert index.canonical_code("A") == "C" and index.canonical_code("C") == "C"
    assert index.printings("A") == ("C", "A", "B", "D")
    with pytest.raises(ValueError, match="two cards"):
        build_index([("A", "B"), ("A", "C")])
    with pytest.raises(ValueError, match="cycle"):
        build_index([("A", "B"), ("B", "A")])


def test_csv_pairs_are_printing_then_original():
    assert field_pairs(["8-017C/1-023R", "1-001H"]) == [("8-017C", "1-023R")]
    pairs = field_pairs(_slash_fields())
    printings = {p for p, _ in pairs}
    originals = {o for _, o in pairs}
    assert not printings & originals  # every family is one original + reprints


def _mini_csv(path, rows):
    header = "code,name,type,cost,power,element,language,text,set,rarity\n"
    body = "".join(
        f'{code},{name},Forward,3,7000,火,eg,"{text}",{st},{rar}\n'
        for code, name, text, st, rar in rows
    )
    path.write_text(header + body, encoding="utf-8")


def test_checked_in_table_adds_pairs_the_data_lacks(tmp_path):
    csv_path = tmp_path / "cards.csv"
    _mini_csv(
        csv_path,
        [
            ("1-001X", "Hero", "Haste", "Opus I", "X"),
            ("9-009X", "Hero", "Haste (old wording)", "Opus IX", "X"),
        ],
    )
    table = tmp_path / "aliases.json"
    table.write_text(
        '{"aliases": {"9-009X": "1-001X", "PR-900": "1-001X"}}', encoding="utf-8"
    )
    db = load_cards_from_csv(csv_path, alias_table=table)
    assert db.get("9-009X").rules_code == "1-001X"
    assert db.get("9-009X").text == "Haste"  # effects follow the canonical card
    assert db.get("9-009X").set_name == "Opus IX"
    assert db.get("PR-900").name == "Hero" and db.get("PR-900").rarity == "PR"
    assert db.get("PR-900").numbers == ("PR-900", "1-001X")


def test_shipped_alias_table_is_valid():
    index = load_reprint_index()
    assert len(index) >= 249
    for printing, original in index.canonical.items():
        assert printing in DB and original in DB


# ------------------------------------------------------------ script registry
@pytest.mark.parametrize("original, reprint", SCRIPTED_PAIRS)
def test_reprint_resolves_to_the_one_canonical_script(original, reprint):
    registry = get_registry()
    script = registry.get(original)
    assert script is not None and registry.get(reprint) is script
    assert reprint in registry
    assert registry.canonical_code(reprint) == original
    assert registry.keywords(reprint) == registry.keywords(original)
    for event in scripting.HANDLER_KEYS.values():
        assert registry.handler(reprint, event) is registry.handler(original, event)
    assert registry.activated(reprint) is registry.activated(original)
    assert registry.activations(reprint) == registry.activations(original)
    # Exactly one .lua for the whole family.
    family = DB.printings(original)
    files = [p for p in SCRIPT_DIR.glob("*.lua") if p.stem in family]
    assert [p.stem for p in files] == [original]


def test_no_script_is_filed_under_a_reprint_code():
    index = load_reprint_index()
    stems = {p.stem for p in SCRIPT_DIR.glob("*.lua")}
    assert not stems & set(index.canonical)
    # Every scripted original's printings all have the script.
    registry = get_registry()
    for printing, original in index.canonical.items():
        assert (registry.get(printing) is not None) == (original in registry)


INDEX = ReprintIndex({"ALIAS-1": "CANON-1"})


def test_second_script_for_an_alias_is_rejected(tmp_path):
    (tmp_path / "CANON-1.lua").write_text("return {}", encoding="utf-8")
    (tmp_path / "ALIAS-1.lua").write_text("return {}", encoding="utf-8")
    with pytest.raises(ScriptError, match="ALIAS-1 is a reprint of CANON-1"):
        LuaCardRegistry(tmp_path, reprints=INDEX)


def test_documented_printing_override_wins_for_that_printing(tmp_path):
    (tmp_path / "CANON-1.lua").write_text(
        'return { keywords = { "Brave" } }', encoding="utf-8"
    )
    (tmp_path / "ALIAS-1.lua").write_text(
        "-- printing text differs: ...\n"
        'return { printing_override = true, keywords = { "Haste" } }',
        encoding="utf-8",
    )
    registry = LuaCardRegistry(tmp_path, reprints=INDEX)
    assert registry.keywords("CANON-1") == {"Brave"}
    assert registry.keywords("ALIAS-1") == {"Haste"}
    assert len(registry) == 2


def test_override_flag_on_a_canonical_code_is_rejected(tmp_path):
    (tmp_path / "CANON-1.lua").write_text(
        "return { printing_override = true }", encoding="utf-8"
    )
    with pytest.raises(ScriptError, match="not a reprint code"):
        LuaCardRegistry(tmp_path, reprints=INDEX)


def test_code_keyed_tables_include_reprints(tmp_path):
    (tmp_path / "CANON-1.lua").write_text(
        "return { forwards_lose_keywords = { 'Haste' },"
        " party_grants = { 'First Strike' },"
        " state_trigger = { condition = { kind = 'x' } } }",
        encoding="utf-8",
    )
    registry = LuaCardRegistry(tmp_path, reprints=INDEX)
    assert registry.state_trigger_codes == {"CANON-1", "ALIAS-1"}
    assert registry.forward_keyword_losses["ALIAS-1"] == {"Haste"}
    assert registry.party_keyword_grants["ALIAS-1"] == {"First Strike"}
    assert len(registry) == 1


def test_hot_reload_rebuilds_aliases_and_scripts(tmp_path, monkeypatch):
    csv_path = tmp_path / "cards.csv"
    _mini_csv(csv_path, [("1-001X", "Hero", "", "Opus I", "X")])
    table = tmp_path / "aliases.json"
    table.write_text('{"aliases": {}}', encoding="utf-8")
    scripts = tmp_path / "cards"
    scripts.mkdir()
    (scripts / "1-001X.lua").write_text(
        'return { keywords = { "Brave" } }', encoding="utf-8"
    )
    monkeypatch.setattr(
        scripting,
        "load_reprint_index",
        lambda: load_reprint_index(csv_path, table),
    )
    registry = LuaCardRegistry(scripts)
    assert registry.get("7-007X") is None

    table.write_text('{"aliases": {"7-007X": "1-001X"}}', encoding="utf-8")
    (scripts / "1-001X.lua").write_text(
        'return { keywords = { "Haste" } }', encoding="utf-8"
    )
    later = os.stat(table).st_mtime + 5
    os.utime(table, (later, later))
    registry.reload()
    assert registry.keywords("7-007X") == {"Haste"}
    assert registry.get("7-007X") is registry.get("1-001X")


# ------------------------------------------- identical behaviour, either code
@pytest.mark.parametrize("code", ["1-023R", "8-017C"])
def test_brynhildr_summon_same_via_either_code(code):
    game = new_game()
    summon = DB.get(code)
    cp(game, summon.element, summon.cost)
    target = put(game, vanilla("Target", power=9000), player=1)
    choose(game, "Target")
    play(game, code)
    assert target.damage == 7000


@pytest.mark.parametrize("code", ["1-007R", "Re-008C"])
def test_gadot_entry_same_via_either_code(code):
    game = new_game()
    ally = put(game, vanilla("Ally", power=5000))
    gadot = enter(game, code)
    assert game.power_of(ally) == 6000
    assert game.power_of(gadot) == DB.get(code).power + 1000


@pytest.mark.parametrize("code", ["3-009C", "Re-009C"])
def test_cater_activated_abilities_same_via_either_code(code):
    game = new_game()
    cater = put(game, code)
    cp(game, "Wind", 1)
    cp(game, "Lightning", 1)
    healthy = put(game, vanilla("Healthy", power=9000), player=1)
    activate(game, cater)
    assert healthy.damage == 1000
    cater.dull = False
    choose(game, "Healthy")
    activate(game, cater, 2)
    assert healthy.damage == 3000


@pytest.mark.parametrize("code, other", [("2-099L", "Re-122L"), ("Re-122L", "2-099L")])
def test_edea_special_paid_with_the_other_printing(code, other):
    """Special Ability discards a same-name card (CR 8.3.5); any printing."""
    game = new_game()
    put(game, code)
    cp(game, "Lightning", 4)
    game.state.players[0].hand = [DB.get(other)]
    target = put(game, vanilla("T", cost=9), player=1)
    choose(game, "T")
    edea = game.state.players[0].forwards[0]
    activate(game, edea)
    assert target.card in game.state.players[1].break_zone


@pytest.mark.parametrize("code", ["2-101H", "13-071R"])
def test_exdeath_power_grants_same_via_either_code(code):
    game = new_game()
    exdeath = put(game, code)
    manikin = put(game, vanilla("M", power=3000, job="Manikin"))
    assert game.power_of(manikin) == 4000
    assert game.power_of(exdeath) == DB.get("2-101H").power + 1000


# ------------------------------------------------------------ deck validity
def _fill(codes, size=50):
    """Pad ``codes`` to ``size`` with distinct vanilla-ish Opus I cards."""
    used = {n for c in codes for n in DB.get(c).numbers}
    filler = [
        c.code
        for c in DB
        if c.code.startswith("1-") and not c.limit_break and c.code not in used
    ]
    padded = list(codes)
    for code in filler:
        if len(padded) >= size:
            break
        padded += [code] * min(3, size - len(padded))
    return padded


def test_valid_deck_mixing_printings():
    deck = _fill(
        [
            "1-023R",
            "8-017C",
            "8-017C/1-023R",
            "Re-008C",
            "1-007R",
            "Re-109C",
            "8-083C",
            "1-117R",
        ]
    )
    assert deck_problems(deck, DB) == []
    cards = validate_deck(deck, DB)
    assert len(cards) == 50 and cards[1].code == "8-017C"


def test_four_copies_across_printings_is_illegal():
    deck = _fill(["1-023R", "1-023R", "8-017C", "8-017C"])
    problems = deck_problems(deck, DB)
    assert [p.kind for p in problems] == ["copy_limit"]
    assert "1-023R" in problems[0].message and "CR 8.1.1.2" in problems[0].message
    assert "8-017C x2" in problems[0].message
    with pytest.raises(DeckValidationError, match="4 cards bear card number 1-023R"):
        validate_deck(deck, DB)


def test_three_printing_family_shares_one_limit():
    deck = _fill(["1-117R", "8-083C", "Re-109C", "Re-109C"])
    assert [p.kind for p in deck_problems(deck, DB)] == ["copy_limit"]


def test_promo_pair_counts_both_numbers():
    deck = _fill(["PR-108", "PR-108", "Re-014H", "Re-014H/PR-108"])
    kinds = [p.kind for p in deck_problems(deck, DB)]
    assert kinds == ["copy_limit", "copy_limit"]  # bears both Re-014H and PR-108


def test_same_name_different_numbers_count_separately():
    brynhildrs = sorted(
        {c.rules_code for c in DB if c.name == "Brynhildr" and c.card_type == "Summon"}
    )
    assert len(brynhildrs) >= 2
    deck = _fill([code for code in brynhildrs[:2] for _ in range(3)])
    assert deck_problems(deck, DB) == []


def test_generic_does_not_lift_the_deck_limit():
    generic = next(
        c.code
        for c in DB
        if c.generic and c.code.startswith("1-") and not c.limit_break
    )
    deck = _fill([generic] * 4)
    assert [p.kind for p in deck_problems(deck, DB)] == ["copy_limit"]


def test_limited_deck_has_no_copy_cap_but_needs_forty():
    assert deck_problems(["1-023R"] * 2 + ["8-017C"] * 38, DB, limited=True) == []
    problems = deck_problems(["1-023R"] * 39, DB, limited=True)
    assert [p.kind for p in problems] == ["main_size"]


def test_unknown_codes_and_size_are_reported_clearly():
    problems = deck_problems(["1-023R", "99-999Z", "NOPE"], DB)
    kinds = [p.kind for p in problems]
    assert "unknown_code" in kinds and "main_size" in kinds
    unknown = next(p for p in problems if p.kind == "unknown_code")
    assert unknown.message == "Unknown card code(s): 99-999Z, NOPE"


def test_limit_break_placement():
    lb_code = next(c.code for c in DB if c.limit_break)
    deck = _fill([lb_code])
    kinds = [p.kind for p in deck_problems(deck, DB, lb=["1-023R"])]
    assert "lb_in_main" in kinds and "not_lb" in kinds
    assert deck_problems(_fill([]), DB, lb=[lb_code] * 3) == []
    assert "lb_size" in [
        p.kind for p in deck_problems(_fill([]), DB, lb=[lb_code] * 9, limited=True)
    ]


def test_bundled_decks_are_constructed_legal():
    from crystalvision.simulation.decks import load_deck

    for name in ("2016_FFVII", "2016_FFX", "2016_FFXIII"):
        assert deck_problems(load_deck(name)["code"].tolist(), DB) == [], name


# ------------------------------------------------------------------- art
def test_art_lookup_follows_the_printing_code(monkeypatch):
    pygame = pytest.importorskip("pygame")
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    from crystalvision.simulation.render import FFTCGRender as Renderer

    looked_up = []
    real_exists = os.path.exists

    def spy(path):
        looked_up.append(os.path.basename(str(path)))
        return real_exists(path)

    monkeypatch.setattr(os.path, "exists", spy)
    renderer = Renderer.__new__(Renderer)
    for code in ("8-017C", "1-023R"):
        Renderer.get_full_card_source.__wrapped__(renderer, DB.get(code).code)
    assert looked_up == ["8-017C_eg.jpg", "1-023R_eg.jpg"]
    del pygame
