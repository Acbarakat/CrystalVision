"""Legacy Collection (Re-*) as a whole: resolution, decks, scripts, games (#66).

Per-card effects are in ``test_simulation_legacy_<element>.py``. Here: every
``Re-*`` code resolves to its original, copy limits count across printings,
each printing behaves exactly like its original through the real engine, and
seeded games run to completion with Legacy Collection decks.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from crystalvision.simulation.engine.cards import (
    DEFAULT_CSV,
    deck_cards,
    load_card_database,
)
from crystalvision.simulation.engine.decklist import deck_problems, validate_deck
from crystalvision.simulation.engine.heuristics import HeuristicPaymentAgent
from crystalvision.simulation.engine.reprints import source_code_fields
from crystalvision.simulation.engine.rules import Game, IllegalAction
from crystalvision.simulation.engine.scripting import SCRIPT_DIR, get_registry

from .legacy_support import (
    Attack,
    ability_action,
    activate,
    backup,
    break_now,
    break_zone,
    cast,
    cp,
    damage,
    deck,
    enter,
    ex_burst,
    fwd,
    monster,
    new_game,
    play,
    put,
    settle,
    to_hand,
    vanilla,
)

DB = load_card_database()
ENGINE = Path(__file__).resolve().parents[1] / "crystalvision/simulation/engine"

#: Re-* number -> original code, from the card data.
PAIRS = dict(
    sorted(
        (
            tuple(field.split("/"))
            for field in source_code_fields(DEFAULT_CSV)
            if field[:3] == "Re-"
        ),
        key=lambda pair: int(pair[0][3:-1]),
    )
)

#: Originals with no script because no clause can be scripted yet.
BLOCKED = {
    "8-034R", "8-053H", "11-073H", "11-134S", "11-136S", "12-048R", "13-054C",
    "13-125R", "14-057H", "15-126R", "16-075R", "16-129L", "17-063R", "18-113H",
    "19-103H", "19-110H", "20-110H",
}  # fmt: skip
#: Originals with no script whose only working clause is a printed keyword the
#: engine reads from the text.
PRINTED_ONLY = {"12-119L", "13-073H"}


def test_the_collection_is_200_pairs():
    assert len(PAIRS) == 200
    assert len(set(PAIRS.values())) == 200


@pytest.mark.parametrize("printing,original", PAIRS.items())
def test_printing_resolves_to_its_original(printing, original):
    made, source = DB.get(printing), DB.get(original)
    assert made.code == printing
    assert made.canonical_code == ("" if printing == original else original)
    for field in (
        "name", "elements", "cost", "power", "card_type", "text", "job",
        "categories", "ex_burst", "multicard", "limit_break",
    ):  # fmt: skip
        assert getattr(made, field) == getattr(source, field), field
    assert set(made.numbers) == {printing, original}
    assert DB.get(f"{printing}/{original}") is made
    registry = get_registry()
    assert registry.get(printing) is registry.get(original)


def test_only_blocked_originals_have_no_script():
    missing = {o for o in PAIRS.values() if get_registry().get(o) is None}
    assert missing == BLOCKED | PRINTED_ONLY


def test_no_script_is_filed_under_a_printing_code():
    assert not list(SCRIPT_DIR.glob("Re-*.lua"))


def test_engine_hard_codes_no_legacy_code():
    hits = [
        path.name
        for path in ENGINE.glob("*.py")
        if re.search(r"Re-\d{3}[CRHLS]", path.read_text(encoding="utf-8"))
        and path.name != "reprints.py"  # documents the Re-014H/PR-108 example
    ]
    assert not hits


def test_categories_printed_on_any_row_belong_to_every_printing():
    # 13-048H's own row lacks the XII that Re-079H/13-048H has.
    for code in ("13-048H", "Re-079H"):
        assert set(DB.get(code).categories) == {"FFT", "XII"}


def test_joined_categories_are_split():
    assert not [c.code for c in DB if any("&middot;" in x for x in c.categories)]


# -- decks ----------------------------------------------------------------


def _legacy_deck(codes, size=50):
    """``codes`` padded with one copy each of other Legacy cards."""
    used = {number for code in codes for number in DB.get(code).numbers}
    spare = [
        printing
        for printing, original in PAIRS.items()
        if not used & {printing, original} and not DB.get(printing).limit_break
    ]
    return list(codes) + spare[: size - len(codes)]


@pytest.mark.parametrize(
    "printing,original",
    [("Re-001H", "12-002H"), ("Re-014H", "PR-108"), ("Re-079H", "13-048H")],
)
def test_copy_limit_counts_both_printings_together(printing, original):
    allowed = _legacy_deck([printing, printing, original])
    assert deck_problems(allowed) == []
    assert len(validate_deck(allowed)) == 50
    over = _legacy_deck([printing, printing, original, original])
    problems = deck_problems(over)
    assert {problem.kind for problem in problems} == {"copy_limit"}
    assert any(original in problem.message for problem in problems)


def test_a_legacy_collection_deck_loads():
    codes = _legacy_deck([])
    cards = validate_deck(codes)
    assert [made.code for made in cards] == codes


# -- every printing plays like its original -----------------------------------


def _table(code):
    """A board on which most effects find something to do."""
    made = DB.get(code)
    game = new_game(attack_turn=True)
    for element in ("Fire", "Ice", "Wind", "Earth", "Lightning", "Water"):
        backup(game, f"My{element}", element=element, job="Standard Unit")
    cp(game, made.elements[0], 3)
    fwd(game, "Unit", job="Standard Unit", categories=("VII", "XIV"), power=9000)
    fwd(game, "Troupe", job="Morze's Soiree Member", categories=("VI", "V"))
    put(game, vanilla("Knight", job="Knight", element="Water"), dull=True)
    fwd(game, "Small", player=1, cost=2, power=4000)
    fwd(game, "Large", player=1, cost=6, power=12000)
    put(game, vanilla("Napper", element="Dark"), 1, dull=True)
    backup(game, "TheirBackup", player=1, cost=4)
    monster(game, "TheirMonster", player=1)
    for player in (0, 1):
        break_zone(
            game,
            vanilla(f"Lost{player}", cost=2, element="Earth", job="Knight"),
            vanilla(f"Spell{player}", card_type="Summon"),
            vanilla(f"Old{player}", card_type="Backup", categories=("VII",)),
            player=player,
        )
        to_hand(game, vanilla(f"Held{player}", cost=2), player)
        to_hand(game, vanilla(f"Kept{player}", cost=4, element="Ice"), player)
    deck(
        game,
        vanilla("Top", categories=("VI", "XIV", "XV"), job="Warrior of Light"),
        vanilla("Second", cost=1, job="Scion of the Seventh Dawn", element="Water"),
        vanilla("Third", card_type="Summon"),
        vanilla("Fourth", element="Lightning", job="Samurai", categories=("IV",)),
        vanilla("Fifth", element="Ice", job="Goblin", categories=("FFL",)),
    )
    damage(game, 0, 5)
    return game, made


def _outcome(code):
    """Play ``code`` through every path it has; return what happened."""
    game, made = _table(code)
    if made.card_type == "Summon":
        if made.elements[0] in ("Light", "Dark"):  # not payable by discards
            cp(game, "Fire", made.cost)
            play(game, made)
        else:
            cast(game, made)
    else:
        permanent = enter(game, made)
        settle(game)
        permanent.entered_turn = 0
        for number in (1, 2, 3, 4):
            to_hand(game, made)
            if game._owner_index(permanent) is None:
                break
            permanent.dull = False
            if ability_action(game, permanent, number) is not None:
                activate(game, permanent, number)
        forwards = game.state.players[0].forwards
        if permanent in forwards:
            permanent.dull = False
            attacking = Attack(forwards.index(permanent))
            if attacking in game.legal_actions():
                try:
                    game.apply(attacking)
                    settle(game)
                except IllegalAction:
                    pass
        if game._owner_index(permanent) is not None:
            break_now(game, permanent)
            settle(game)
    if made.ex_burst:
        ex_burst(game, code)
    sides = []
    for side in game.state.players:
        field = [
            (p.card.name, p.dull, p.frozen, p.damage, game.power_of(p))
            for p in (*side.forwards, *side.backups, *side.monsters)
        ]
        zones = [
            [c.name for c in zone]
            for zone in (side.hand, side.break_zone, side.damage_zone,
                         side.removed_from_game, side.deck[-6:])
        ]  # fmt: skip
        sides.append((field, zones))
    log = [line.replace(made.code, made.rules_code) for line in game.state.log]
    return sides, log


@pytest.mark.parametrize("printing,original", PAIRS.items())
def test_printing_plays_exactly_like_its_original(printing, original):
    sides, log = _outcome(printing)
    original_sides, original_log = _outcome(original)
    assert sides == original_sides
    assert log == original_log


# -- full games ---------------------------------------------------------------


def _decks():
    """The collection's 200 cards as four 50-card singleton decks."""
    codes = sorted(
        PAIRS,
        key=lambda code: (DB.get(code).elements[0], int(code[3:-1])),
    )
    return [codes[start::4] for start in range(4)]


@pytest.mark.parametrize("seed", range(6))
def test_seeded_games_with_legacy_decks_finish(seed):
    decks = _decks()
    pair = (decks[seed % 4], decks[(seed + 1) % 4])
    game = Game([deck_cards(codes) for codes in pair], seed=seed)
    game.play_out(HeuristicPaymentAgent(seed=seed), max_steps=20000)
    assert game.over
    assert game.state.winner in (0, 1)
