"""The flat game state (#128): its layout, its rules, the bridge, the shadow check."""

import ast
import copy
import dataclasses
from array import array
from pathlib import Path

import pytest

pytest.importorskip("pettingzoo")
pytest.importorskip("lupa")

from crystalvision.simulation.engine import compiled, state  # noqa: E402
from crystalvision.simulation.engine.cards import load_card_database  # noqa: E402
from crystalvision.simulation.engine.flat import blocks  # noqa: E402
from crystalvision.simulation.engine.flat import declare  # noqa: E402
from crystalvision.simulation.engine.flat import layout as at  # noqa: E402
from crystalvision.simulation.engine.flat import messages, schema, shadow  # noqa: E402
from crystalvision.simulation.engine.flat.board import Board  # noqa: E402
from crystalvision.simulation.engine.flat.bridge import Bridge  # noqa: E402
from crystalvision.simulation.engine.flat.printings import (  # noqa: E402
    KEYS,
    NotFlat,
    Printings,
)
from crystalvision.simulation.engine.clone import clone, fingerprint  # noqa: E402
from crystalvision.simulation.engine.rules import Game  # noqa: E402
from crystalvision.simulation.engine.scripting import get_registry  # noqa: E402
from crystalvision.simulation.engine.state import Permanent  # noqa: E402
from crystalvision.simulation.learning import bench  # noqa: E402

FLAT = Path(blocks.__file__).parent


@pytest.fixture(scope="module")
def printings():
    return Printings(get_registry())


@pytest.fixture
def game():
    """A game in its first turn; both decks are 50 different real cards."""
    cards = [c for c in load_card_database().cards.values() if c.code[:2] == "1-"]
    return Game([cards[:50], cards[50:100]], seed=3)


def test_names_are_used_once_and_records_do_not_overlap():
    names = schema.layout()
    assert all(getattr(at, name) == value for name, value in names.items())
    with pytest.raises(ValueError, match="Used twice"):
        schema._merged({"A": 1}, {"A": 2})
    assert schema._fields("X_", "A", ("B", 3), "C") == {
        "X_A": 0,
        "X_B": 1,
        "X_C": 4,
        "X_SIZE": 5,
    }
    assert names["S_PLAYERS"] + 2 * names["P_SIZE"] == names["S_SIZE"]


def test_every_card_has_a_row(printings):
    """Also proves that no script key or handler is unknown to the table."""
    cards = list(load_card_database().cards.values())
    numbers = {printings.number(card) for card in cards}
    assert 0 not in numbers
    for card in cards[:200]:
        row = printings.number(card) * at.Q_SIZE
        assert printings.cards[printings.number(card)] == card
        assert printings.table[row + at.Q_POWER] == (card.power or 0)


def test_an_unknown_script_key_is_an_error(printings, monkeypatch):
    monkeypatch.delitem(KEYS, "must_attack")
    fresh = Printings(get_registry())
    with pytest.raises(KeyError, match="must_attack"):
        for card in load_card_database().cards.values():
            fresh.number(card)


# ----------------------------------------------------------------------
# The bridge
# ----------------------------------------------------------------------
@pytest.fixture
def busy(game):
    """The game with two cards of the active player on each field zone."""
    player = game.state.players[0]
    for zone in (player.forwards, player.backups, player.monsters):
        zone.extend([Permanent(player.deck.pop(0)) for _ in range(2)])
    return game


#: A value for every field of a permanent that is not the one it starts with
OTHER = {
    "int": 3,
    "int | None": 3,
    "bool": True,
    "str | None": "Fire",
    "list | None": [],
    "dict[str, int]": {"Fire": 3},
}


def _fields_of_a_permanent():
    """Names and types from the source; the compiled class has no annotations."""
    source = Path(state.__file__).read_text(encoding="utf-8")
    for node in ast.parse(source).body:
        if isinstance(node, ast.ClassDef) and node.name == "Permanent":
            return {
                item.target.id: ast.unparse(item.annotation)
                for item in node.body
                if isinstance(item, ast.AnnAssign)
            }


def _other(name, kind, permanent):
    if name == "must_block_attacker":
        return permanent
    if name == "damaged_by":
        return [(permanent.entered_turn + 1, permanent)]
    return [(1, None, 1)] if kind.startswith("list[") else OTHER[kind]


def test_every_field_of_a_permanent_is_in_the_block(busy):
    """The block has its value, or a flag that the core leaves alone."""
    busy.state.turn = 1
    permanent, other = busy.state.players[0].forwards
    flags = []
    for name, kind in _fields_of_a_permanent().items():
        if name == "card":
            continue
        ours = Bridge()
        before = ours.write(busy)[:]
        old = getattr(permanent, name)
        setattr(permanent, name, _other(name, kind, other))
        after = ours.write(busy)
        assert blocks.differences(before, after), name
        row = at.S_PLAYERS + at.P_FIELD + at.F_FLAGS
        rare = at.RARE | at.MINOR | at.GRANTED
        if after[row] & rare:
            flags.append(name)
        else:  # the value itself: it comes back
            game = clone(busy)
            theirs = Bridge()
            theirs.write(game)
            known = game.state.players[0].forwards
            changed = getattr(known[0], name)
            setattr(known[0], name, copy.copy(old))
            if name == "damaged_by":
                theirs.pairs = 0  # as if the core had added it
            theirs.read(game)
            assert getattr(known[0], name) == changed, name
        setattr(permanent, name, old)
        assert blocks.differences(before, ours.write(busy)) == []
    assert len(flags) == 19


def test_equal_states_have_equal_blocks(game):
    ours = Bridge()
    block = ours.write(game)[:]
    assert len(block) == at.S_SIZE
    assert blocks.differences(block, Bridge(ours).write(clone(game))) == []
    player = game.state.players[1]
    # The deck is stored bottom card first.
    top = at.S_PLAYERS + at.P_SIZE + at.P_DECK + len(player.deck) - 1
    assert ours.cards[block[top] // at.COPY] is player.deck[0]
    assert block[top] & at.PRINTING == ours.printings.number(player.deck[0])
    player.reveal("hand", [0], player.hand[:1])
    changed = blocks.differences(block, ours.write(game))
    assert len(changed) == 1 and changed[0].startswith("hand of 1")


def test_copies_of_a_card_are_told_apart():
    card = load_card_database().get("1-001H")
    game = Game([[card] * 50, [card] * 50], seed=1)
    ours = Bridge()
    block = ours.write(game)[:]
    hand = game.state.players[0].hand
    hand[0], hand[1] = hand[1], hand[0]
    changed = blocks.differences(block, ours.write(game))
    assert len(changed) == 1 and changed[0].startswith("hand of 0")


def test_uids_do_not_matter_but_what_they_mean_does(busy):
    ours = Bridge()
    first, second = busy.state.players[0].forwards
    busy.state.attacker = first
    before = ours.write(busy)[:]
    busy.state.attacker = second
    assert blocks.differences(before, ours.write(busy)) == [
        "S_ATTACKER: forwards 0 of 0 != forwards 1 of 0"
    ]


def test_reading_changes_only_what_is_different(busy):
    """Also what the block cannot say stays: a card seen by a player, a float
    from a script, and an attacker that has left the field."""
    player = busy.state.players[0]
    player.hand.reveal_to(1, player.hand[:2])
    player.deck.reveal_to(0, player.deck[-3:])
    player.forwards[0].damage = 3000.0
    player.forwards[0].temporary_keywords["Haste"] = 1
    busy.state.attacker = busy.state.party = None
    busy.state.party = [player.forwards.pop(), player.forwards[0]]
    busy.state.attacker = busy.state.party[0]
    before = fingerprint(busy)
    ours = Bridge()
    ours.write(busy)
    ours.read(busy)
    assert fingerprint(busy) == before
    assert isinstance(player.forwards[0].damage, float)


def test_reading_moves_the_same_objects(busy):
    """A block with zones, rows and references of another copy of the game."""
    ours = Bridge()
    ours.write(busy)
    player = busy.state.players[0]
    first, second = player.forwards
    drawn, backup = player.deck[0], player.backups[0]
    # As core.py would: draw, dull, break the first Forward, seen cards.
    p, block = at.S_PLAYERS, ours.block
    n = block[p + at.P_NDECK] = block[p + at.P_NDECK] - 1
    block[p + at.P_HAND + block[p + at.P_NHAND]] = (
        block[p + at.P_DECK + n] | at.SEEN << 1
    )
    block[p + at.P_NHAND] += 1
    row = p + at.P_FIELD
    block[p + at.P_BREAK] = block[row + at.F_CARD]
    block[p + at.P_NBREAK] = 1
    block[at.S_ATTACKER] = block[row + at.F_UID]
    block[row : row + at.F_SIZE] = block[row + at.F_SIZE : row + 2 * at.F_SIZE]
    block[p + at.P_NFIELD] = 1
    block[row + at.F_FLAGS] |= at.DULL
    block[row + at.F_MUST_BLOCK] = block[row + at.ZONE + at.F_UID]
    expected = block[:]
    ours.read(busy)
    assert player.hand[-1] is drawn and drawn not in player.deck[:1]
    assert player.hand.known_to(1) == {id(drawn)}
    assert player.forwards == [second] and player.forwards[0] is second
    assert player.break_zone[0] is first.card and busy.state.attacker is first
    assert second.dull and second.must_block_attacker is backup
    # The attacker has left, which another block says with 0.
    expected[at.S_ATTACKER] = 0
    assert blocks.differences(expected, Bridge(ours).write(busy)) == []


def test_reading_makes_new_permanents(busy):
    ours = Bridge()
    ours.write(busy)
    player, block = busy.state.players[0], ours.block
    card = player.hand[0]
    row = at.S_PLAYERS + at.P_FIELD + 2 * at.F_SIZE
    block[row : row + at.F_SIZE] = block[row - at.F_SIZE : row]
    block[row + at.F_CARD] = ours.codes[id(card)]
    block[row + at.F_UID] = block[at.S_NEXT_UID]
    block[row + at.F_ENTERED] = 7
    block[at.S_PLAYERS + at.P_NFIELD] = 3
    ours.read(busy)
    made = player.forwards[2]
    assert made.card is card and made.entered_turn == 7
    assert ours.permanents[block[at.S_NEXT_UID]] is made


def test_a_bridge_follows_the_card_scripts(game, monkeypatch):
    from crystalvision.simulation.engine import cards

    ours = Bridge()
    ours.write(game)
    table, codes = ours.printings, ours.codes
    ours.write(game)
    assert ours.printings is table and ours.codes is codes
    monkeypatch.setattr(cards, "_info_epoch", object())
    block = ours.write(game)
    assert ours.printings is not table
    card = block[at.S_PLAYERS + at.P_HAND]
    assert ours.printings.cards[card & at.PRINTING] == game.state.players[0].hand[0]


@pytest.mark.parametrize(
    "change, said",
    [
        (lambda game, player: player.hand.extend(player.deck * 3), "room for"),
        (lambda game, player: player.forwards.extend(player.forwards * 9), "room for"),
        (lambda game, player: setattr(player.forwards[0], "damage", 0.5), "number"),
        (lambda game, player: setattr(player.forwards[0], "damage", 1 << 31), "number"),
        (
            lambda game, player: player.forwards[0].damaged_by.append((9, None)),
            "another turn",
        ),
        (
            lambda game, player: setattr(
                game, "rules", dataclasses.replace(game.rules, cp_per_discard=3)
            ),
            "these rules",
        ),
    ],
)
def test_what_a_block_cannot_say_is_refused(busy, change, said):
    ours = Bridge()
    before = ours.write(clone(busy))[:]
    changed = clone(busy)
    change(changed, changed.state.players[0])
    with pytest.raises(NotFlat, match=said):
        ours.write(changed)
    # The bridge is as good as new.
    assert blocks.differences(before, ours.write(busy)) == []


@pytest.mark.skipif(compiled.active(), reason="C functions cannot be called one by one")
def test_an_overflow_is_reported_and_nothing_is_overwritten(game):
    from crystalvision.simulation.engine.flat import core

    block = Bridge().write(game)
    p = at.S_PLAYERS
    block[p + at.P_NDAMAGE] = at.DAMAGE_MAX
    before = block[:]
    core.put(block, p + at.P_NDAMAGE, p + at.P_DAMAGE, at.DAMAGE_MAX, 1)
    assert block[at.S_OVERFLOW] == 1
    before[at.S_OVERFLOW] = 1
    assert block == before


# ----------------------------------------------------------------------
# Real games
# ----------------------------------------------------------------------
@pytest.mark.parametrize("workload", ["random", "snapshot"])
def test_the_core_plays_like_the_engine(workload):
    bench.warm_up()
    checked = shadow.Shadow()
    shadow.play(checked, [workload], 1)
    lists = checked.results.pop("legal actions the same")
    assert checked.results["the same"] > 0.4 * checked.results.total()
    assert lists > 100


@pytest.mark.parametrize("workload", ["random_heur", "snapshot"])
def test_a_game_that_goes_to_the_block_and_back_is_the_same(workload):
    """Every decision, digest and random number of the whole game."""
    bench.warm_up()
    tasks = bench.tasks_for(workload, 1)
    plain = [bench._strip(bench.trace(task)) for task in tasks]
    checked = shadow.Shadow()
    with shadow.shadowed(checked):
        assert [bench._strip(bench.trace(task)) for task in tasks] == plain
    assert not checked.failures and checked.went_on > 100


class _Forgetful(Board):
    """A core that forgets the last card a player drew."""

    def play(self, code, cards=0):
        before = self.block[at.S_PLAYERS + at.P_NHAND]
        answer = super().play(code, cards)
        if self.block[at.S_PLAYERS + at.P_NHAND] > before:
            self.block[at.S_PLAYERS + at.P_NHAND] -= 1
        return answer


def test_the_shadow_check_notices_a_wrong_core():
    bench.warm_up()
    checked = shadow.Shadow()
    checked.board = _Forgetful
    with pytest.raises(shadow.Different, match="hand of 0"):
        shadow.play(checked, ["random"], 1)


def test_the_shadow_check_notices_a_wrong_bridge(monkeypatch):
    class Lazy:
        """A bridge that does not read damage (compiled, it has no subclasses)."""

        def __init__(self, like=None):
            vars(self)["real"] = Bridge(like and like.real)

        def __getattr__(self, name):
            return getattr(self.real, name)

        def __setattr__(self, name, value):
            setattr(self.real, name, value)

        def read(self, game):
            damage = [p.damage for p in game.state.players[0].forwards]
            self.real.read(game)
            for permanent, old in zip(game.state.players[0].forwards, damage):
                permanent.damage = old

    monkeypatch.setattr(shadow, "Bridge", Lazy)
    bench.warm_up()
    with pytest.raises(shadow.Different, match="forwards of 0"):
        shadow.play(shadow.Shadow(), ["random"], 2)


def test_an_unknown_log_entry_is_an_error(printings):
    block = array("i", bytes(4 * at.S_SIZE))
    block[at.S_NLOG] = 1
    block[at.S_LOG + at.L_CODE] = 9999
    with pytest.raises(ValueError, match="No words"):
        messages.lines(block, printings, ("A", "B"))


def test_the_core_only_uses_numbers():
    """What ``declare.declarations`` relies on: positional parameters, and only
    names of the schema besides its own."""
    source = (FLAT / "core.py").read_text(encoding="utf-8")
    functions = {n.name for n in ast.parse(source).body if hasattr(n, "name")}
    known = {*schema.layout(), *functions, "range"}
    for function in ast.parse(source).body:
        if not isinstance(function, ast.FunctionDef):
            continue
        local = {a.arg for a in function.args.args} | {
            n.id
            for n in ast.walk(function)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
        }
        used = {n.id for n in ast.walk(function) if isinstance(n, ast.Name)}
        assert used <= known | local, function.name
        texts = [
            n
            for n in ast.walk(function)
            if isinstance(n, ast.Constant) and not isinstance(n.value, int)
        ]
        assert len(texts) == (ast.get_docstring(function) is not None)
    declared = declare.declarations(source)
    assert "cdef int find(int* S, int uid) noexcept" in declared
    assert "cdef void say(int* S, int code, int a, int b, int c)" in declared
