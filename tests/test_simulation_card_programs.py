"""Card scripts on the block (#128): the Lua reader, the compiler of programs, the rows
of field abilities, and cards that do what the engine makes them do."""

import collections
import copy
import random

import pytest

pytest.importorskip("pettingzoo")
pytest.importorskip("lupa")

from crystalvision.simulation.engine import abilities  # noqa: E402
from crystalvision.simulation.engine.abilities import ActivateAbility  # noqa: E402
from crystalvision.simulation.engine.actions import (  # noqa: E402
    Pass,
    PlayCard,
)
from crystalvision.simulation.engine.agents import RandomAgent  # noqa: E402
from crystalvision.simulation.engine.cards import load_card_database  # noqa: E402
from crystalvision.simulation.engine.clone import clone  # noqa: E402
from crystalvision.simulation.engine.flat import board, damage  # noqa: E402
from crystalvision.simulation.engine.flat import layout as at  # noqa: E402
from crystalvision.simulation.engine.flat import lua, play, shadow  # noqa: E402
from crystalvision.simulation.engine.flat.arrays import pointer  # noqa: E402
from crystalvision.simulation.engine.flat.bridge import Bridge  # noqa: E402
from crystalvision.simulation.engine.flat.printings import Printings  # noqa: E402
from crystalvision.simulation.engine.flat.programs import (  # noqa: E402
    Compiler,
    NoProgram,
)
from crystalvision.simulation.engine.replay import state_digest  # noqa: E402
from crystalvision.simulation.engine.rules import Game  # noqa: E402
from crystalvision.simulation.engine.scripting import get_registry  # noqa: E402
from crystalvision.simulation.engine.state import Permanent, Phase  # noqa: E402

CARDS = load_card_database().cards
A, ONE = ("name", "a"), ("number", 1)  # of the Lua reader


def _binary(operator, left, right):
    return ("binary", operator, left, right)


@pytest.fixture(autouse=True)
def on(monkeypatch):
    monkeypatch.setenv(play.SWITCH, "on")


# ----------------------------------------------------------------------
# Cards that are played
# ----------------------------------------------------------------------
@pytest.fixture(scope="module")
def payers():
    """Four Backups without a script for each Element, of different names."""
    found = collections.defaultdict(dict)
    for card in shadow.CardGames().payers:
        for element in card.elements:
            found[element].setdefault(card.name, card.code)
    return {element: list(codes.values())[:4] for element, codes in found.items()}


def _table(payers, element, mine=(), theirs=(), hand=(), broken=(), deck=()):
    """An environment in the first Main Phase of player 0, who can pay up to 8 CP of
    ``element``: with 4 Backups, and with 2 cards that are in hand after ``hand``. All
    Characters came in an earlier turn."""
    env = shadow.any_env(1)
    state = env.game.state
    state.turn, state.turn_player, state.phase = 9, 0, Phase.MAIN_1
    for player, codes in zip(state.players, ([*mine, *payers[element]], theirs)):
        for zone in shadow.FIELD.values():
            getattr(player, zone)[:] = []
        for code in codes:
            card = copy.copy(CARDS[code])
            zone = getattr(player, shadow.FIELD[card.card_type])
            zone.append(Permanent(card, entered_turn=3))
        player.hand[:] = [copy.copy(CARDS["1-016C"])] * (player is state.players[1])
        player.break_zone[:] = player.damage_zone[:] = []
    player = state.players[0]
    player.hand[:] = [copy.copy(CARDS[code]) for code in (*hand, *payers[element][:2])]
    player.break_zone[:] = [copy.copy(CARDS[code]) for code in broken]
    player.deck.extend(copy.copy(CARDS[code]) for code in deck)
    env.play_trusted()
    env._block_play = play.BlockPlay()
    return env


def _do(env, *actions, left=()):
    """Play the actions, then pass until the stack is empty, on the block and on the
    engine. Returns the new log lines. The block must play every step itself, except
    for the ``(step, reason)`` in ``left``."""
    game = env.game
    twin, before = clone(game), len(game.state.log)
    counts = env._block_play.counts = {}

    def both(action):
        if isinstance(action, (PlayCard, ActivateAbility)):
            action = RandomAgent(1).choose_payment(game, action)
        env._block_play.apply(game, action)
        twin.apply(action)
        assert state_digest(game) == state_digest(twin)
        assert game.legal_actions() == twin.legal_actions()

    for action in actions:
        both(action)
    while game.state.stack:
        both(Pass())
    assert {key for key in counts if key[1] != at.DONE} == set(left)
    return [line.split("] ", 1)[1] for line in game.state.log[before:]]


def _ability(env, code):
    """The action of the first activated ability of a card."""
    found = [a for a in env.game.legal_actions() if isinstance(a, ActivateAbility)]
    return next(a for a in found if a.ability_id == f"{code}:lua-activated")


PLAY = [PlayCard(0, None)]


@pytest.mark.parametrize(
    "element,table,actions,said",
    [
        pytest.param(
            "Lightning",
            {"theirs": ["1-055C"], "hand": ["1-123R"]},
            PLAY,
            ["1-055C breaks", "player_1 takes 1 damage (1)"],
            id="a card that does something as it leaves",
        ),
        pytest.param(
            "Wind",
            {"hand": ["1-077C"], "broken": ["1-160H", "1-141L"]},
            PLAY,
            ["1-160H is put onto the field"],
            id="a card of cost 2 from the Break Zone",
        ),
        pytest.param(
            "Wind",
            {"hand": ["1-079R"], "deck": ["1-082R"]},
            PLAY,
            ["1-082R is added to player_0's hand"],
            id="a search that finds a card",
        ),
        pytest.param(
            "Wind",
            {"hand": ["1-079R"]},
            PLAY,
            ["1-079R Nora - activated ability: searches; finds no matching card"],
            id="a search that finds none",
        ),
        pytest.param(
            "Water",
            {"mine": ["1-160H", "1-011C"], "hand": ["12-127C"]},
            PLAY,
            [
                "12-127C Steiner - activated ability: gives "
                f"{card} (Forward) +2000 power"
                for card in ("1-160H Gordon", "12-127C Steiner")
            ],
            id="one of two actions, for all Forwards there are",
        ),
        pytest.param(
            "Water",
            {"mine": ["1-214S"], "hand": ["1-170C", "1-172C"]},
            PLAY * 2,
            ["1-214S Yuna - activated ability: dulls 1-214S Yuna (Forward)"],
            id="twice something that happens once per turn",
        ),
        pytest.param(
            "Fire",
            {"theirs": ["2-129L"], "hand": ["1-004C"]},
            PLAY,
            [
                "1-004C Ifrit - activated ability: deals damage to 2-129L Cecil "
                "(Forward) [4000 requested; 0 applied]"
            ],
            id="damage that becomes 0",
        ),
        pytest.param(
            "Light",
            {"hand": ["1-183H"]},
            PLAY,
            ["11-128H breaks", "20-128H breaks", "25-103H breaks"],
            id="several Light Characters",
        ),
    ],
)
def test_a_card_does_what_the_engine_makes_it_do(payers, element, table, actions, said):
    env = _table(payers, element, **table)
    log = _do(env, *actions)
    assert [line for line in log if line in said] == said


def test_a_forward_that_breaks_later_in_the_turn(payers):
    """1-192S Cid Raines: if it breaks this turn, the opponent discards 1 card."""
    env = _table(payers, "Ice", theirs=["1-160H"], hand=["1-192S"])
    target = env.game.state.players[1].forwards[0]
    target.dull = True
    log = _do(env, *PLAY)
    assert log[-2:] == ["1-160H breaks", "player_1 discards 1-016C Tifa"]


@pytest.mark.parametrize("switch", ["on", "off"])
def test_a_search_takes_one_of_several_copies(payers, monkeypatch, switch):
    """#136: 3-049C Izana. No other copy may leave the deck or the hand, which holds as
    long as every copy of a card in a game is an object of its own."""
    monkeypatch.setenv(play.SWITCH, switch)
    game = Game([[CARDS["1-075C"]] * 50] * 2, seed=1)
    for player in game.state.players:
        assert len({id(card) for card in (*player.deck, *player.hand)}) == 50
    env = _table(payers, "Wind", hand=["3-049C", "1-075C"], deck=["1-075C"] * 3)
    player = env.game.state.players[0]
    if switch == "on":
        _do(env, *PLAY)
    else:
        paid = RandomAgent(1).choose_payment(env.game, PlayCard(0, None))
        env.game.apply(paid)
        while env.game.state.stack:
            env.game.apply(Pass())
    copies = [sum(c.code == "1-075C" for c in z) for z in (player.hand, player.deck)]
    assert copies == [2, 2]
    assert not any(card.code == "1-075C" for card in player.break_zone)


def test_an_ability_with_a_cost_puts_a_card_on_the_bottom(payers):
    env = _table(payers, "Water", mine=["1-169C"])
    player = env.game.state.players[0]
    top, second = player.deck[:2]
    _do(env, _ability(env, "1-169C"))
    assert player.deck[-1] is top and player.deck[0] is second
    assert player.backups[0].dull


# What the block leaves to the engine
def test_a_choice_that_triggers_an_ability(payers):
    """1-037H Kuja: when chosen by the opponent, they discard 1 card."""
    env = _table(payers, "Ice", theirs=["1-037H"], hand=["1-192S"])
    env.game.state.players[1].forwards[0].dull = True
    log = _do(env, *PLAY, left={(play.STEPS.index("rule processes"), at.LEFT_CHOSEN)})
    assert any(line.startswith("player_0 discards") for line in log)


def test_two_of_one_name_of_which_one_cannot_be_broken(payers):
    """They stay until another card enters, and the limits count again."""
    env = _table(payers, "Fire", mine=["1-160H", "1-160H"], hand=["1-016C"])
    player = env.game.state.players[0]
    player.forwards[0].cannot_break_turn = 9
    log = _do(env, *PLAY, left={(play.STEPS.index("actions"), at.LEFT_LIMIT)})
    assert log[-1] == "1-160H breaks"
    assert [each.card.code for each in player.forwards] == ["1-160H", "1-016C"]


@pytest.mark.parametrize("first", [0, 400, 800])
def test_every_scripted_card_can_be_checked(first):
    """A few of the games of the workload ``cards``."""
    checked = shadow.Shadow()
    shadow.play(checked, ["cards"], 12, first)
    assert checked.moves > 100
    assert not checked.failures


# ----------------------------------------------------------------------
# Field abilities as rows
# ----------------------------------------------------------------------
ROWS = (
    at.Q_POWERS,
    at.Q_KEYWORDS,
    at.Q_GRANTS,
    at.Q_PROTECTS,
    at.Q_DAMAGE,
    at.Q_OWN_COST,
    at.Q_COSTS,
)
CAUSES = {
    "battle": at.BY_NOTHING,
    "summon": at.BY_SUMMON,
    "ability": at.BY_ABILITY,
    "special": at.BY_SPECIAL,
}
EFFECTS = {"choose": at.NOT_CHOSEN, "break": at.NOT_BROKEN, "dull": at.NOT_DULLED}


class _Unknown(Exception):
    """The block would ask the engine."""


class _Answers:
    """What the rules on the block say about a game, next to the engine."""

    def __init__(self, game) -> None:
        self.game, self.bridge = game, Bridge()
        self.bridge.write(game)
        self.S = pointer(self.bridge.block)
        self.T = pointer(self.bridge.printings.table)
        self.flags = 0
        for seat in range(2):
            p = at.S_PLAYERS + seat * at.P_SIZE
            self.flags |= board.field_has(self.S, self.T, p, at.Q_FLAGS)
        self.field = [
            (permanent, board.find(self.S, self.bridge.uid(permanent)))
            for player in game.state.players
            for zone in shadow.FIELD.values()
            for permanent in getattr(player, zone)
        ]

    def compare(self, rng):
        """``(what, the block's answer, the engine's)`` for every question."""
        S, T, game, turn = self.S, self.T, self.game, self.game.state.turn
        for permanent, f in self.field:
            yield "power", lambda: board.power_of(S, T, f, self.flags), (
                game.power_of(permanent)
            )
            for bit, name in play.KEYWORDS.items():
                yield name, lambda: bool(board.has_keyword(S, T, f, bit, self.flags)), (
                    abilities.has_keyword(permanent, name, turn, game)
                )
            for source, s in rng.sample(self.field, 2):
                yield from self.against(permanent, f, source, s, rng)
        for seat, player in enumerate(game.state.players):
            p = at.S_PLAYERS + seat * at.P_SIZE
            for index in range(len(player.hand)):
                yield "cost", lambda: board.cost_of(S, T, p, index), (
                    play.cost_of(game, seat, index)
                )

    def against(self, permanent, f, source, s, rng):
        """What ``source`` can do to ``permanent``."""
        S, T, game = self.S, self.T, self.game
        seat = int(s >= at.S_PLAYERS + at.P_SIZE)
        summon = rng.random() < 0.3
        origin = at.FROM_BACKUP if source.is_backup else at.FROM_ABILITY
        by = source
        if summon:
            origin, by = at.FROM_SUMMON, rng.choice(SUMMONS)
        for name, effect in EFFECTS.items():
            yield name, lambda: bool(board.protected(S, T, f, effect, origin, seat)), (
                game.is_protected_from(permanent, name, by, seat)
            )
        kind = "summon" if summon else rng.choice(["battle", "ability", "special"])
        amount = rng.choice([1000, 5000, 8000, 12000])

        def becomes():
            if summon:
                damage.by_one(S, at.NONE, 0)
            else:
                damage.by_one(S, self.bridge.uid(source), self.bridge.code(source.card))
            return damage.becomes(S, T, f, amount, CAUSES[kind])

        before = permanent.damage, list(permanent.damaged_by)
        dealt = game.deal_damage(permanent, amount, None if summon else source, kind)
        permanent.damage, permanent.damaged_by[:] = before
        yield "damage", becomes, dealt


SUMMONS = [card for card in CARDS.values() if card.card_type == "Summon"]


@pytest.mark.python_engine  # C functions cannot be called one by one
def test_rows_say_what_the_engine_says(monkeypatch):
    """Power, keywords, protection, damage and costs on boards that suit each card
    with a row."""

    def ask(*_args):
        raise _Unknown

    monkeypatch.setattr(board, "ask", ask)
    games, table = shadow.CardGames(), Printings(get_registry())
    rng = random.Random(8)
    known, unknown, fired = 0, 0, collections.Counter()
    for card in games.scripted:
        q = table.number(card) * at.Q_SIZE
        if not any(table.table[q + row] for row in ROWS):
            continue
        game = games.env(card, rng).game
        for what, ours, theirs in _Answers(game).compare(rng):
            try:
                assert ours() == theirs, (card.code, what)
            except _Unknown:
                unknown += 1
                continue
            known += 1
            if what != "cost" and theirs:
                fired[what] += 1
    assert unknown < known / 20
    assert min(fired[name] for name in ("choose", "break", "dull", "Haste")) > 0


# ----------------------------------------------------------------------
# Programs
# ----------------------------------------------------------------------
@pytest.fixture(scope="module")
def table():
    return Printings(get_registry())


def _program(table, source, *path):
    return Compiler(table, source).handler(*path or ("on_enter",))


def _operations(table, node):
    """The operations of a chain of statements, by name."""
    names = {value: name for name, value in vars(at).items() if name.startswith("V_")}
    found = []
    while node:
        found.append(names[table.table[node + at.N_OP]])
        node = table.table[node + at.N_NEXT]
    return found


def test_a_script_becomes_statements(table):
    first, choices = _program(
        table,
        """
        local COST = 3
        local function target(ctx) return ctx:choose_opponent_forward(COST) end
        return { on_enter = function(ctx)
            local chosen = target(ctx)
            if chosen and chosen:power() > 5000 then chosen:dull() end
            return
        end }
        """,
    )
    assert _operations(table, first) == ["V_SET", "V_IF", "V_RETURN"]
    assert choices == 1


def test_an_empty_function_does_nothing(table):
    first, choices = _program(table, "return { on_enter = function() end }")
    assert _operations(table, first) == ["V_DO"]
    assert choices == 0


@pytest.mark.parametrize(
    "body,why",
    [
        ("while true do end", "The statement while"),
        ("local a, b = 1, 2", "Several variables at once"),
        ("local a = 1 a = ctx:source()", "a changes its type"),
        ("ctx:does_not_exist()", "ctx:does_not_exist"),
        ("ctx:source():does_not_exist()", "target:does_not_exist"),
        ("return unknown", "The name unknown"),
        ("ctx:draw(1, 2, 3, 4, 5)", "Too many arguments"),
        ("ctx:draw(1.5)", "The number 1.5"),
        ("for i = 1, 3 do ctx:draw(1) end", "The statement for"),
        ("ctx:draw(1) goto = 1", "goto"),
        ("local x = @", "@"),
    ],
)
def test_what_has_no_program(table, body, why):
    with pytest.raises(NoProgram) as error:
        _program(table, f"return {{ on_enter = function(ctx) {body} end }}")
    assert why in str(error.value)


def test_a_condition_must_not_do_anything(table):
    source = "return { condition = function(ctx) %s end }"
    good = Compiler(table, source % "return ctx:own_forward_count() > 1")
    assert _operations(table, good.test("condition")) == ["V_RETURN"]
    for body in ("ctx:draw(1) return true", "return ctx:choose_forward() ~= nil"):
        with pytest.raises(NoProgram):
            Compiler(table, source % body).test("condition")


def test_most_handlers_have_a_program(table):
    """What runs in Lua must not become more unnoticed."""
    for card in load_card_database().cards.values():
        table.number(card)
    assert sum(table.table[place] != 0 for place in table.places.values()) >= 739


# ----------------------------------------------------------------------
# Lua
# ----------------------------------------------------------------------
def test_the_reader_reads_every_script():
    for script in get_registry()._scripts.values():
        lua.parse(script.source)


@pytest.mark.parametrize(
    "source,read",
    [
        ("local a", ("local", ("a",), ())),
        ("a.b = 'x\\n'", ("set", ("index", A, ("string", "b")), ("string", "x\n"))),
        ("a[1] = 0x10", ("set", ("index", A, ("number", 1)), ("number", 16))),
        ("a:b{1}", ("do", ("method", A, "b", (("table", ((None, ONE),)),)))),
        ("a 's' -- why", ("do", ("call", A, (("string", "s"),)))),
        (
            "for i = 1, 2 do break end",
            ("for", "i", ONE, ("number", 2), ONE, (("break",),)),
        ),
        ("for i, a in a do end", ("in", ("i", "a"), A, ())),
        ("if a then else end", ("if", ((A, ()),), ())),
        ("while not a do end", ("while", ("not", A), ())),
        (
            "return 1 + 1 * -1 .. a .. a",
            (
                "return",
                (
                    _binary(
                        "..",
                        _binary("+", ONE, _binary("*", ONE, ("-", ONE))),
                        _binary("..", A, A),
                    ),
                ),
            ),
        ),
        (
            "return a or a and 1 == 1",
            ("return", (_binary("or", A, _binary("and", A, _binary("==", ONE, ONE))),)),
        ),
    ],
)
def test_the_reader(source, read):
    assert lua.parse(source) == (read,)


@pytest.mark.parametrize(
    "source",
    ["a", "local = 1", "if a then", "return {1 2}", "return '\\q'", "for i = 1 do end"],
)
def test_what_the_reader_refuses(source):
    with pytest.raises(lua.NotRead):
        lua.parse(source)


def test_a_value_is_read_like_its_source():
    value = {"kind": "Forward", "cost": [1, 2], "dull": False, "name": None}
    source = "return {kind = 'Forward', cost = {1, 2}, dull = false, name = nil}"
    assert lua.literal(value) == lua.parse(source)[0][1][0]
