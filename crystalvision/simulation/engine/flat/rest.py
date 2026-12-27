"""Games between two moves, as small as they get.

A running game takes about 130 KB: two blocks with room for the largest game there can
be, an object for every card, zone and permanent, and the lines of its log. Between two
moves a :class:`Resting` is enough, of a few KB: the numbers of the block as few bytes,
and what only the engine's objects hold. ``BlockPlay.rest`` makes one, and
``BlockPlay.wake`` a game from it that goes on as if nothing had happened.

Its objects are made of the block when somebody needs them (``Bridge.read``), and are
other ones than before: whoever looks at such a game must take it anew after each move.
"""

# ruff: noqa: F405
from __future__ import annotations

import copy
import random
import zlib
from array import array
from functools import lru_cache
from typing import Any

from ..rules import Game
from ..state import GameState, PlayerState
from .arrays import identity, number_size, octets, pointer, read_number, write_number
from .board import find
from .layout import *  # noqa: F403

#: Room for the bytes of one block. Each call takes one and gives it back.
BYTES: list[bytearray] = []
#: What does not fit into a block, or only a mark for it: such objects stay
UNSAID = RARE | MINOR | GRANTED | ABILITIES
LINES = 2048  # characters of a log that are compressed together
WORDS = 624  # that ``random.Random`` makes at a time
ROUNDS = 8  # so often, for a generator to be counted out


class Log:
    """The lines of a log, most of them compressed."""

    __slots__ = ("count", "packed", "last")

    def __init__(self) -> None:
        self.count = 0
        self.packed: tuple[bytes, ...] = ()
        self.last = ""  # the latest lines, each with a mark at its end

    def add(self, lines: list[str]) -> None:
        if not lines:
            return
        self.count += len(lines)
        self.last += "\0".join(lines) + "\0"
        if len(self.last) >= LINES:
            self.packed += (zlib.compress(self.last.encode(), 6),)
            self.last = ""

    def lines(self) -> list[str]:
        texts = [zlib.decompress(part).decode() for part in self.packed]
        lines = ("".join(texts) + self.last).split("\0")
        lines.pop()  # what follows the last mark
        return lines


class Resting:
    """What there is of a game between two moves."""

    __slots__ = (
        "game",
        "numbers",
        "printings",
        "printed",
        "cards",
        "kept",
        "bridge",
        "choices",
        "log",
        "lazy",
        "alone",
        "quiet",
        "draws",
        "choosers",
    )

    def __init__(self, game: Game) -> None:
        #: the game without its state: who chooses, random numbers, rules
        self.game = game
        self.numbers = b""  # the block
        self.printings: Any = None  # what the numbers of cards mean
        self.printed = b""  # the cards of the game (:func:`printed`)
        #: and themselves, if something that stays knows them: a list, and id -> number
        self.cards: tuple[list, dict] | None = None
        #: uid -> permanents of which the block does not say all
        self.kept: dict | None = None
        #: The objects themselves, for a game of which the block does not say all
        self.bridge: Any = None
        self.choices: Any = None  # codes as bytes, or a list from the engine
        self.log: Log | None = None
        self.lazy = self.alone = self.quiet = False
        self.draws = 0
        self.choosers: tuple = ()  # what ``BlockPlay.find_selectors`` has found


# ----------------------------------------------------------------------
# Random numbers
# ----------------------------------------------------------------------
class Drawn:
    """A ``random.Random`` of a certain seed after so many words were drawn from it. The
    generator itself takes 2.9 KB."""

    __slots__ = ("seed", "words")

    def __init__(self, seed: Any, words: int) -> None:
        self.seed = seed
        self.words = words

    def again(self) -> random.Random:
        made = random.Random(self.seed)
        if self.words:
            made.getrandbits(32 * self.words)
        return made


def drawn(rng: Any, seed: Any) -> Any:
    """What there is to remember of ``rng``, which began with ``seed``: itself, if it
    turns out to be another one."""
    if type(rng) is not random.Random or seed is None:
        return rng
    state = rng.getstate()
    for rounds in range(ROUNDS):
        words = (rounds - 1) * WORDS + state[1][WORDS]
        if words >= 0:
            found = Drawn(seed, words)
            if found.again().getstate() == state:
                return found
    return rng


def again(rng: Any) -> Any:
    """The generator that :func:`drawn` was given."""
    return rng.again() if type(rng) is Drawn else rng


# ----------------------------------------------------------------------
# Numbers
# ----------------------------------------------------------------------
def pack(block: array) -> bytes:
    """What ``block`` says of a game between two moves."""
    room = BYTES.pop() if BYTES else bytearray(5 * S_SIZE)
    size = carry(pointer(block), octets(room), octets(room), True)
    packed = bytes(room[:size])
    BYTES.append(room)
    return packed


def unpack(packed: bytes, printed: bytes, block: array) -> None:
    """The other way round. ``block`` is an empty one, ``printed`` says which cards the
    game has."""
    carry(pointer(block), octets(packed), octets(printed), False)


def carry(S, D, P, there) -> int:
    """All that matters in the block ``S`` to the bytes ``D``, or back. Returns how many
    bytes they are."""
    at = part(S, D, 0, 0, S_PARTY, there)
    at = part(S, D, at, S_PARTY + FIELD_MAX, S_STACK - S_PARTY - FIELD_MAX, there)
    at = part(S, D, at, S_PARTY, S[S_NPARTY], there)
    at = part(S, D, at, S_STACK, S[S_NSTACK] * E_SIZE, there)
    at = part(S, D, at, S_PENDING, S[S_NPENDING] * E_SIZE, there)
    at = part(S, D, at, S_CASTS, 2 * S[S_NCASTS], there)
    at = part(S, D, at, S_DEALT, 2 * S[S_NDEALT], there)
    at = part(S, D, at, S_WATCHES, S[S_NWATCHES] * WATCH_SIZE, there)
    for seat in range(2):
        p = S_PLAYERS + seat * P_SIZE
        at = part(S, D, at, p, P_DECK, there)
        at = cards(S, D, P, at, p + P_DECK, S[p + P_NDECK], there)
        at = cards(S, D, P, at, p + P_HAND, S[p + P_NHAND], there)
        at = cards(S, D, P, at, p + P_BREAK, S[p + P_NBREAK], there)
        at = cards(S, D, P, at, p + P_DAMAGE, S[p + P_NDAMAGE], there)
        at = cards(S, D, P, at, p + P_REMOVED, S[p + P_NREMOVED], there)
        for z in range(3):
            count = S[p + P_NFIELD + z] * F_SIZE
            at = part(S, D, at, p + P_FIELD + z * ZONE, count, there)
    return at


def part(S, D, at, start, count, there) -> int:
    for i in range(start, start + count):
        if there:
            at = write_number(D, at, S[i])
        else:
            S[i] = read_number(D, at)
            at += number_size(D, at)
    return at


def cards(S, D, P, at, start, count, there) -> int:
    """A zone of cards, two bytes for each: which card of the game it is, and who has
    seen it. ``P`` says which printing that is."""
    for i in range(start, start + count):
        if there:
            known = S[i] // COPY
            D[at], D[at + 1] = known & 255, known >> 8
        else:
            known = D[at] + (D[at + 1] << 8)
            place = 4 * (known % COPIES_MAX - 1)
            S[i] = known * COPY + (P[place] + (P[place + 1] << 8)) % COPY
        at += 2
    return at


# ----------------------------------------------------------------------
# Cards. Games share them: within one game two copies of a card are two objects, but
# another game may have the same two.
# ----------------------------------------------------------------------
@lru_cache(maxsize=256)
def same_codes(decks: tuple) -> tuple:
    """The codes of the cards in both decks: one object for all games that have them."""
    return decks


def printed(printings: Any, those: list) -> bytes:
    """Which cards ``those`` are, but for the first, which is None: for each its
    printing, and ``COPY`` times how many of the same come before it."""
    seen: dict[int, int] = {}
    found = []
    for card in those[1:]:
        number = printings.number(card)
        before = seen.get(number, 0)
        seen[number] = before + 1
        found.append((number + COPY * before).to_bytes(4, "little"))
    return b"".join(found)


def cards_of(printings: Any, known: bytes) -> tuple[list, dict]:
    """Such cards, and id(card) -> number as ``Bridge.code`` gives them."""
    copies: dict = printings.copies
    P = octets(known)
    those: list = [None]
    codes: dict = {}
    for i in range(len(known) // 4):
        at = 4 * i
        entry = P[at] + (P[at + 1] << 8) + (P[at + 2] << 16) + (P[at + 3] << 24)
        card = copies.get(entry)
        if card is None:
            card = printings.cards[entry % COPY]
            if entry >= COPY:
                card = copy.copy(card)
            copies[entry] = card
        those.append(card)
        codes[identity(card)] = entry % COPY + COPY * (i + 1)
    return those, codes


# ----------------------------------------------------------------------
# What a block does not say
# ----------------------------------------------------------------------
def unsaid(block: array) -> bool:
    """Whether the block only has marks for something in the game."""
    S = pointer(block)
    if S[S_TURN_EFFECTS] or S[S_END_EFFECTS]:
        return True
    for i in range(S[S_NSTACK]):
        if S[S_STACK + i * E_SIZE + E_KIND] == OPAQUE:
            return True
    for i in range(S[S_NPENDING]):
        if S[S_PENDING + i * E_SIZE + E_KIND] == OPAQUE:
            return True
    for seat in range(2):
        for z in range(3):
            p = S_PLAYERS + seat * P_SIZE
            f = p + P_FIELD + z * ZONE
            for _ in range(S[p + P_NFIELD + z]):
                if S[f + F_FLAGS] & UNSAID:
                    return True
                f += F_SIZE
    return False


def noted(block: array) -> list[int]:
    """The uids of permanents whose lists say more than the block."""
    S, found = pointer(block), []
    for seat in range(2):
        for z in range(3):
            p = S_PLAYERS + seat * P_SIZE
            f = p + P_FIELD + z * ZONE
            for _ in range(S[p + P_NFIELD + z]):
                if S[f + F_FLAGS] & NOTED:
                    found.append(S[f + F_UID])
                f += F_SIZE
    return found


def absent(block: array) -> list[int]:
    """The uids of permanents that have left the field, but that something is about."""
    S, found = pointer(block), []
    refer(S, S[S_ATTACKER], found)
    refer(S, S[S_BLOCKER], found)
    for i in range(S[S_NPARTY]):
        refer(S, S[S_PARTY + i], found)
    for i in range(2 * S[S_NDEALT]):
        refer(S, S[S_DEALT + i], found)
    for i in range(S[S_NWATCHES]):
        refer(S, S[S_WATCHES + i * WATCH_SIZE], found)
        refer(S, S[S_WATCHES + i * WATCH_SIZE + 2], found)
    for i in range(S[S_NSTACK]):
        refer_all(S, S_STACK + i * E_SIZE, found)
    for i in range(S[S_NPENDING]):
        refer_all(S, S_PENDING + i * E_SIZE, found)
    for seat in range(2):
        for z in range(3):
            p = S_PLAYERS + seat * P_SIZE
            f = p + P_FIELD + z * ZONE
            for _ in range(S[p + P_NFIELD + z]):
                refer(S, S[f + F_MUST_BLOCK], found)
                f += F_SIZE
    return found


def refer_all(S, e, found: list) -> None:
    """The permanents of an entry of the stack."""
    refer(S, S[e + E_UID], found)
    for i in range(S[e + E_NCHOSEN]):
        refer(S, S[e + E_CHOSEN + 2 * i], found)
    v = e + E_EVENT
    if S[v + EV_WHAT]:
        refer(S, S[v + EV_UID], found)
        for i in range(S[v + EV_NMEMBERS]):
            refer(S, S[v + EV_MEMBERS + i], found)
        if S[v + EV_WHAT] == EVENT_BLOCKS:
            refer(S, S[v + EV_CAUSER], found)


def refer(S, uid, found: list) -> None:
    if uid > 0 and not find(S, uid) and uid not in found:
        found.append(uid)


# ----------------------------------------------------------------------
# Objects
# ----------------------------------------------------------------------
def empty_state(names: tuple[str, str]) -> GameState:
    """The state of a game in which there is nothing yet."""
    return GameState([PlayerState(names[0]), PlayerState(names[1])], turn=0)
