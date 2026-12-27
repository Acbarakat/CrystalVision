"""The players' part of the text that a state digest hashes (``digest.py``), for a
game that is played on a block.

Most of a game stays the same from one digest to the next. The block says what does:
the text of a zone, or of a permanent, is only written again if its numbers changed.
"""

# ruff: noqa: F405
from __future__ import annotations

from array import array

from ..digest import PermanentText, codes_text, tuple_text
from ..rules import Game
from ..state import GameState, Permanent, PlayerState
from .arrays import copy_player, equal, pointer, same_player
from .bridge import Bridge
from .layout import *  # noqa: F403
from .printings import Printings

#: The row of a permanent with one of these does not say everything about it.
MORE = GRANTED | RARE | MINOR | NOTED | ABILITIES
#: Where the cards of a player are: how many, and the first
CARDS = (
    (P_NDECK, P_DECK),
    (P_NHAND, P_HAND),
    (P_NBREAK, P_BREAK),
    (P_NDAMAGE, P_DAMAGE),
    (P_NREMOVED, P_REMOVED),
)


class Texts:
    """The texts of the players of one game, as they were the last time."""

    __slots__ = ("printings", "seen", "zones", "rows", "writers", "players", "dealt")

    def __init__(self, printings: Printings) -> None:
        self.printings = printings  # what the numbers of cards mean
        self.seen = array("i", bytes(4 * S_SIZE))  # the block then
        #: By seat: the text of each zone; for each zone of the field, that of each row
        #: in ``seen``, or None if it may change while the row does not, and who wrote
        #: it; and the text of all together, None if it may change like that
        self.zones: list[list] = [[None] * 8, [None] * 8]
        self.rows: list[list] = [[[], [], []], [[], [], []]]
        self.writers: list[list] = [[[], [], []], [[], [], []]]
        self.players: list = [None, None]
        self.dealt: set = set()  # uids of those that had taken damage in the turn

    def both(self, game: Game, bridge: Bridge) -> str:
        """What ``digest.game_text`` says of the players. The objects of ``game`` and
        the block are both up to date."""
        S, B = pointer(bridge.block), pointer(self.seen)
        state: GameState = game.state
        before, dealt = self.dealt, set()
        for i in range(S[S_NDEALT]):
            dealt.add(S[S_DEALT + 2 * i])
        self.dealt, both = dealt, []
        dealt = dealt | before  # what they took may be others than before
        for seat in range(2):
            player: PlayerState = state.players[seat]
            p = S_PLAYERS + seat * P_SIZE
            text = self.players[seat]
            if text is None or dealt or not same_player(S, B, p) or odd(S, p, player):
                text = self.one(S, B, p, player, dealt, seat)
                copy_player(B, S, p)
                plain = not odd(S, p, player)
                self.players[seat] = text if plain else None
            both.append(text)
        return tuple_text(both)

    def one(self, S, B, p, player: PlayerState, dealt, seat) -> str:
        texts, rows, writers = self.zones[seat], self.rows[seat], self.writers[seat]
        zones = (
            player.deck,
            player.hand,
            player.break_zone,
            player.damage_zone,
            player.removed_from_game,
        )
        for w in range(5):
            count, start = CARDS[w]
            n = S[p + count]
            if texts[w] is None or n != B[p + count] or not equal(S, B, p + start, n):
                texts[w] = codes_text(zones[w])
        for z, zone in enumerate((player.forwards, player.backups, player.monsters)):
            texts[5 + z] = field_text(
                S, B, p + P_FIELD + z * ZONE, zone, rows[z], writers[z], dealt
            )
        return tuple_text([repr(player.name), *texts])


def field_text(S, B, f, zone, rows: list, writers: list, dealt: set) -> str:
    """The text of a zone of the field, whose first row is at ``f``."""
    texts, n = [], 0
    for item in zone:
        permanent: Permanent = item
        if n == len(rows):
            rows.append(None)
            writers.append(PermanentText())
        text = rows[n]
        if (
            text is None
            or not equal(S, B, f, F_SIZE)
            or not whole(permanent)
            or S[f + F_UID] in dealt
        ):
            writer: PermanentText = writers[n]
            text = writer.of(permanent)
            plain = whole(permanent) and not S[f + F_FLAGS] & MORE
            rows[n] = text if plain else None
        texts.append(text)
        f += F_SIZE
        n += 1
    return tuple_text(texts)


def odd(S, p, player: PlayerState) -> bool:
    """Whether a permanent of the player may change while its row stays the same."""
    for z, zone in enumerate((player.forwards, player.backups, player.monsters)):
        f = p + P_FIELD + z * ZONE
        for item in zone:
            permanent: Permanent = item
            if S[f + F_FLAGS] & MORE or not whole(permanent):
                return True
            f += F_SIZE
    return False


def whole(permanent: Permanent) -> bool:
    """Whether its numbers are ints. A script can make them floats, which are the
    same numbers in the block but not as text."""
    override = permanent.power_override
    return (
        type(permanent.damage) is int
        and type(permanent.power_bonus) is int
        and (override is None or type(override) is int)
    )
