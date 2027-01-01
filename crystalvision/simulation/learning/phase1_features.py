"""Phase 1 features: Phase 0's 21 features + 216 hand counts + 3 deck features.

Layout (240 entries):

* ``[0:21]``    the Phase 0 features (:mod:`.features`), so Phase 0 weights
  load straight into the first block.
* ``[21:237]``  ``hand_<code>``: the acting seat's Hand after the action,
  one count per Opus I code (216 codes), scaled by 1/3 (max copies). For
  ``PlayCard`` / ``DiscardOne`` the chosen card is removed, so this block
  differs between actions and is how the linear learner picks *which*
  card to play or keep. For every other action it equals the current Hand
  (it then only carries state value).
* ``[237:240]`` deck features: ``my_deck_frac`` and ``opp_deck_frac``
  (cards left / 50) and ``opp_hand_summons_x_attack``: the number of
  Summons in the opponent's Hand that the seat may know under its reveal
  mode (``opponent_hand_known``), / 5, set only on attack and party-attack
  actions. Under "forget" it is always 0; under "persist" it counts the
  Summons the engine records as legally seen and still in that Hand
  (CR 7.4); under "all" it reads the full opponent Hand. It is the only
  feature through which opponent-Hand knowledge reaches the policy.

A linear Q ranks actions only by features that differ between actions,
so pure state features (deck fractions, non-play hand counts) shape the
value estimate, not the argmax.
"""

# ruff: noqa: F405
from __future__ import annotations

from array import array
from functools import lru_cache
from typing import TYPE_CHECKING

from .lazy import np
from .scores import zeros

from ..engine.actions import Attack, PartyAttack, PlayCard
from ..engine.flat.arrays import pointer
from ..engine.flat.layout import *  # noqa: F403
from ..envs.pettingzoo import (
    DiscardOne,
    PartyAdd,
    PartyDeclare,
    PartyStart,
    opponent_hand_known,
)
from .decks import DECK_SIZE, OPUS_PREFIX
from .features import (
    FEATURE_NAMES,
    FEATURE_SIZE,
    action_rows,
    fill_rows,
    state_values,
)

if TYPE_CHECKING:
    from ..engine.rules import Game


@lru_cache(maxsize=1)
def opus1_codes() -> tuple[str, ...]:
    from ..engine.cards import load_card_database

    return tuple(
        sorted(c.code for c in load_card_database() if c.code.startswith(OPUS_PREFIX))
    )


HAND_START = FEATURE_SIZE
HAND_SIZE = 216
DECK_START = HAND_START + HAND_SIZE
DECK_FEATURES = ("my_deck_frac", "opp_deck_frac", "opp_hand_summons_x_attack")


def phase1_feature_names() -> tuple[str, ...]:
    codes = opus1_codes()
    if len(codes) != HAND_SIZE:
        raise RuntimeError(f"expected {HAND_SIZE} Opus I codes, got {len(codes)}")
    return FEATURE_NAMES + tuple(f"hand_{c}" for c in codes) + DECK_FEATURES


@lru_cache(maxsize=1)
def _code_index() -> dict[str, int]:
    return {code: i for i, code in enumerate(opus1_codes())}


PHASE1_FEATURE_SIZE = DECK_START + len(DECK_FEATURES)

# Actions that carry ``opp_hand_summons_x_attack``.
ATTACK_ACTIONS = (Attack, PartyAttack, PartyStart, PartyAdd, PartyDeclare)


class Phase1Featurizer:
    """Builds phi(s, a) for one decision; shares the per-decision work."""

    def __init__(self, game: Game, seat: int, reveal_mode: str) -> None:
        self.game = game
        self.seat = seat
        state = game.state
        mine = state.players[seat]
        theirs = state.players[1 - seat]
        index = _code_index()
        self.hand_slots = [index.get(card.code) for card in mine.hand]
        counts: dict = {}
        for slot in self.hand_slots:
            if slot is not None:
                counts[slot] = counts.get(slot, 0.0) + 1.0
        self.hand_values = {slot: count / 3.0 for slot, count in counts.items()}
        known = opponent_hand_known(game, seat, reveal_mode)
        self.summons = len([c for c in known if c.card_type == "Summon"]) / 5.0
        self.deck = (len(mine.deck) / DECK_SIZE, len(theirs.deck) / DECK_SIZE)
        self.base = state_values(game, seat)

    def phi(self, action) -> np.ndarray:
        return self.phis((action,))[0]

    def phis(self, actions) -> np.ndarray:
        """phi(s, a) of every action, one per row."""
        return np.asarray(self.rows(actions))

    def rows(self, actions) -> memoryview:
        """:meth:`phis` without numpy."""
        out = zeros(len(actions), PHASE1_FEATURE_SIZE)
        rows = action_rows(self.game, self.seat, actions, self.base)
        _fill(out, rows, actions, self)
        return out


def _fill(out, rows: list, actions, featurizer: Phase1Featurizer) -> None:
    """Write the features that are not 0 into ``out``."""
    hand = featurizer.hand_values
    mine, theirs = featurizer.deck
    row = 0
    for action, phi in zip(actions, rows):
        column = 0
        for value in phi:
            if value:
                out[row, column] = value
            column += 1
        out[row, DECK_START] = mine
        out[row, DECK_START + 1] = theirs
        for slot, value in hand.items():
            out[row, HAND_START + slot] = value
        if isinstance(action, (PlayCard, DiscardOne)):
            slot = featurizer.hand_slots[action.hand_index]
            if slot is not None:
                out[row, HAND_START + slot] = hand[slot] - 1.0 / 3.0
        elif isinstance(action, ATTACK_ACTIONS):
            out[row, DECK_START + 2] = featurizer.summons
        row += 1


# ----------------------------------------------------------------------
# The same from the numbers of ``env.facts``
# ----------------------------------------------------------------------
UNKNOWN, NOT_THERE = -2, -1
#: The printing table that was asked last, and the place of each of its cards among the
#: hand features: NOT_THERE for a card of another set, UNKNOWN until it is looked up
_slots: tuple[object, array] = (None, array("i"))


def slots_of(printings) -> array:
    global _slots
    if _slots[0] is not printings:
        _slots = printings, array("i", [UNKNOWN]) * PRINTINGS_MAX
    return _slots[1]


def fill_cards(out, facts: array, printings) -> None:
    """The features from ``HAND_START`` on, as :func:`_fill` writes them, into ``out``,
    where they are all 0."""
    X, slots = pointer(facts), pointer(slots_of(printings))
    n, hand = X[X_NCHOICES], X[X_NHAND]
    for i in range(hand):
        printing = X[X_CARDS + i]
        if slots[printing] == UNKNOWN:
            code = printings.cards[printing].code
            slots[printing] = _code_index().get(code, NOT_THERE)
        X[X_CARDS + i] = slots[printing]
    for i in range(hand):
        slot, count = X[X_CARDS + i], 0
        for j in range(hand):
            count += X[X_CARDS + j] == slot
        if slot != NOT_THERE:
            for row in range(n):
                out[row, HAND_START + slot] = count / 3.0
    full = float(DECK_SIZE)
    mine, theirs = X[X_MY_DECK] / full, X[X_THEIR_DECK] / full
    w = X_SIZE
    for row in range(n):
        out[row, DECK_START] = mine
        out[row, DECK_START + 1] = theirs
        kind = X[w + W_KIND]
        if kind == DO_PLAY or kind == DO_DISCARD:
            slot = X[X_CARDS + X[w + W_INDEX]]
            if slot != NOT_THERE:
                out[row, HAND_START + slot] -= 1.0 / 3.0
        elif kind == DO_ATTACK or kind == DO_PARTY:
            out[row, DECK_START + 2] = X[X_SUMMONS] / 5.0
        w += W_SIZE


def decision_phis(env, seat: int) -> np.ndarray:
    """phi(s, a) of every current action of ``env``, one per row."""
    return np.asarray(phi_rows(env, seat))


def phi_rows(env, seat: int) -> memoryview:
    """:func:`decision_phis` without numpy."""
    facts = env.facts(seat)
    if facts is None:
        featurizer = Phase1Featurizer(env.game, seat, env.reveal_modes[seat])
        return featurizer.rows(env.legal_actions)
    out = zeros(facts[X_NCHOICES], PHASE1_FEATURE_SIZE)
    fill_rows(out, facts)
    fill_cards(out, facts, env.printings)
    return out
