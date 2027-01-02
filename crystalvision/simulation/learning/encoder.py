"""Seat-safe entity encoder for the search-distillation network (issue #122).

:func:`encode_decision` turns one decision of the base-action env into plain
numpy arrays that a set/transformer network can read. It is a pure function
of what the deciding seat may know under ``reveal=forget``:

* its own Hand (card by card), every field permanent of both seats (with
  dull, frozen, damage, current power, keywords, attacking/blocking), the
  stack, and the public zones (Break Zones, Damage Zones, Removed From Game);
* the *multiset* of its own remaining Main Deck (its own decklist minus every
  card it can see), which does not depend on the deck order;
* counts only for the opponent's Hand and Main Deck.

It never reads the opponent's Hand or Main Deck contents, the deck order, the
log, ``reveal_log`` or ``card_log``. ``tests/test_simulation_distill_encoder.py``
checks that the encoding is unchanged when every hidden card is redealt
(``ismcts.determinize``) and when the true hidden arrangement is permuted.

Cards are described by **features from the card database**, not by a card-ID
one-hot: type, cost, power, Elements, printed keywords, EX Burst and the other
flags, hashed Job and Category buckets, text-derived tags and the reviewed
target-polarity table (``engine/target_polarity.json``). An unseen card (a new
set) therefore gets a meaningful input.

Layout of one encoded decision (all ``float32`` unless stated):

``codes`` (list of str) / ``zones`` (int8 ``[E]``) / ``dyn`` (``[E, DYN_SIZE]``)
    One row per *entity*: own Hand cards, field permanents of both seats and
    stack objects. ``codes`` index the card-feature table
    (:func:`card_features`); ``zones`` are indices into :data:`ENTITY_ZONES`.
``pools`` (``[POOL_COUNT, CARD_SIZE + 1]``)
    Mean card features and size of each pooled public zone
    (:data:`POOL_ZONES`), including the deciding seat's own remaining deck.
``scalars`` (``[SCALAR_SIZE]``)
    Counts, damage, phase, step, turn, first player, stack and env-level
    sub-step progress (:data:`SCALAR_NAMES`).
``act_type`` (int8 ``[A]``) / ``act_src`` / ``act_tgt`` (int16 ``[A]``) / ``act_feats`` (``[A, ACTION_SIZE]``)
    One row per legal action: its type (:data:`ACTION_TYPES`), the entity it
    plays/attacks with/blocks with/activates (``act_src``) and the entity it
    targets (``act_tgt``), ``-1`` when none, plus a few action scalars.

Everything here is numpy only; torch is not needed to encode.

If a game is played on its block, and nobody has asked for the list of legal actions,
the same arrays are made of ``env.position(seat)`` (``engine/flat/facts.py``), without
looking at the objects of the game. They then come packed, in a :class:`Position`, which
can be read like the dict.
"""

# ruff: noqa: F405

from __future__ import annotations

import json
import re
import zlib
from array import array
from functools import lru_cache
from operator import attrgetter
from typing import TYPE_CHECKING

from .lazy import np

from ..engine.sha import sha256
from ..engine.abilities import ActivateAbility, has_keyword
from ..engine.actions import Attack, Block, EndTurn, Pass, PlayCard
from ..engine.flat.arrays import floats, pointer, shorts, signs
from ..engine.flat.layout import *  # noqa: F403
from ..engine.state import Phase, Step
from ..envs.pettingzoo import (
    DiscardOne,
    PartyAdd,
    PartyDeclare,
    PartyStart,
    first_player_of,
)

if TYPE_CHECKING:
    from ..engine.rules import Game
    from ..engine.state import PlayerState

ENCODER_VERSION = 1

CARD_TYPES = ("Forward", "Backup", "Summon", "Monster")
ELEMENTS = ("Fire", "Ice", "Wind", "Earth", "Lightning", "Water", "Light", "Dark")
KEYWORDS = ("Haste", "Brave", "First Strike", "Back Attack")
COST_BINS = 8  # cost 0..6, then 7+
JOB_BUCKETS = 16
CATEGORY_BUCKETS = 16
POLARITIES = ("harmful", "beneficial", "mixed", "none")

# Text-derived tags: a regular expression over the lower-cased printed text
# (markup removed). They describe what a card does, so a new card with the
# same kind of effect gets the same tags.
TEXT_TAGS = (
    ("damage_effect", r"deals? (?:it |them |each of them )?\d+ damage"),
    ("damage_opponent", r"damage to (?:your )?opponent"),
    ("break_effect", r"\bbreak (?:it|them|all|\d|up to|the)\b"),
    ("dull_effect", r"\bdull (?:it|them|all|\d|up to)\b"),
    ("freeze", r"\bfreeze\b"),
    ("bounce", r"return .{0,80}? to (?:its|their) owner'?s'? hands?"),
    ("draw", r"\bdraw (?:\d+|a) cards?"),
    ("search", r"\bsearch for\b"),
    ("power_up", r"gains? \+\d+ power"),
    ("power_down", r"-\d+ power|loses? \d+ power"),
    ("cannot_block", r"cannot block"),
    ("cannot_be_blocked", r"cannot be blocked"),
    ("activate_effect", r"\bactivate (?:it|them|all|\d|up to)\b"),
    ("remove_from_game", r"remove .{0,80}? from the game"),
    ("play_onto_field", r"play .{0,80}? onto the field"),
    ("discard", r"\bdiscard"),
    ("protect", r"cannot be broken|cannot be chosen|cannot be returned"),
    ("enters_trigger", r"when .{0,60}? enters the field"),
    ("attack_trigger", r"when .{0,60}? attacks"),
    ("leaves_trigger", r"put from the field into the break zone|leaves the field"),
    ("party", r"\bparty\b"),
    ("mass_effect", r"\ball (?:the )?(?:forwards|characters|backups)\b"),
    ("cost_reduce", r"cost .{0,40}?reduced|reduce the cost"),
    ("opponent_controls", r"opponent controls"),
    ("you_control", r"you control"),
    ("grants_keyword", r"gains? (?:haste|brave|first strike)"),
    ("break_zone", r"break zone"),
    ("damage_zone", r"damage zone"),
)
_TAG_PATTERNS = tuple((name, re.compile(pattern)) for name, pattern in TEXT_TAGS)
# Raw-text tags (the cost symbols are not ASCII and are not lower-cased).
RAW_TAGS = (
    ("action_ability", r"》\s*:"),
    ("dull_cost", r"《ダル》|《Dull》"),
)
_RAW_PATTERNS = tuple((name, re.compile(pattern)) for name, pattern in RAW_TAGS)
_MARKUP = re.compile(r"\[\[/?[a-z]*\]\]|<[^>]+>")

CARD_FEATURE_NAMES = (
    *(f"type_{name.lower()}" for name in CARD_TYPES),
    "cost",
    *(f"cost_bin_{k}" for k in range(COST_BINS)),
    "power",
    *(f"element_{name.lower()}" for name in ELEMENTS),
    "multi_element",
    "light_or_dark",
    "ex_burst",
    "generic",
    "limit_break",
    "special_ability",
    "crystal_effect",
    *(f"keyword_{name.lower().replace(' ', '_')}" for name in KEYWORDS),
    *(f"job_{k}" for k in range(JOB_BUCKETS)),
    *(f"category_{k}" for k in range(CATEGORY_BUCKETS)),
    *(f"tag_{name}" for name, _ in TEXT_TAGS),
    *(f"tag_{name}" for name, _ in RAW_TAGS),
    "has_polarity",
    *(f"polarity_{name}" for name in POLARITIES),
)
CARD_SIZE = len(CARD_FEATURE_NAMES)

# Entities: one row each.
ENTITY_ZONES = (
    "own_hand",
    "own_forward",
    "own_backup",
    "own_monster",
    "opp_forward",
    "opp_backup",
    "opp_monster",
    "stack_own",
    "stack_opp",
)
ZONE_INDEX = {name: index for index, name in enumerate(ENTITY_ZONES)}
_FIELD_ZONES = ("forwards", "backups", "monsters")
DYN_NAMES = (
    "dull",
    "frozen",
    "damage",
    "power_now",
    "power_delta",
    "entered_this_turn",
    "attacked_this_turn",
    "haste_now",
    "brave_now",
    "first_strike_now",
    "attacking",
    "blocking",
    "temporary_forward",
    "is_forward",
    "skip_next_activation",
    "stack_summon",
    "stack_ability",
    "stack_trigger",
    "stack_special",
    "stack_depth",
    "has_legal_action",
)
DYN_SIZE = len(DYN_NAMES)
_DYN = {name: index for index, name in enumerate(DYN_NAMES)}

# Pooled public zones: mean card features + size.
POOL_ZONES = (
    "own_deck",
    "own_break_zone",
    "opp_break_zone",
    "own_damage_zone",
    "opp_damage_zone",
    "own_removed",
    "opp_removed",
)
POOL_COUNT = len(POOL_ZONES)
POOL_SIZE = CARD_SIZE + 1

_PHASES = tuple(Phase)
_STEPS = tuple(Step)
SCALAR_NAMES = (
    "my_hand",
    "opp_hand",
    "my_deck",
    "opp_deck",
    "my_damage",
    "opp_damage",
    "my_break_zone",
    "opp_break_zone",
    "turn",
    "is_my_turn",
    "went_first",
    *(f"phase_{phase.value}" for phase in _PHASES),
    *(f"step_{step.value}" for step in _STEPS),
    "step_none",
    "stack_size",
    "hand_discard_pending",
    "party_forming",
    "party_picked",
    "discards_picked",
    "my_forwards",
    "opp_forwards",
    "my_backups",
    "opp_backups",
    "my_active_backups",
    "opp_active_backups",
    "my_hand_excess",
    "my_response_window",
    "bias",
)
SCALAR_SIZE = len(SCALAR_NAMES)
if (SCALAR_SIZE, DYN_SIZE) != (Y_NENTITIES, Z_SIZE - Z_DULL):
    raise ImportError("engine/flat/schema.py describes other positions")

ACTION_TYPES = (
    "PlayCard",
    "Attack",
    "PartyStart",
    "PartyAdd",
    "PartyDeclare",
    "Block",
    "ActivateAbility",
    "Pass",
    "EndTurn",
    "DiscardOne",
    "Other",
)
_ACTION_TYPE_INDEX = {name: index for index, name in enumerate(ACTION_TYPES)}
ABILITY_BUCKETS = 4
ACTION_FEATURE_NAMES = (
    "card_cost",
    "power_margin",
    "attack_x_opp_damage",
    "party_size",
    "end_turn_with_attack",
    *(f"ability_{k}" for k in range(ABILITY_BUCKETS)),
)
ACTION_SIZE = len(ACTION_FEATURE_NAMES)


def spec() -> dict:
    """Everything that defines the encoding (for checkpoints and datasets)."""
    return {
        "version": ENCODER_VERSION,
        "card_features": list(CARD_FEATURE_NAMES),
        "text_tags": [list(tag) for tag in TEXT_TAGS],
        "raw_tags": [list(tag) for tag in RAW_TAGS],
        "entity_zones": list(ENTITY_ZONES),
        "dyn": list(DYN_NAMES),
        "pool_zones": list(POOL_ZONES),
        "scalars": list(SCALAR_NAMES),
        "action_types": list(ACTION_TYPES),
        "action_features": list(ACTION_FEATURE_NAMES),
        "reveal": "forget",
    }


def spec_hash() -> str:
    raw = json.dumps(spec(), sort_keys=True, ensure_ascii=False).encode()
    return sha256(raw).hexdigest()


# ----------------------------------------------------------------------
# Card features
# ----------------------------------------------------------------------
def _bucket(text: str, buckets: int) -> int:
    """A stable (``PYTHONHASHSEED``-independent) hash bucket of ``text``."""
    return zlib.crc32(text.strip().lower().encode("utf-8")) % buckets


def _categories(card) -> list[str]:
    names: list[str] = []
    for value in card.categories:
        for part in re.split(r"&middot;|·", str(value)):
            part = part.strip()
            if part and part not in names:
                names.append(part)
    return names


def _polarity(code: str) -> str | None:
    from ..engine.polarity import load_table

    entry = load_table().get(code)
    return None if entry is None else entry.get("polarity")


def _card_features_uncached(card) -> np.ndarray:
    phi = np.zeros(CARD_SIZE, dtype=np.float32)
    at = 0

    def put(values) -> None:
        nonlocal at
        values = np.asarray(values, dtype=np.float32)
        phi[at : at + len(values)] = values
        at += len(values)

    put([card.card_type == name for name in CARD_TYPES])
    put([card.cost / 10.0])
    bins = np.zeros(COST_BINS, dtype=np.float32)
    bins[min(max(card.cost, 0), COST_BINS - 1)] = 1.0
    put(bins)
    put([card.power / 10000.0])
    put([name in card.elements for name in ELEMENTS])
    put(
        [
            len(card.elements) > 1,
            bool(set(card.elements) & {"Light", "Dark"}),
            card.ex_burst,
            card.multicard,
            card.limit_break,
            card.sability,
            card.crystal_effect,
        ]
    )
    put([card.has_keyword(name) for name in KEYWORDS])
    jobs = np.zeros(JOB_BUCKETS, dtype=np.float32)
    for job in re.split(r"[/,]", card.job or ""):
        if job.strip():
            jobs[_bucket(job, JOB_BUCKETS)] = 1.0
    put(jobs)
    categories = np.zeros(CATEGORY_BUCKETS, dtype=np.float32)
    for category in _categories(card):
        categories[_bucket(category, CATEGORY_BUCKETS)] = 1.0
    put(categories)
    raw = card.text or ""
    text = _MARKUP.sub(" ", raw).lower()
    put([bool(pattern.search(text)) for _name, pattern in _TAG_PATTERNS])
    put([bool(pattern.search(raw)) for _name, pattern in _RAW_PATTERNS])
    polarity = _polarity(card.code)
    put([polarity is not None, *(polarity == name for name in POLARITIES)])
    assert at == CARD_SIZE
    return phi


@lru_cache(maxsize=None)
def _card_features_by_value(key: tuple) -> np.ndarray:
    return _card_features_uncached(_KEY_CARDS[key])


_KEY_CARDS: dict = {}


def card_features(card) -> np.ndarray:
    """The static feature vector of a card (cached; read-only array)."""
    phi = card._features
    if phi is not None:
        return phi  # looked up before for this very card object
    key = (
        card.code,
        card.card_type,
        card.cost,
        card.power,
        card.elements,
        card.text,
        card.job,
        card.categories,
        card.ex_burst,
        card.multicard,
        card.limit_break,
        card.sability,
        card.crystal_effect,
    )
    if key not in _KEY_CARDS:
        _KEY_CARDS[key] = card
    phi = _card_features_by_value(key)
    phi.flags.writeable = False
    object.__setattr__(card, "_features", phi)  # not a dataclass field
    return phi


class CardTable:
    """Card code -> row of a feature table (grows as new codes appear)."""

    def __init__(self, codes=()) -> None:
        self.codes: list[str] = []
        self.index: dict[str, int] = {}
        self.rows: list[np.ndarray] = []
        #: The printings that were asked for last, and number of a printing -> its row + 1
        self._printings = None
        self._row_of = array("i")
        for code in codes:
            self.add_code(code)

    def add_code(self, code: str, card=None) -> int:
        if code in self.index:
            return self.index[code]
        if card is None:
            from ..engine.cards import load_card_database

            card = load_card_database().get(code)
        return self.add_features(code, card_features(card))

    def add_features(self, code: str, features: np.ndarray) -> int:
        """Like :meth:`add_code`, for features worked out elsewhere."""
        if code not in self.index:
            self.index[code] = len(self.codes)
            self.codes.append(code)
            self.rows.append(features)
        return self.index[code]

    def rows_for(self, codes, cards=None) -> np.ndarray:
        cards = cards or {}
        return np.asarray(
            [self.add_code(code, cards.get(code)) for code in codes], dtype=np.int32
        )

    def rows_of(self, position: Position) -> array:
        """The rows of the entities of a position."""
        printings = position.printings
        if printings is None:
            return array("i", self.rows_for(position.codes, position.cards).tobytes())
        if self._printings is not printings:
            self._printings, self._row_of = printings, array("i")
        row_of = self._row_of
        missing = len(printings.cards) - len(row_of)
        if missing:
            row_of.extend([0] * missing)
        rows = position.numbers[:]
        for i, number in enumerate(rows):
            row = row_of[number]
            if not row:
                card = printings.cards[number]
                row = row_of[number] = 1 + self.add_code(card.code, card)
            rows[i] = row - 1
        return rows

    def matrix(self) -> np.ndarray:
        if not self.rows:
            return np.zeros((0, CARD_SIZE), dtype=np.float32)
        return np.stack(self.rows).astype(np.float32)


# ----------------------------------------------------------------------
# Decisions
# ----------------------------------------------------------------------
_BY_CODE = attrgetter("code")
_POOL_LIMIT = 4096  # entries of about 500 bytes
_pools: dict[tuple[int, ...], np.ndarray] = {}


def _pool(cards) -> np.ndarray:
    """Mean card features and size of a zone, as a multiset: the cards are
    sorted by code first, so even float rounding cannot depend on order."""
    features = [card_features(card) for card in sorted(cards, key=_BY_CODE)]
    # Feature vectors are cached for good, so their ids name them. A search
    # asks for the same few multisets (a player's deck) in every simulation.
    key = tuple(map(id, features))
    out = _pools.get(key)
    if out is None:
        out = np.zeros(POOL_SIZE, dtype=np.float32)
        if features:
            out[:CARD_SIZE] = np.mean(features, axis=0)
        out[CARD_SIZE] = len(features) / 50.0
        out.flags.writeable = False
        if len(_pools) >= _POOL_LIMIT:
            _pools.clear()
        _pools[key] = out
    return out


def _stack_card(item):
    if getattr(item, "card", None) is not None:
        return item.card
    source = getattr(item, "source", None)
    return getattr(source, "card", source)


def _max_active_power(game: Game, player: PlayerState) -> int:
    return max(
        (game.power_of(f) for f in player.forwards if not f.dull and f.is_forward),
        default=0,
    )


@lru_cache(maxsize=None)
def _ability_bucket(ability_id: str) -> int:
    suffix = ability_id.split(":", 1)[1] if ":" in ability_id else ability_id
    return _bucket(suffix, ABILITY_BUCKETS)


def encode_decision(env, seat: int, actions=None, reveal_mode: str = "forget") -> dict:
    """Encode the decision of ``seat`` in ``env`` (see the module docstring).

    ``actions`` defaults to ``env.legal_actions``. Only ``reveal=forget`` is
    supported: the encoder never uses opponent Hand knowledge.
    """
    if reveal_mode != "forget":
        raise ValueError("the distillation encoder supports reveal=forget only")
    if actions is None:
        position = env.position(seat)
        if position is not None:
            return encode_position(*position, env.printings)
    game: Game = env.game
    state = game.state
    turn = state.turn
    mine = state.players[seat]
    theirs = state.players[1 - seat]
    if actions is None:
        actions = env.legal_actions

    codes: list[str] = []
    cards: dict[str, object] = {}
    zones: list[int] = []
    dyn_rows: list[list[float]] = []
    hand_entity: dict[int, int] = {}
    field_entity: dict[tuple[int, str, int], int] = {}

    def add(card, zone: str) -> list[float]:
        codes.append(card.code)
        cards.setdefault(card.code, card)
        zones.append(ZONE_INDEX[zone])
        row = [0.0] * DYN_SIZE
        dyn_rows.append(row)
        return row

    for index, card in enumerate(mine.hand):
        hand_entity[index] = len(codes)
        add(card, "own_hand")

    party = set(id(p) for p in state.party)
    for owner, prefix in ((seat, "own"), (1 - seat, "opp")):
        player = state.players[owner]
        for zone_attr, zone_name in zip(_FIELD_ZONES, ("forward", "backup", "monster")):
            for index, permanent in enumerate(getattr(player, zone_attr)):
                field_entity[(owner, zone_attr, index)] = len(codes)
                row = add(permanent.card, f"{prefix}_{zone_name}")
                power = game.power_of(permanent)
                row[_DYN["dull"]] = permanent.dull
                row[_DYN["frozen"]] = permanent.frozen
                row[_DYN["damage"]] = permanent.damage / 10000.0
                row[_DYN["power_now"]] = power / 10000.0
                row[_DYN["power_delta"]] = (power - permanent.card.power) / 10000.0
                row[_DYN["entered_this_turn"]] = permanent.entered_turn == turn
                row[_DYN["attacked_this_turn"]] = permanent.attacked_turn == turn
                if permanent.is_forward:
                    row[_DYN["haste_now"]] = has_keyword(permanent, "Haste", turn, game)
                    row[_DYN["brave_now"]] = has_keyword(permanent, "Brave", turn, game)
                    row[_DYN["first_strike_now"]] = has_keyword(
                        permanent, "First Strike", turn, game
                    )
                row[_DYN["attacking"]] = (
                    permanent is state.attacker or id(permanent) in party
                )
                row[_DYN["blocking"]] = permanent is state.blocker
                row[_DYN["temporary_forward"]] = permanent.temporary_forward
                row[_DYN["is_forward"]] = permanent.is_forward
                row[_DYN["skip_next_activation"]] = permanent.skip_next_activation

    depth = len(state.stack)
    for position, item in enumerate(state.stack):
        card = _stack_card(item)
        if card is None or not hasattr(card, "code"):
            continue
        row = add(card, "stack_own" if item.controller == seat else "stack_opp")
        kind = item.kind if item.kind in ("summon", "ability", "trigger") else "ability"
        row[_DYN[f"stack_{kind}"]] = 1.0
        row[_DYN["stack_special"]] = bool(getattr(item, "special", False))
        row[_DYN["stack_depth"]] = (depth - 1 - position) / 5.0

    pools = np.array(
        [
            _pool(list(mine.deck)),  # a multiset: the mean ignores order
            _pool(mine.break_zone),
            _pool(theirs.break_zone),
            _pool(mine.damage_zone),
            _pool(theirs.damage_zone),
            _pool(mine.removed_from_game),
            _pool(theirs.removed_from_game),
        ]
    )  # already float32

    phase = [float(state.phase is value) for value in _PHASES]
    step = [float(state.step is value) for value in _STEPS]
    party_picked = getattr(env, "party_picked", None)
    picked_discards = getattr(env, "_picked_discards", None) or ()
    scalars = np.asarray(
        [
            len(mine.hand) / 10.0,
            len(theirs.hand) / 10.0,
            len(mine.deck) / 50.0,
            len(theirs.deck) / 50.0,
            mine.damage / 7.0,
            theirs.damage / 7.0,
            len(mine.break_zone) / 50.0,
            len(theirs.break_zone) / 50.0,
            turn / 30.0,
            float(state.turn_player == seat),
            float(first_player_of(game) == seat),
            *phase,
            *step,
            float(state.step is None),
            len(state.stack) / 5.0,
            float(state.hand_discard_pending),
            float(party_picked is not None),
            (len(party_picked) if party_picked else 0) / 5.0,
            len(picked_discards) / 5.0,
            len(mine.forwards) / 5.0,
            len(theirs.forwards) / 5.0,
            len(mine.backups) / 5.0,
            len(theirs.backups) / 5.0,
            len(mine.active_backups()) / 5.0,
            len(theirs.active_backups()) / 5.0,
            max(0, len(mine.hand) - game.rules.hand_limit) / 5.0,
            float(state.response_player == seat),
            1.0,
        ],
        dtype=np.float32,
    )

    # Actions.
    n = len(actions)
    act_type = [0] * n
    act_src = [-1] * n
    act_tgt = [-1] * n
    act_feats = [[0.0] * ACTION_SIZE for _ in range(n)]
    opp_max = _max_active_power(game, theirs)
    opp_damage = theirs.damage / 7.0
    attacks_open = None
    for i, action in enumerate(actions):
        kind = type(action).__name__
        act_type[i] = _ACTION_TYPE_INDEX.get(kind, _ACTION_TYPE_INDEX["Other"])
        f = act_feats[i]
        if isinstance(action, PlayCard):
            card = mine.hand[action.hand_index]
            act_src[i] = hand_entity[action.hand_index]
            f[0] = card.cost / 10.0
            if card.card_type == "Forward":
                f[1] = (card.power - opp_max) / 10000.0
        elif isinstance(action, DiscardOne):
            hand = state.players[state.turn_player].hand
            if state.turn_player == seat:
                act_src[i] = hand_entity[action.hand_index]
            f[0] = hand[action.hand_index].cost / 10.0
        elif isinstance(action, Attack):
            attacker = mine.forwards[action.forward_index]
            act_src[i] = field_entity[(seat, "forwards", action.forward_index)]
            f[1] = (game.power_of(attacker) - opp_max) / 10000.0
            f[2] = opp_damage
        elif isinstance(action, (PartyStart, PartyAdd, PartyDeclare)):
            members = action.forward_indices
            if isinstance(action, PartyAdd):
                act_src[i] = field_entity[(seat, "forwards", action.forward_index)]
            total = sum(game.power_of(mine.forwards[k]) for k in members)
            f[1] = (total - opp_max) / 10000.0
            f[2] = opp_damage
            f[3] = len(members) / 5.0
        elif isinstance(action, Block):
            blocker = mine.forwards[action.forward_index]
            act_src[i] = field_entity[(seat, "forwards", action.forward_index)]
            if state.attacker is not None:
                f[1] = (
                    game.power_of(blocker) - game.power_of(state.attacker)
                ) / 10000.0
        elif isinstance(action, ActivateAbility):
            ref = action.source
            act_src[i] = field_entity.get((ref.player, ref.zone, ref.index), -1)
            if action.target is not None:
                t = action.target
                act_tgt[i] = field_entity.get((t.player, t.zone, t.index), -1)
            if act_src[i] >= 0:
                source = getattr(state.players[ref.player], ref.zone)[ref.index]
                f[0] = source.card.cost / 10.0
            f[5 + _ability_bucket(action.ability_id)] = 1.0
        elif isinstance(action, EndTurn):
            if attacks_open is None:
                attacks_open = bool(game._attack_actions())
            f[4] = float(attacks_open)
        elif isinstance(action, Pass):
            pass
        if act_src[i] >= 0:
            dyn_rows[act_src[i]][_DYN["has_legal_action"]] = 1.0

    return {
        "codes": codes,
        "cards": cards,
        "zones": np.asarray(zones, dtype=np.int8),
        "dyn": np.array(dyn_rows, dtype=np.float32).reshape(-1, DYN_SIZE),
        "pools": pools,
        "scalars": scalars,
        "act_type": np.array(act_type, dtype=np.int8),
        "act_src": np.array(act_src, dtype=np.int16),
        "act_tgt": np.array(act_tgt, dtype=np.int16),
        "act_feats": np.array(act_feats, dtype=np.float32).reshape(-1, ACTION_SIZE),
    }


# ----------------------------------------------------------------------
# The same from the numbers of ``env.position``
# ----------------------------------------------------------------------
#: What the numbers for the scalars and for an entity are divided by
_SCALAR_UNITS = array(
    "i",
    [
        *(10, 10, 50, 50, 7, 7, 50, 50, 30, 1, 1),
        *[1] * (len(_PHASES) + len(_STEPS) + 1),
        *(5, 1, 1, 5, 5, *[5] * 6, 5, 1, 1),
    ],
)
_DYN_UNITS = array("i", [1] * DYN_SIZE)
for _name in ("damage", "power_now", "power_delta"):
    _DYN_UNITS[_DYN[_name]] = 10000
_DYN_UNITS[_DYN["stack_depth"]] = 5
#: ``DO_... >> 24`` -> its place in :data:`ACTION_TYPES`
_TYPE_OF = array("i", [0] * (1 + (DO_DISCARD >> 24)))
for _kind, _name in (
    (DO_PLAY, "PlayCard"),
    (DO_ATTACK, "Attack"),
    (DO_PARTY, "PartyStart"),
    (DO_ABILITY, "ActivateAbility"),
    (DO_PASS, "Pass"),
    (DO_END_TURN, "EndTurn"),
    (DO_BLOCK, "Block"),
    (DO_DISCARD, "DiscardOne"),
):
    _TYPE_OF[_kind >> 24] = _ACTION_TYPE_INDEX[_name]


#: The printing table that was asked last, and the features of all its cards
_looks: tuple[object, array] = (None, array("f"))


def _looks_of(printings) -> array:
    global _looks
    if _looks[0] is not printings:
        _looks = printings, array("f")
    features = _looks[1]
    known = len(features) // CARD_SIZE
    if known != len(printings.cards):
        nothing = np.zeros(CARD_SIZE, dtype=np.float32)
        for card in printings.cards[known:]:
            row = nothing if card is None else card_features(card)
            features.frombytes(row.tobytes())
    return features


def encode_position(known, seen, printings) -> Position:
    """:func:`encode_decision` of what ``env.position`` says."""
    X, Y = pointer(known), pointer(seen)
    entities, n = Y[Y_NENTITIES], X[X_NCHOICES]
    numbers = array("i", bytes(4 * entities))
    if entities:  # an empty array has no memory
        N = pointer(numbers)
        for i in range(entities):
            N[i] = Y[Y_SIZE + i * Z_SIZE + Z_CARD]

    dyn = POOL_COUNT * POOL_SIZE
    scalars = dyn + entities * DYN_SIZE
    feats = scalars + SCALAR_SIZE
    end = feats + n * ACTION_SIZE
    values = array("f", bytes(4 * end))
    small = array("b", bytes(entities + n))
    about = array("h", b"\xff" * (4 * n))  # -1
    looks, order = _looks_of(printings), printings.ranks()  # which stay until the end
    features, ranks = floats(looks), pointer(order)
    F = floats(values)
    first = Y_SIZE + entities * Z_SIZE
    for i in range(POOL_COUNT):
        _put_pool(Y, first, Y[Y_POOLS + i], ranks, features, F, i * POOL_SIZE)
        first += Y[Y_POOLS + i]
    for i in range(n):
        w = X_SIZE + i * W_SIZE
        if X[w + W_KIND] == DO_ABILITY:
            chosen = X[w + W_INDEX]
            printing = Y[Y_SIZE + _entity_of(Y, chosen) * Z_SIZE + Z_CARD]
            bucket = _ability_bucket(printings.abilities[printing][chosen & 255])
            F[feats + i * ACTION_SIZE + 5 + bucket] = 1.0
    _put_choices(X, Y, pointer(_TYPE_OF), signs(small), shorts(about), F, feats)
    scalar_units, dyn_units = pointer(_SCALAR_UNITS), pointer(_DYN_UNITS)
    _put_state(Y, scalar_units, dyn_units, signs(small), n, F, scalars, dyn)
    return Position(entities, n, values, small, about, numbers, printings)


def _entity_of(Y, chosen) -> int:
    """The row of an own permanent: ``chosen`` is its zone and place there, as in
    ``DO_ABILITY``."""
    row, zone = Y[Y_HANDS] + (chosen >> 8 & 255), chosen >> 16
    if zone > FORWARD:
        row += Y[Y_FORWARDS]
    if zone > BACKUP:
        row += Y[Y_BACKUPS]
    return row


def _put_pool(Y, first, count, ranks, features, F, to) -> None:
    """:func:`_pool` of the ``count`` cards from ``first`` on: in the order of their
    codes, and with the additions of ``np.mean``."""
    for i in range(first, first + count):
        printing, at = Y[i], i
        while at > first and ranks[Y[at - 1]] > ranks[printing]:
            Y[at] = Y[at - 1]
            at -= 1
        Y[at] = printing
    size = CARD_SIZE
    for i in range(first, first + count):
        row = Y[i] * size
        for k in range(size):
            F[to + k] += features[row + k]
    for k in range(size if count else 0):
        F[to + k] = F[to + k] / count
    F[to + size] = count / 50.0


def _put_state(Y, scalar_units, dyn_units, zones, first, F, scalars, dyn) -> None:
    for i in range(SCALAR_SIZE):
        F[scalars + i] = Y[i] / float(scalar_units[i])
    w, size = Y_SIZE, DYN_SIZE
    for i in range(Y[Y_NENTITIES]):
        zones[first + i] = Y[w + Z_PLACE]
        for k in range(size):
            F[dyn + k] = Y[w + Z_DULL + k] / float(dyn_units[k])
        w += Z_SIZE
        dyn += size


def _put_choices(X, Y, types, act_type, act_src, F, f) -> None:
    """The arrays of the choices, and in ``Y`` which entities they are about. The
    features go to ``f`` in ``F``, which has the buckets of abilities already."""
    w, size = X_SIZE, ACTION_SIZE
    for i in range(X[X_NCHOICES]):
        kind, source = X[w + W_KIND], -1
        act_type[i] = types[kind >> 24]
        F[f] = X[w + W_COST] / 10.0
        F[f + 1] = X[w + W_MARGIN] / 10000.0
        if kind == DO_PLAY or kind == DO_DISCARD:
            source = X[w + W_INDEX]
        elif kind == DO_ATTACK or kind == DO_BLOCK:
            source = Y[Y_HANDS] + X[w + W_INDEX]
        elif kind == DO_ABILITY:
            source = _entity_of(Y, X[w + W_INDEX])
            F[f] = Y[Y_SIZE + source * Z_SIZE + Z_PRICE] / 10.0
        elif kind == DO_END_TURN:
            F[f + 4] = X[w + W_TYPE]
        if kind == DO_ATTACK or kind == DO_PARTY:
            F[f + 2] = Y[Y_DAMAGES + 1] / 7.0
        if kind == DO_PARTY:
            F[f + 3] = X[w + W_TYPE] / 5.0
        if source >= 0:
            act_src[i] = source
            Y[Y_SIZE + source * Z_SIZE + Z_CHOICE] = 1
        w += W_SIZE
        f += size


class Position:
    """An encoding, as :func:`encode_decision` gives it: it can be read like that dict.
    What is in the arrays lies in three pieces, and that is how evaluators read it:

    * ``values``: ``pools``, ``dyn``, ``scalars`` and ``act_feats``;
    * ``small``: ``act_type`` and ``zones``;
    * ``about``: ``act_src`` and ``act_tgt``.

    ``numbers`` are the cards of the entities in ``printings``. Without those, ``codes``
    and ``cards`` say which they are."""

    __slots__ = (
        "entities",
        "actions",
        "values",
        "small",
        "about",
        "numbers",
        "printings",
        "_codes",
        "_cards",
    )

    def __init__(
        self,
        entities,
        actions,
        values,
        small,
        about,
        numbers,
        printings,
        codes=None,
        cards=None,
    ) -> None:
        self.entities = entities
        self.actions = actions
        self.values = values
        self.small = small
        self.about = about
        self.numbers = numbers
        self.printings = printings
        self._codes = codes
        self._cards = cards

    @property
    def codes(self) -> list[str]:
        if self._codes is None:
            names = self.printings.cards
            self._codes = [names[number].code for number in self.numbers]
        return self._codes

    @property
    def cards(self) -> dict[str, object] | None:
        """code -> card. None: whoever asks has to know them."""
        if self._cards is None and self.printings is not None:
            found: dict[str, object] = {}
            for number in self.numbers:
                card = self.printings.cards[number]
                found.setdefault(card.code, card)
            self._cards = found
        return self._cards

    def __getitem__(self, key: str):
        entities, actions = self.entities, self.actions
        if key == "codes":
            return self.codes
        if key == "cards":
            return self.cards
        if key == "act_type" or key == "zones":
            small = np.frombuffer(self.small, dtype=np.int8)
            return small[:actions] if key == "act_type" else small[actions:]
        if key == "act_src" or key == "act_tgt":
            about = np.frombuffer(self.about, dtype=np.int16)
            return about[:actions] if key == "act_src" else about[actions:]
        values = np.frombuffer(self.values, dtype=np.float32)
        dyn = POOL_COUNT * POOL_SIZE
        scalars = dyn + entities * DYN_SIZE
        feats = scalars + SCALAR_SIZE
        if key == "pools":
            return values[:dyn].reshape(POOL_COUNT, POOL_SIZE)
        if key == "dyn":
            return values[dyn:scalars].reshape(entities, DYN_SIZE)
        if key == "scalars":
            return values[scalars:feats]
        if key == "act_feats":
            return values[feats:].reshape(actions, ACTION_SIZE)
        raise KeyError(key)

    def get(self, key: str, default=None):
        return self[key] if key in KEYS else default

    @staticmethod
    def keys() -> tuple[str, ...]:
        return KEYS


def as_position(x) -> Position:
    """An encoding in the form of a dict, as a :class:`Position`"""
    if type(x) is Position:
        return x
    entities, actions = len(x["codes"]), len(x["act_type"])
    shapes = {
        "pools": (np.float32, (POOL_COUNT, POOL_SIZE)),
        "dyn": (np.float32, (entities, DYN_SIZE)),
        "scalars": (np.float32, (SCALAR_SIZE,)),
        "act_feats": (np.float32, (actions, ACTION_SIZE)),
        "act_type": (np.int8, (actions,)),
        "zones": (np.int8, (entities,)),
        "act_src": (np.int16, (actions,)),
        "act_tgt": (np.int16, (actions,)),
    }
    pieces = {np.float32: array("f"), np.int8: array("b"), np.int16: array("h")}
    for key, (dtype, shape) in shapes.items():
        if x[key].shape != shape:
            raise ValueError(f"{key} does not have the shape of one position")
        pieces[dtype].frombytes(x[key].astype(dtype).tobytes())
    return Position(
        *(entities, actions, *pieces.values(), None, None),
        *(list(x["codes"]), x.get("cards")),
    )


ARRAY_KEYS = (
    "zones",
    "dyn",
    "pools",
    "scalars",
    "act_type",
    "act_src",
    "act_tgt",
    "act_feats",
)


KEYS = ("codes", "cards", *ARRAY_KEYS)


def comparable(encoding) -> tuple:
    """A hashable, exact view of an encoding (for equality tests)."""
    return (
        tuple(encoding["codes"]),
        *(encoding[key].tobytes() for key in ARRAY_KEYS),
        *(encoding[key].shape for key in ARRAY_KEYS),
    )
