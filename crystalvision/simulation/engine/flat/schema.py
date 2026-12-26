"""Every field of the flat game state, named once.

The state of one game is an ``array('i')``. A name is the position of a field:
``S[S_TURN]`` is the turn, and ``S[p + P_NHAND]`` the number of cards in the
hand of the player whose part starts at ``p``. The printing table ``T`` works
the same way with ``Q_`` names. ``layout.py`` has all of them as Python names,
and ``build.py`` as C constants.
"""

from __future__ import annotations

# Room for the most cards the rules can put there; every write checks it.
DECK_MAX = 100
HAND_MAX = 100
BREAK_MAX = 100
DAMAGE_MAX = 16
REMOVED_MAX = 100
FIELD_MAX = 16  # rows of Forwards, of Backups and of Monsters
DEALT_MAX = 64
LOG_MAX = 64
CP_MAX = 32  # of one payment
PRINTINGS_MAX = 1 << 13
COPIES_MAX = 1 << 11  # cards in one game
ABILITIES_MAX = 4
NAMES_MAX = 4


def _merged(*parts: dict[str, int]) -> dict[str, int]:
    names: dict[str, int] = {}
    for part in parts:
        twice = names.keys() & part.keys()
        if twice:
            raise ValueError(f"Used twice: {sorted(twice)}")
        names.update(part)
    return names


def _numbered(names: str, start: int = 0) -> dict[str, int]:
    return {name: start + i for i, name in enumerate(names.split())}


def _bits(names: str) -> dict[str, int]:
    return {name: 1 << i for i, name in enumerate(names.split())}


def _fields(prefix: str, *fields) -> dict[str, int]:
    """Positions of ``fields`` in a record: a name takes one number, and
    ``(name, count)`` takes ``count``. The record's length is ``<prefix>SIZE``."""
    found, position = {}, 0
    for entry in fields:
        name, count = entry if isinstance(entry, tuple) else (entry, 1)
        found[prefix + name] = position
        position += count
    found[prefix + "SIZE"] = position
    return found


def layout() -> dict[str, int]:
    """Every constant of the block and the printing table, by name."""
    # A permanent
    permanent = _fields(
        "F_",
        "CARD",  # its printing and copy
        "UID",  # stays the same while it is on the field
        "FLAGS",
        "ENTERED",
        "ATTACKED",
        "ATTACKS",
        "ATTACK_LIMIT",
        "USED",  # turn an ability that is usable once per turn was used
        "SUPPRESSED",  # turn it lost its abilities
        "DAMAGE",
        "BONUS",
        "OVERRIDE",  # power it has instead of the printed one
        "OVERRIDE_UNTIL",
        "UNBREAKABLE",  # turn it cannot be broken
        "SHIELD",  # turn its next damage becomes 0
        "REMOVAL",  # turn it is removed instead of put into the Break Zone
        "MUST_BLOCK",  # uid of the attacker it must block
    )
    zone = FIELD_MAX * permanent["F_SIZE"]
    player = _fields(
        "P_",
        ("NFIELD", 3),  # Forwards, Backups, Monsters
        "NDECK",
        "NHAND",
        "NBREAK",
        "NDAMAGE",
        "NREMOVED",
        ("DECK", DECK_MAX),  # bottom card first, so a draw takes the last
        ("HAND", HAND_MAX),
        ("BREAK", BREAK_MAX),
        ("DAMAGE", DAMAGE_MAX),
        ("REMOVED", REMOVED_MAX),
        ("FIELD", 3 * zone),
    )
    entry = _fields("L_", "TURN", "CODE", "A", "B", "C")
    # What ``core.payments`` counts, and the payment that it was asked for
    paid = _fields(
        "PAY_",
        "TOTAL",
        "NEED",  # an Element
        "OF",  # as much CP of it
        "CARD",  # place in hand of the card that is played
        "BACKUP",  # place of the Backup whose ability is used
        "ABILITY",  # its row of the printing table, NONE for a card
        "NAMES",  # the row of its card
        "CHEAPEST",  # whether only the cheapest payments count
        "WANTED",  # the number of the payment to write down
        "COUNT",
        "BEST",  # how expensive the cheapest one is
        "TIES",  # how many are
        "BACKUPS",  # bits
        "DISCARDS",  # bits
        "SPECIAL",  # place in hand, as DISCARD
        "SACRIFICE",
        "DISCARD",
        "WAY",  # which of the CP expires, if any: number WAY of those that may
        ("MADE", CP_MAX),  # the Element of each CP while payments are counted
        ("CP", CP_MAX),  # the same of the payment that is written down
    )
    state = _fields(
        "S_",
        "TURN",
        "TURN_PLAYER",
        "PHASE",
        "STEP",
        "PRIORITY",  # seat that holds priority
        "PASSED",  # bit per seat that passed
        "NSTACK",
        "INTENT",
        ("INTENT_ACTION", 2),
        "ATTACKER",  # uid
        "BLOCKER",  # uid
        "NPARTY",
        ("PARTY", FIELD_MAX),  # uids
        "DISCARDING",  # the turn player has to discard to the hand limit
        "WINNER",
        "DRAWN",
        "CASTS",  # Summons cast this turn
        "PYTHON_EFFECTS",  # effects that only the engine's Python lists hold
        "NEXT_UID",
        "OVERFLOW",
        "QUIET",  # nobody reads the log
        # Rules of this game
        "DAMAGE_LIMIT",
        "HAND_LIMIT",
        "MAX_BACKUPS",
        "MAX_TURNS",
        "EX_AT_LIMIT",
        # Who dealt damage to whom this turn: pairs of uids
        "NDEALT",
        ("DEALT", 2 * DEALT_MAX),
        # Log entries since the caller last took them
        "NLOG",
        ("LOG", LOG_MAX * entry["L_SIZE"]),
        ("PLAYERS", 2 * player["P_SIZE"]),
    )
    ability = _fields(
        "A_", "FLAGS", "WINDOW", "NEED", "COUNT", "COST", "DAMAGE", "NAME"
    )
    printing = _fields(
        "Q_",
        "FLAGS",
        "EVENTS",
        "KIND",
        "POWER",
        "COST",
        "NEED",
        "COUNT",
        "LIGHT_DARK",
        "ELEMENTS",
        "CP",  # Elements it can be discarded for
        "ORDER",  # its Elements in printed order: index + 1, four bits each
        "CP_ORDER",
        "PRICE",  # its printed cost, which COST may exceed
        "NNAMES",
        "NABILITIES",
        ("NAMES", NAMES_MAX),
        ("ABILITIES", ABILITIES_MAX * ability["A_SIZE"]),
    )
    log = _numbered(
        "SAYS_TURN SAYS_PLAYS SAYS_ATTACKS SAYS_PARTY SAYS_NO_BLOCK SAYS_BLOCKS "
        "SAYS_UNBLOCKED SAYS_BLOCKER_GONE SAYS_TAKES SAYS_TAKES_PARTY SAYS_MEMBER "
        "SAYS_BREAKS SAYS_DAMAGE SAYS_WINS SAYS_BOTH_LOSE SAYS_MUST_DISCARD "
        "SAYS_DISCARDS SAYS_TURN_LIMIT SAYS_ATTACK_ENDS SAYS_ATTACK_GONE "
        "SAYS_NOT_LEGAL"
    )
    kinds = _numbered(
        "DO_PLAY DO_ATTACK DO_PARTY DO_ABILITY DO_PASS DO_END_TURN DO_BLOCK "
        "DO_DISCARD",
        1,
    )
    left = (
        "LEFT_SUMMON LEFT_ABILITY LEFT_STACK LEFT_TRIGGER LEFT_EX_BURST "
        "LEFT_BLOCK_RULE LEFT_DAMAGE_RULE LEFT_FIELD_RULE LEFT_RARE LEFT_EFFECTS "
        "LEFT_COST LEFT_LIMIT LEFT_OVERFLOW"
    ).split()
    questions = _numbered(
        "ASK_KEYWORD ASK_POWER ASK_ELEMENTS ASK_ATTACK ASK_COST ASK_LIGHT_DARK "
        "ASK_ABILITY ASK_CONDITION ASK_GRANTED ASK_LOCKED ASK_STATE_TRIGGER "
        "ASK_BREAK_RULE ASK_MUST_ATTACK"
    )
    return _merged(
        # "no turn", "nobody", "no such card"
        {"NONE": -(1 << 30)},
        # A card is one number: its printing, COPY times the number of this copy
        # in the game and, in a hidden zone, who has seen it (SEEN: seat 0,
        # twice that: seat 1). ``& CARD`` leaves printing and copy.
        {
            "PRINTING": PRINTINGS_MAX - 1,
            "COPY": PRINTINGS_MAX,
            "COPIES_MAX": COPIES_MAX,
            "CARD": PRINTINGS_MAX * COPIES_MAX - 1,
            "SEEN": PRINTINGS_MAX * COPIES_MAX,
        },
        _numbered("FORWARD BACKUP MONSTER SUMMON"),
        _numbered("ACTIVE DRAW MAIN_1 ATTACK MAIN_2 END"),
        _numbered(
            "ATTACK_DECLARATION ATTACK_RESPONSE BLOCKER_DECLARATION "
            "BLOCK_RESPONSE DAMAGE_RESOLUTION"
        ),
        _numbered("TO_ATTACK TO_END_TURN NO_ATTACK"),
        # Flags of a permanent. RARE and MINOR: a field that the block does not
        # have is set, and the rules here do (RARE) or do not (MINOR) read it.
        # PASSING: all that RARE and MINOR stand for ends with this turn.
        _bits(
            "DULL FROZEN TEMPORARY_FORWARD FORWARD_EXPIRES SKIPS_ACTIVATION "
            "TRIGGER_PENDING NO_AUTO GRANTED RARE MINOR PASSING"
        ),
        # Flags of a printing
        _bits(
            "GENERIC HASTE BRAVE FIRST_STRIKE BACK_ATTACK EX_BURST OWN_COST "
            "FIELD_COST SUMMON_COST ODD_NEED ANY_CP LIGHT_DARK_RULE LOCKS "
            "KEYWORD_RULE OWN_KEYWORD_RULE CANNOT_PARTY PARTY_RULE LIMIT_RULE MUST_ATTACK "
            "BLOCK_RULE DAMAGE_RULE BREAK_RULE ENTRY_RULE ACTIVATION_RULE "
            "POWER_GRANTS STATE_TRIGGER"
        ),
        # Events a printing's script reacts to. ANY: also those of other cards
        _bits(
            "ON_ENTER ON_ANY_ENTER ON_ATTACK ON_ANY_ATTACK ON_ATTACK_PHASE "
            "ON_BLOCK ON_BLOCKED ON_DAMAGE_OPPONENT ON_LEAVE ON_ANY_LEAVE "
            "ON_RECEIVE_DAMAGE ON_OPPONENT_DAMAGE ON_MAIN_1"
        ),
        # Flags of an activated ability
        _bits(
            "TURN_ONLY ONCE DULLS X_COST SPECIAL SACRIFICE_BACKUP DISCARD ODD "
            "CONDITION OTHER_BACKUP"
        ),
        # Actions: the kind in the top byte, then what it is about
        {name: value << 24 for name, value in kinds.items()},
        # What the core answers. LEFT_...: it cannot play this move yet, and why
        {"DONE": 0},
        {name: -2 - i for i, name in enumerate(left)},
        questions,
        log,
        permanent,
        {"ZONE": zone},
        player,
        entry,
        paid,
        state,
        ability,
        printing,
        {
            "DECK_MAX": DECK_MAX,
            "HAND_MAX": HAND_MAX,
            "HAND_BITS": 31,  # hand cards that fit into the bits of a number
            "BREAK_MAX": BREAK_MAX,
            "DAMAGE_MAX": DAMAGE_MAX,
            "REMOVED_MAX": REMOVED_MAX,
            "FIELD_MAX": FIELD_MAX,
            "DEALT_MAX": DEALT_MAX,
            "LOG_MAX": LOG_MAX,
            "CP_MAX": CP_MAX,
            "PRINTINGS_MAX": PRINTINGS_MAX,
            "ABILITIES_MAX": ABILITIES_MAX,
            "NAMES_MAX": NAMES_MAX,
            # Legal actions, at most, and how many of them may follow the last
            # party that is looked for: more parties, cards, abilities and a pass
            "OUT_MAX": 1400,
            "OUT_REST": 2 * FIELD_MAX + HAND_MAX + 3 * FIELD_MAX * ABILITIES_MAX + 2,
            "PAYMENTS_MAX": 256,  # as many as ``Game.payment_rows_for_action`` lists
            "ODD_COST": 1 << 20,  # ASK_COST: whether it can be paid, not the cost
        },
    )
