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
HAND_BITS = 31  # hand cards that fit into the bits of a number
BREAK_MAX = 100
DAMAGE_MAX = 16
REMOVED_MAX = 100
FIELD_MAX = 16  # rows of Forwards, of Backups and of Monsters
DEALT_MAX = 64
WATCHES_MAX, WATCH_SIZE = 8, 4
STEPS_MAX = 8  # that change one damage
MODES_MAX = 2  # actions that an effect selects
LOG_MAX = 128
CP_MAX = 32  # of one payment
PRINTINGS_MAX = 1 << 13
COPIES_MAX = 1 << 11  # cards in one game
ABILITIES_MAX = 4
NAMES_MAX = 4
STACK_MAX = 12  # on the stack
PENDING_MAX = 16  # auto-abilities that wait to be put there
MEMBERS_MAX = 5  # of a party that is blocked
PICKS_MAX = 4  # choices of one effect
CHOSEN_MAX = 12  # targets of one effect
CASTS_MAX = 16  # Summons of one turn
NOTES_MAX = 64
GONE_MAX = 8
LOCALS_MAX = 24  # variables of a program
LISTS_MAX = 128  # numbers in its lists
FRAMES_MAX = 3  # programs inside of each other
#: Handlers of a script, in the order of ``Q_ON``
HANDLERS = (
    "enter_field character_enter attack attack_2 attack_phase_start block block_2 "
    "blocked damage_opponent receive_damage opponent_receive_damage summon_cast "
    "leave_field broken backup_broken damaged_forward_break_zone main_phase_1_start "
    "play ex_burst delayed_break chosen chosen_by_opponent ally_chosen_by_opponent "
    "forwards_chosen_by_opponent"
).split()
#: Texts that the rules use themselves; the table numbers all others after them
TEXTS = ("", "hand", "deck", "break_zone", "removed_from_game", "damage_zone")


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
        "KEYWORDS",  # those it has until the end of the turn
        "LOST",  # and those it has lost
        "ONCE",  # effects of it that were used and can be once per turn: bits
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
    entry = _fields("L_", "TURN", "CODE", "A", "B", "C", "BY")
    # What an auto-ability saw happen
    event = _fields(
        "EV_",
        "WHAT",  # EVENT_..., 0 for none
        "PLAYER",
        "UID",
        "CARD",
        "ZONE",  # a text: where it went, or came from
        "FLAGS",
        "CAUSE",  # why it broke: how the effect counts, and whose it is
        "CAUSER",  # or who controls what entered, or the attacker that was blocked
        "NMEMBERS",  # the attackers of a block, the first one first
        ("MEMBERS", MEMBERS_MAX),
    )
    # A Summon or ability that is on the stack or about to be put there
    waiting = _fields(
        "E_",
        "SERIAL",  # another number for every one in a game
        "KIND",
        "SEAT",  # who controls it
        "CARD",
        "UID",  # of the permanent it comes from, NONE for a Summon
        "HANDLER",  # its record in the printing table
        "ABILITY",  # which activated ability of the card it is
        "SPECIAL",
        "X",
        "POWER",  # of the Forward that paid for it
        ("EVENT", event["EV_SIZE"]),
        "DECLARED",  # whether the targets below were chosen as it was put there
        "CANCELLED",
        "NPICKS",
        ("PICKS", PICKS_MAX),  # how many targets, and flags
        "NCHOSEN",
        ("CHOSEN", 2 * CHOSEN_MAX),  # uid and card of each, pick after pick
        "NMODES",  # and which of several actions
        ("MODES", MODES_MAX),
    )
    # A temporary effect on a permanent, for the lists of the engine
    note = _fields("NOTE_", "WHAT", "UID", "CARD", "SEAT", "VALUE")
    # A running program
    frame = _fields(
        "R_",
        ("ENTRY", waiting["E_SIZE"]),
        "HOW",  # how its effects count: BY_...
        "MODE",  # whether it only chooses: LIVE, FIRST or RECORDS
        "STATUS",  # why it ends
        "RESULT",
        "CURSOR",  # the pick that is next
        "USED",  # the target that is
        "MODE_CURSOR",  # and the action that is
        "NLISTS",
        ("LOCALS", LOCALS_MAX),
        ("LISTS", LISTS_MAX),
    )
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
        "SPENT",  # how many CP follow in the payment that is written down
        "WAY",  # which of the CP expires, if any: number WAY of those that may
        ("MADE", CP_MAX),  # the Element of each CP while payments are counted
        ("CP", CP_MAX),  # the same of the payment that is written down
    )
    # What a player knows when it scores its choices (``facts.py``): the state, seen
    # from its seat, and after that a record for each choice
    known = _fields(
        "X_",
        "DAMAGE_LIMIT",
        "MY_DAMAGE",
        "THEIR_DAMAGE",
        "FORWARDS",  # how many more it has than the opponent
        "BACKUPS",
        "HAND",
        "WENT_FIRST",
        "MY_TURN",
        "MY_DECK",
        "THEIR_DECK",
        "THEIR_HAND",
        "KNOWN",  # how many of the opponent's hand it may know, and of these Summons
        "SUMMONS",
        "NHAND",
        ("CARDS", HAND_BITS),  # the printings in its hand
        "NCHOICES",
    )
    choice = _fields(
        "W_",
        "KIND",  # DO_..., DO_PARTY for all parties together
        # Of the card that is played; of the end of a turn: 1 if it could attack; of a
        # party: how many may be in it
        "TYPE",
        "COST",  # of the card that is played or discarded
        "MARGIN",  # its power beyond that of the strongest active Forward of the other side
        "INDEX",  # of the card in hand or the Forward; of an ability, as in the action
    )
    # What the network sees of the state (``learning/encoder.py``), from the seat of the
    # player. First its scalars; those that are two are of the player and the opponent
    position = _fields(
        "Y_",
        ("HANDS", 2),
        ("DECKS", 2),
        ("DAMAGES", 2),
        ("BREAKS", 2),
        "TURN",
        "MY_TURN",
        "WENT_FIRST",
        ("PHASES", 6),
        ("STEPS", 5),
        "NO_STEP",
        "STACK",
        "DISCARDING",
        "FORMS_PARTY",  # never: the environment asks for the members on its own
        "PARTY",
        "PICKED",
        ("FORWARDS", 2),
        ("BACKUPS", 2),
        ("ACTIVE", 2),  # Backups
        "EXCESS",  # cards beyond the hand limit
        "RESPONDS",
        "ONE",
        # After these, a record for each card it sees by itself, and then the printings
        # of each zone that it sees as a whole: this many
        "NENTITIES",
        ("POOLS", 7),
    )
    entity = _fields(
        "Z_",
        "CARD",  # its printing
        "PLACE",  # as in ``encoder.ENTITY_ZONES``
        "PRICE",
        # and what the network sees of it
        "DULL",
        "FROZEN",
        "DAMAGE",
        "POWER",
        "MORE",  # power than printed
        "ENTERED",
        "ATTACKED",
        "HASTE",
        "BRAVE",
        "FIRST_STRIKE",
        "ATTACKING",
        "BLOCKING",
        "TEMPORARY",
        "FORWARD",
        "SKIPS",
        ("KINDS", 3),  # on the stack: as ``E_KIND``
        "SPECIAL",
        "DEPTH",
        "CHOICE",  # whether a choice is about it, for the encoder to say
    )
    state = _fields(
        "S_",
        "TURN",
        "TURN_PLAYER",
        "PHASE",
        "STEP",
        "PRIORITY",  # seat that holds priority
        "PASSED",  # bit per seat that passed
        "INTENT",
        ("INTENT_ACTION", 2),
        "ATTACKER",  # uid
        "BLOCKER",  # uid
        "NPARTY",
        ("PARTY", FIELD_MAX),  # uids
        "DISCARDING",  # the turn player has to discard to the hand limit
        "WINNER",
        "DRAWN",
        # Effects that only the engine's Python lists hold: for the rest of the turn, and
        # what happens at its end
        "TURN_EFFECTS",
        "END_EFFECTS",
        "NEXT_UID",
        "NEXT_SERIAL",
        "OVERFLOW",
        "QUIET",  # nobody reads the log
        "COPY",  # what happens here did not: only targets are chosen
        # Rules of this game
        "DAMAGE_LIMIT",
        "HAND_LIMIT",
        "MAX_BACKUPS",
        "MAX_TURNS",
        "EX_AT_LIMIT",
        ("SELECTS", 2),  # how each seat makes the choices of an effect
        "ASKS",  # bits of the choices that somebody else makes
        # How many there are of what follows
        "NSTACK",
        "NPENDING",
        "NCASTS",
        "NDEALT",
        "NWATCHES",
        "NNOTES",
        "NGONE",
        "TAKEN",  # as many of those that are gone were taken over
        "NLOG",
        ("STACK", STACK_MAX * waiting["E_SIZE"]),
        ("PENDING", PENDING_MAX * waiting["E_SIZE"]),
        ("CASTS", 2 * CASTS_MAX),  # Summons cast this turn: seat and card
        ("DEALT", 2 * DEALT_MAX),  # who took damage this turn, and from whom: uids
        # What happens if a permanent breaks this turn: its uid, the seat, and the
        # uid and card of the one that says it
        ("WATCHES", WATCHES_MAX * WATCH_SIZE),
        # What the objects of the game do not know yet: notes, permanents as they left
        # the field (the last GONE_MAX, in turns) and log entries
        ("NOTES", NOTES_MAX * note["NOTE_SIZE"]),
        ("GONE", GONE_MAX * permanent["F_SIZE"]),
        ("LOG", LOG_MAX * entry["L_SIZE"]),
        ("EVENT", event["EV_SIZE"]),  # what is happening, while it is
        "NDEALERS",  # who deals the next damage: uid and card of each
        ("DEALERS", 2 * FIELD_MAX),
        "NSTEPS",  # and what changes it
        ("STEPS", 2 * STEPS_MAX),
        ("PLAYERS", 2 * player["P_SIZE"]),
    )
    ability = _fields(
        "A_",
        "FLAGS",
        "WINDOW",
        "NEED",
        "COUNT",
        "COST",
        "DAMAGE",
        "NAME",
        "HANDLER",
        "TEST",  # its condition as a program, 0 if only Lua can run it
    )
    handler = _fields(
        "H_",
        "PROGRAM",  # its first node, 0 if only Lua can run it
        "KIND",  # ``LuaCardRegistry.target_choice``
        "CHOICES",  # how many it makes, at most: 0, 1 or more
        "KEY",  # its place in HANDLERS, or after them the number of an ability
    )
    node = _fields("N_", "OP", "A", "B", "C", "D", "NEXT")
    # Which permanents may be chosen. NONE: it does not matter
    spec = _fields(
        "SP_",
        "COSTS",  # as bits, 0 for any
        "ZONES",  # bits
        "SCOPE",  # 0 both players, 1 the controller, 2 the opponent
        "COUNT",
        "UP_TO",
        "MIN",  # cost
        "MAX",
        "DULL",
        "DAMAGED",
        "ATTACKING",
        "BLOCKING",
        "NOT_SELF",
        "ELEMENTS",  # bits
        "NOT_ELEMENTS",
        "CATEGORIES",  # bits, as in the row of a printing
        "CATEGORIES_2",
        "NAMES",  # where they are: how many, then each
        "NOT_NAMES",
        "JOBS",
        "ANY",  # the first of several others, one of which must also hold
        "NEXT",
    )
    # What a field ability adds to power, or the keyword it gives
    grant = _fields(
        "G_",
        "WHAT",  # so much power, or keywords as bits
        "TO",  # SP_...: which cards get it, 0 for only its own
        "FORWARDS",  # whether only Forwards do, in any zone of the field
        "IF",  # conditions: C_..., 0 for none
        "POWER",  # of the one that gets it, at least
        "EACH",  # COUNTS_...: what there has to be one of for each time, 0 for once
        "SPEC",  # SP_...: which of them count
        "NEXT",
    )
    condition = _fields(
        "C_",
        "TURN",  # 1 the controller's, 2 the opponent's, 0 any
        "NAMES",  # one of these is on the controller's field; 0 for no matter
        "DAMAGE",  # points of damage, at least
        "COUNTS",  # COUNTS_...: what is counted, 0 for nothing
        "SPEC",
        "MIN",
        "MAX",
        "NEXT",
    )
    # What Summons and abilities may not do to a card
    protection = _fields(
        "U_",
        "WHAT",  # NOT_...
        "ITSELF",  # whether it is only about the card with the ability
        "NAME",  # NONE: any
        "ZONES",  # as bits
        "FROM",  # FROM_...: by what
        "OPPONENT",  # only by the opponent's
        "DULL",  # 1 while the card is dull, 0 while it is not, NONE any time
        "TURN",  # 1 in its controller's turn, 2 in the opponent's, 0 in any
        "NAMES",  # while its controller has one of these; 0 for no matter
        "NEXT",
    )
    # What changes damage
    damage = _fields(
        "D_",
        "WHAT",  # TAKES_..., SHIELDS_PARTY, DEALS_... and so on
        "AMOUNT",
        "WHOSE",  # OF_...: damage to which cards, or TO_...: to whom, as bits
        "JOB",  # the damaged card has it: where names are, 0 for any
        "NAME",  # NONE: any
        "DULL",  # only while the damaged card is, or the dealer with DEALS_NONE
        "DEALERS",  # what the dealer is, as bits, 0 for no matter
        "KINDS",  # BY_... as bits; BY_NOTHING is battle damage
        "TURN",  # as C_TURN
        "COST",  # of the damaged card, at least; of the EX Burst card, at most
        "NEXT",
    )
    # A rule about what cards cost
    cost = _fields(
        "K_",
        "WHAT",  # COSTS_...
        "AMOUNT",
        "FLOOR",  # it does not make them cheaper than this
        "IF",
        "SIDE",  # whose cards: 1 the controller's, 2 the opponent's, 0 both
        "KINDS",  # which of them, as bits
        "NAMES",
        "JOB",  # NONE: any
        "ELEMENTS",
        "CATEGORIES",
        "CATEGORIES_2",
        "NEXT",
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
        "PRINTED",  # the Elements that are printed on it
        "PRICE",  # its printed cost, which COST may exceed
        "MORE",  # more flags
        "TITLE",  # its name as a text
        "TYPE",  # as a text
        "JOB",  # as a name
        ("CATEGORIES", 2),  # bits
        "WATCHES",  # what kind of card triggers its enter_field besides itself
        "FILTER",  # which one triggers its character_enter: SP_...
        "AIM",  # what heuristics do with its effects: HARMS, HELPS or neither
        "AIMS_AT",  # zones as bits
        "POWERS",  # what it adds to power: the first G_...; NONE: only the engine knows
        "KEYWORDS",  # the keywords it has itself under conditions, in the same way
        "GRANTS",  # those it gives others
        "PROTECTS",  # U_...: what it protects, itself or others
        "DAMAGE",  # D_...: what it changes about damage
        "OWN_COST",  # rules for its own cost: K_...
        "COSTS",  # those for others
        "NNAMES",
        "NABILITIES",
        ("ON", len(HANDLERS)),  # handlers: records of this table, 0 for none
        ("NAMES", NAMES_MAX),
        ("ABILITIES", ABILITIES_MAX * ability["A_SIZE"]),
    )
    log = _numbered(
        "SAYS_TURN SAYS_PLAYS SAYS_ATTACKS SAYS_PARTY SAYS_NO_BLOCK SAYS_BLOCKS "
        "SAYS_UNBLOCKED SAYS_BLOCKER_GONE SAYS_TAKES SAYS_TAKES_PARTY SAYS_MEMBER "
        "SAYS_BREAKS SAYS_DAMAGE SAYS_WINS SAYS_BOTH_LOSE SAYS_MUST_DISCARD "
        "SAYS_DISCARDS SAYS_TURN_LIMIT SAYS_NO_DAMAGE SAYS_ATTACK_ENDS "
        "SAYS_ATTACK_GONE "
        "SAYS_NOT_LEGAL "
        # About a Summon or ability
        "SAYS_ON_STACK SAYS_RESOLVES SAYS_REMOVED SAYS_CHOOSES SAYS_NO_TARGET "
        "SAYS_NONE_CHOSEN SAYS_NOT_VALID SAYS_CANCELLED SAYS_STOPPED SAYS_BURST "
        # What an effect does; the names of L_CARD and L_BY come first
        "SAYS_DEALS SAYS_GIVES SAYS_SETS SAYS_DULLS SAYS_ACTIVATES SAYS_FREEZES "
        "SAYS_DESTROYS SAYS_NOT_BROKEN SAYS_NOT_DULLED SAYS_GRANTS SAYS_FINDS "
        "SAYS_FINDS_NONE SAYS_FROM_BREAK SAYS_NONE_BROKEN SAYS_SELECTS "
        "SAYS_ENTERS SAYS_CANNOT_ENTER SAYS_ON_TOP SAYS_AT_BOTTOM SAYS_TO_BREAK SAYS_MILLS "
        "SAYS_IN_BREAK SAYS_REMOVES_KEYWORD SAYS_MODE SAYS_NO_MODE "
        "SAYS_RETURNS SAYS_TO_HAND SAYS_FROM_HAND SAYS_DRAWS SAYS_CANNOT_DRAW "
        "SAYS_USES SAYS_PAID SAYS_FOR_COST SAYS_BACKUP_FOR_COST SAYS_LEAVES "
        "SAYS_REMOVED_CARD"
    )
    nodes = _numbered(
        "V_NOTHING V_CONSTANT V_LOCAL V_SET V_DO V_IF V_RETURN V_EACH V_CALL "
        "V_NOT V_AND V_OR V_GIVEN V_CHOICE V_ELSE V_EQUAL V_LESS V_AT_MOST "
        "V_ADD V_SUBTRACT V_MULTIPLY V_LENGTH "
        "V_SEAT V_EVENT V_EVENT_SOURCE V_EVENT_PLAYER V_ENTERED_FROM V_EVENT_ZONE V_EVENT_TITLE "
        "V_EVENT_BROKEN V_WAS_BACKUP V_WAS_FORWARD V_PARTY "
        "V_SOURCE V_FORWARDS V_CONTROLS V_CAST V_IS_BLOCKING V_SOURCE_ATTACKS "
        "V_SOURCE_BLOCKS V_ATTACKER V_BLOCKER V_HAS_BLOCKER V_DAMAGE_TAKEN V_MY_TURN "
        "V_X V_PAID_POWER V_HAND V_LIST_FORWARDS V_HAS_TARGET V_LIST V_COUNT "
        "V_ATTACKS_WITH V_SUMMONS V_MEETS V_PARTY_MEMBERS V_ITEM V_CARDS "
        "V_MODE V_SNAPSHOT "
        "V_POWER V_COST V_DAMAGED V_IS_ACTIVE V_IS_DULL V_IS_FORWARD V_ON_FIELD V_HAS_NAME "
        "V_HAS_ELEMENT V_CARD_OF V_SAME V_CHOOSE V_CHOOSE_SOME "
        # What changes the game follows
        "V_ACTS V_DRAW V_ACTIVATE_BACKUPS V_SWEEP V_MAY_DISCARD V_DISCARD "
        "V_DISCARD_FROM V_DAMAGE_ME V_WATCH V_TOP_TO_BOTTOM V_PLAY_BROKEN V_MAY V_ONCE "
        "V_SEARCH V_FIND V_RETURN_CARD V_PLAY_CARD V_TO_HAND V_TO_TOP V_TO_BOTTOM "
        "V_TO_BREAK V_TO_REMOVED V_MILL V_DRAW_CARDS V_DAMAGE_PLAYERS V_DAMAGE "
        "V_GAIN_POWER V_SET_POWER V_SUPPRESS V_UNBREAKABLE V_SHIELD V_DULL V_ACTIVATE "
        "V_FREEZE V_DESTROY V_RETURN V_GRANT V_LOSE V_PUT_IN_BREAK V_REMOVE"
    )
    kinds = _numbered(
        "DO_PLAY DO_ATTACK DO_PARTY DO_ABILITY DO_PASS DO_END_TURN DO_BLOCK "
        "DO_DISCARD",
        1,
    )
    left = (
        "LEFT_SUMMON LEFT_ABILITY LEFT_STACK LEFT_TRIGGER LEFT_EX_BURST "
        "LEFT_BLOCK_RULE LEFT_DAMAGE_RULE LEFT_FIELD_RULE LEFT_RARE LEFT_EFFECTS "
        "LEFT_COST LEFT_LIMIT LEFT_OVERFLOW LEFT_SCRIPT LEFT_CHOICE LEFT_PROTECTED "
        "LEFT_CHOSEN"
    ).split()
    questions = _numbered(
        "ASK_KEYWORD ASK_POWER ASK_ELEMENTS ASK_ATTACK ASK_COST ASK_ABILITY "
        "ASK_CONDITION ASK_STATE_TRIGGER "
        "ASK_BREAK_RULE ASK_MUST_ATTACK ASK_JOB "
        # Random numbers
        "ASK_PICK ASK_SHUFFLE ASK_COIN "
        # Choices in the record of a game: what is the next, and what was chosen
        "ASK_TOLD ASK_NOTE_TARGET ASK_NOTE_ANSWER"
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
            # A mark for cards while a search deals the hidden ones again
            "FROM_THERE": 4 * PRINTINGS_MAX * COPIES_MAX,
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
            "TRIGGER_PENDING NO_AUTO GRANTED RARE MINOR PASSING NOTED ABILITIES"
        ),
        # Flags of a printing
        _bits(
            "GENERIC HASTE BRAVE FIRST_STRIKE BACK_ATTACK EX_BURST OWN_COST "
            "FIELD_COST SUMMON_COST ODD_NEED ANY_CP LIGHT_DARK_EXEMPT "
            "LIGHT_DARK_EXCEPTION LOCKS KEYWORD_RULE KEYWORD_GRANTS OWN_KEYWORD_RULE "
            "CANNOT_PARTY PARTY_RULE LIMIT_RULE MUST_ATTACK BLOCK_RULE DAMAGE_RULE "
            "BREAK_RULE ENTRY_RULE ACTIVATION_RULE POWER_GRANTS STATE_TRIGGER"
        ),
        # More of them, about the effects of cards
        _bits(
            "FORCE_TARGET UNRETURNABLE REMOVES_BROKEN "
            "OWN_SUMMONS EVERY_ATTACK EVERY_LEAVE ENTER_FILTER ALL_JOBS JOB_RULE"
        ),
        # Keywords until the end of the turn; HASTE, BRAVE and FIRST_STRIKE are as
        # in a printing
        {
            "CANNOT_ATTACK": 1 << 8,
            "CANNOT_BLOCK": 1 << 9,
            "UNCHOSEN": 1 << 10,
            "UNCHOSEN_BY_OPPONENT": 1 << 11,
            "UNCHOSEN_BY_SUMMONS": 1 << 12,
            "UNBLOCKED": 1 << 13,
            "MUST_BLOCK": 1 << 14,
        },
        # Events a printing's script reacts to. ANY: also those of other cards
        _bits(
            "ON_ENTER ON_ANY_ENTER ON_ATTACK ON_ANY_ATTACK ON_ATTACK_PHASE "
            "ON_BLOCK ON_BLOCKED ON_DAMAGE_OPPONENT ON_LEAVE ON_ANY_LEAVE "
            "ON_RECEIVE_DAMAGE ON_OPPONENT_DAMAGE ON_MAIN_1 ON_SUMMON ON_CHOSEN"
        ),
        # What can happen, and flags of it
        _numbered(
            "EVENT_ENTERS EVENT_ATTACKS EVENT_ATTACK_PHASE EVENT_BLOCKS "
            "EVENT_DAMAGES EVENT_DAMAGED EVENT_SUMMON EVENT_LEAVES EVENT_MAIN_1",
            1,
        ),
        _bits("BROKEN WAS_BACKUP WAS_MONSTER WAS_FORWARD AS_PARTY"),
        # What waits on the stack. OPAQUE: only the engine knows what it is
        _numbered("OPAQUE IS_SUMMON IS_ABILITY IS_TRIGGER"),
        # What a condition counts. OTHERS: Forwards of the controller that do not fit;
        # ELEMENTS: the different Elements of those on the field that do
        _numbered(
            "COUNTS_FIELD COUNTS_ELEMENTS COUNTS_OTHERS COUNTS_DAMAGE COUNTS_HAND "
            "COUNTS_BREAK COUNTS_REMOVED",
            1,
        ),
        _numbered(
            "COSTS_SET COSTS_LESS COSTS_LESS_DAMAGE COSTS_LESS_BREAK COSTS_LESS_FIELD "
            "COSTS_ONLY COSTS_PLAY COSTS_CHARACTER COSTS_SUMMON COSTS_SUMMON_MORE",
            1,
        ),
        # Damage. The first four are up to the controller of the card that takes it.
        _numbered(
            "TAKES_NONE TAKES_HALF TAKES_LESS TAKES_NO_LITTLE CHANGES SHIELDS_PARTY "
            "DEALS_NONE DEALS_TIMES NO_BURST",
            1,
        ),
        _numbered("OF_ITSELF OF_FORWARDS OF_OTHERS OF_PARTY OF_ALL"),
        {"TO_FORWARD": 1, "TO_PLAYER": 2},
        {"FROM_HAND": 1, "FROM_REMOVED": 2, "EVERY_CARD": 4},  # V_CARDS
        {"PLAYED_DULL": 8},  # after the kinds of Character
        _numbered("NOT_CHOSEN NOT_BROKEN NOT_DULLED"),
        _numbered("FROM_ANY FROM_SUMMON FROM_ABILITY FROM_BACKUP"),
        # How the damage of an effect counts
        _numbered("BY_NOTHING BY_SUMMON BY_ABILITY BY_SPECIAL"),
        # A pick: how many targets, and flags
        {"PICKED": 255, "NOTIFIES": 256, "UNFULFILLED": 512, "SNAPSHOT": 1024},
        {"UNDECLARED": 2048},
        # Parts of what an ability costs, for the log
        _numbered(
            "PAID_CP PAID_SPECIAL PAID_CARD PAID_BACKUP PAID_DULL PAID_SOURCE "
            "PAID_REMOVED"
        ),
        # How a program runs, and how it ended
        _numbered("LIVE FIRST RECORDS"),
        _numbered("RUNS RETURNED CHOSE ACTED CANCELS"),
        # Whether a handler chooses targets (``LuaCardRegistry.target_choice``)
        _numbered("CHOOSES_NOT CHOOSES_ANY CHOOSES_ONCE CHOOSES_ELSEWHERE"),
        # How a seat chooses. REPEATS: as in the record of the game; OTHERWISE: only
        # the engine can ask it
        _numbered("TAKES_FIRST DRAWS_LOTS AIMS REPEATS OTHERWISE"),
        # KEEPS_CARDS: nobody is asked, and then "you may discard" means no;
        # NOTES_CHOICES: the game is recorded
        _bits(
            "ASKS_SEARCH ASKS_ORDER ASKS_SEVERAL ASKS_MODE KEEPS_CARDS NOTES_CHOICES"
        ),
        # ``play.CHOICES_OF``
        _numbered("TARGET_CHOICE BURST_CHOICE OPTIONAL_CHOICE DISCARD_CHOICE"),
        _numbered("NEITHER HARMS HELPS"),
        _numbered(
            "NOTE_POWER NOTE_OVERRIDE NOTE_KEYWORD NOTE_SUPPRESSED NOTE_UNBREAKABLE "
            "NOTE_SHIELD NOTE_ONCE NOTE_LOST",
            1,
        ),
        {f"ON_{name}_handler".upper(): i for i, name in enumerate(HANDLERS)},
        {f"TEXT_{name}".upper(): i for i, name in enumerate(TEXTS) if name},
        # Flags of an activated ability
        _bits(
            "TURN_ONLY ONCE DULLS X_COST SPECIAL SACRIFICE_BACKUP DISCARD ODD "
            "CONDITION OTHER_BACKUP SPENDS_SOURCE REMOVES_SOURCE"
        ),
        # Actions: the kind in the top byte, then what it is about
        {name: value << 24 for name, value in kinds.items()},
        # What the core answers. LEFT_...: it cannot play this move yet, and why
        {"DONE": 0},
        {name: -2 - i for i, name in enumerate(left)},
        questions,
        log,
        nodes,
        permanent,
        {"ZONE": zone},
        player,
        entry,
        event,
        waiting,
        note,
        frame,
        paid,
        known,
        choice,
        position,
        entity,
        state,
        ability,
        handler,
        node,
        spec,
        grant,
        condition,
        protection,
        damage,
        cost,
        printing,
        {
            "STACK_MAX": STACK_MAX,
            "PENDING_MAX": PENDING_MAX,
            "MEMBERS_MAX": MEMBERS_MAX,
            "PICKS_MAX": PICKS_MAX,
            "CHOSEN_MAX": CHOSEN_MAX,
            "CASTS_MAX": CASTS_MAX,
            "NOTES_MAX": NOTES_MAX,
            "GONE_MAX": GONE_MAX,
            "LOCALS_MAX": LOCALS_MAX,
            "LISTS_MAX": LISTS_MAX,
            "FRAMES_MAX": FRAMES_MAX,
            "WATCHES_ALL": 4,  # besides FORWARD, BACKUP, MONSTER and SUMMON
            "DECK_MAX": DECK_MAX,
            "HAND_MAX": HAND_MAX,
            "HAND_BITS": HAND_BITS,
            "BREAK_MAX": BREAK_MAX,
            "DAMAGE_MAX": DAMAGE_MAX,
            "REMOVED_MAX": REMOVED_MAX,
            "FIELD_MAX": FIELD_MAX,
            "DEALT_MAX": DEALT_MAX,
            "WATCHES_MAX": WATCHES_MAX,
            "WATCH_SIZE": WATCH_SIZE,
            "STEPS_MAX": STEPS_MAX,
            "MODES_MAX": MODES_MAX,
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
