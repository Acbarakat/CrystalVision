cimport cython

cdef enum:
    GENERIC = 1
    HASTE = 2
    BACKATTACK = 4
    OWNCOST = 8
    FIELDCOST = 16
    ANYCP = 32
    LOCKS = 64
    GRANTS = 128
    CONDKEY = 256
    LOSEKEY = 512
    CANNOTPARTY = 1024
    PARTYANY = 2048
    PARTYTEXT = 4096
    ATTACKLIMIT = 8192
    PHASESTART = 16384
    LDEXEMPT = 32768
    LDEXC = 65536
    ODDNEED = 262144
    SUMMONCOST = 524288
    STATETRIGGER = 1048576
    DAMAGEZONE = 2097152
    DULL = 1
    TEMPFORWARD = 4
    RARE = 8
    A_TURNONLY = 1
    A_ONCE = 2
    A_DULL = 4
    A_XCOST = 8
    A_SPECIAL = 16
    A_SACBACKUP = 32
    A_DISCARD = 64
    A_ODD = 128
    A_CONDITION = 256
    A_EXCLSAC = 512
    Q_FLAGS = 0
    Q_POWER = 1
    Q_KIND = 2
    Q_COST = 3
    Q_NEED = 4
    Q_COUNT = 5
    Q_LD = 6
    Q_NNAMES = 7
    Q_NABIL = 8
    Q_ELEMENTS = 9
    Q_CP = 10
    Q_NAMES = 11
    Q_ABIL = 15
    Q_SIZE = 43
    A_F_FLAGS = 0
    A_F_WINDOW = 1
    A_F_NEED = 2
    A_F_COUNT = 3
    A_F_COST = 4
    A_F_DAMAGE = 5
    A_F_NAME = 6
    A_F_SIZE = 7
    F_CARD = 0
    F_ENTERED = 1
    F_ATTACKED = 2
    F_ATTACKS = 3
    F_USED = 4
    F_SUPPRESSED = 5
    F_LIMIT = 6
    F_SIDE = 7
    F_DAMAGE = 8
    F_BONUS = 9
    F_OVERRIDE = 10
    F_FLAGS = 11
    F_SIZE = 12
    P_NFIELD = 0
    P_NDECK = 3
    P_NHAND = 4
    P_NBREAK = 5
    P_NDAMAGE = 6
    P_NREMOVED = 7
    P_HAND = 8
    P_DECK = 32
    P_BREAK = 92
    P_DZONE = 192
    P_REMOVED = 200
    P_FIELD = 300
    P_SIZE = 876
    S_TURN = 0
    S_TP = 1
    S_PHASE = 2
    S_STEP = 3
    S_RESPONSE = 4
    S_PASSED = 5
    S_NSTACK = 6
    S_INTENT = 7
    S_RNG = 8
    S_PLAYERS = 633
    S_SIZE = 2385
    SUMMON = 3
    FORWARD = 0
    PLAY = 16777216
    ATTACK = 33554432
    PARTY = 50331648
    ABILITY = 67108864
    PASS = 83886080
    ENDTURN = 100663296
    FZ = 192

@cython.locals(active=int, made=int, most=int, used=int)
cdef int reachable(int total, int needed, int backups, int backups_of, int discards, int discards_of, int capped) noexcept

@cython.locals(b=int, d=int, f=int, i=int, m=int, q=int)
cdef void read_sources(int* S, int* T, int p, int* C) noexcept

@cython.locals(b=int, bit=int, bo=int, d=int, do=int, i=int)
cdef int can_pay(int* S, int* T, int p, int* C, int total, int element, int needed, int capped, int nb, int nb2, int nc, int nc2) noexcept

@cython.locals(i=int, j=int)
cdef int share_name(int* T, int a, int b) noexcept

@cython.locals(found=int, i=int, z=int)
cdef int field_flags(int* S, int* T, int p) noexcept

@cython.locals(q=int)
cdef int has_haste(int* S, int* T, int f, int both) noexcept

cdef int may_attack(int* S, int* T, int f, int both) noexcept

@cython.locals(both=int, i=int)
cdef int parties(int* S, int* T, int p, int* E, int n_e, int left, int start, int mask, int shared, int* out, int n) noexcept

@cython.locals(capped=int, cost=int, count=int, flags=int, k=int, nb=int, need=int, r=int, step=int, window=int, x=int, y=int)
cdef int usable(int* S, int* T, int seat, int p, int z, int i, int f, int q, int a, int* C, int both) noexcept

@cython.locals(i=int)
cdef int has_name(int* T, int q, int name) noexcept

@cython.locals(blocked=int, both=int, deploys=int, empty=int, f=int, flags=int, i=int, j=int, k=int, lua=int, main=int, mine=int, n=int, n_e=int, o=int, p=int, prep=int, q=int, r=int, seat=int, theirs=int, w=int, z=int)
cdef int legal(int* S, int* T, int* out, int* C, int* E) noexcept
