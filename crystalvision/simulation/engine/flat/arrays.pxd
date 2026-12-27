"""C side of arrays.py (compiled engine only; see docs/speed.md)."""

from cpython.array cimport array
from cpython.bytearray cimport PyByteArray_AS_STRING, PyByteArray_Check
from cpython.bytes cimport PyBytes_AS_STRING
from cpython.list cimport PyList_Check, PyList_GET_ITEM, PyList_GET_SIZE, PyList_SetSlice
from cpython.long cimport PyLong_FromVoidPtr
from libc.string cimport memcmp, memcpy, memset

from .layout cimport *


cdef inline int* pointer(object block) except NULL:
    return (<array?> block).data.as_ints


cdef inline float* floats(object block) except NULL:
    return (<array?> block).data.as_floats


cdef inline short* shorts(object block) except NULL:
    return (<array?> block).data.as_shorts


cdef inline signed char* signs(object block) except NULL:
    return (<array?> block).data.as_schars


cdef inline int clear(object block) except -1:
    memset((<array?> block).data.as_voidptr, 0, len(block) * sizeof(int))


cdef inline object identity(object instance):
    return PyLong_FromVoidPtr(<void*> instance)


cdef inline void copy_block(int* to, int* block) noexcept:
    copy_rest(to, block)
    copy_part(to, block, S_LOG, block[S_NLOG] * L_SIZE)
    copy_player(to, block, S_PLAYERS)
    copy_player(to, block, S_PLAYERS + P_SIZE)


cdef inline void copy_rest(int* to, int* block) noexcept:
    copy_part(to, block, 0, S_STACK + block[S_NSTACK] * E_SIZE)
    copy_part(to, block, S_PENDING, block[S_NPENDING] * E_SIZE)
    copy_part(to, block, S_CASTS, 2 * block[S_NCASTS])
    copy_part(to, block, S_DEALT, 2 * block[S_NDEALT])
    copy_part(to, block, S_WATCHES, block[S_NWATCHES] * WATCH_SIZE)
    copy_part(to, block, S_NOTES, block[S_NNOTES] * NOTE_SIZE)
    copy_part(to, block, S_GONE, min(block[S_NGONE], GONE_MAX) * F_SIZE)


cdef inline void copy_player(int* to, int* block, int p) noexcept:
    cdef int z
    copy_part(to, block, p, P_DECK)
    copy_part(to, block, p + P_DECK, block[p + P_NDECK])
    copy_part(to, block, p + P_HAND, block[p + P_NHAND])
    copy_part(to, block, p + P_BREAK, block[p + P_NBREAK])
    copy_part(to, block, p + P_DAMAGE, block[p + P_NDAMAGE])
    copy_part(to, block, p + P_REMOVED, block[p + P_NREMOVED])
    for z in range(3):
        copy_part(to, block, p + P_FIELD + z * ZONE, block[p + P_NFIELD + z] * F_SIZE)


cdef inline bint same_player(int* a, int* b, int p) noexcept:
    cdef int z
    if not (
        equal(a, b, p, P_DECK)
        and equal(a, b, p + P_DECK, a[p + P_NDECK])
        and equal(a, b, p + P_HAND, a[p + P_NHAND])
        and equal(a, b, p + P_BREAK, a[p + P_NBREAK])
        and equal(a, b, p + P_DAMAGE, a[p + P_NDAMAGE])
        and equal(a, b, p + P_REMOVED, a[p + P_NREMOVED])
    ):
        return False
    for z in range(3):
        if not equal(a, b, p + P_FIELD + z * ZONE, a[p + P_NFIELD + z] * F_SIZE):
            return False
    return True


cdef inline int common(object ours, object theirs, bint last) except -1:
    cdef Py_ssize_t i, n, m
    if ours is None:
        return 0
    if not (PyList_Check(ours) and PyList_Check(theirs)):
        raise TypeError("Not lists")
    n, m = PyList_GET_SIZE(ours), PyList_GET_SIZE(theirs)
    i = 0
    while i < n and i < m:
        if last:
            if PyList_GET_ITEM(ours, n - 1 - i) != PyList_GET_ITEM(theirs, m - 1 - i):
                break
        elif PyList_GET_ITEM(ours, i) != PyList_GET_ITEM(theirs, i):
            break
        i += 1
    return i


cdef inline void copy_part(int* to, int* block, int start, int count) noexcept:
    memcpy(to + start, block + start, count * sizeof(int))


cdef inline bint equal(int* a, int* b, int start, int count) noexcept:
    return memcmp(a + start, b + start, count * sizeof(int)) == 0


cdef inline bint same(object ours, object theirs) except -1:
    # Zones are subclasses of list, which ``cdef list`` does not allow.
    cdef Py_ssize_t i, n
    if not (PyList_Check(ours) and PyList_Check(theirs)):
        raise TypeError("Not lists")
    n = PyList_GET_SIZE(ours)
    if n != PyList_GET_SIZE(theirs):
        return False
    for i in range(n):
        if PyList_GET_ITEM(ours, i) != PyList_GET_ITEM(theirs, i):
            return False
    return True


cdef inline int refill(object zone, object items) except -1:
    return PyList_SetSlice(zone, 0, PyList_GET_SIZE(zone), items)


cdef inline unsigned char* octets(object packed) except NULL:
    if PyByteArray_Check(packed):
        return <unsigned char*> PyByteArray_AS_STRING(packed)
    return <unsigned char*> PyBytes_AS_STRING(<bytes?> packed)


cdef inline int write_number(unsigned char* to, int at, int value) noexcept:
    cdef unsigned int bits = <unsigned int> value
    cdef int i, size
    if 0 <= value < 252:
        to[at] = <unsigned char> value
        return at + 1
    if value == NONE:
        to[at] = 252
        return at + 1
    size = 2 if bits < 1 << 16 else 3 if bits < 1 << 24 else 4
    to[at] = <unsigned char> (251 + size)
    for i in range(size):
        to[at + 1 + i] = <unsigned char> (bits >> (8 * i))
    return at + 1 + size


cdef inline int number_size(unsigned char* packed, int at) noexcept:
    return packed[at] - 250 if packed[at] >= 253 else 1


cdef inline int read_number(unsigned char* packed, int at) noexcept:
    cdef unsigned int bits = 0
    cdef int i
    if packed[at] < 252:
        return packed[at]
    if packed[at] == 252:
        return NONE
    for i in range(packed[at] - 251):
        bits |= <unsigned int> packed[at + 1 + i] << (8 * i)
    return <int> bits
