"""C side of arrays.py (compiled engine only; see docs/speed.md)."""

from cpython.array cimport array
from cpython.list cimport PyList_Check, PyList_GET_ITEM, PyList_GET_SIZE, PyList_SetSlice
from cpython.long cimport PyLong_FromVoidPtr
from libc.string cimport memcmp, memcpy


cdef inline int* pointer(object block) except NULL:
    return (<array?> block).data.as_ints


cdef inline object identity(object instance):
    return PyLong_FromVoidPtr(<void*> instance)


cdef inline int copy_block(object to, object block) except -1:
    cdef array a = to, b = block
    memcpy(a.data.as_ints, b.data.as_ints, len(b) * sizeof(int))
    return 0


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
