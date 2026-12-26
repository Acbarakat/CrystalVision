"""C side of arrays.py (compiled engine only; see docs/speed.md)."""

from cpython.array cimport array
from cpython.long cimport PyLong_FromVoidPtr


cdef inline int* pointer(object block) except NULL:
    return (<array?> block).data.as_ints


cdef inline object identity(object instance):
    return PyLong_FromVoidPtr(<void*> instance)
