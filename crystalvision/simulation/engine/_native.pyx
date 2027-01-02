# cython: language_level=3
"""Small helpers of the compiled engine."""

import functools
from _thread import get_ident

cimport cython
from cpython.buffer cimport (
    PyBUF_C_CONTIGUOUS, PyBUF_FORMAT, PyBuffer_Release, PyObject_GetBuffer)
from cpython.ref cimport PyObject
from libc.stdint cimport int64_t, uint32_t
from libc.stdlib cimport free, malloc

cdef extern from "Python.h":
    int PyObject_GenericSetAttr(object instance, object name, object value) except -1
    PyObject* PyDict_GetItemWithError(object, object) except? NULL


def set_attribute(object instance, str name, object value):
    """``object.__setattr__``, which refuses typed classes that define their
    own ``__setattr__``."""
    PyObject_GenericSetAttr(instance, name, value)


_shown = set()


def show_fields(object instance, tuple names):
    """The ``repr`` of a dataclass. The one Cython writes itself works only
    in the thread that imported the module."""
    key = (id(instance), get_ident())
    if key in _shown:  # inside its own fields
        return "..."
    _shown.add(key)
    try:
        shown = ", ".join([f"{name}={getattr(instance, name)!r}" for name in names])
        return f"{type(instance).__qualname__}({shown})"
    finally:
        _shown.discard(key)


#: How many results a large cache keeps for good, and how many more for a while
KEEP = 256


def lru_cache(maxsize=128):
    """``functools.lru_cache``, but of a large cache only :data:`KEEP` results stay and
    as many others until there are more. It does not write down which one was used last:
    forked processes would each need a copy of the pages with these notes."""
    if maxsize is None or maxsize < KEEP:
        return functools.lru_cache(maxsize)
    return Kept


@cython.final
cdef class Kept:
    """The results of a function with plain arguments."""

    cdef public object __wrapped__
    cdef dict first, more
    cdef dict __dict__

    def __init__(self, function):
        self.cache_clear()
        functools.update_wrapper(self, function)

    def __call__(self, *args):
        cdef object key = args
        if len(args) == 1 and type(args[0]) is str:
            key = args[0]
        cdef PyObject* found = PyDict_GetItemWithError(self.first, key)
        if found is NULL:
            found = PyDict_GetItemWithError(self.more, key)
        if found is not NULL:
            return <object>found
        result = self.__wrapped__(*args)
        if len(self.first) < KEEP:
            self.first[key] = result
        else:
            if len(self.more) >= KEEP:
                self.more = {}
            self.more[key] = result
        return result

    def cache_clear(self):
        self.first, self.more = {}, {}


# ----------------------------------------------------------------------
# numpy's ``rows @ weights`` without numpy (``learning/scores.py``)
# ----------------------------------------------------------------------
cdef extern from *:
    """
    #ifndef _WIN32
    #include <dlfcn.h>
    static void *cv_library(const char *path) { return dlopen(path, RTLD_NOW); }
    static void *cv_function(void *from, const char *name) { return dlsym(from, name); }
    #else
    static void *cv_library(const char *path) { return NULL; }
    static void *cv_function(void *from, const char *name) { return NULL; }
    #endif
    """
    void* cv_library(const char* path)
    void* cv_function(void* library, const char* name)

ctypedef void (*Gemv)(
    int, int, int64_t, int64_t, double, const double*, int64_t, const double*,
    int64_t, double, double*, int64_t) noexcept nogil
ctypedef double (*Dot)(
    int64_t, const double*, int64_t, const double*, int64_t) noexcept nogil

cdef Gemv _gemv = NULL
cdef Dot _dot = NULL
cdef enum:
    BY_COLUMN = 102
    TRANSPOSED = 112


def open_blas(str path):
    """Load numpy's OpenBLAS; whether it has the functions that numpy calls."""
    global _gemv, _dot
    cdef void* library = cv_library(path.encode())
    if library == NULL:
        return False
    _dot = <Dot>cv_function(library, b"scipy_cblas_ddot64_")
    _gemv = <Gemv>cv_function(library, b"scipy_cblas_dgemv64_")
    return _dot != NULL and _gemv != NULL


def products(rows, weights):
    """``(rows @ weights).tolist()`` for floats in rows that follow each other."""
    cdef Py_buffer table, vector
    cdef Py_ssize_t count, size, i
    cdef double* out
    PyObject_GetBuffer(rows, &table, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT)
    try:
        PyObject_GetBuffer(weights, &vector, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT)
        try:
            if (table.ndim != 2 or vector.ndim != 1 or table.format != b"d"
                    or vector.format != b"d" or table.shape[1] != vector.shape[0]
                    or vector.shape[0] == 0):
                raise ValueError("rows of floats and as many weights are needed")
            count, size = table.shape[0], table.shape[1]
            if count == 0:
                return []
            if count == 1:  # as numpy does
                return [_dot(size, <double*>table.buf, 1, <double*>vector.buf, 1)]
            out = <double*>malloc(count * sizeof(double))
            if out == NULL:
                raise MemoryError
            try:
                _gemv(BY_COLUMN, TRANSPOSED, size, count, 1.0, <double*>table.buf,
                      size, <double*>vector.buf, 1, 0.0, out, 1)
                return [out[i] for i in range(count)]
            finally:
                free(out)
        finally:
            PyBuffer_Release(&vector)
    finally:
        PyBuffer_Release(&table)


# ----------------------------------------------------------------------
# Memory that forked processes share (``memory.py``)
# ----------------------------------------------------------------------
cdef extern from *:
    """
    #if defined(__GLIBC__) && __GLIBC_PREREQ(2, 33)
    #include <malloc.h>
    #include <unistd.h>
    /* Where the C library takes memory from when none of its free pieces fits. */
    static size_t cv_heap_top(void) {
        struct mallinfo2 now = mallinfo2();
        return (size_t)sbrk(0) - now.keepcost;
    }
    #else
    static size_t cv_heap_top(void) { return 0; }
    #endif

    /* Python's own way to say that an object lives as long as the process: nobody
       counts its references any more, so nobody writes to its page. */
    #if defined(_Py_IMMORTAL_REFCNT)
    #define CV_IMMORTAL _Py_IMMORTAL_REFCNT
    #elif defined(_Py_IMMORTAL_INITIAL_REFCNT)
    #define CV_IMMORTAL _Py_IMMORTAL_INITIAL_REFCNT
    #endif
    #if defined(CV_IMMORTAL) && !defined(Py_GIL_DISABLED)
    static int cv_can_keep(void) { return 1; }
    static int cv_is_kept(PyObject *o) { return _Py_IsImmortal(o); }
    static void cv_keep(PyObject *o) {
        if (PyUnicode_CheckExact(o)) PyObject_Hash(o);  /* it notes the result */
        o->ob_refcnt = CV_IMMORTAL;
    }
    #else
    static int cv_can_keep(void) { return 0; }
    static int cv_is_kept(PyObject *o) { return 1; }
    static void cv_keep(PyObject *o) { }
    #endif

    static int cv_runs(PyObject *o) {
        return PyFrame_Check(o) || PyGen_Check(o) || PyCoro_CheckExact(o);
    }
    static int cv_held(PyObject *o, visitproc visit, void *found) {
        PyCodeObject *code;
        PyObject *key, *value;
        Py_ssize_t at = 0;
        int i;
        if (PyCode_Check(o)) {  /* does not say itself what it holds */
            code = (PyCodeObject *)o;
            PyObject *parts[] = {code->co_consts, code->co_names,
                code->co_exceptiontable, code->co_localsplusnames,
                code->co_localspluskinds, code->co_filename, code->co_name,
                code->co_qualname, code->co_linetable};
            for (i = 0; i < 9; i++) visit(parts[i], found);
            return 0;
        }
        if (PyDict_Check(o))  /* does not say which texts are its keys */
            while (PyDict_Next(o, &at, &key, &value)) visit(key, found);
        if (!PyObject_IS_GC(o) || Py_TYPE(o)->tp_traverse == NULL) return 0;
        return Py_TYPE(o)->tp_traverse(o, visit, found);
    }
    """
    size_t cv_heap_top()
    bint cv_can_keep()
    bint cv_is_kept(void*)
    void cv_keep(void*)
    bint cv_runs(void*)
    int cv_held(void*, int (*)(void*, void*) noexcept, void*)
    void* PyObject_Malloc(size_t)
    void PyObject_Free(void*)

from libc.stdlib cimport realloc

cdef struct Found:
    void** items
    size_t count, room, kept
    void* stop


cdef int _find(void* item, void* found) noexcept:
    cdef Found* all = <Found*>found
    cdef void** more
    if item == NULL or item == all.stop or cv_is_kept(item) or cv_runs(item):
        return 0
    if all.count == all.room:
        more = <void**>realloc(all.items, 2 * all.room * sizeof(void*))
        if more == NULL:
            return 0
        all.items, all.room = more, 2 * all.room
    cv_keep(item)
    all.kept += 1
    all.items[all.count] = item
    all.count += 1
    return 0


def keep_forever(list roots, object stop=None):
    """Make ``roots`` and all that can be reached from them live as long as the
    process, except through ``stop`` and running functions. Returns how many objects
    that are."""
    cdef Found found
    if not cv_can_keep():
        return 0
    found.count = found.kept = 0
    found.room = 4096
    found.stop = <void*>stop
    found.items = <void**>malloc(found.room * sizeof(void*))
    if found.items == NULL:
        raise MemoryError
    for root in roots:
        _find(<void*>root, &found)
        cv_held(<void*>root, _find, &found)  # also if it was kept already
        while found.count:
            found.count -= 1
            cv_held(found.items[found.count], _find, &found)
    free(found.items)
    return found.kept


cdef extern from *:
    """
    #ifdef __linux__
    #include <sys/mman.h>
    static int cv_give_back(size_t start, size_t size) {
        return madvise((void *)start, size, MADV_DONTNEED);
    }
    #else
    static int cv_give_back(size_t start, size_t size) { return -1; }
    #endif
    #ifdef __GLIBC__
    #include <malloc.h>
    static void cv_trim(void) { malloc_trim(0); }
    #else
    static void cv_trim(void) { }
    #endif
    """
    int cv_give_back(size_t start, size_t size)
    void cv_trim()


def give_back(list ranges):
    """Return free memory of the C library to the system, and the pages of ``ranges``,
    which must be (start, size) of mapped files nobody can write to: those come back
    from the file when they are needed."""
    cdef size_t start, size
    cv_trim()
    for start, size in ranges:
        cv_give_back(start, size)


def fill_gaps():
    """Take the free pieces between the objects, so that whatever comes next gets
    pages of its own. Returns how many bytes that are.

    Only while Python uses its usual allocator: it has pools of 16 KB, each for blocks
    of one size, and a pool begins with the number of its blocks in use."""
    cdef size_t size, top, bytes_taken = 0
    cdef int left
    cdef void* piece
    for size in range(16, 513, 16):
        for left in range(200_000):
            piece = PyObject_Malloc(size)
            if piece == NULL:
                break
            if (<uint32_t*>(<size_t>piece & ~<size_t>16383))[0] == 1:  # a new pool
                PyObject_Free(piece)
                break
            bytes_taken += size
    top = cv_heap_top()
    size = 120_000  # larger ones have pages of their own anyway
    while top and size >= 24:
        piece = malloc(size)
        if piece == NULL or <size_t>piece >= top:
            free(piece)
            # Pieces come in steps of 16 bytes, of which the last 8 are in use.
            size = size * 15 // 16 if size > 1024 else (size - 9) // 16 * 16 + 8
        else:
            bytes_taken += size
    return bytes_taken
