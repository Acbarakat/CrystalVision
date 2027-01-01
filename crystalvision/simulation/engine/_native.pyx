# cython: language_level=3
"""Small helpers of the compiled engine."""

from _thread import get_ident

cdef extern from "Python.h":
    int PyObject_GenericSetAttr(object instance, object name, object value) except -1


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

from libc.stdint cimport uint32_t
from libc.stdlib cimport free, malloc, realloc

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
            size = size * 15 // 16 if size > 1024 else size - 16
        else:
            bytes_taken += size
    return bytes_taken
