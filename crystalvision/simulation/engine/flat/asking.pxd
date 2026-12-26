"""C types of asking.py (compiled engine only; see docs/speed.md)."""


cdef class Asked:
    cdef int answer(self, int what, int a, int b) noexcept


cdef Asked _asked

cpdef void answers(Asked asked) noexcept
cpdef int ask(int what, int a, int b) noexcept
