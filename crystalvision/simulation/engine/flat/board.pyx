# cython: language_level=3, wraparound=False, cdivision=True
"""``board.py`` for the compiled core."""

import time
from array import array

from cpython.array cimport array as c_array
from libc.stdlib cimport free, malloc
from libc.string cimport memcpy

from . cimport core
from .layout cimport FIELD_MAX, HAND_MAX, OUT_MAX, S_SIZE, UNSURE

COPY, PLAY, ACT, SETTLE, LEGAL, PASS = range(6)


cdef class Board:
    """A block, the printing table and room for results."""

    cdef public c_array block
    cdef public c_array table
    cdef int out[OUT_MAX]
    cdef int cp[3 + FIELD_MAX + HAND_MAX]
    cdef int who[6 * FIELD_MAX]

    def __init__(self, block, table):
        if len(block) != S_SIZE:
            raise ValueError("Not a block")
        self.block = block
        self.table = table

    cdef int _step(self, int* S, int what, int a, int b) noexcept:
        cdef int* T = self.table.data.as_ints
        if what == 1:
            return core.play(S, T, a, b, self.out, self.cp, self.who)
        if what == 2:
            return core.act(S, T, a, b, self.who)
        if what == 3:
            return core.settle(S, T, self.who)
        if what == 4:
            return core.legal(S, T, self.out, self.cp, self.who)
        if what == 5:
            return core.pass_priority(S, T, a, self.who)
        return 0

    def play(self, int code, int cards=0):
        return self._step(self.block.data.as_ints, 1, code, cards)

    def act(self, int code, int cards=0):
        return self._step(self.block.data.as_ints, 2, code, cards)

    def settle(self):
        return self._step(self.block.data.as_ints, 3, 0, 0)

    def pass_priority(self, int seat):
        return self._step(self.block.data.as_ints, 5, seat, 0)

    def has_priority_point(self):
        return bool(core.has_priority_point(self.block.data.as_ints))

    def legal(self):
        cdef int n = self._step(self.block.data.as_ints, 4, 0, 0)
        cdef int i, count = n if n > 0 else 0
        if n < -UNSURE:
            count = -n % UNSURE
        return n, [self.out[i] for i in range(count)]

    def seconds(self, int what, int a, int b, int times):
        cdef int* S = <int*> malloc(S_SIZE * sizeof(int))
        cdef int i, total = 0
        start = time.perf_counter()
        for i in range(times):
            memcpy(S, self.block.data.as_ints, S_SIZE * sizeof(int))
            total += self._step(S, what, a, b) + S[i % S_SIZE]
        end = time.perf_counter()
        free(S)
        return end - start if total != -1 else 0.0

    def in_turn(self, list moves, int times, bint playing):
        cdef int* S = <int*> malloc(S_SIZE * sizeof(int))
        cdef int* states = <int*> malloc(len(moves) * S_SIZE * sizeof(int))
        cdef int* what = <int*> malloc(len(moves) * 2 * sizeof(int))
        cdef int i, j, n = len(moves), total = 0
        for i in range(n):
            block, what[2 * i], what[2 * i + 1] = moves[i]
            memcpy(states + i * S_SIZE, (<c_array> block).data.as_ints,
                   S_SIZE * sizeof(int))
        start = time.perf_counter()
        for j in range(times):
            for i in range(n):
                memcpy(S, states + i * S_SIZE, S_SIZE * sizeof(int))
                if playing:
                    total += self._step(S, 1, what[2 * i], what[2 * i + 1])
                total += S[(i + j) % S_SIZE]
        end = time.perf_counter()
        free(S)
        free(states)
        free(what)
        return end - start if total != -1 else 0.0
