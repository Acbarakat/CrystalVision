# cython: language_level=3
import time
from core cimport legal, S_SIZE
from libc.string cimport memcpy
cdef int scratch[S_SIZE]
def run(int[::1] S, int[::1] T, int times):
    cdef int out[256]
    cdef int C[64]
    cdef int E[16]
    cdef int n = 0, i, total = 0
    cdef double a = time.perf_counter(), b, c
    for i in range(times):
        S[7] = i & 1
        n = legal(&S[0], &T[0], out, C, E); total += n
    b = time.perf_counter()
    for i in range(times):
        S[20] = i
        memcpy(scratch, &S[0], S_SIZE * sizeof(int)); total += scratch[i % S_SIZE]
    c = time.perf_counter()
    if n < -1: n = (-n - 2) % 1000
    return [out[i] for i in range(n)] if n != -1 else None, 1e9 * (b - a) / times, 1e9 * (c - b) / times
