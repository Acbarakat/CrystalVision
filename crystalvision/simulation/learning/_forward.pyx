# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
# cython: initializedcheck=False, nonecheck=False
"""The distillation network (``network.DistillNet``) for one position, bit for bit.

torch needs about 2.3 ms for a position with 16 tokens, and nearly all of that goes into
starting its 100 or so small operations. The arithmetic itself takes about 0.1 ms. This
module does the same arithmetic in the same order, so every bit of the result is the
same. ``inference.py`` checks that against the installed torch before it uses this.

A sum of floats depends on the order of its additions. What torch 2.x does with one
thread on a CPU with AVX2 (MKL for products, oneDNN for GELU, SLEEF for ``exp``):

* A product ``x @ w`` takes the rows of ``x`` in blocks of six and the columns of the
  result in blocks of 16. A cell is one chain of fused multiply-adds (:func:`_chain`).
  Three rows that are left over have two chains, for even and odd places
  (:func:`_pairs`), and so do up to eight columns that are left over. One or two rows
  that are left over have two chains as well, but their steps are not fused
  (:func:`_loose`). Chains end after 256 places, and the next one is added.
* With only one row, or only one column, a cell is a dot product in eight lanes
  (:func:`_dots`).
* From 56 rows on it is different again. ``fits`` says no to that many, and torch plays
  such a position.
"""

from libc.math cimport expf, sqrtf
from libc.stdlib cimport free
from libc.string cimport memcpy, memset

import numpy as np

cdef extern from "math.h" nogil:
    float fmaf(float, float, float)

cdef extern from "stdlib.h" nogil:
    int posix_memalign(void**, size_t, size_t)

cdef extern from "immintrin.h" nogil:
    ctypedef struct __m256:
        pass
    ctypedef struct __m256i:
        pass
    __m256 _mm256_loadu_ps(const float*)
    void _mm256_storeu_ps(float*, __m256)
    __m256 _mm256_set1_ps(float)
    __m256 _mm256_setzero_ps()
    __m256 _mm256_broadcast_ss(const float*)
    __m256 _mm256_fmadd_ps(__m256, __m256, __m256)
    __m256 _mm256_fnmadd_ps(__m256, __m256, __m256)
    __m256 _mm256_add_ps(__m256, __m256)
    __m256 _mm256_sub_ps(__m256, __m256)
    __m256 _mm256_mul_ps(__m256, __m256)
    __m256 _mm256_div_ps(__m256, __m256)
    __m256 _mm256_max_ps(__m256, __m256)
    __m256 _mm256_min_ps(__m256, __m256)
    __m256 _mm256_and_ps(__m256, __m256)
    __m256 _mm256_andnot_ps(__m256, __m256)
    __m256 _mm256_xor_ps(__m256, __m256)
    __m256 _mm256_floor_ps(__m256)
    __m256 _mm256_cmp_ps(__m256, __m256, int)
    __m256 _mm256_castsi256_ps(__m256i)
    __m256i _mm256_cvtps_epi32(__m256)
    __m256 _mm256_cvtepi32_ps(__m256i)
    __m256i _mm256_set1_epi32(int)
    __m256i _mm256_add_epi32(__m256i, __m256i)
    __m256i _mm256_sub_epi32(__m256i, __m256i)
    __m256i _mm256_slli_epi32(__m256i, int)
    __m256i _mm256_srai_epi32(__m256i, int)
    int _CMP_LT_OS
    void _mm_prefetch(const char*, int)
    int _MM_HINT_T0

cdef extern from *:
    bint HAS_AVX2 "__builtin_cpu_supports(\"avx2\")"
    bint HAS_FMA "__builtin_cpu_supports(\"fma\")"

ctypedef const float* In

cdef enum:
    D = 128  # numbers per token
    HEADS = 4
    HEAD = 32  # numbers per token and head
    WIDE = 256  # numbers per token inside of a feed-forward layer
    STATE = 8  # tokens before the entities: the scalars and seven zones
    ROWS = 55  # tokens, or actions, that a product can have
    # The step of a ``range`` has to be the number itself
    LANES = 8
    PANEL = 16
    CHAIN = 256  # places after which a chain ends
    VECTORS = 16  # of a token

cdef float* room_for(size_t count) except NULL:
    """Room for so many numbers, from the start of a line of the cache on"""
    cdef void* found = NULL
    if posix_memalign(&found, 64, count * sizeof(float)):
        raise MemoryError
    return <float*> found


cdef float ZEROS[4 * D]
memset(ZEROS, 0, sizeof(ZEROS))


def supported() -> bool:
    """Whether this CPU has the instructions."""
    return HAS_AVX2 and HAS_FMA


def fits(int entities, int actions) -> bool:
    """Whether a position is one for :class:`Network`."""
    return 0 <= entities <= ROWS - STATE and 0 < actions <= ROWS


# ----------------------------------------------------------------------
# Products. Each kernel makes PANEL columns (or LANES) of some rows: ``x`` has the rows,
# ``b`` the columns, side by side, ``step`` numbers from one place to the next, and
# ``c`` what is added at the end.
# ----------------------------------------------------------------------
cdef inline void _finish(__m256 low, __m256 high, In c, float* out) noexcept nogil:
    _mm256_storeu_ps(out, _mm256_add_ps(low, _mm256_loadu_ps(c)))
    _mm256_storeu_ps(out + LANES, _mm256_add_ps(high, _mm256_loadu_ps(c + LANES)))


cdef inline void _chain(
    int rows, int places, In* x, In b, long step, In* c, float** out, In ahead
) noexcept nogil:
    """Four to six rows: one chain of fused steps."""
    cdef __m256 a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, v, low, high
    cdef In x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3], x4 = x[4], x5 = x[5]
    cdef int k
    a0 = a1 = a2 = a3 = a4 = a5 = _mm256_setzero_ps()
    a6 = a7 = a8 = a9 = a10 = a11 = _mm256_setzero_ps()
    for k in range(places):
        if ahead != NULL:
            _mm_prefetch(<const char*> (ahead + k * step), _MM_HINT_T0)
        low = _mm256_loadu_ps(b)
        high = _mm256_loadu_ps(b + LANES)
        b += step
        v = _mm256_broadcast_ss(x0 + k)
        a0 = _mm256_fmadd_ps(v, low, a0)
        a1 = _mm256_fmadd_ps(v, high, a1)
        v = _mm256_broadcast_ss(x1 + k)
        a2 = _mm256_fmadd_ps(v, low, a2)
        a3 = _mm256_fmadd_ps(v, high, a3)
        v = _mm256_broadcast_ss(x2 + k)
        a4 = _mm256_fmadd_ps(v, low, a4)
        a5 = _mm256_fmadd_ps(v, high, a5)
        v = _mm256_broadcast_ss(x3 + k)
        a6 = _mm256_fmadd_ps(v, low, a6)
        a7 = _mm256_fmadd_ps(v, high, a7)
        if rows > 4:
            v = _mm256_broadcast_ss(x4 + k)
            a8 = _mm256_fmadd_ps(v, low, a8)
            a9 = _mm256_fmadd_ps(v, high, a9)
        if rows > 5:
            v = _mm256_broadcast_ss(x5 + k)
            a10 = _mm256_fmadd_ps(v, low, a10)
            a11 = _mm256_fmadd_ps(v, high, a11)
    _finish(a0, a1, c[0], out[0])
    _finish(a2, a3, c[1], out[1])
    _finish(a4, a5, c[2], out[2])
    _finish(a6, a7, c[3], out[3])
    if rows > 4:
        _finish(a8, a9, c[4], out[4])
    if rows > 5:
        _finish(a10, a11, c[5], out[5])


cdef inline void _pairs(int places, In* x, In b, long step, In* c, float** out) noexcept nogil:
    """Three rows: a chain of fused steps for even places and one for odd ones."""
    cdef __m256 a0, a1, a2, a3, a4, a5, b0, b1, b2, b3, b4, b5, v, low, high
    cdef In x0 = x[0], x1 = x[1], x2 = x[2]
    cdef int k
    a0 = a1 = a2 = a3 = a4 = a5 = _mm256_setzero_ps()
    b0 = b1 = b2 = b3 = b4 = b5 = _mm256_setzero_ps()
    for k in range(0, places - 1, 2):
        low = _mm256_loadu_ps(b)
        high = _mm256_loadu_ps(b + LANES)
        b += step
        v = _mm256_broadcast_ss(x0 + k)
        a0 = _mm256_fmadd_ps(v, low, a0)
        a1 = _mm256_fmadd_ps(v, high, a1)
        v = _mm256_broadcast_ss(x1 + k)
        a2 = _mm256_fmadd_ps(v, low, a2)
        a3 = _mm256_fmadd_ps(v, high, a3)
        v = _mm256_broadcast_ss(x2 + k)
        a4 = _mm256_fmadd_ps(v, low, a4)
        a5 = _mm256_fmadd_ps(v, high, a5)
        low = _mm256_loadu_ps(b)
        high = _mm256_loadu_ps(b + LANES)
        b += step
        v = _mm256_broadcast_ss(x0 + k + 1)
        b0 = _mm256_fmadd_ps(v, low, b0)
        b1 = _mm256_fmadd_ps(v, high, b1)
        v = _mm256_broadcast_ss(x1 + k + 1)
        b2 = _mm256_fmadd_ps(v, low, b2)
        b3 = _mm256_fmadd_ps(v, high, b3)
        v = _mm256_broadcast_ss(x2 + k + 1)
        b4 = _mm256_fmadd_ps(v, low, b4)
        b5 = _mm256_fmadd_ps(v, high, b5)
    a0 = _mm256_add_ps(a0, b0)
    a1 = _mm256_add_ps(a1, b1)
    a2 = _mm256_add_ps(a2, b2)
    a3 = _mm256_add_ps(a3, b3)
    a4 = _mm256_add_ps(a4, b4)
    a5 = _mm256_add_ps(a5, b5)
    if places % 2:
        k = places - 1
        low = _mm256_loadu_ps(b)
        high = _mm256_loadu_ps(b + LANES)
        v = _mm256_broadcast_ss(x0 + k)
        a0 = _mm256_fmadd_ps(v, low, a0)
        a1 = _mm256_fmadd_ps(v, high, a1)
        v = _mm256_broadcast_ss(x1 + k)
        a2 = _mm256_fmadd_ps(v, low, a2)
        a3 = _mm256_fmadd_ps(v, high, a3)
        v = _mm256_broadcast_ss(x2 + k)
        a4 = _mm256_fmadd_ps(v, low, a4)
        a5 = _mm256_fmadd_ps(v, high, a5)
    _finish(a0, a1, c[0], out[0])
    _finish(a2, a3, c[1], out[1])
    _finish(a4, a5, c[2], out[2])


cdef inline void _narrow(int places, In* x, In b, long step, In* c, float** out) noexcept nogil:
    """The same for six rows and only LANES columns."""
    cdef __m256 a[6]
    cdef __m256 o[6]
    cdef __m256 v
    cdef int k, r
    for r in range(6):
        a[r] = o[r] = _mm256_setzero_ps()
    for k in range(0, places - 1, 2):
        v = _mm256_loadu_ps(b)
        for r in range(6):
            a[r] = _mm256_fmadd_ps(_mm256_broadcast_ss(x[r] + k), v, a[r])
        v = _mm256_loadu_ps(b + step)
        for r in range(6):
            o[r] = _mm256_fmadd_ps(_mm256_broadcast_ss(x[r] + k + 1), v, o[r])
        b += 2 * step
    for r in range(6):
        a[r] = _mm256_add_ps(a[r], o[r])
        if places % 2:
            v = _mm256_broadcast_ss(x[r] + places - 1)
            a[r] = _mm256_fmadd_ps(v, _mm256_loadu_ps(b), a[r])
        _mm256_storeu_ps(out[r], _mm256_add_ps(a[r], _mm256_loadu_ps(c[r])))


cdef inline void _loose(
    int rows, int places, In* x, In b, long step, In* c, float** out
) noexcept nogil:
    """One or two rows: as :func:`_pairs`, but each step rounds twice."""
    cdef __m256 a0, a1, a2, a3, b0, b1, b2, b3, v, low, high
    cdef In x0 = x[0], x1 = x[1]
    cdef int k
    a0 = a1 = a2 = a3 = b0 = b1 = b2 = b3 = _mm256_setzero_ps()
    for k in range(0, places - 1, 2):
        low = _mm256_loadu_ps(b)
        high = _mm256_loadu_ps(b + LANES)
        b += step
        v = _mm256_broadcast_ss(x0 + k)
        a0 = _mm256_add_ps(a0, _mm256_mul_ps(v, low))
        a1 = _mm256_add_ps(a1, _mm256_mul_ps(v, high))
        if rows > 1:
            v = _mm256_broadcast_ss(x1 + k)
            a2 = _mm256_add_ps(a2, _mm256_mul_ps(v, low))
            a3 = _mm256_add_ps(a3, _mm256_mul_ps(v, high))
        low = _mm256_loadu_ps(b)
        high = _mm256_loadu_ps(b + LANES)
        b += step
        v = _mm256_broadcast_ss(x0 + k + 1)
        b0 = _mm256_add_ps(b0, _mm256_mul_ps(v, low))
        b1 = _mm256_add_ps(b1, _mm256_mul_ps(v, high))
        if rows > 1:
            v = _mm256_broadcast_ss(x1 + k + 1)
            b2 = _mm256_add_ps(b2, _mm256_mul_ps(v, low))
            b3 = _mm256_add_ps(b3, _mm256_mul_ps(v, high))
    a0 = _mm256_add_ps(a0, b0)
    a1 = _mm256_add_ps(a1, b1)
    a2 = _mm256_add_ps(a2, b2)
    a3 = _mm256_add_ps(a3, b3)
    if places % 2:
        low = _mm256_loadu_ps(b)
        high = _mm256_loadu_ps(b + LANES)
        v = _mm256_broadcast_ss(x0 + places - 1)
        a0 = _mm256_add_ps(a0, _mm256_mul_ps(v, low))
        a1 = _mm256_add_ps(a1, _mm256_mul_ps(v, high))
        if rows > 1:
            v = _mm256_broadcast_ss(x1 + places - 1)
            a2 = _mm256_add_ps(a2, _mm256_mul_ps(v, low))
            a3 = _mm256_add_ps(a3, _mm256_mul_ps(v, high))
    _finish(a0, a1, c[0], out[0])
    if rows > 1:
        _finish(a2, a3, c[1], out[1])


cdef void _product(
    int rows,
    int places,
    int columns,
    In x,
    long x_step,  # from one row to the next
    In w,
    long panel,  # from one PANEL of columns to the next
    long step,  # from one place to the next
    In bias,  # NULL for none
    float* out,  # a row needs room for whole panels
    long out_step,
) noexcept nogil:
    """``out = bias + x @ w``"""
    cdef In xs[6]
    cdef In cs[6]
    cdef float* outs[6]
    cdef float nowhere[PANEL]
    cdef In b
    cdef int first, part, i, j, r, some
    for first in range(0, places, 256):
        part = min(CHAIN, places - first)
        for j in range(0, columns, 16):
            b = w + (j // PANEL) * panel + first * step
            i = 0
            while i < rows:
                some = min(6, rows - i)
                for r in range(6):
                    if r < some:
                        xs[r] = x + (i + r) * x_step + first
                        outs[r] = out + (i + r) * out_step + j
                        cs[r] = outs[r] if first else bias + j if bias != NULL else ZEROS
                    else:
                        xs[r], outs[r], cs[r] = ZEROS, nowhere, ZEROS
                if some > 3 and columns - j <= LANES:
                    _narrow(part, xs, b, step, cs, outs)
                elif some == 6 and i == 0 and step == PANEL:
                    _chain(6, part, xs, b, step, cs, outs, b + panel)
                elif some == 6:
                    _chain(6, part, xs, b, step, cs, outs, NULL)
                elif some == 5:
                    _chain(5, part, xs, b, step, cs, outs, NULL)
                elif some == 4:
                    _chain(4, part, xs, b, step, cs, outs, NULL)
                elif some == 3:
                    _pairs(part, xs, b, step, cs, outs)
                elif some == 2:
                    _loose(2, part, xs, b, step, cs, outs)
                else:
                    _loose(1, part, xs, b, step, cs, outs)
                i += some


cdef inline float _sum(__m256 a) noexcept nogil:
    cdef float s[LANES]
    _mm256_storeu_ps(s, a)
    return ((s[0] + s[1]) + (s[4] + s[5])) + ((s[2] + s[3]) + (s[6] + s[7]))


cdef void _dots(int places, int columns, In x, In w, In bias, float* out) noexcept nogil:
    """``out = bias + w @ x`` for one ``x``; ``w`` has a row for each column of ``out``,
    with room for whole lanes."""
    cdef __m256 a[8]
    cdef __m256 v
    cdef float rest[LANES]
    cdef int j, k, r, some, full = places - places % LANES
    memset(rest, 0, sizeof(rest))
    for k in range(full, places):
        rest[k - full] = x[k]
    cdef long step = (places + LANES - 1) // LANES * LANES
    for j in range(0, columns, 8):
        some = min(8, columns - j)
        for r in range(8):
            a[r] = _mm256_setzero_ps()
        if some == 8:
            for k in range(0, full, 8):
                v = _mm256_loadu_ps(x + k)
                for r in range(8):
                    a[r] = _mm256_fmadd_ps(v, _mm256_loadu_ps(w + r * step + k), a[r])
        else:
            for k in range(0, full, 8):
                v = _mm256_loadu_ps(x + k)
                for r in range(some):
                    a[r] = _mm256_fmadd_ps(v, _mm256_loadu_ps(w + r * step + k), a[r])
        if full < places:
            v = _mm256_loadu_ps(rest)
            for r in range(some):
                a[r] = _mm256_fmadd_ps(v, _mm256_loadu_ps(w + r * step + full), a[r])
        for r in range(some):
            out[j + r] = _sum(a[r]) + bias[j + r]
        w += 8 * step


# ----------------------------------------------------------------------
# Functions of one number
# ----------------------------------------------------------------------
cdef inline __m256 _bits(int pattern) noexcept nogil:
    return _mm256_castsi256_ps(_mm256_set1_epi32(pattern))


cdef inline __m256 _exp_for_gelu(__m256 x) noexcept nogil:
    """oneDNN's ``exp``"""
    cdef __m256 one = _mm256_set1_ps(1), smallest = _bits(<int> 0xC2AEAC50), n, p, small
    cdef __m256i power
    small = _mm256_cmp_ps(x, smallest, _CMP_LT_OS)
    x = _mm256_max_ps(_mm256_min_ps(x, _bits(0x42B17218)), smallest)
    n = _mm256_mul_ps(x, _bits(0x3FB8AA3B))
    n = _mm256_floor_ps(_mm256_add_ps(n, _mm256_set1_ps(0.5)))
    x = _mm256_fnmadd_ps(n, _bits(0x3F317218), x)
    power = _mm256_cvtps_epi32(_mm256_sub_ps(n, one))
    power = _mm256_slli_epi32(_mm256_add_epi32(power, _mm256_set1_epi32(127)), 23)
    p = _bits(0x3C07CFCE)
    p = _mm256_fmadd_ps(p, x, _bits(0x3D2B9D0D))
    p = _mm256_fmadd_ps(p, x, _bits(0x3E2AAD40))
    p = _mm256_fmadd_ps(p, x, _bits(0x3EFFFEE3))
    p = _mm256_fmadd_ps(p, x, _bits(0x3F7FFFFB))
    p = _mm256_fmadd_ps(p, x, one)
    p = _mm256_mul_ps(p, _mm256_andnot_ps(small, _mm256_castsi256_ps(power)))
    return _mm256_mul_ps(p, _mm256_set1_ps(2))


cdef inline __m256 _gelu_of(__m256 s) noexcept nogil:
    """oneDNN's ``gelu_erf``, after Abramowitz and Stegun"""
    cdef __m256 one = _mm256_set1_ps(1), sign = _bits(<int> 0x80000000), x, t, p, half
    x = _mm256_mul_ps(s, _bits(0x3F3504F3))
    t = _mm256_fmadd_ps(_bits(0x3EA7BA05), _mm256_andnot_ps(sign, x), one)
    t = _mm256_div_ps(one, t)
    x = _exp_for_gelu(_mm256_xor_ps(_mm256_mul_ps(x, x), sign))
    x = _mm256_mul_ps(_mm256_xor_ps(x, sign), t)
    p = _bits(0x3F87DC22)
    p = _mm256_fmadd_ps(p, t, _bits(<int> 0xBFBA00E3))
    p = _mm256_fmadd_ps(p, t, _bits(0x3FB5F0E3))
    p = _mm256_fmadd_ps(p, t, _bits(<int> 0xBE91A98E))
    p = _mm256_fmadd_ps(p, t, _bits(0x3E827906))
    x = _mm256_xor_ps(_mm256_fmadd_ps(x, p, one), _mm256_and_ps(s, sign))
    half = _mm256_mul_ps(s, _mm256_set1_ps(0.5))
    return _mm256_fmadd_ps(x, half, half)


cdef void _gelu(float* x, int count) noexcept nogil:
    cdef int i
    for i in range(0, count, 8):
        _mm256_storeu_ps(x + i, _gelu_of(_mm256_loadu_ps(x + i)))


cdef inline __m256 _exp(__m256 x) noexcept nogil:
    """SLEEF's ``expf8_u10``"""
    cdef __m256i n = _mm256_cvtps_epi32(_mm256_mul_ps(x, _mm256_set1_ps(1.4426950408889634)))
    cdef __m256i half = _mm256_srai_epi32(n, 1), bias = _mm256_set1_epi32(127)
    cdef __m256 f = _mm256_cvtepi32_ps(n), s, p
    s = _mm256_fmadd_ps(f, _mm256_set1_ps(-0.693145751953125), x)
    s = _mm256_fmadd_ps(f, _mm256_set1_ps(-1.428606765330187045e-06), s)
    p = _mm256_set1_ps(0.000198527617612853646278381)
    p = _mm256_fmadd_ps(p, s, _mm256_set1_ps(0.00139304355252534151077271))
    p = _mm256_fmadd_ps(p, s, _mm256_set1_ps(0.00833336077630519866943359))
    p = _mm256_fmadd_ps(p, s, _mm256_set1_ps(0.0416664853692054748535156))
    p = _mm256_fmadd_ps(p, s, _mm256_set1_ps(0.166666671633720397949219))
    p = _mm256_fmadd_ps(p, s, _mm256_set1_ps(0.5))
    p = _mm256_fmadd_ps(_mm256_mul_ps(s, s), p, s)
    p = _mm256_add_ps(_mm256_set1_ps(1), p)
    n = _mm256_add_epi32(_mm256_sub_epi32(n, half), bias)
    half = _mm256_add_epi32(half, bias)
    p = _mm256_mul_ps(p, _mm256_castsi256_ps(_mm256_slli_epi32(half, 23)))
    p = _mm256_mul_ps(p, _mm256_castsi256_ps(_mm256_slli_epi32(n, 23)))
    return _mm256_andnot_ps(_mm256_cmp_ps(x, _mm256_set1_ps(-104), _CMP_LT_OS), p)


cdef void _softmax(float* x, int count) noexcept nogil:
    """In place, for at least LANES numbers and with room for whole lanes"""
    cdef int i, full = count - count % LANES
    cdef float top = x[0]
    cdef float s[LANES]
    cdef __m256 v, a = _mm256_setzero_ps()
    for i in range(1, count):
        if x[i] > top:
            top = x[i]
    v = _mm256_set1_ps(top)
    for i in range(0, count, 8):
        _mm256_storeu_ps(x + i, _exp(_mm256_sub_ps(_mm256_loadu_ps(x + i), v)))
    for i in range(0, full, 8):
        a = _mm256_add_ps(a, _mm256_loadu_ps(x + i))
    _mm256_storeu_ps(s, a)
    for i in range(full, count):
        s[i - full] += x[i]
    top = ((s[0] + s[4]) + (s[2] + s[6])) + ((s[1] + s[5]) + (s[3] + s[7]))
    v = _mm256_set1_ps(<float> 1 / top)
    for i in range(0, count, 8):
        _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), v))


cdef float _sigmoid(float x) noexcept nogil:
    cdef float one = 1, e = one + expf(-x)
    return one / e


# ----------------------------------------------------------------------
# Layers
# ----------------------------------------------------------------------
cdef float SHARES[VECTORS]  # 1, 1/2, 1/3...
cdef float WEIGHTS[LANES]  # what a lane counts after those before it
cdef int _i
for _i in range(VECTORS):
    SHARES[_i] = <float> 1 / <float> (_i + 1)
for _i in range(LANES):
    WEIGHTS[_i] = <float> 1 / <float> (_i + 1)


cdef void _add(float* x, In y, int count) noexcept nogil:
    cdef int i
    for i in range(0, count, 8):
        _mm256_storeu_ps(
            x + i, _mm256_add_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i))
        )


cdef void _layer_norm(In x, In gamma, In beta, float eps, float* out, int rows) noexcept nogil:
    """Mean and variance after Welford: of each lane, then of the lanes one by one"""
    cdef int i, j, r, some
    cdef __m256 m[4]
    cdef __m256 v[4]
    cdef __m256 z, d, share, scale
    cdef float means[LANES]
    cdef float sums[LANES]
    cdef float mean, sum_, delta
    cdef In y
    for i in range(0, rows, 4):
        some = min(4, rows - i)
        for r in range(4):
            m[r] = v[r] = _mm256_setzero_ps()
        for j in range(VECTORS):
            share = _mm256_set1_ps(SHARES[j])
            for r in range(4):  # as fast as one row: a step waits for the one before it
                z = _mm256_loadu_ps(x + (r if r < some else 0) * D + LANES * j)
                d = _mm256_sub_ps(z, m[r])
                m[r] = _mm256_fmadd_ps(share, d, m[r])
                v[r] = _mm256_fmadd_ps(d, _mm256_sub_ps(z, m[r]), v[r])
        for r in range(some):
            _mm256_storeu_ps(means, m[r])
            _mm256_storeu_ps(sums, v[r])
            mean = sum_ = 0
            for j in range(LANES):
                delta = means[j] - mean
                mean = fmaf(WEIGHTS[j], delta, mean)
                sum_ += fmaf(delta * delta * WEIGHTS[j], j * (VECTORS), sums[j])
            scale = _mm256_set1_ps(<float> 1 / sqrtf(sum_ / <float> D + eps))
            z = _mm256_set1_ps(-mean)
            for j in range(0, D, 8):
                d = _mm256_mul_ps(_mm256_add_ps(_mm256_loadu_ps(x + j), z), scale)
                d = _mm256_fmadd_ps(d, _mm256_loadu_ps(gamma + j), _mm256_loadu_ps(beta + j))
                _mm256_storeu_ps(out + j, d)
            x += D
            out += D


cdef void _attend(int tokens, bint padded, In qkv, float* out, float* room) noexcept nogil:
    """One head: ``softmax(q @ k / sqrt(HEAD)) @ v``. ``padded``: nobody looks at the
    last token."""
    cdef int i, j, k, wide = (tokens + PANEL - 1) // PANEL * PANEL
    cdef In key = qkv + D
    cdef float* keys = room + tokens * wide
    cdef __m256 scale = _mm256_set1_ps(5.656854249492381)
    if tokens % PANEL:
        memset(keys + (wide - PANEL) * HEAD, 0, PANEL * HEAD * sizeof(float))
    for j in range(tokens):
        for k in range(HEAD):
            keys[(j // PANEL * HEAD + k) * PANEL + j % PANEL] = key[k]
        key += 3 * D
    _product(tokens, HEAD, tokens, qkv, 3 * D, keys, PANEL * HEAD, PANEL, NULL, room, wide)
    for i in range(tokens):
        for j in range(i * wide, i * wide + tokens, 8):
            _mm256_storeu_ps(room + j, _mm256_div_ps(_mm256_loadu_ps(room + j), scale))
        if padded:
            room[i * wide + tokens - 1] = -1e9
        _softmax(room + i * wide, tokens)
    _product(tokens, tokens, HEAD, room, wide, qkv + 2 * D, PANEL, 3 * D, NULL, out, D)


cdef class Linear:
    """A linear layer."""

    cdef float* panels
    cdef float* rows
    cdef float* bias
    cdef int places, columns

    def __cinit__(self, const float[:, :] weight, const float[:] bias):
        cdef int j, k, m = weight.shape[0], n = weight.shape[1]
        cdef long wide = (m + PANEL - 1) // PANEL * PANEL
        cdef long step = (n + LANES - 1) // LANES * LANES
        self.columns, self.places = m, n
        self.panels = room_for(wide * n)
        self.rows = room_for(m * step)
        self.bias = room_for(wide)
        memset(self.panels, 0, wide * n * sizeof(float))
        memset(self.rows, 0, m * step * sizeof(float))
        memset(self.bias, 0, wide * sizeof(float))
        for j in range(m):
            self.bias[j] = bias[j]
            for k in range(n):
                self.rows[j * step + k] = weight[j, k]
                self.panels[(j // PANEL * n + k) * PANEL + j % PANEL] = weight[j, k]

    def __dealloc__(self):
        free(self.panels)
        free(self.rows)
        free(self.bias)

    cdef void go(self, In x, int rows, float* out, long out_step) noexcept nogil:
        cdef int i, n = self.places
        if rows == 1 or self.columns == 1:
            for i in range(rows):
                _dots(n, self.columns, x + i * n, self.rows, self.bias, out + i * out_step)
        else:
            _product(
                rows, n, self.columns, x, n, self.panels, PANEL * n, PANEL, self.bias, out, out_step
            )


cdef class Norm:
    """Layer normalization."""

    cdef float gamma[D]
    cdef float beta[D]

    def __cinit__(self, const float[:] weight, const float[:] bias):
        cdef int i
        for i in range(D):
            self.gamma[i], self.beta[i] = weight[i], bias[i]

    cdef void go(self, In x, int rows, float* out) noexcept nogil:
        _layer_norm(x, self.gamma, self.beta, 1e-5, out, rows)


cdef class Block:
    """One layer of the transformer."""

    cdef Norm before, between
    cdef Linear qkv, mix, widen, narrow

    def __cinit__(self, weights: dict, str name):
        self.before, self.between = _norm(weights, name + "ln1"), _norm(weights, name + "ln2")
        self.qkv, self.mix = _linear(weights, name + "qkv"), _linear(weights, name + "out")
        self.widen = _linear(weights, name + "ff.0")
        self.narrow = _linear(weights, name + "ff.2")

    cdef void go(
        self, float* x, int tokens, bint padded, float* a, float* b, float* room
    ) noexcept nogil:
        cdef int head
        self.before.go(x, tokens, a)
        self.qkv.go(a, tokens, b, 3 * D)
        for head in range(HEADS):
            _attend(tokens, padded, b + HEAD * head, a + HEAD * head, room)
        self.mix.go(a, tokens, b, D)
        _add(x, b, tokens * D)
        self.between.go(x, tokens, a)
        self.widen.go(a, tokens, b, WIDE)
        _gelu(b, tokens * WIDE)
        self.narrow.go(b, tokens, a, D)
        _add(x, a, tokens * D)


def _linear(weights: dict, name: str) -> Linear:
    return Linear(weights[f"{name}.weight"], weights[f"{name}.bias"])


def _norm(weights: dict, name: str) -> Norm:
    return Norm(weights[f"{name}.weight"], weights[f"{name}.bias"])


cdef class Network:
    """``DistillNet`` with the weights of a checkpoint (name -> array)."""

    cdef Linear card, dyn, pool, scalar, act, act_in, act_mid, act_out, value_in, value_out
    cdef Norm last
    cdef list blocks
    cdef float[:, ::1] zone, pool_token, act_type
    cdef float* room
    cdef int cards, dyns, pools, scalars, feats

    def __cinit__(self, weights: dict):
        self.card, self.dyn = _linear(weights, "card_proj"), _linear(weights, "dyn_proj")
        self.pool, self.scalar = _linear(weights, "pool_proj"), _linear(weights, "scalar_proj")
        self.act, self.last = _linear(weights, "act_proj"), _norm(weights, "ln")
        self.act_in, self.act_mid = _linear(weights, "act_head.0"), _linear(weights, "act_head.2")
        self.act_out = _linear(weights, "act_head.4")
        self.value_in = _linear(weights, "value_head.0")
        self.value_out = _linear(weights, "value_head.2")
        self.zone = np.array(weights["zone_emb.weight"], np.float32)
        self.pool_token = np.array(weights["pool_emb"], np.float32)
        self.act_type = np.array(weights["act_type_emb.weight"], np.float32)
        layers = len([name for name in weights if name.endswith(".qkv.weight")])
        self.blocks = [Block(weights, f"blocks.{i}.") for i in range(layers)]
        # Tokens, two times three numbers for each of theirs, attention, and cards
        self.room = room_for(ROWS * (1 + 4 + 4 + 2) * D)

    def __dealloc__(self):
        free(self.room)

    def evaluate(
        self,
        const float[:, ::1] table,  # the features of cards
        const int[::1] rows,  # which of them the entities are
        const signed char[::1] zones,
        const float[:, ::1] dyn,
        const float[:, ::1] pools,
        const float[::1] scalars,
        const signed char[::1] act_type,
        const short[::1] act_src,
        const short[::1] act_tgt,
        const float[:, ::1] act_feats,
    ):
        """``(logits, P(win))`` of one position (``encoder.py``) that :func:`fits`."""
        cdef int entities = rows.shape[0], actions = act_type.shape[0], i, k, n
        # Without entities, torch gets one that is masked.
        cdef int tokens = STATE + max(entities, 1)
        cdef float* x = self.room
        cdef float* a = x + ROWS * D
        cdef float* b = a + ROWS * 4 * D
        cdef float* room = b + ROWS * 4 * D
        cdef float* y
        cdef float value[PANEL]
        cdef Block block
        if not fits(entities, actions):
            raise ValueError(f"{entities} entities and {actions} actions do not fit")
        if not (
            zones.shape[0] == dyn.shape[0] == entities
            and act_src.shape[0] == act_tgt.shape[0] == act_feats.shape[0] == actions
            and table.shape[1] == self.card.places
            and dyn.shape[1] == self.dyn.places
            and pools.shape[0] == STATE - 1
            and pools.shape[1] == self.pool.places
            and scalars.shape[0] == self.scalar.places
            and act_feats.shape[1] == self.act.places
        ):
            raise ValueError("the arrays do not have the shapes of one position")
        for i in range(entities):
            if not (0 <= rows[i] < table.shape[0] and 0 <= zones[i] < self.zone.shape[0]):
                raise IndexError("no such card or zone")
        for i in range(actions):
            if not (
                0 <= act_type[i] < self.act_type.shape[0]
                and act_src[i] < entities
                and act_tgt[i] < entities
            ):
                raise IndexError("no such type of action, or entity")
        # Tokens
        n = self.card.places
        for i in range(entities):
            memcpy(b + i * n, &table[rows[i], 0], n * sizeof(float))
        self.scalar.go(&scalars[0], 1, x, D)
        y = x + D
        self.pool.go(&pools[0, 0], STATE - 1, y, D)
        _add(y, &self.pool_token[0, 0], (STATE - 1) * D)
        y = x + STATE * D
        if entities:
            self.card.go(b, entities, y, D)
            for i in range(entities):
                _add(y + i * D, &self.zone[zones[i], 0], D)
            self.dyn.go(&dyn[0, 0], entities, a, D)
            _add(y, a, entities * D)
        else:
            memset(y, 0, D * sizeof(float))
        for block in self.blocks:
            block.go(x, tokens, entities == 0, a, b, room)
        self.last.go(x, tokens, a)
        # Actions: the state, the action, the entity it is with and its target
        y = b
        self.act.go(&act_feats[0, 0], actions, x, D)
        for i in range(actions):
            memcpy(y, a, D * sizeof(float))
            memcpy(y + D, &self.act_type[act_type[i], 0], D * sizeof(float))
            _add(y + D, x + i * D, D)
            for k in (act_src[i], act_tgt[i]):
                y += D
                if k < 0:
                    memset(y + D, 0, D * sizeof(float))
                else:
                    memcpy(y + D, a + (STATE + k) * D, D * sizeof(float))
            y += 2 * D
        self.act_in.go(b, actions, x, D)
        _gelu(x, actions * D)
        self.act_mid.go(x, actions, b, D)
        _gelu(b, actions * D)
        logits = np.empty(actions, np.float32)
        cdef float[::1] out = logits
        self.act_out.go(b, actions, &out[0], 1)
        self.value_in.go(a, 1, x, D)
        _gelu(x, D)
        self.value_out.go(x, 1, value, 1)
        return logits, <double> _sigmoid(value[0])
