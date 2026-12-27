# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
# cython: initializedcheck=False, nonecheck=False
"""The distillation network (``network.DistillNet``), bit for bit as for one position.

torch needs about 2.3 ms for a position with 16 tokens, and nearly all of that goes into
starting its 100 or so small operations. The arithmetic itself takes about 0.1 ms. This
module does the same arithmetic in the same order, so every bit of the result is the
same. ``inference.py`` checks that against the installed torch before it uses this.
Several positions can go through it side by side. Torch would pad them to one size, and
so change the last bits; here each has its own products.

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

from libc.math cimport exp, expf, sqrtf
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
    MANY = 8  # positions side by side: what they need at a time fits in the L2 cache
    MOST = 440  # MANY * ROWS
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


cdef float ZEROS[CHAIN]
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


cdef struct Rows:
    # Rows to multiply, of one or more matrices, and where the results go. Which sums a
    # row has depends on its place in its matrix (``_put``) and on nothing else, so rows
    # of different matrices can share a block.
    int chained, paired, loose
    In x[3 * MOST]
    float* out[3 * MOST]


cdef inline void _put(Rows* rows, int row, int of, In x, float* out) noexcept nogil:
    """Add row number ``row`` of a matrix with ``of`` rows, which has at least two."""
    cdef int left = of % 6, i
    if left > 3 or row < of - left:
        i = rows.chained
        rows.chained += 1
    elif left == 3:
        i = MOST + rows.paired
        rows.paired += 1
    else:
        i = 2 * MOST + rows.loose
        rows.loose += 1
    rows.x[i], rows.out[i] = x, out


cdef inline void _empty(Rows* rows) noexcept nogil:
    rows.chained = rows.paired = rows.loose = 0


cdef void _products(
    Rows* rows,
    int places,
    int columns,
    In w,
    long panel,  # from one PANEL of columns to the next
    long step,  # from one place to the next
    In bias,  # NULL for none
) noexcept nogil:
    """``out = bias + x @ w`` for each of ``rows``; ``out`` needs room for whole panels.
    All rows meet a panel of ``w`` before the next one: to load it takes about as long as
    to multiply it with ten rows."""
    cdef In xs[6]
    cdef In cs[6]
    cdef float* outs[6]
    cdef float nowhere[PANEL]
    cdef In b
    cdef int first, part, i, j, r, some, at, kind, count, most
    for first in range(0, places, 256):
        part = min(CHAIN, places - first)
        for j in range(0, columns, 16):
            b = w + (j // PANEL) * panel + first * step
            for kind in range(3):
                most = 6 if kind == 0 else 3 if kind == 1 else 2
                count = rows.chained if kind == 0 else rows.paired if kind == 1 else rows.loose
                at = kind * MOST
                while count > 0:
                    some = min(most, count)
                    for r in range(6):
                        if r < some:
                            xs[r] = rows.x[at + r] + first
                            outs[r] = rows.out[at + r] + j
                            cs[r] = outs[r] if first else bias + j if bias != NULL else ZEROS
                        else:
                            xs[r], outs[r], cs[r] = ZEROS, nowhere, ZEROS
                    if kind == 1:
                        _pairs(part, xs, b, step, cs, outs)
                    elif kind == 2 and some == 2:
                        _loose(2, part, xs, b, step, cs, outs)
                    elif kind == 2:
                        _loose(1, part, xs, b, step, cs, outs)
                    elif columns - j <= LANES:
                        _narrow(part, xs, b, step, cs, outs)
                    elif some == 6 and at == 0 and step == PANEL:
                        _chain(6, part, xs, b, step, cs, outs, b + panel)
                    elif some == 6:
                        _chain(6, part, xs, b, step, cs, outs, NULL)
                    elif some == 5:
                        _chain(5, part, xs, b, step, cs, outs, NULL)
                    else:
                        _chain(4, part, xs, b, step, cs, outs, NULL)
                    at += some
                    count -= some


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
cdef int EACH[ROWS]
cdef float SHARES[VECTORS]  # 1, 1/2, 1/3...
cdef float WEIGHTS[LANES]  # what a lane counts after those before it
cdef int _i
for _i in range(ROWS):
    EACH[_i] = _i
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


cdef void _attend(
    int tokens,
    bint padded,
    int count,
    const int* which,
    In qkv,
    float* out,
    float* room,
    Rows* rows,
) noexcept nogil:
    """One head: ``softmax(q @ k / sqrt(HEAD)) @ v`` for ``count`` of the tokens.
    ``padded``: nobody looks at the last token."""
    cdef int i, j, k, wide = (tokens + PANEL - 1) // PANEL * PANEL
    cdef In key = qkv + D
    cdef float* keys = room + count * wide
    cdef __m256 scale = _mm256_set1_ps(5.656854249492381)
    if tokens % PANEL:
        memset(keys + (wide - PANEL) * HEAD, 0, PANEL * HEAD * sizeof(float))
    for j in range(tokens):
        for k in range(HEAD):
            keys[(j // PANEL * HEAD + k) * PANEL + j % PANEL] = key[k]
        key += 3 * D
    _empty(rows)
    for i in range(count):
        _put(rows, which[i], tokens, qkv + which[i] * 3 * D, room + i * wide)
    _products(rows, HEAD, tokens, keys, PANEL * HEAD, PANEL, NULL)
    _empty(rows)
    for i in range(count):
        for j in range(i * wide, i * wide + tokens, 8):
            _mm256_storeu_ps(room + j, _mm256_div_ps(_mm256_loadu_ps(room + j), scale))
        if padded:
            room[i * wide + tokens - 1] = -1e9
        _softmax(room + i * wide, tokens)
        _put(rows, which[i], tokens, room + i * wide, out + i * D)
    _products(rows, tokens, HEAD, qkv + 2 * D, PANEL, 3 * D, NULL)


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

    cdef void go(self, In x, int count, float* out, long out_step, Rows* rows) noexcept nogil:
        """A matrix with ``count`` rows"""
        cdef int i
        _empty(rows)
        self.put(x, count, out, out_step, rows)
        self.multiply(rows, 0, self.columns)

    cdef void put(self, In x, int count, float* out, long out_step, Rows* rows) noexcept nogil:
        """The same, but what is not done yet when this returns waits in ``rows``."""
        cdef int i, n = self.places
        for i in range(count):
            if count == 1 or self.columns == 1:
                _dots(n, self.columns, x + i * n, self.rows, self.bias, out + i * out_step)
            else:
                _put(rows, i, count, x + i * n, out + i * out_step)

    cdef void multiply(self, Rows* rows, int first, int columns) noexcept nogil:
        """The columns from ``first`` on"""
        cdef int n = self.places
        if rows.chained + rows.paired + rows.loose:
            _products(
                rows, n, columns, self.panels + first * n, PANEL * n, PANEL, self.bias + first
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


cdef struct Batch:
    # Positions that go through the network side by side
    int count
    int tokens[MANY]
    int actions[MANY]
    bint padded[MANY]
    int used[MANY]  # how many tokens the heads look at
    int which[MANY][ROWS]  # which these are
    int place[MANY][ROWS]  # token -> its place among them
    float* x[MANY]  # the tokens
    float* a[MANY]  # and other numbers of each of them, or of the actions
    float* b[MANY]  # up to four times as many
    float* acts[MANY]  # what is known of the actions themselves
    short* about[MANY]  # their entities, and then the targets
    Rows rows


cdef class Block:
    """One layer of the transformer."""

    cdef Norm before, between
    cdef Linear qkv, mix, widen, narrow

    def __cinit__(self, weights: dict, str name):
        self.before, self.between = _norm(weights, name + "ln1"), _norm(weights, name + "ln2")
        self.qkv, self.mix = _linear(weights, name + "qkv"), _linear(weights, name + "out")
        self.widen = _linear(weights, name + "ff.0")
        self.narrow = _linear(weights, name + "ff.2")

    cdef void go(self, Batch* these, bint last, float* room) noexcept nogil:
        """``last``: the results are only for the tokens that are used, which come to the
        front. They look at all of the tokens, but nobody looks at the others."""
        cdef int i, r, head, tokens, count
        cdef int counts[MANY]
        cdef const int* which[MANY]
        cdef float* x
        cdef float* a
        cdef float* b
        cdef Rows* rows = &these.rows
        for i in range(these.count):
            if last:
                counts[i], which[i] = these.used[i], these.which[i]
            else:
                counts[i], which[i] = these.tokens[i], EACH
        # Queries, keys and values
        _empty(rows)
        for i in range(these.count):
            tokens, a, b = these.tokens[i], these.a[i], these.b[i]
            self.before.go(these.x[i], tokens, a)
            for r in range(tokens):
                _put(rows, r, tokens, a + r * D, b + r * 3 * D + (D if last else 0))
        self.qkv.multiply(rows, D if last else 0, 2 * D if last else 3 * D)
        if last:
            _empty(rows)
            for i in range(these.count):
                for r in range(counts[i]):
                    _put(
                        rows,
                        which[i][r],
                        these.tokens[i],
                        these.a[i] + which[i][r] * D,
                        these.b[i] + which[i][r] * 3 * D,
                    )
            self.qkv.multiply(rows, 0, D)
        for i in range(these.count):
            tokens, a, b = these.tokens[i], these.a[i], these.b[i]
            for head in range(HEADS):
                _attend(
                    tokens,
                    these.padded[i],
                    counts[i],
                    which[i],
                    b + HEAD * head,
                    a + HEAD * head,
                    room,
                    rows,
                )
        _empty(rows)
        for i in range(these.count):
            self.put(these, i, counts[i], which[i], these.a[i], D, these.b[i], D)
        self.mix.multiply(rows, 0, D)
        _empty(rows)
        for i in range(these.count):
            count, x = counts[i], these.x[i]
            for r in range(count):
                if which[i][r] != r:
                    memcpy(x + r * D, x + which[i][r] * D, D * sizeof(float))
            _add(x, these.b[i], count * D)
            self.between.go(x, count, these.a[i])
            self.put(these, i, count, which[i], these.a[i], D, these.b[i], WIDE)
        self.widen.multiply(rows, 0, WIDE)
        _empty(rows)
        for i in range(these.count):
            _gelu(these.b[i], counts[i] * WIDE)
            self.put(these, i, counts[i], which[i], these.b[i], WIDE, these.a[i], D)
        self.narrow.multiply(rows, 0, D)
        for i in range(these.count):
            _add(these.x[i], these.a[i], counts[i] * D)

    cdef void put(
        self,
        Batch* these,
        int i,
        int count,
        const int* which,
        In x,
        int x_step,
        float* out,
        int out_step,
    ) noexcept nogil:
        """Rows of position ``i``: these tokens, one after the other"""
        cdef int r
        for r in range(count):
            _put(&these.rows, which[r], these.tokens[i], x + r * x_step, out + r * out_step)


def softmax(const float[::1] logits) -> list:
    """``guided._softmax``: NumPy's additions, in NumPy's order."""
    cdef double e[128]
    cdef double sums[8]
    cdef double top = logits[0], total = 0.0
    cdef int n = logits.shape[0], i, k, whole
    if n > 128:
        raise ValueError(f"{n} actions do not fit")
    for i in range(1, n):
        if logits[i] > top:
            top = logits[i]
    for i in range(n):
        e[i] = exp(<double> logits[i] - top)
    i = 0
    if n >= 8:
        whole = n // 8 * 8
        for k in range(8):
            sums[k] = e[k]
        for i in range(8, whole, 8):
            for k in range(8):
                sums[k] += e[i + k]
        total = ((sums[0] + sums[1]) + (sums[2] + sums[3])) + (
            (sums[4] + sums[5]) + (sums[6] + sums[7])
        )
        i = whole
    while i < n:
        total += e[i]
        i += 1
    return [e[i] / total for i in range(n)]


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
    cdef Batch these
    cdef short about[MANY][2 * ROWS]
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
        # For each position: ``Batch``, and then the attention of one
        self.room = room_for((MANY * (1 + 1 + 4 + 1) + 2) * ROWS * D)

    def __dealloc__(self):
        free(self.room)

    def evaluate_many(self, const float[:, ::1] table, list positions):
        """``(logits, P(win))`` of each position that :func:`fits`. ``table`` has the features
        of cards. A position is: which rows of it the entities are, how many entities and
        actions there are, and ``values``, ``small`` and ``about`` (``encoder.Position``).
        This is faster than one after the other, and every bit is the same."""
        cdef int first
        found = []
        for first in range(0, len(positions), 8):
            self._go(table, positions[first : first + MANY], found)
        return found

    cdef int _go(self, const float[:, ::1] table, list positions, list found) except -1:
        cdef Batch* these = &self.these
        cdef Rows* rows = &these.rows
        cdef float* room = self.room
        cdef float value[PANEL]
        cdef float[::1] out
        cdef Block block
        cdef int i, n, layer
        these.count = len(positions)
        for i in range(these.count):
            these.x[i], these.about[i] = room, self.about[i]
            room += self._read(these, i, table, positions[i])
        for layer in range(len(self.blocks)):
            block = self.blocks[layer]
            block.go(these, layer == len(self.blocks) - 1, room)
        _empty(rows)
        for i in range(these.count):
            self.last.go(these.x[i], these.used[i], these.a[i])
            self._gather(these, i)
            self.act_in.put(these.b[i], these.actions[i], these.x[i], D, rows)
        self.act_in.multiply(rows, 0, D)
        _empty(rows)
        for i in range(these.count):
            _gelu(these.x[i], these.actions[i] * D)
            self.act_mid.put(these.x[i], these.actions[i], these.b[i], D, rows)
        self.act_mid.multiply(rows, 0, D)
        for i in range(these.count):
            n = these.actions[i]
            _gelu(these.b[i], n * D)
            logits = np.empty(n, np.float32)
            out = logits
            self.act_out.go(these.b[i], n, &out[0], 1, rows)
            self.value_in.go(these.a[i], 1, these.x[i], D, rows)
            _gelu(these.x[i], D)
            self.value_out.go(these.x[i], 1, value, 1, rows)
            found.append((logits, <double> _sigmoid(value[0])))
        return 0

    cdef long _read(
        self, Batch* these, int which, const float[:, ::1] table, tuple position
    ) except -1:
        """The tokens of a position, and how much room it needs from ``x`` on."""
        cdef const int[::1] rows = position[0]
        cdef int entities = position[1], actions = position[2], i, n
        cdef const float[::1] values = position[3]
        cdef const signed char[::1] small = position[4]
        cdef const short[::1] about = position[5]
        cdef int pools = (STATE - 1) * self.pool.places, dyn = entities * self.dyn.places
        cdef int feats = pools + dyn + self.scalar.places, act_type, src, tgt, zone
        # Without entities, torch gets one that is masked.
        cdef int tokens = STATE + max(entities, 1), most = max(tokens, actions)
        cdef float* x = these.x[which]
        cdef float* a = x + most * D
        cdef float* b = a + most * D
        cdef float* acts = b + most * 4 * D
        cdef float* y
        if not fits(entities, actions):
            raise ValueError(f"{entities} entities and {actions} actions do not fit")
        if not (
            rows.shape[0] == entities
            and table.shape[1] == self.card.places
            and values.shape[0] == feats + actions * self.act.places
            and small.shape[0] == actions + entities
            and about.shape[0] == 2 * actions
        ):
            raise ValueError("the arrays do not have the shapes of one position")
        for i in range(entities):
            zone = small[actions + i]
            if not (0 <= rows[i] < table.shape[0] and 0 <= zone < self.zone.shape[0]):
                raise IndexError("no such card or zone")
        for i in range(actions):
            act_type, src, tgt = small[i], about[i], about[actions + i]
            if not (
                0 <= act_type < self.act_type.shape[0] and src < entities and tgt < entities
            ):
                raise IndexError("no such type of action, or entity")
            these.about[which][i], these.about[which][ROWS + i] = src, tgt
        n = self.card.places
        for i in range(entities):
            memcpy(b + i * n, &table[rows[i], 0], n * sizeof(float))
        self.scalar.go(&values[pools + dyn], 1, x, D, &these.rows)
        y = x + D
        self.pool.go(&values[0], STATE - 1, y, D, &these.rows)
        _add(y, &self.pool_token[0, 0], (STATE - 1) * D)
        y = x + STATE * D
        if entities:
            self.card.go(b, entities, y, D, &these.rows)
            for i in range(entities):
                _add(y + i * D, &self.zone[small[actions + i], 0], D)
            self.dyn.go(&values[pools], entities, a, D, &these.rows)
            _add(y, a, entities * D)
        else:
            memset(y, 0, D * sizeof(float))
        self.act.go(&values[feats], actions, b, D, &these.rows)
        for i in range(actions):
            memcpy(acts + i * D, &self.act_type[small[i], 0], D * sizeof(float))
        _add(acts, b, actions * D)
        self._look(these, which, actions, tokens)
        these.tokens[which], these.actions[which] = tokens, actions
        these.padded[which] = entities == 0
        these.a[which], these.b[which], these.acts[which] = a, b, acts
        return most * 7 * D

    cdef void _look(self, Batch* these, int which, int actions, int tokens) noexcept nogil:
        """Which tokens the heads look at: the state, and the entities of the actions"""
        cdef int* place = these.place[which]
        cdef int i, k, used = 1
        for i in range(tokens):
            place[i] = 0
        for i in range(2 * ROWS):
            k = these.about[which][i]
            if k >= 0 and i % ROWS < actions:
                place[STATE + k] = 1
        these.which[which][0] = 0
        for i in range(STATE, tokens):
            if place[i]:
                these.which[which][used], place[i] = i, used
                used += 1
        these.used[which] = used

    cdef void _gather(self, Batch* these, int which) noexcept nogil:
        """Actions: the state, the action, the entity it is with and its target"""
        cdef float* a = these.a[which]
        cdef float* y = these.b[which]
        cdef int i, k, side
        for i in range(these.actions[which]):
            memcpy(y, a, D * sizeof(float))
            memcpy(y + D, these.acts[which] + i * D, D * sizeof(float))
            for side in range(2):
                k = these.about[which][side * ROWS + i]
                if k < 0:
                    memset(y + (2 + side) * D, 0, D * sizeof(float))
                else:
                    k = these.place[which][STATE + k]
                    memcpy(y + (2 + side) * D, a + k * D, D * sizeof(float))
            y += 4 * D
