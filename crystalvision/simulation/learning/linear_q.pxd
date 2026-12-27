"""C types of linear_q.py (compiled engine only; see docs/speed.md)."""

cimport cython


@cython.locals(values=list, least=double, value=double, index=int, found=list)
cpdef list best_indices(list values)
