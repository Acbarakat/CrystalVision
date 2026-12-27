"""C types of messages.py (compiled engine only; see docs/speed.md)."""

cimport cython

from ..cards cimport Card
from .arrays cimport pointer
from .layout cimport *


@cython.locals(S=cython.p_int, cards=list, found=list, entry=int, end=int, turn=int, what=int, a=int, b=int, c=int, by=int, count=int, members=list, power=int, _=int)
cpdef list lines(object block, object printings, tuple names)
@cython.locals(source=Card)
cpdef object about_effect(list cards, int what, int by, int a, int b, int c, list members)
cpdef object waiting(object printings, int number, int kind, int ability)
cpdef object cost(list cards, int what, int number)
@cython.locals(found=Card)
cpdef object label(list cards, int number)
@cython.locals(found=Card)
cpdef object card(list cards, int number)
@cython.locals(found=Card)
cpdef object code(list cards, int number)
cpdef object forward(list cards, int number)
