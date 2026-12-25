"""The names of ``schema.py`` as constants: ``from .layout import *``."""

from .schema import layout

globals().update(layout())
del layout
