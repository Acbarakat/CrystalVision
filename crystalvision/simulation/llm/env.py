"""Load a ``.env`` file so ``LANGFUSE_*`` and ``OLLAMA_*`` need not be exported.

The command line entry points (``simulate.py``, ``python -m
crystalvision.simulation.llm``) call :func:`load_env` once at startup. It uses
python-dotenv's standard behavior: the nearest ``.env`` found walking up from
the working directory is read, and variables already present in the process
environment win (``override=False``). No value is ever printed or logged.

Set ``CRYSTALVISION_LOAD_DOTENV=0`` to skip it (the test suite does, so a
developer's real keys can never make a test reach the network).
"""

from __future__ import annotations

import os

from dotenv import find_dotenv, load_dotenv

OPT_OUT_VARIABLE = "CRYSTALVISION_LOAD_DOTENV"


def load_env() -> str | None:
    """Load the nearest ``.env`` into ``os.environ``; return its path or None.

    Existing environment variables are kept. Returns None when no file was
    found or loading was switched off with ``CRYSTALVISION_LOAD_DOTENV=0``.
    """
    if os.environ.get(OPT_OUT_VARIABLE, "").lower() in ("0", "false", "no"):
        return None
    path = find_dotenv(usecwd=True)
    if not path:
        return None
    load_dotenv(path, override=False)
    return path
