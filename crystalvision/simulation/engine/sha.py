"""SHA-256 for small things.

``hashlib`` loads OpenSSL, which takes 4 MB in every process. This one is a few
times slower (about 200 MB/s), so what hashes a lot, like the recorder of a game,
uses ``hashlib``.
"""

from __future__ import annotations

try:
    from _sha2 import sha256
except ImportError:  # before Python 3.12
    from hashlib import sha256

__all__ = ["sha256"]
