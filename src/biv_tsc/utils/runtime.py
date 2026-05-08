"""Runtime helpers."""

from __future__ import annotations

import os


def configure_runtime(numba_cache_dir: str = "/tmp/numba_cache") -> None:
    os.environ.setdefault("NUMBA_CACHE_DIR", numba_cache_dir)

