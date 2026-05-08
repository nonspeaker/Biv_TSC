"""Path helpers."""

from __future__ import annotations

from pathlib import Path


def relative_or_name(path: Path, base: Path) -> Path:
    try:
        return path.relative_to(base)
    except ValueError:
        return Path(path.name)


def path_slug(path: Path) -> str:
    return "__".join(path.parts)

