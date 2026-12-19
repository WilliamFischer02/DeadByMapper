"""Which build is this: the release number plus the commit an exe was built from.

``__version__`` (x.y.z, see CHANGELOG.md) names a release. The build stamp says exactly which commit a built exe
holds: a small JSON file the build writes into the bundle (``packaging/deadbymapper.spec`` -> ``data/build_info.json``).
A run from the repository has no stamp and says "source".

Nothing here may raise or start a process: it is read at startup, by ``--version`` and by the crash report.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from . import __version__

STAMP_FILE = "build_info.json"


def read_stamp(path: Path) -> dict[str, str]:
    """The stamp at ``path`` as plain strings; empty when there is none or it cannot be read."""
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(doc, dict):
        return {}
    out = {k: str(doc[k]) for k in ("version", "commit", "built") if isinstance(doc.get(k), str) and doc[k]}
    if doc.get("dirty") is True:
        out["dirty"] = "yes"
    return out


@lru_cache(maxsize=1)
def stamp() -> dict[str, str]:
    from .config import paths

    try:
        return read_stamp(paths.data_dir() / STAMP_FILE)
    except Exception:  # a path that cannot be worked out is "no stamp", never a failed start
        return {}


def commit() -> str:
    """Short commit of the build ("" from source); "+" appended when the build had uncommitted changes."""
    s = stamp()
    if not s.get("commit"):
        return ""
    return s["commit"] + ("+" if s.get("dirty") else "")


def describe(version: str, s: dict[str, str]) -> str:
    if not s.get("commit"):
        return f"{version} (source)"
    text = f"{version} (build {s['commit']}{'+' if s.get('dirty') else ''}"
    if s.get("built"):
        text += f", {s['built'][:10]}"
    return text + ")"


def label() -> str:
    """ "4.5.3 (build 1a2b3c4, 2026-12-19)" for an exe, "4.5.3 (source)" from the repository."""
    return describe(__version__, stamp())
