"""Conversions every view builder uses: plain, finite Python numbers and lists for QML."""

from __future__ import annotations

import math
from typing import Any


def _r(v: float, q: float = 0.05) -> float:
    v = _f(v, -1.0)
    return round(v / q) * q if v != -1.0 else -1.0


def _plain(v: Any) -> list[Any]:
    """A JavaScript array as a Python list (PySide hands some over as a QJSValue)."""
    if hasattr(v, "toVariant"):
        v = v.toVariant()
    return list(v) if isinstance(v, (list, tuple)) else []


def _f(v: Any, default: float = 0.0, nd: int | None = None) -> float:
    """A plain, finite Python float for QML. Sensors may hand us numpy scalars (QML cannot convert a
    PyObjectWrapper to double), None or NaN; all of those become ``default``."""
    try:
        x = float(v)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(x):
        return default
    return round(x, nd) if nd is not None else x


def _i(v: Any, default: int = 0) -> int:
    try:
        return int(v)
    except (TypeError, ValueError, OverflowError):
        return default
