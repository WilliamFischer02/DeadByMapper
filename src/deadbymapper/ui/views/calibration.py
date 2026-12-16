"""The Calibrate page: the mouse turn rate the player may type in, and how sure the one in use is."""

from __future__ import annotations

import math
from typing import Any

from .common import _f, _i

# Mouse turn rate the player may type in (degrees of camera yaw per mouse count). Outside this the
# number is a typo: 0.001 deg = 360 000 counts per turn, 2 deg = 180 counts per turn.
DPC_MIN = 0.001
DPC_MAX = 2.0


def parse_turn_rate(value: Any, unit: str) -> float | None:
    """A typed-in turn rate -> degrees per count, or None when it is not a plausible number.
    ``unit``: "turn" = mouse counts for a full 360 degree turn, "deg" = degrees per count.
    Typed text may group thousands ("7,200") or use a decimal comma for degrees ("0,05")."""
    if isinstance(value, str):
        value = value.strip().replace(" ", "").replace(" ", "").replace("°", "")
        if unit == "deg" and "," in value and "." not in value:
            value = value.replace(",", ".")
        else:
            value = value.replace(",", "")
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v) or v <= 0:
        return None
    dpc = 360.0 / v if unit == "turn" else v if unit == "deg" else float("nan")
    if not math.isfinite(dpc) or not DPC_MIN <= dpc <= DPC_MAX:
        return None
    return dpc


def calibration_level(source: str, rel_sigma: float | None, settled: bool) -> float:
    """How sure the turn rate is, 0..1, for a level meter (the page never shows the raw sigma).
    -1 = not a measurement at all (typed in: as sure as the player's number)."""
    if source == "simulator":
        return 1.0
    if source == "settings":
        return -1.0
    if source in ("seed", "carried"):
        # a real measurement, but not of THESE settings on THIS PC: never better than "getting there"
        if rel_sigma is None or not math.isfinite(rel_sigma):
            return 0.2
        return round(min(max(1.0 - float(rel_sigma) / 0.25, 0.08), 0.6), 3)
    if source != "learned":
        return 0.08  # the placeholder: a rough guess that only gets the breadcrumb's shape roughly right
    if rel_sigma is None or not math.isfinite(rel_sigma):
        level = 0.3
    else:
        # +-25 % or worse = barely started, +-5 % = solid, +-2 % = as good as it gets
        level = min(max(1.0 - float(rel_sigma) / 0.25, 0.08), 1.0)
    return round(max(level, 0.8) if settled else level, 3)


def calibration_word(source: str, level: float) -> str:
    if source == "simulator":
        return "Simulator value"
    if source == "settings":
        return "Your number"
    if source == "carried":
        return "Carried over"
    if source == "seed":
        return "Starting value"
    if source != "learned":
        return "Rough guess"
    return "Solid" if level >= 0.75 else "Getting there" if level >= 0.4 else "Rough"


def calibration_view_dict(cv: Any) -> dict[str, Any]:
    source = str(getattr(cv, "source", "placeholder") or "placeholder")
    dpc = _f(getattr(cv, "deg_per_count", 0.0))
    rel = getattr(cv, "rel_sigma", None)
    rel_f = _f(rel, float("nan")) if rel is not None else None
    settled = bool(getattr(cv, "settled", False))
    level = calibration_level(source, rel_f if rel_f is None or math.isfinite(rel_f) else None, settled)
    return {
        "source": source,
        "degPerCount": round(dpc, 5),
        "countsPerTurn": _i(round(_f(getattr(cv, "counts_per_turn", 0.0)))),
        "level": level,
        "word": calibration_word(source, level),
        # amber badge on the rail: the breadcrumb's shape is still only roughly right
        "rough": source in ("placeholder", "seed", "carried") or (source == "learned" and not settled and level < 0.75),
        # one line: where the number comes from and what was assumed (input/turn_prior.py)
        "detail": str(getattr(cv, "detail", "") or ""),
        "settled": settled,
        "trials": _i(getattr(cv, "trials", 0)),
        "sensitivity": str(getattr(cv, "game_sensitivity", "") or ""),
        "fov": str(getattr(cv, "game_fov", "") or ""),
    }
