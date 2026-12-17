"""Contract of the live "scan" (M17): the player's own picture laid onto the ground around them.

Types only - no Qt, no model, no I/O. The producer (`perception/scan_*.py`) turns the CURRENT frame into a
``ViewDepth``; the view (`ui/scan/`) draws it. A depth source is replaceable: "ground" needs no model (a flat floor
and a known camera, like the bowl view of a car's parking camera), "model" is a learned depth network.

Binding rules (docs/FAIR_PLAY.md; docs/DECISIONS.md 2026-12-16 "live scan"):
    1. Only the player's own trial and own camera: in a trial, ``own_trial``, healthy or injured. Otherwise nothing.
    2. Memory only. No pixel, colour or depth value of the scan is written to disk, an event or a log; everything is
       dropped when the trial ends, the map is cleared or the view is switched off.
    3. PICTURE TEXTURE on upright things comes from the current frame only (at most ``MAX_AGE_S`` old). What is
       remembered is coarse grey floor tone, and shapes without any picture on them. So nobody - killer or
       survivor - stays painted in the scan after they left the screen.
    4. Nothing in it detects, marks, names or tracks a person. The HUD, the name column and the own character are
       masked out before anything else. Changed 2026-12-17 (coordinator): the own character stays out of the floor
       and the memory, but the pixels of its box may be drawn from the CURRENT frame (rule 3) as an upright card at
       the player's place, with the HUD boxes and the name column still masked in it; never remembered. (The game's
       own prompt, progress label or skill check inside that box can show, at most one view old: the player's own
       HUD, no names.)
    5. It is a drawing, never evidence: the localizer, the match model and the learners do not read it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

MAX_AGE_S = 0.5


@dataclass(frozen=True, slots=True)
class ViewCamera:
    """The game's camera as measured on recordings (docs/research/2026-12-16/depth.md): height above the floor,
    pitch downwards, distance behind the character. ``hfov_deg`` is horizontal, of the 16:9 trial picture."""

    hfov_deg: float
    pitch_deg: float = 13.0
    height_m: float = 1.7
    arm_m: float = 2.7


@dataclass(frozen=True, slots=True)
class ViewDepth:
    """Metres along the optical axis per pixel of a small grid over the 16:9 trial picture; NaN = unknown (HUD, own
    character, sky, too far). Never a guess where nothing is known."""

    ts_ns: int
    depth_m: np.ndarray  # float32, (h, w)
    camera: ViewCamera
    source: str = "ground"  # "ground" | "model"
    metric: bool = False  # True only when the scale was measured, not assumed


class DepthSource(Protocol):
    name: str

    def depth(self, bgr: np.ndarray, ts_ns: int, camera: ViewCamera) -> ViewDepth | None: ...
