"""Regions of interest, normalised to the game client area, aware of HUD scale and of the aspect ratio.

DBD lets players scale the HUD; elements shrink toward their anchor. A region authored at HUD scale 1.0
is transformed by scaling its offset from the anchor point. Calibrated per-resolution regions (captured
by the wizard, ``calibration/hud_<w>x<h>_<scale>.json``) always win over these defaults.

Aspect ratio
------------
The defaults are authored at 16:9 (measured at 1920x1080). How the game lays its HUD out at another
aspect ratio is NOT KNOWN, so :class:`HudLayout` offers the candidate behaviours and perception picks
the one whose regions actually read (``perception/hud_layout.py``):

``stretch``  today's behaviour: the same fractions of the client area at any aspect (a HUD that would
             be stretched with the window - the least likely, kept as the honest "nothing known").
``height``   Unreal's "shortest side" rule: the UI is scaled by the screen height relative to 1080, so
             an element keeps its size in units of screen HEIGHT and stays glued to its anchor corner,
             edge or centre (at 16:10 it covers 11 % more of the width than at 16:9).
``width``    Unreal's "scale to fit" rule, min(w / 1920, h / 1080): at an aspect narrower than 16:9
             (16:10, 4:3) that is the WIDTH - an element keeps its size in units of screen width,
             anchored to the real screen edges. (Wider than 16:9 it equals ``height``.)
``box``      the HUD laid out in a centred 16:9 box (a constrained HUD aspect ratio): at 16:10 a box
             as wide as the screen with bands above and below, at 21:9 one as high as the screen with
             bands left and right. Another DBD tool anchors its regions like this at 16:10 (research
             note 2026-12-14, technique 4 - the rule re-derived here, nothing copied).

At 16:9 (within 1 %) every model is the same layout and gives BIT-IDENTICAL pixel boxes to the code
before aspect handling (``tests/test_hud_aspect.py`` pins them). Regions with ``scope: "screen"``
describe the 3-D scene or the whole screen (heart search area, own-character mask) and keep today's
fractions under every model; ``scope: "client"`` regions come from a per-PC calibration and are
already measured in that client's fractions (no transform at all).
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from ..config.paths import data_dir

log = logging.getLogger(__name__)

_ANCHORS = {
    "top_left": (0.0, 0.0),
    "top_center": (0.5, 0.0),
    "top_right": (1.0, 0.0),
    "center": (0.5, 0.5),
    "bottom_left": (0.0, 1.0),
    "bottom_center": (0.5, 1.0),
    "bottom_right": (1.0, 1.0),
}

ASPECT_REF = 16 / 9  # the aspect ratio the default regions were authored (and verified) at
ASPECT_TOL = 0.01  # within 1 % of 16:9 (1366x768, 1600x900 ...) the layout IS the authored one
LAYOUT_MODELS = ("stretch", "height", "width", "box")
# Layout SCOPE groups: the game lays out its trial HUD and its menu screens by different rules off 16:9
# (2560x1600, 2026-12-14: the trial HUD sits in a centred 16:9 box, the menus do not). Each group has its
# own layout decision (perception/hud_layout.py); a region names its group in hud_regions.default.json.
LAYOUT_GROUPS = ("trial", "menu")
# The evidence that decides each group (the screen classifier's vote kinds; old saved records are
# attributed to a group by the kinds they were decided with).
GROUP_EVIDENCE = {"trial": frozenset({"perks"}), "menu": frozenset({"loading", "text"})}


@dataclass(frozen=True, slots=True)
class Region:
    name: str
    x: float
    y: float
    w: float
    h: float
    anchor: str = "top_left"
    calibrated: bool = False
    privacy: str = ""  # "never_ocr": other players' names live here - never OCR, crop or store it
    scope: str = "hud"  # "hud" (moves with the HUD layout) | "screen" (3-D scene) | "client" (per-PC calibration)
    group: str = "trial"  # layout scope group ("trial" HUD | "menu" screens): whose layout decision places it

    @property
    def never_ocr(self) -> bool:
        return self.privacy == "never_ocr"

    def scaled(self, hud_scale: float) -> Region:
        if hud_scale == 1.0 or self.scope == "client":
            return self
        ax, ay = _ANCHORS[self.anchor]
        nx = ax + (self.x - ax) * hud_scale
        ny = ay + (self.y - ay) * hud_scale
        return Region(
            self.name,
            nx,
            ny,
            self.w * hud_scale,
            self.h * hud_scale,
            self.anchor,
            self.calibrated,
            self.privacy,
            self.scope,
            self.group,
        )

    def to_pixels(self, width: int, height: int) -> tuple[int, int, int, int]:
        x0 = int(round(min(max(self.x, 0.0), 1.0) * width))
        y0 = int(round(min(max(self.y, 0.0), 1.0) * height))
        x1 = int(round(min(max(self.x + self.w, 0.0), 1.0) * width))
        y1 = int(round(min(max(self.y + self.h, 0.0), 1.0) * height))
        return x0, y0, max(x1 - x0, 1), max(y1 - y0, 1)

    def crop(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        x, y, cw, ch = self.to_pixels(w, h)
        return image[y : y + ch, x : x + cw]


def aspect_ratio(width: float, height: float) -> float:
    return float(width) / float(height) if height else ASPECT_REF


def is_reference_aspect(width: float, height: float) -> bool:
    """True at 16:9 (within ``ASPECT_TOL``): the authored layout applies as it is."""
    return abs(aspect_ratio(width, height) / ASPECT_REF - 1.0) < ASPECT_TOL


def aspect_name(width: float, height: float) -> str:
    """'16:9', '16:10', '4:3', '21:9' ... (nearest common name) or 'w:h' as measured."""
    a = aspect_ratio(width, height)
    for name, v in (("16:9", 16 / 9), ("16:10", 16 / 10), ("4:3", 4 / 3), ("5:4", 5 / 4), ("21:9", 64 / 27)):
        if abs(a / v - 1.0) < ASPECT_TOL:
            return name
    if abs(a / (43 / 18) - 1.0) < ASPECT_TOL:  # 3440x1440
        return "21:9"
    if abs(a / (32 / 9) - 1.0) < ASPECT_TOL:
        return "32:9"
    return f"{a:.3f}:1"


@dataclass(frozen=True, slots=True)
class HudLayout:
    """Where a region authored at 16:9 lies in a client area of another aspect ratio.

    A point authored at fraction ``v`` with anchor coordinate ``a`` maps to
    ``off + size * (a + (v - a) * k)`` per axis: the HUD's canvas (the whole client area, or the centred
    16:9 box) starts at ``off`` and spans ``size`` of the client; ``k`` scales offsets from the anchor
    (HUD scale times the aspect correction of the model). At 16:9 ``off`` = 0, ``size`` = 1 and
    ``k`` = HUD scale exactly, so every formula reduces to the one used before (bit-identical).
    """

    model: str = "stretch"
    aspect: float = ASPECT_REF
    hud_scale: float = 1.0
    off_x: float = 0.0
    off_y: float = 0.0
    size_x: float = 1.0
    size_y: float = 1.0
    kx: float = 1.0
    ky: float = 1.0

    @staticmethod
    def for_aspect(model: str, aspect: float, hud_scale: float = 1.0) -> HudLayout:
        if model not in LAYOUT_MODELS:
            raise ValueError(f"unknown HUD layout model {model!r} (known: {', '.join(LAYOUT_MODELS)})")
        r = ASPECT_REF / aspect  # > 1: narrower than 16:9 (16:10, 4:3); < 1: wider (21:9)
        if abs(1.0 / r - 1.0) < ASPECT_TOL:
            r = 1.0  # the authored aspect: one layout, exactly today's arithmetic
        hud = float(hud_scale)
        off_x = off_y = 0.0
        size_x = size_y = 1.0
        kx = ky = hud
        if r != 1.0:
            if model == "height":
                kx = hud * r
            elif model == "width":
                ky = hud / r
            elif model == "box":
                if r > 1.0:  # narrower: a box as wide as the client, bands above and below
                    size_y = 1.0 / r
                    off_y = (1.0 - size_y) / 2.0
                else:  # wider: a box as high as the client, bands left and right
                    size_x = r
                    off_x = (1.0 - size_x) / 2.0
        return HudLayout(model, float(aspect), hud, off_x, off_y, size_x, size_y, kx, ky)

    @staticmethod
    def for_frame(model: str, width: int, height: int, hud_scale: float = 1.0) -> HudLayout:
        return HudLayout.for_aspect(model, aspect_ratio(width, height), hud_scale)

    # ------------------------------------------------------------------ geometry
    @property
    def reference(self) -> bool:
        """The authored layout itself (16:9): models do not differ."""
        return (
            self.off_x == 0.0
            and self.off_y == 0.0
            and self.size_x == 1.0
            and self.size_y == 1.0
            and self.kx == self.hud_scale
            and self.ky == self.hud_scale
        )

    @property
    def geometry(self) -> tuple[float, float, float, float, float, float]:
        """What the mapping depends on (two layouts with equal geometry place every region alike)."""
        return (self.off_x, self.off_y, self.size_x, self.size_y, self.kx, self.ky)

    @property
    def unit_h(self) -> float:
        """Client-height fraction of one authored height unit: the scale of SQUARE elements whose size
        was measured as a fraction of the 16:9 height (portrait discs, perk diamonds)."""
        return self.size_y * self.ky

    def x(self, x: float, ax: float) -> float:
        """Client fraction of an authored x whose element is anchored at ``ax`` (0 left, 0.5, 1 right)."""
        return self.off_x + self.size_x * (ax + (x - ax) * self.kx)

    def y(self, y: float, ay: float) -> float:
        return self.off_y + self.size_y * (ay + (y - ay) * self.ky)

    def right(self, d: float) -> float:
        """Client x of the left edge of a right-anchored band ``d`` (authored width fraction) wide."""
        return (self.off_x + self.size_x) - self.size_x * d * self.kx

    def bottom(self, d: float) -> float:
        """Client y of the top edge of a bottom-anchored band ``d`` (authored height fraction) high."""
        return (self.off_y + self.size_y) - self.size_y * d * self.ky

    def region(self, r: Region) -> Region:
        if r.scope == "client":
            return r
        if r.scope == "screen" or self.reference:
            return r.scaled(self.hud_scale)
        ax, ay = _ANCHORS[r.anchor]
        return replace(
            r,
            x=self.x(r.x, ax),
            y=self.y(r.y, ay),
            w=r.w * self.size_x * self.kx,
            h=r.h * self.size_y * self.ky,
        )

    def regions(self, base: dict[str, Region]) -> dict[str, Region]:
        return {k: self.region(v) for k, v in base.items()}

    def describe(self) -> str:
        return f"{self.model} @ {self.aspect:.3f}:1, HUD {round(self.hud_scale * 100)} %"


def as_layout(layout: HudLayout | float) -> HudLayout:
    """A reader's ``hud_scale`` argument (a float, the 16:9 behaviour) or a full layout."""
    if isinstance(layout, HudLayout):
        return layout
    return HudLayout.for_aspect("stretch", ASPECT_REF, float(layout))


def candidate_layouts(width: int, height: int, hud_scale: float = 1.0) -> list[HudLayout]:
    """The layouts worth trying for a client of this size, most likely first.

    At 16:9 there is only one. Narrower than 16:9: height (Unreal's default "shortest side" rule),
    width (scale to fit), box (constrained 16:9 HUD), stretch. Wider: height (= scale to fit there),
    box, stretch."""
    a = aspect_ratio(width, height)
    if is_reference_aspect(width, height):
        return [HudLayout.for_aspect("stretch", a, hud_scale)]
    names = ("height", "width", "box", "stretch") if a < ASPECT_REF else ("height", "box", "stretch")
    return [HudLayout.for_aspect(n, a, hud_scale) for n in names]


def union_region(regions: list[Region]) -> Region:
    """The bounding box of several placements of one region (same name, privacy, anchor)."""
    if len(regions) == 1:
        return regions[0]
    x0 = min(r.x for r in regions)
    y0 = min(r.y for r in regions)
    x1 = max(r.x + r.w for r in regions)
    y1 = max(r.y + r.h for r in regions)
    return replace(regions[0], x=x0, y=y0, w=x1 - x0, h=y1 - y0)


def privacy_mask_rects(
    names: tuple[str, ...], width: int, height: int, hud_scale: float = 1.0, base: dict[str, Region] | None = None
) -> tuple[tuple[float, float, float, float], ...]:
    """(x, y, w, h) client fractions that cover each named region under EVERY candidate layout of a
    client of this size - for blacking out other players' names in stored video while the layout is
    not known. At 16:9 this is exactly ``regions[name].scaled(hud_scale)`` (today's mask)."""
    regs = base or load_regions()
    cands = candidate_layouts(width, height, hud_scale)
    out = []
    for n in names:
        u = union_region([c.region(regs[n]) for c in cands])
        out.append((u.x, u.y, u.w, u.h))
    return tuple(out)


def _region_from_json(name: str, r: dict[str, Any], scope: str | None = None) -> Region:
    group = str(r.get("group", "trial"))
    if group not in LAYOUT_GROUPS:
        raise ValueError(f"region {name!r}: unknown layout group {group!r} (known: {', '.join(LAYOUT_GROUPS)})")
    return Region(
        name,
        float(r["x"]),
        float(r["y"]),
        float(r["w"]),
        float(r["h"]),
        r.get("anchor", "top_left"),
        bool(r.get("calibrated")),
        str(r.get("privacy", "")),
        scope or str(r.get("scope", "hud")),
        group,
    )


def load_regions(path: Path | None = None) -> dict[str, Region]:
    raw = json.loads((path or data_dir() / "game" / "hud_regions.default.json").read_text(encoding="utf-8"))
    return {name: _region_from_json(name, r) for name, r in raw["regions"].items()}


# --------------------------------------------------------------------------- per-PC calibration files
def calibration_file(folder: Path, client_w: int, client_h: int, hud_scale: float) -> Path:
    """``hud_<w>x<h>_<scale>.json`` in the per-PC calibration folder (game client resolution, HUD %)."""
    return folder / f"hud_{int(client_w)}x{int(client_h)}_{round(hud_scale * 100)}.json"


class CalibrationStore:
    """Per-PC HUD calibration for one (client resolution, HUD scale): regions measured on THIS PC (they
    win over the defaults and are used as they are) and the HUD layout model perception decided on.

    File format (all keys optional)::

        {"regions": {"gen_counter": {"x": .., "y": .., "w": .., "h": .., "privacy": ..}, ...},
         "layouts": {"trial": {"model": "box", "decided": true, "how": "...", "votes": {...}, "aspect": "16:10"},
                     "menu": {"model": "height", "decided": true, "equivalent": ["height", "width"], ...}}}

    Files written before layout scope groups hold one ``"layout": {...}`` record instead; it is read
    for the groups whose evidence decided it and replaced by ``layouts`` at the next save.

    ``readonly`` stores never write (offline learners, probes): the per-PC folder belongs to the live app.
    ``process_readonly`` makes every store of this PROCESS read-only: the background recorder sets it (it
    reads what the app decided and never writes the app's files - also not after it has handed over).
    """

    process_readonly: ClassVar[bool] = False

    def __init__(self, path: Path, *, readonly: bool = False) -> None:
        self.path = path
        self.readonly = readonly

    def _read(self) -> dict[str, Any]:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except (OSError, ValueError):
            log.warning("HUD calibration %s unreadable - using the defaults", self.path, exc_info=True)
            return {}
        return raw if isinstance(raw, dict) else {}

    def regions(self) -> dict[str, Region]:
        """Calibrated regions (scope "client": already in this client's fractions)."""
        out: dict[str, Region] = {}
        for name, r in (self._read().get("regions") or {}).items():
            try:
                out[name] = replace(_region_from_json(name, r, scope="client"), calibrated=True)
            except (KeyError, TypeError, ValueError):
                log.warning("HUD calibration %s: region %r unusable - default kept", self.path, name)
        return out

    @staticmethod
    def _legacy_applies(rec: dict[str, Any], group: str) -> bool:
        """An old single-layout record (before layout scope groups): it speaks for a group only when ALL
        its evidence is that group's kind. Mixed evidence came from the one arbiter that blended both
        scopes (the thing that never decided at 16:10), and a record without evidence proves nothing:
        such a group stays open, which is the safe state (every candidate's name column is blacked out
        for OCR) and costs a few seconds of voting (review 9)."""
        ev = rec.get("evidence")
        kinds = set(ev.get(rec.get("model"), ()) or ()) if isinstance(ev, dict) else set()
        return bool(kinds) and kinds <= GROUP_EVIDENCE[group]

    def _layouts(self, doc: dict[str, Any]) -> dict[str, dict[str, Any]]:
        """{group: record} - the per-group records, or the old single record for the groups it covers."""
        out: dict[str, dict[str, Any]] = {}
        groups = doc.get("layouts")
        if isinstance(groups, dict):
            for g, rec in groups.items():
                if g in LAYOUT_GROUPS and isinstance(rec, dict) and rec.get("model") in LAYOUT_MODELS:
                    out[g] = rec
            return out
        old = doc.get("layout")
        if isinstance(old, dict) and old.get("model") in LAYOUT_MODELS:
            out = {g: old for g in LAYOUT_GROUPS if self._legacy_applies(old, g)}
        return out

    def layout(self, group: str = "trial") -> dict[str, Any] | None:
        """The saved layout record of one scope group (``layouts.<group>``; an old file's single
        ``layout`` record counts for the groups whose evidence it was decided with)."""
        return self._layouts(self._read()).get(group)

    def save_layout(self, record: dict[str, Any], group: str = "trial") -> bool:
        """Write one group's layout record, keeping everything else in the file (replaced as a whole).
        An old single ``layout`` record is carried over into the groups it covers, then dropped."""
        if self.readonly or CalibrationStore.process_readonly:
            return False
        try:
            doc = self._read()
            groups = self._layouts(doc)
            groups[group] = record
            doc.pop("layout", None)
            doc["layouts"] = {g: groups[g] for g in LAYOUT_GROUPS if g in groups}
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(doc, indent=1), encoding="utf-8")
            os.replace(tmp, self.path)
            return True
        except OSError:
            log.warning("could not save the HUD layout to %s", self.path, exc_info=True)
            return False
